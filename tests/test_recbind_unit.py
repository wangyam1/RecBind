"""Comprehensive local unit tests for RecBind (runs on CPU/MPS in seconds without downloading checkpoints)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from recbind.backbones.languagebind_pure import (
    LanguageBindModalitySpec,
    PureCLIPTextEncoder,
    PureLanguageBindVisionEncoder,
    _merge_and_remap_state_dict,
)
from recbind.models.losses import (
    RecBindCompositeLoss,
    Stage1ManifoldAlignmentLoss,
    compute_gram_volume_matrix,
)
from recbind.models.recbind import RecBindModel, VALID_TOPOLOGIES
from recbind.utils.metrics import compute_classification_metrics, compute_modality_gap, compute_retrieval_metrics
from recbind.utils.spectral import run_spectral_diagnostics


def _mini_spec(modality: str, add_time: bool = False, num_frames: int = 1, img_sz=(28, 28)) -> LanguageBindModalitySpec:
    return LanguageBindModalitySpec(
        modality=modality,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        image_size=img_sz,
        patch_size=14,
        num_frames=num_frames,
        add_time_attn=add_time,
        projection_dim=32,
        text_hidden_size=32,
        text_intermediate_size=64,
        text_num_hidden_layers=2,
        text_num_attention_heads=4,
        text_vocab_size=256,
        text_max_position_embeddings=16,
    )


def test_split_equivalence_and_lora_merge() -> None:
    # 1) 4D audio/thermal/image split equivalence
    spec_a = _mini_spec("image", add_time=False, num_frames=1, img_sz=(28, 28))
    enc_a = PureLanguageBindVisionEncoder(spec_a, split_layer=2).freeze()
    x_img = torch.randn(2, 3, 28, 28)
    full_out = enc_a(x_img, thought_tokens=None)
    h_mid = enc_a.encode_early(x_img)
    split_out = enc_a.encode_late(h_mid, thought_tokens=None, return_attn=True)
    assert torch.allclose(full_out["embed"], split_out["embed"], atol=1e-6), "4D split mismatch!"
    assert split_out["cls_attn"].shape == (2, 1, 4)

    # 2) 5D video with temporal attention split equivalence + thought token injection
    spec_v = _mini_spec("video", add_time=True, num_frames=4, img_sz=(28, 28))
    enc_v = PureLanguageBindVisionEncoder(spec_v, split_layer=2).freeze()
    x_vid = torch.randn(2, 3, 4, 28, 28)
    full_v = enc_v(x_vid)
    h_mid_v = enc_v.encode_early(x_vid)
    split_v = enc_v.encode_late(h_mid_v, thought_tokens=None)
    assert torch.allclose(full_v["embed"], split_v["embed"], atol=1e-6), "5D video split mismatch!"

    thoughts = torch.randn(2, 3, 64, requires_grad=True)
    rec_v = enc_v.encode_late(h_mid_v, thought_tokens=thoughts, return_attn=True)
    assert rec_v["embed"].shape == (2, 32)
    assert rec_v["cls_attn"].shape == (2, 4, 4)
    rec_v["embed"].sum().backward()
    assert thoughts.grad is not None and thoughts.grad.abs().sum().item() > 0, "No grad through frozen late video ViT!"
    assert all(p.grad is None for p in enc_v.parameters()), "Frozen video encoder received gradients!"

    # 3) LoRA merge test
    spec_th = _mini_spec("thermal")
    spec_th.lora_r = 2
    spec_th.lora_alpha = 16.0
    w_base = torch.ones(64, 64)
    lora_a = torch.full((2, 64), 0.5)
    lora_b = torch.full((64, 2), 0.25)
    raw_sd = {
        "vision_model.encoder.base_model.model.layers.0.self_attn.q_proj.weight": w_base.clone(),
        "vision_model.encoder.base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": lora_a,
        "vision_model.encoder.base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight": lora_b,
    }
    v_sd, _ = _merge_and_remap_state_dict(raw_sd, spec_th)
    expected = w_base + (16.0 / 2.0) * (lora_b @ lora_a)
    assert torch.allclose(v_sd["layers.0.self_attn.q_proj.weight"], expected, atol=1e-6), "LoRA merge failed!"

    # 4) Text encoder forward
    txt_enc = PureCLIPTextEncoder(spec_a).freeze()
    ids = torch.tensor([[1, 12, 45, 255, 0, 0], [1, 7, 255, 0, 0, 0]])
    mask = (ids != 0).long()
    te = txt_enc(ids, mask)
    assert te.shape == (2, 32)
    assert torch.allclose(te.norm(dim=-1), torch.ones(2), atol=1e-5)
    print("[PASS] test_split_equivalence_and_lora_merge")


def test_all_topologies_stage1_stage2_and_halting() -> None:
    spec_v = _mini_spec("video", add_time=True, num_frames=4, img_sz=(28, 28))
    spec_a = _mini_spec("audio", add_time=False, num_frames=1, img_sz=(28, 56))
    enc_v = PureLanguageBindVisionEncoder(spec_v, split_layer=2).freeze()
    enc_a = PureLanguageBindVisionEncoder(spec_a, split_layer=2).freeze()

    x_v = torch.randn(4, 3, 4, 28, 28)
    x_a = torch.randn(4, 3, 28, 56)
    hv = enc_v.encode_early(x_v)
    ha = enc_a.encode_early(x_a)
    text_embs = F.normalize(torch.randn(4, 32), dim=-1)
    class_protos = F.normalize(torch.randn(6, 32), dim=-1)
    labels = torch.tensor([0, 2, 4, 1])

    s1_loss_fn = Stage1ManifoldAlignmentLoss()
    ret_loss_fn = RecBindCompositeLoss(task_type="retrieval")
    cls_loss_fn = RecBindCompositeLoss(task_type="classification")

    for topo in VALID_TOPOLOGIES:
        model = RecBindModel(enc_v, enc_a, topology=topo, num_thoughts=3, max_rounds=3, num_semantic_anchors=6)
        if model.arbitrator is not None:
            model.arbitrator.set_semantic_anchors(class_protos)

        # Stage-1 check (for recursive topologies)
        if topo not in ("zero_shot", "late_fusion"):
            out_s1 = model.forward_stage1(hv, ha)
            l1 = s1_loss_fn(out_s1)
            assert torch.isfinite(l1["loss"])
            l1["loss"].backward()
            model.zero_grad(set_to_none=True)

        # Stage-2 joint + single + corrupted check (both retrieval and classification!)
        out_j = model.forward_joint(hv, ha, text_anchors=class_protos, num_rounds=3, return_thoughts=(topo not in ("zero_shot", "late_fusion")))
        out_sa = model.forward_single("a", hv, num_rounds=3)
        out_sb = model.forward_single("b", ha, num_rounds=3)
        assert out_j["final_fused"].shape == (4, 32)
        assert out_sa["final_embed"].shape == (4, 32)
        assert out_sb["final_embed"].shape == (4, 32)

        if topo != "zero_shot":
            l_ret = ret_loss_fn(out_j, model.logit_scale, text_embeds=text_embs, out_single_a=out_sa, out_single_b=out_sb, out_corrupted=out_j)
            assert torch.isfinite(l_ret["loss"])
            l_ret["loss"].backward()
            has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.trainable_parameters())
            assert has_grad, f"No gradient for topology={topo}!"
            assert all(p.grad is None for p in enc_v.parameters())
            assert all(p.grad is None for p in enc_a.parameters())
            model.zero_grad(set_to_none=True)

            out_j2 = model.forward_joint(hv, ha, text_anchors=class_protos, num_rounds=3)
            l_cls = cls_loss_fn(out_j2, model.logit_scale, class_protos=class_protos, labels=labels)
            assert torch.isfinite(l_cls["loss"])
            l_cls["loss"].backward()
            model.zero_grad(set_to_none=True)

        # Adaptive halting eval check
        model.eval()
        with torch.no_grad():
            h_low = model.forward_joint(hv, ha, text_anchors=class_protos, num_rounds=3, halt_threshold=0.0)
            h_high = model.forward_joint(hv, ha, text_anchors=class_protos, num_rounds=3, halt_threshold=1.01)
            if topo not in ("zero_shot", "late_fusion"):
                assert float(h_high["rounds_executed"].mean().item()) == 1.0
                assert float(h_low["rounds_executed"].mean().item()) == 3.0

    print("[PASS] test_all_topologies_stage1_stage2_and_halting")


def test_gram_volume_and_metrics() -> None:
    a = F.normalize(torch.randn(8, 32), dim=-1)
    # Collinear triplet must have near-zero volume
    vol_same = compute_gram_volume_matrix(a, a, a).diag()
    assert (vol_same < 2e-3).all(), f"Expected ~0 volume for identical vectors, got {vol_same}"
    # Orthogonal triplet must have volume ~1
    e1 = torch.zeros(1, 32); e1[0, 0] = 1.0
    e2 = torch.zeros(1, 32); e2[0, 1] = 1.0
    e3 = torch.zeros(1, 32); e3[0, 2] = 1.0
    vol_orth = compute_gram_volume_matrix(e1, e2, e3)[0, 0]
    assert abs(vol_orth.item() - 1.0) < 1e-3, f"Expected 1.0 for orthogonal triad, got {vol_orth.item()}"

    rm = compute_retrieval_metrics(a @ a.t())
    assert rm["R@1"] == 100.0 and rm["MedR"] == 1.0
    cm = compute_classification_metrics(a, a, torch.arange(8))
    assert cm["Top1"] == 100.0 and cm["MacroF1"] == 100.0
    mg = compute_modality_gap(a, a)
    assert mg["modality_gap_l2"] < 1e-5 and abs(mg["paired_cosine"] - 1.0) < 1e-5
    sp = run_spectral_diagnostics(torch.randn(64, 32), torch.randn(64, 32), k=8, q=16)
    assert sp["rank_a"]["erank"] > 1.0 and 0.0 <= sp["grassmann_omega_8"] <= 1.0
    print("[PASS] test_gram_volume_and_metrics")


if __name__ == "__main__":
    test_split_equivalence_and_lora_merge()
    test_all_topologies_stage1_stage2_and_halting()
    test_gram_volume_and_metrics()
    print("\nALL RECBIND UNIT TESTS PASSED!")
