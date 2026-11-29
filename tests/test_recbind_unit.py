"""Comprehensive local unit tests for RecBind (runs on CPU/MPS in seconds without downloading checkpoints)."""

from __future__ import annotations

import math
import os
import tempfile

from PIL import Image
import torch
import torch.nn.functional as F

from recbind.backbones.languagebind_pure import (
    LanguageBindModalitySpec,
    PureCLIPTextEncoder,
    PureLanguageBindVisionEncoder,
    _merge_and_remap_state_dict,
)
from recbind.data.llvip_dataset import LLVIPDataset, partition_llvip_image_names
from recbind.models.losses import (
    RecBindCompositeLoss,
    Stage1ManifoldAlignmentLoss,
    _resolve_scale,
    compute_gram_volume_matrix,
    symmetric_infonce,
)
from recbind.models.recbind import NON_RECURSIVE_TOPOLOGIES, RecBindModel, VALID_TOPOLOGIES
from recbind.utils.metrics import compute_classification_metrics, compute_modality_gap, compute_retrieval_metrics
from recbind.utils.spectral import run_spectral_diagnostics
from scripts.train_recbind import corrupt_mid_features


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


def test_resolve_scale_and_no_double_exp() -> None:
    # Verify exact single-exp behavior and finite gradients even at/above ln(100)
    x = F.normalize(torch.randn(4, 32), dim=-1)
    y = F.normalize(torch.randn(4, 32), dim=-1)

    # LanguageBind default log-scale -> scale ~ 14.2857 (NOT exp(14.2857)!)
    ls_lb = torch.tensor(2.659260036932778, requires_grad=True)
    sc_lb = _resolve_scale(ls_lb, is_log_scale=True)
    assert abs(float(sc_lb.item()) - 14.2857) < 1e-2

    # ImageBind saturated log-scale ln(100) and above-clamp value 10.0 -> finite loss & finite grad!
    for val in (math.log(100.0), 10.0, 0.0):
        ls = torch.tensor(val, requires_grad=True)
        loss = symmetric_infonce(x, y, ls, is_log_scale=True)
        assert torch.isfinite(loss), f"Non-finite loss for log_scale={val}"
        loss.backward()
        assert ls.grad is not None and torch.isfinite(ls.grad), f"Non-finite grad for log_scale={val}: {ls.grad}"

    # Verify passing already-exponentiated scale with is_log_scale=False matches raw log-scale with is_log_scale=True
    ls_ref = torch.tensor(2.659260036932778)
    l_raw = symmetric_infonce(x, y, ls_ref, is_log_scale=True)
    l_pre = symmetric_infonce(x, y, _resolve_scale(ls_ref, is_log_scale=True), is_log_scale=False)
    assert torch.allclose(l_raw, l_pre, atol=1e-6)
    print("[PASS] test_resolve_scale_and_no_double_exp")


def test_all_topologies_stage1_stage2_params_and_halting() -> None:
    torch.manual_seed(0)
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

    param_counts = {}

    for topo in VALID_TOPOLOGIES:
        model = RecBindModel(enc_v, enc_a, topology=topo, num_thoughts=3, max_rounds=3, num_semantic_anchors=6)
        param_counts[topo] = model.parameter_summary()["trainable_M"]
        # LanguageBind init logit_scale must stay exact 2.6592
        assert abs(float(model.logit_scale.item()) - spec_v.logit_scale_init) < 1e-5

        if model.arbitrator is not None:
            model.arbitrator.set_semantic_anchors(class_protos)

        # Verify lora_late exact init equivalence (B=0 => matches frozen encode_late!)
        if topo == "lora_late":
            with torch.no_grad():
                ref_v = enc_v.encode_late(hv, return_attn=True)
                ref_a = enc_a.encode_late(ha, return_attn=True)
                lo_v = model.lora_a(enc_v, hv, return_attn=True)
                lo_a = model.lora_b(enc_a, ha, return_attn=True)
                assert torch.allclose(ref_v["embed"], lo_v["embed"], atol=1e-5), "LoRA video init mismatch!"
                assert torch.allclose(ref_a["embed"], lo_a["embed"], atol=1e-5), "LoRA audio init mismatch!"
                assert torch.allclose(ref_v["cls_attn"], lo_v["cls_attn"], atol=1e-5)

        # Stage-1 check (for recursive topologies)
        if topo not in NON_RECURSIVE_TOPOLOGIES:
            out_s1 = model.forward_stage1(hv, ha)
            l1 = s1_loss_fn(out_s1)
            assert torch.isfinite(l1["loss"])
            l1["loss"].backward()
            model.zero_grad(set_to_none=True)

        # Stage-2 joint + single + corrupted (with corrupt_mask_a!) check
        out_j = model.forward_joint(
            hv, ha, text_anchors=class_protos, num_rounds=3, return_thoughts=(topo not in NON_RECURSIVE_TOPOLOGIES)
        )
        out_sa = model.forward_single("a", hv, num_rounds=3, r1_cache=out_j.get("r1_a"))
        out_sb = model.forward_single("b", ha, num_rounds=3, r1_cache=out_j.get("r1_b"))
        assert out_j["final_fused"].shape == (4, 32)
        assert out_sa["final_embed"].shape == (4, 32)
        assert out_sb["final_embed"].shape == (4, 32)

        if topo != "zero_shot":
            hv_c, ha_c, mask_a = corrupt_mid_features(hv, ha, return_mask=True)
            out_corr = model.forward_joint(hv_c, ha_c, text_anchors=class_protos, num_rounds=3)
            l_ret = ret_loss_fn(
                out_j,
                model.logit_scale,
                text_embeds=text_embs,
                out_single_a=out_sa,
                out_single_b=out_sb,
                out_corrupted=out_corr,
                corrupt_mask_a=mask_a,
            )
            assert torch.isfinite(l_ret["loss"])
            l_ret["loss"].backward()
            has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.trainable_parameters())
            assert has_grad, f"No gradient for topology={topo}!"
            assert all(p.grad is None for p in enc_v.parameters())
            assert all(p.grad is None for p in enc_a.parameters())
            model.zero_grad(set_to_none=True)

            out_j2 = model.forward_joint(hv, ha, text_anchors=class_protos, num_rounds=3)
            out_corr2 = model.forward_joint(hv_c, ha_c, text_anchors=class_protos, num_rounds=3)
            l_cls = cls_loss_fn(
                out_j2,
                model.logit_scale,
                class_protos=class_protos,
                labels=labels,
                out_corrupted=out_corr2,
                corrupt_mask_a=mask_a,
            )
            assert torch.isfinite(l_cls["loss"])
            l_cls["loss"].backward()
            model.zero_grad(set_to_none=True)

        # Adaptive halting eval check
        model.eval()
        with torch.no_grad():
            h_low = model.forward_joint(hv, ha, text_anchors=class_protos, num_rounds=3, halt_threshold=0.0)
            h_high = model.forward_joint(hv, ha, text_anchors=class_protos, num_rounds=3, halt_threshold=1.01)
            if topo not in NON_RECURSIVE_TOPOLOGIES:
                assert float(h_high["rounds_executed"].mean().item()) == 1.0
                assert float(h_low["rounds_executed"].mean().item()) == 3.0

    # Active parameter budget assertions
    assert param_counts["zero_shot"] == 0.0
    assert param_counts["self_rec_a"] < param_counts["unidir_b2a"] < param_counts["bidir"]
    assert param_counts["self_rec_b"] < param_counts["unidir_a2b"] < param_counts["bidir"]
    assert abs(param_counts["late_fusion_arb"] - param_counts["bidir"]) / param_counts["bidir"] < 0.15
    assert abs(param_counts["lora_late"] - param_counts["bidir"]) / param_counts["bidir"] < 0.15
    print("[PASS] test_all_topologies_stage1_stage2_params_and_halting")


def test_stage1_zero_target_mixing() -> None:
    torch.manual_seed(1)
    spec_v = _mini_spec("image", add_time=False, num_frames=1, img_sz=(28, 28))
    spec_a = _mini_spec("thermal", add_time=False, num_frames=1, img_sz=(28, 28))
    enc_v = PureLanguageBindVisionEncoder(spec_v, split_layer=2).freeze()
    enc_a = PureLanguageBindVisionEncoder(spec_a, split_layer=2).freeze()
    model = RecBindModel(enc_v, enc_a, topology="bidir", num_thoughts=4, max_rounds=3).eval()

    ha = enc_v.encode_early(torch.randn(3, 3, 28, 28))
    hb = enc_a.encode_early(torch.randn(3, 3, 28, 28))
    ha_alt = enc_v.encode_early(torch.randn(3, 3, 28, 28) * 10.0)
    hb_alt = enc_a.encode_early(torch.randn(3, 3, 28, 28) * 10.0)

    with torch.no_grad():
        out_ref = model.forward_stage1(ha, hb)
        out_diff_a = model.forward_stage1(ha_alt, hb)
        out_diff_b = model.forward_stage1(ha, hb_alt)

    # `in_a` must depend ONLY on partner `hb` (ZERO `tgt_a` mixing!)
    assert torch.allclose(out_ref["in_a"], out_diff_a["in_a"], atol=1e-6), "Stage-1 target leakage into in_a!"
    assert torch.allclose(out_ref["in_a"], model._apply_inner("a", out_ref["proj_b2a"], round_idx=1), atol=1e-6)
    # `in_b` must depend ONLY on partner `ha` (ZERO `tgt_b` mixing!)
    assert torch.allclose(out_ref["in_b"], out_diff_b["in_b"], atol=1e-6), "Stage-1 target leakage into in_b!"
    assert torch.allclose(out_ref["in_b"], model._apply_inner("b", out_ref["proj_a2b"], round_idx=1), atol=1e-6)
    print("[PASS] test_stage1_zero_target_mixing")


def test_open_retrieval_saved_default_anchors() -> None:
    torch.manual_seed(2)
    spec_v = _mini_spec("video", add_time=True, num_frames=4, img_sz=(28, 28))
    spec_a = _mini_spec("audio", add_time=False, num_frames=1, img_sz=(28, 56))
    enc_v = PureLanguageBindVisionEncoder(spec_v, split_layer=2).freeze()
    enc_a = PureLanguageBindVisionEncoder(spec_a, split_layer=2).freeze()

    hv = enc_v.encode_early(torch.randn(3, 3, 4, 28, 28))
    ha = enc_a.encode_early(torch.randn(3, 3, 28, 56))
    train_anchors = F.normalize(torch.randn(16, 32), dim=-1)

    for topo in ("bidir", "late_fusion_arb", "lora_late"):
        m1 = RecBindModel(enc_v, enc_a, topology=topo, num_thoughts=3, max_rounds=3, num_semantic_anchors=16)
        assert m1.arbitrator is not None
        assert not bool(m1.arbitrator.anchors_initialized.item())
        m1.arbitrator.set_semantic_anchors(train_anchors)
        assert bool(m1.arbitrator.anchors_initialized.item())

        trainable_sd = {
            k: v.detach().cpu()
            for k, v in m1.state_dict().items()
            if not (k.startswith("encoder_a.") or k.startswith("encoder_b."))
        }
        assert "arbitrator.default_anchors" in trainable_sd
        assert "arbitrator.anchors_initialized" in trainable_sd

        m2 = RecBindModel(
            enc_v,
            enc_a,
            topology=topo,
            num_thoughts=3,
            max_rounds=3,
            num_semantic_anchors=16,
            late_fusion_hidden_dim=m1.late_fusion_hidden_dim,
            lora_rank=m1.lora_rank,
        )
        m2.load_state_dict(trainable_sd, strict=False)
        assert m2.arbitrator is not None
        assert bool(m2.arbitrator.anchors_initialized.item())
        assert torch.allclose(m2.arbitrator.default_anchors, train_anchors, atol=1e-6)

        m2.eval()
        with torch.no_grad():
            o_none = m2.forward_joint(hv, ha, text_anchors=None, num_rounds=3)
            o_explicit = m2.forward_joint(hv, ha, text_anchors=train_anchors, num_rounds=3)
            assert torch.allclose(o_none["final_fused"], o_explicit["final_fused"], atol=1e-6)
    print("[PASS] test_open_retrieval_saved_default_anchors")


def test_llvip_train_val_stem_disjointness() -> None:
    # 1) Pure helper test
    names = [f"{i:06d}.jpg" for i in range(100)]
    tr_n = partition_llvip_image_names(names, split="train", val_ratio=0.15, seed=42)
    va_n = partition_llvip_image_names(names, split="val", val_ratio=0.15, seed=42)
    te_n = partition_llvip_image_names(names, split="test", val_ratio=0.15, seed=42)
    assert len(tr_n) == 85 and len(va_n) == 15 and len(te_n) == 100
    assert set(tr_n).isdisjoint(set(va_n))
    assert set(tr_n) | set(va_n) == set(names)
    assert tr_n == partition_llvip_image_names(names, split="train", val_ratio=0.15, seed=42)

    # 2) Full LLVIPDataset mock directory test (both cls with fg/bg crops AND retrieval)
    with tempfile.TemporaryDirectory() as tmpdir:
        for sub in ("visible/train", "visible/test", "infrared/train", "infrared/test", "Annotations"):
            os.makedirs(os.path.join(tmpdir, sub), exist_ok=True)
        img = Image.new("RGB", (320, 240), color=(30, 40, 50))
        xml_tpl = (
            "<annotation><size><width>320</width><height>240</height></size>"
            "<object><name>person</name><bndbox><xmin>40</xmin><ymin>40</ymin>"
            "<xmax>120</xmax><ymax>160</ymax></bndbox></object></annotation>"
        )
        for i in range(20):
            stem = f"tr_{i:04d}"
            img.save(os.path.join(tmpdir, "visible/train", f"{stem}.jpg"))
            img.save(os.path.join(tmpdir, "infrared/train", f"{stem}.jpg"))
            with open(os.path.join(tmpdir, "Annotations", f"{stem}.xml"), "w", encoding="utf-8") as f:
                f.write(xml_tpl)
        for i in range(6):
            stem = f"te_{i:04d}"
            img.save(os.path.join(tmpdir, "visible/test", f"{stem}.jpg"))
            img.save(os.path.join(tmpdir, "infrared/test", f"{stem}.jpg"))
            with open(os.path.join(tmpdir, "Annotations", f"{stem}.xml"), "w", encoding="utf-8") as f:
                f.write(xml_tpl)

        for mode in ("cls", "retrieval"):
            ds_tr = LLVIPDataset(tmpdir, split="train", mode=mode, seed=42)
            ds_va = LLVIPDataset(tmpdir, split="val", mode=mode, seed=42)
            ds_te = LLVIPDataset(tmpdir, split="test", mode=mode, seed=42)
            assert len(ds_tr) > 0 and len(ds_va) > 0 and len(ds_te) > 0

            def _base_stems(ds: LLVIPDataset) -> set:
                stems = set()
                for s in ds.samples:
                    sid = str(s["sample_id"])
                    if sid.endswith("_fg") or sid.endswith("_bg"):
                        sid = sid[:-3]
                    stems.add(sid)
                return stems

            tr_stems = _base_stems(ds_tr)
            va_stems = _base_stems(ds_va)
            te_stems = _base_stems(ds_te)
            assert tr_stems.isdisjoint(va_stems), f"Train/val stem leakage in mode={mode}!"
            assert tr_stems.isdisjoint(te_stems) and va_stems.isdisjoint(te_stems)
            assert len(tr_stems) == 17 and len(va_stems) == 3 and len(te_stems) == 6
    print("[PASS] test_llvip_train_val_stem_disjointness")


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
    test_resolve_scale_and_no_double_exp()
    test_all_topologies_stage1_stage2_params_and_halting()
    test_stage1_zero_target_mixing()
    test_open_retrieval_saved_default_anchors()
    test_llvip_train_val_stem_disjointness()
    test_gram_volume_and_metrics()
    print("\nALL RECBIND UNIT TESTS PASSED!")
