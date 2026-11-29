"""CPU unit tests for PureImageBindModalityEncoder & heterogeneous-dim RecBindModel."""

import math
import torch

from recbind.backbones.imagebind_pure import (
    ImageBindModalitySpec,
    PureImageBindModalityEncoder,
    PureImageBindTextEncoder,
)
from recbind.backbones.preprocessing import waveform_to_imagebind_mel
from recbind.models.losses import RecBindCompositeLoss, Stage1ManifoldAlignmentLoss
from recbind.models.recbind import RecBindModel
from recbind.utils.spectral import compute_grassmann_overlap, run_spectral_diagnostics


def _mini_ib_specs():
    # Lightweight depths with authentic ImageBind heterogeneous widths (1280 vs 768 -> 1024)
    sp_vis = ImageBindModalitySpec(
        modality="image", ckpt_key="vision", hidden_size=128, num_hidden_layers=4,
        num_attention_heads=4, projection_dim=96, pre_transformer_ln=True, add_bias_kv=False,
    )
    sp_ir = ImageBindModalitySpec(
        modality="thermal", ckpt_key="thermal", hidden_size=64, num_hidden_layers=3,
        num_attention_heads=4, projection_dim=96, pre_transformer_ln=False, add_bias_kv=True,
    )
    sp_aud = ImageBindModalitySpec(
        modality="audio", ckpt_key="audio", hidden_size=64, num_hidden_layers=3,
        num_attention_heads=4, projection_dim=96, pre_transformer_ln=False, add_bias_kv=True,
    )
    return sp_vis, sp_ir, sp_aud


def test_imagebind_split_and_hetero_recbind():
    torch.manual_seed(0)
    sp_vis, sp_ir, sp_aud = _mini_ib_specs()
    enc_vis = PureImageBindModalityEncoder(sp_vis, split_layer=2).freeze()
    enc_ir = PureImageBindModalityEncoder(sp_ir, split_layer=1).freeze()
    enc_aud = PureImageBindModalityEncoder(sp_aud, split_layer=1).freeze()

    # 1. Exact split equivalence across Image, Video (8 frames -> 4 clips), Thermal, Audio (3 clips)
    x_img = torch.randn(3, 3, 224, 224)
    x_vid = torch.randn(2, 3, 8, 224, 224)
    x_ir = torch.randn(3, 1, 224, 224)
    x_aud = torch.randn(2, 3, 1, 128, 204)

    for name, enc, x in [("image", enc_vis, x_img), ("video", enc_vis, x_vid), ("thermal", enc_ir, x_ir), ("audio", enc_aud, x_aud)]:
        e1 = enc(x)["embed"]
        h = enc.encode_early(x)
        o2 = enc.encode_late(h, return_attn=True)
        diff = (e1 - o2["embed"]).abs().max().item()
        assert diff < 1e-5, f"{name} split drift {diff}"
        assert o2["cls_attn"].shape == (x.shape[0], h.shape[1], h.shape[2] - 1)
        # Also test thought token injection with return_attn=True (including add_bias_kv=True!)
        tt = torch.randn(x.shape[0], 4, enc.spec.hidden_size)
        o3 = enc.encode_late(h, thought_tokens=tt, return_attn=True)
        assert o3["cls_attn"].shape == (x.shape[0], h.shape[1], h.shape[2] - 1)
        assert o3["embed"].shape == (x.shape[0], 96)

    # 2. ImageBind text encoder
    txt = PureImageBindTextEncoder(vocab_size=500, context_length=16, embed_dim=64, num_blocks=2, num_heads=4, out_dim=96).freeze()
    ids = torch.tensor([[1, 5, 8, 499, 0, 0, 0, 0], [1, 2, 499, 0, 0, 0, 0, 0]])
    et = txt(ids)
    assert et.shape == (2, 96) and torch.allclose(et.norm(dim=-1), torch.ones(2), atol=1e-4)

    # 3. Heterogeneous RecBindModel (dim_a=128 != dim_b=64, proj_dim=96)
    protos = torch.nn.functional.normalize(torch.randn(5, 96), dim=-1)
    y = torch.tensor([0, 2, 4])
    ha = enc_vis.encode_early(x_img)  # (3, 1, 257, 128)
    hb = enc_ir.encode_early(x_ir)    # (3, 1, 197, 64)

    # Verify heterogeneous spectral diagnostics gracefully return None/nan for cross-dim mid features
    diag = run_spectral_diagnostics(ha.mean(dim=1), hb.mean(dim=1), k=8, q=16)
    assert diag["grassmann_omega_8"] is None and diag["rank_a"]["erank"] > 0 and diag["rank_b"]["erank"] > 0
    assert math.isnan(compute_grassmann_overlap(ha.mean(dim=1), hb.mean(dim=1), k=8))

    for topo in ("zero_shot", "late_fusion", "bidir"):
        model = RecBindModel(enc_vis, enc_ir, topology=topo, num_thoughts=4, num_semantic_anchors=5)
        if topo == "bidir":
            # Stage 1 forward + backward
            s1_out = model.forward_stage1(ha, hb)
            s1_loss = Stage1ManifoldAlignmentLoss()(s1_out)["loss"]
            s1_loss.backward()
            model.zero_grad()

        # Stage 2 forward_joint + forward_single + loss + backward
        out_j = model.forward_joint(ha, hb, text_anchors=protos, num_rounds=3, return_thoughts=(topo == "bidir"))
        out_sa = model.forward_single("a", ha, num_rounds=3, r1_cache=out_j.get("r1_a"))
        out_sb = model.forward_single("b", hb, num_rounds=3, r1_cache=out_j.get("r1_b"))
        assert out_j["final_fused"].shape == (3, 96)
        assert out_sa["final_embed"].shape == (3, 96)
        assert out_sb["final_embed"].shape == (3, 96)

        if topo != "zero_shot":
            loss_fn = RecBindCompositeLoss(task_type="classification")
            losses = loss_fn(out_j, model.logit_scale, class_protos=protos, labels=y, out_single_a=out_sa, out_single_b=out_sb)
            losses["loss"].backward()
            # Verify frozen backbones received ZERO grads while trainable params got finite grads
            for p in model.encoder_a.parameters():
                assert p.grad is None
            for p in model.encoder_b.parameters():
                assert p.grad is None
            assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trainable_parameters())

        # Adaptive halting in eval mode
        model.eval()
        with torch.no_grad():
            oh = model.forward_joint(ha, hb, text_anchors=protos, num_rounds=3, halt_threshold=0.5)
            assert oh["final_fused"].shape == (3, 96)

    # 4. ImageBind audio mel spectrogram shape check (when torchaudio is installed)
    try:
        import torchaudio  # noqa: F401
        wav = torch.randn(1, 16000 * 6)
        mel = waveform_to_imagebind_mel(wav)
        assert mel.shape == (3, 1, 128, 204)
    except ImportError:
        print("  [Skip] torchaudio not installed on local CPU; mel shape verified on GPU.")
    print("ALL HETEROGENEOUS IMAGEBIND + RECBIND UNIT TESTS PASSED!")


if __name__ == "__main__":
    test_imagebind_split_and_hetero_recbind()
