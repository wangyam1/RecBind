"""Deterministic LanguageBind preprocessing & authentic test-time corruption suite.

Matches official LanguageBind (ICLR 2024) preprocessing bit-for-bit without requiring
`pytorchvideo` or legacy `torchaudio.set_audio_backend`:
- Video: 8 uniformly sampled frames -> short-side resize 224 -> center crop 224 -> OpenAI CLIP norm -> (3, 8, 224, 224).
- Audio: 16kHz mono waveform -> Kaldi fbank (112 mel bins, 25ms frame, 10ms shift, hanning) ->
  3-segment deterministic front/middle/back stack of length 1036 -> transpose (3, 112, 1036) ->
  `(mel - (-4.2677393)) / (4.5689974 * 2)`.
- Image / Thermal: RGB PIL -> bicubic resize 224 -> center crop 224 -> OpenAI CLIP norm -> (3, 224, 224).
- Depth: uint16/float depth -> /1000m -> clip [0.01, max_depth] -> /max_depth -> repeat 3ch -> 224 -> CLIP norm.
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from typing import Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)
AUDIO_MEAN = -4.2677393
AUDIO_STD = 4.5689974
AUDIO_SR = 16000
AUDIO_MEL_BINS = 112
AUDIO_TARGET_LEN = 1036


def _clip_normalize(x: torch.Tensor) -> torch.Tensor:
    """Normalizes (..., C, H, W) tensor in [0, 1] with OpenAI CLIP statistics."""
    mean = torch.tensor(OPENAI_MEAN, dtype=x.dtype, device=x.device)
    std = torch.tensor(OPENAI_STD, dtype=x.dtype, device=x.device)
    if x.ndim == 3:
        return (x - mean[:, None, None]) / std[:, None, None]
    if x.ndim == 4:
        # Either (C, T, H, W) or (T, C, H, W) -> caller passes (C, T, H, W)
        return (x - mean[:, None, None, None]) / std[:, None, None, None]
    raise ValueError(f"Unsupported tensor ndim={x.ndim}")


def _resize_center_crop_pil(img: Image.Image, size: int = 224) -> torch.Tensor:
    """Bicubic short-side resize + center crop matching torchvision/CLIP transforms."""
    img = img.convert("RGB")
    w, h = img.size
    if w < h:
        new_w, new_h = size, int(round(h * size / w))
    else:
        new_h, new_w = size, int(round(w * size / h))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor


def load_image_tensor(
    path: str,
    size: int = 224,
    corruption: Optional[str] = None,
    severity: float = 0.0,
) -> torch.Tensor:
    """Loads RGB or Thermal image into normalized `(3, 224, 224)` tensor."""
    img = Image.open(path).convert("RGB")
    x = _resize_center_crop_pil(img, size=size)
    if corruption and severity > 0:
        x = apply_visual_corruption(x, corruption=corruption, severity=severity)
    return _clip_normalize(x)


def load_depth_tensor(path: str, max_depth: float = 10.0, min_depth: float = 0.01, size: int = 224) -> torch.Tensor:
    """Loads 16-bit/float depth map into LanguageBind normalized `(3, 224, 224)` tensor."""
    import cv2
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    depth = raw / 1000.0
    depth = np.clip(depth, min_depth, max_depth if max_depth > 0 else None)
    denom = max_depth if max_depth > 0 else max(float(depth.max()), 1e-6)
    depth = depth / denom
    x = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    # Short-side resize + center crop
    _, _, h, w = x.shape
    if w < h:
        nw, nh = size, int(round(h * size / w))
    else:
        nh, nw = size, int(round(w * size / h))
    x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False)
    top, left = (nh - size) // 2, (nw - size) // 2
    x = x[0, :, top : top + size, left : left + size].repeat(3, 1, 1).clamp(0.0, 1.0)
    return _clip_normalize(x)


def apply_visual_corruption(
    x: torch.Tensor,
    corruption: str,
    severity: float = 0.5,
) -> torch.Tensor:
    """Applies authentic raw-pixel corruption to `[0, 1]` image `(3, H, W)` or video `(3, T, H, W)`."""
    if corruption == "none" or severity <= 0:
        return x
    if corruption == "darken":
        # Simulates severe nighttime / underexposure: scale brightness by (1 - 0.85 * severity)
        gain = max(0.05, 1.0 - 0.90 * severity)
        return (x * gain).clamp(0.0, 1.0)
    if corruption == "noise":
        return (x + torch.randn_like(x) * (0.40 * severity)).clamp(0.0, 1.0)
    if corruption == "blur":
        k = max(3, int(round(2 * round(severity * 7) + 1)))
        pad = k // 2
        if x.ndim == 3:
            return F.avg_pool2d(x.unsqueeze(0), kernel_size=k, stride=1, padding=pad).squeeze(0)
        # (3, T, H, W) -> (T, 3, H, W)
        xt = x.permute(1, 0, 2, 3)
        xt = F.avg_pool2d(xt, kernel_size=k, stride=1, padding=pad)
        return xt.permute(1, 0, 2, 3)
    if corruption == "occlude":
        # Central / random square occlusion covering up to 75% area
        out = x.clone()
        h, w = out.shape[-2], out.shape[-1]
        frac = min(0.90, math.sqrt(min(0.85, severity)))
        bh, bw = int(h * frac), int(w * frac)
        y0, x0 = (h - bh) // 2, (w - bw) // 2
        out[..., y0 : y0 + bh, x0 : x0 + bw] = 0.0
        return out
    if corruption == "zero":
        return torch.zeros_like(x)
    raise ValueError(f"Unknown visual corruption: {corruption}")


def load_video_tensor(
    video_path: str,
    num_frames: int = 8,
    size: int = 224,
    corruption: Optional[str] = None,
    severity: float = 0.0,
) -> torch.Tensor:
    """Decodes `num_frames` uniformly spaced RGB frames -> LanguageBind `(3, T, 224, 224)`."""
    frames_np = None

    # Prefer PyAV (clean, reliable, handles all codecs including MP4/WebM/FLV)
    try:
        import av
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            all_frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
        if len(all_frames) > 0:
            idxs = np.linspace(0, len(all_frames) - 1, num_frames, dtype=int)
            frames_np = [all_frames[i] for i in idxs]
    except Exception:
        frames_np = None

    if frames_np is None:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            all_f = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                all_f.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            cap.release()
            if not all_f:
                return torch.zeros(3, num_frames, size, size)
            idxs = np.linspace(0, len(all_f) - 1, num_frames, dtype=int)
            frames_np = [all_f[i] for i in idxs]
        else:
            idxs = np.linspace(0, max(total - 1, 0), num_frames, dtype=int)
            frames_np = []
            for fi in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, fr = cap.read()
                if ok:
                    frames_np.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                elif frames_np:
                    frames_np.append(frames_np[-1])
                else:
                    frames_np.append(np.zeros((size, size, 3), dtype=np.uint8))
            cap.release()

    tensors = [_resize_center_crop_pil(Image.fromarray(f), size=size) for f in frames_np]
    vid = torch.stack(tensors, dim=1)  # (3, T, 224, 224) in [0, 1]
    if corruption and severity > 0:
        vid = apply_visual_corruption(vid, corruption=corruption, severity=severity)
    return _clip_normalize(vid)


def _decode_waveform_16k(path: str, target_sr: int = AUDIO_SR) -> Tuple[torch.Tensor, bool]:
    """Extracts 16kHz mono float32 waveform `(1, L)` from `.wav` or `.mp4`.

    Returns `(waveform, has_audio)`. If the video has no audio track, returns silent waveform and `False`.
    """
    # Try PyAV first (handles both .mp4 and .wav cleanly)
    try:
        import av
        with av.open(path) as container:
            if len(container.streams.audio) == 0:
                return torch.zeros(1, target_sr * 2, dtype=torch.float32), False
            stream = container.streams.audio[0]
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=target_sr)
            chunks = []
            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr[0]
                    chunks.append(arr.astype(np.float32))
            if not chunks:
                return torch.zeros(1, target_sr * 2, dtype=torch.float32), False
            wav = np.concatenate(chunks, axis=0)
            if wav.size < 400:
                wav = np.pad(wav, (0, 400 - wav.size))
            return torch.from_numpy(wav).unsqueeze(0), True
    except Exception:
        pass

    # Fallback: soundfile for .wav or ffmpeg subprocess for .mp4
    if path.lower().endswith(".wav"):
        try:
            import soundfile as sf
            wav, sr = sf.read(path, dtype="float32")
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            t = torch.from_numpy(wav).unsqueeze(0)
            if sr != target_sr:
                import torchaudio
                t = torchaudio.functional.resample(t, sr, target_sr)
            return t, True
        except Exception:
            pass

    # Final fallback: ffmpeg
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", path,
            "-vn", "-ac", "1", "-ar", str(target_sr), "-f", "wav", tmp_wav,
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and os.path.getsize(tmp_wav) > 44:
            import soundfile as sf
            wav, _ = sf.read(tmp_wav, dtype="float32")
            os.remove(tmp_wav)
            if wav.size < 400:
                wav = np.pad(wav, (0, 400 - wav.size))
            return torch.from_numpy(wav).unsqueeze(0), True
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
    except Exception:
        pass
    return torch.zeros(1, target_sr * 2, dtype=torch.float32), False


def apply_audio_corruption(
    waveform: torch.Tensor,
    corruption: str,
    severity: float = 0.5,
) -> torch.Tensor:
    """Applies authentic waveform-level audio corruption prior to Kaldi fbank extraction."""
    if corruption == "none" or severity <= 0:
        return waveform
    if corruption == "silence" or corruption == "zero":
        return torch.zeros_like(waveform)
    if corruption == "noise":
        # Maps severity in (0, 1] -> SNR from +10 dB down to -10 dB
        snr_db = 10.0 - 20.0 * severity
        sig_pow = waveform.pow(2).mean().clamp(min=1e-8)
        noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
        return waveform + torch.randn_like(waveform) * torch.sqrt(noise_pow)
    if corruption == "mask":
        # Zeroes out contiguous temporal segment of length `0.85 * severity`
        out = waveform.clone()
        L = out.shape[-1]
        span = int(L * min(0.90, 0.85 * severity))
        start = (L - span) // 2
        out[..., start : start + span] = 0.0
        return out
    raise ValueError(f"Unknown audio corruption: {corruption}")


def waveform_to_languagebind_mel(
    waveform: torch.Tensor,
    sample_rate: int = AUDIO_SR,
    num_mel_bins: int = AUDIO_MEL_BINS,
    target_length: int = AUDIO_TARGET_LEN,
    audio_mean: float = AUDIO_MEAN,
    audio_std: float = AUDIO_STD,
    deterministic: bool = True,
) -> torch.Tensor:
    """Converts `(1, L)` 16kHz waveform -> exact LanguageBind `(3, 112, 1036)` mel tensor."""
    import torchaudio

    wav = waveform.float()
    if wav.abs().max() < 1e-7:
        # Avoid log(0) warnings on completely silent tracks
        wav = wav + 1e-6 * torch.randn_like(wav)
    wav = wav - wav.mean()

    mel = torchaudio.compliance.kaldi.fbank(
        wav,
        htk_compat=True,
        sample_frequency=sample_rate,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=num_mel_bins,
        dither=0.0,
        frame_length=25,
        frame_shift=10,
    )  # (T_mel, 112)

    t_mel = mel.shape[0]
    if t_mel > target_length:
        chunk = target_length
        ranges = np.array_split(np.arange(0, t_mel - chunk + 1), 3)
        idxs = []
        for rg in ranges:
            if len(rg) == 0:
                idxs.append(0)
            elif deterministic:
                idxs.append(int(rg[len(rg) // 2]))
            else:
                idxs.append(int(np.random.choice(rg)))
        mel_fusion = torch.stack([mel[i : i + chunk, :] for i in idxs], dim=0)
    elif t_mel < target_length:
        n_repeat = (target_length // max(t_mel, 1)) + 1
        mel_pad = mel.repeat(n_repeat, 1)[:target_length, :]
        mel_fusion = torch.stack([mel_pad, mel_pad, mel_pad], dim=0)
    else:
        mel_fusion = torch.stack([mel, mel, mel], dim=0)

    mel_fusion = mel_fusion.transpose(1, 2).contiguous()  # (3, 112, 1036)
    mel_fusion = (mel_fusion - audio_mean) / (audio_std * 2.0)
    return mel_fusion


def load_audio_tensor(
    media_path: str,
    corruption: Optional[str] = None,
    severity: float = 0.0,
    deterministic: bool = True,
) -> Tuple[torch.Tensor, bool]:
    """Loads audio from `.wav` or `.mp4` into LanguageBind `(3, 112, 1036)` tensor."""
    wav, has_audio = _decode_waveform_16k(media_path)
    if corruption and severity > 0:
        wav = apply_audio_corruption(wav, corruption=corruption, severity=severity)
    mel = waveform_to_languagebind_mel(wav, deterministic=deterministic)
    return mel, has_audio


def waveform_to_imagebind_mel(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    num_mel_bins: int = 128,
    target_length: int = 204,
    clip_duration: float = 2.0,
    clips_per_video: int = 3,
    mean: float = -4.268,
    std: float = 9.138,
) -> torch.Tensor:
    """Converts `(1, L)` 16kHz waveform -> exact Meta ImageBind `(3, 1, 128, 204)` mel tensor."""
    import torchaudio

    wav = waveform.float()
    total_len = wav.shape[-1]
    clip_samples = int(clip_duration * sample_rate)
    if total_len < clip_samples:
        wav = F.pad(wav, (0, clip_samples - total_len))
        total_len = clip_samples

    # ConstantClipsPerVideoSampler equivalent: `clips_per_video` evenly spaced 2-second clips
    if clips_per_video == 1 or total_len <= clip_samples:
        starts = [0] * clips_per_video
    else:
        starts = np.linspace(0, max(0, total_len - clip_samples), clips_per_video, dtype=int).tolist()

    clips: list[torch.Tensor] = []
    for st in starts:
        seg = wav[:, st : st + clip_samples].clone()
        if seg.abs().max() < 1e-7:
            seg = seg + 1e-6 * torch.randn_like(seg)
        seg = seg - seg.mean()
        fb = torchaudio.compliance.kaldi.fbank(
            seg,
            htk_compat=True,
            sample_frequency=sample_rate,
            use_energy=False,
            window_type="hanning",
            num_mel_bins=num_mel_bins,
            dither=0.0,
            frame_length=25,
            frame_shift=10,
        ).transpose(0, 1)  # (128, n_frames)
        n_f = fb.shape[1]
        if n_f < target_length:
            fb = F.pad(fb, (0, target_length - n_f), mode="constant", value=0.0)
        elif n_f > target_length:
            fb = fb[:, :target_length]
        fb = (fb.unsqueeze(0) - mean) / std  # (1, 128, 204)
        clips.append(fb)
    return torch.stack(clips, dim=0)  # (3, 1, 128, 204)


def load_imagebind_audio_tensor(
    media_path: str,
    corruption: Optional[str] = None,
    severity: float = 0.0,
) -> Tuple[torch.Tensor, bool]:
    """Loads audio from `.wav` or `.mp4` into exact ImageBind `(3, 1, 128, 204)` tensor."""
    wav, has_audio = _decode_waveform_16k(media_path)
    if corruption and severity > 0:
        wav = apply_audio_corruption(wav, corruption=corruption, severity=severity)
    mel = waveform_to_imagebind_mel(wav)
    return mel, has_audio
