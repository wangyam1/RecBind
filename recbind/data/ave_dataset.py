"""Official AVE (Audio-Visual Event, 28 classes, 4,143 clips) dataset loader.

Direct HuggingFace download from `UnFaZeD07/AVE-Dataset` (official trainSet / valSet / testSet
splits + full 10-second MP4 clips with synchronized video and audio tracks).
Supports:
- Emergent cross-modal retrieval `V -> A` & `A -> V` (LanguageBind Table 7 benchmark)
- Language-anchored multi-modal event classification `V -> T`, `A -> T`, `V + A -> T`
- Authentic test-time visual & audio corruptions (darken, blur, occlude, SNR noise, silence)
"""

from __future__ import annotations

import os
import zipfile
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from ..backbones.preprocessing import load_audio_tensor, load_imagebind_audio_tensor, load_video_tensor


AVE_CLASSES: Tuple[str, ...] = (
    "Accordion",
    "Acoustic guitar",
    "Baby cry, infant cry",
    "Banjo",
    "Bark",
    "Bus",
    "Cat",
    "Chainsaw",
    "Church bell",
    "Clock",
    "Female speech, woman speaking",
    "Fixed-wing aircraft, airplane",
    "Flute",
    "Frying (food)",
    "Goat",
    "Helicopter",
    "Horse",
    "Male speech, man speaking",
    "Mandolin",
    "Motorcycle",
    "Race car, auto racing",
    "Rodents, rats, mice",
    "Shofar",
    "Toilet flush",
    "Train horn",
    "Truck",
    "Ukulele",
    "Violin, fiddle",
)

AVE_CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(AVE_CLASSES)}

AVE_TEMPLATES: Tuple[str, ...] = (
    "a video of {c}.",
    "a clip showing {c}.",
    "the sound of {c}.",
    "audio and video of {c}.",
    "a scene featuring {c}.",
    "{c}.",
)


def build_ave_prompts(classes: Tuple[str, ...] = AVE_CLASSES) -> List[List[str]]:
    """Returns per-class prompt ensembles matching CLIP/LanguageBind zero-shot protocol."""
    return [[tpl.format(c=c.lower()) for tpl in AVE_TEMPLATES] for c in classes]


def prepare_ave_dataset(cache_dir: str, repo_id: str = "UnFaZeD07/AVE-Dataset") -> str:
    """Downloads and extracts `UnFaZeD07/AVE-Dataset` once into `cache_dir/AVE`."""
    from huggingface_hub import hf_hub_download

    ave_root = os.path.join(cache_dir, "AVE")
    os.makedirs(ave_root, exist_ok=True)

    for fname in ("Annotations.txt", "trainSet.txt", "valSet.txt", "testSet.txt"):
        dst = os.path.join(ave_root, fname)
        if not os.path.isfile(dst):
            hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset", local_dir=ave_root)

    video_dir = os.path.join(ave_root, "AVE")
    marker = os.path.join(ave_root, ".extracted_ok")
    if not os.path.isfile(marker):
        zip_path = os.path.join(ave_root, "videos.zip")
        if not os.path.isfile(zip_path):
            hf_hub_download(repo_id=repo_id, filename="videos.zip", repo_type="dataset", local_dir=ave_root)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ave_root)
        with open(marker, "w", encoding="utf-8") as f:
            f.write("ok\n")
    return ave_root


def _resolve_ave_video_dir(ave_root: str) -> str:
    for cand in (
        os.path.join(ave_root, "AVE"),
        os.path.join(ave_root, "videos"),
        os.path.join(ave_root, "AVE_Dataset", "AVE"),
        ave_root,
    ):
        if os.path.isdir(cand) and any(fn.endswith(".mp4") for fn in os.listdir(cand)[:50]):
            return cand
    # Deep search fallback
    for root, _, files in os.walk(ave_root):
        if any(fn.endswith(".mp4") for fn in files):
            return root
    raise FileNotFoundError(f"Could not find extracted AVE .mp4 directory under {ave_root}")


class AVEDataset(Dataset):
    """AVE Audio-Visual Event dataset returning LanguageBind video `(3,8,224,224)` + audio `(3,112,1036)`."""

    def __init__(
        self,
        ave_root: str,
        split: str = "train",
        num_frames: int = 8,
        max_samples: Optional[int] = None,
        video_corruption: Optional[str] = None,
        video_severity: float = 0.0,
        audio_corruption: Optional[str] = None,
        audio_severity: float = 0.0,
        deterministic_audio: bool = True,
        audio_mode: str = "languagebind",  # "languagebind" (3,112,1036) | "imagebind" (3,1,128,204)
    ):
        assert split in ("train", "val", "test")
        assert audio_mode in ("languagebind", "imagebind")
        split_file = {"train": "trainSet.txt", "val": "valSet.txt", "test": "testSet.txt"}[split]
        self.ave_root = ave_root
        self.video_dir = _resolve_ave_video_dir(ave_root)
        self.num_frames = num_frames
        self.video_corruption = video_corruption
        self.video_severity = video_severity
        self.audio_corruption = audio_corruption
        self.audio_severity = audio_severity
        self.deterministic_audio = deterministic_audio
        self.audio_mode = audio_mode

        self.samples: List[Dict[str, object]] = []
        with open(os.path.join(ave_root, split_file), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("Category&"):
                    continue
                parts = line.split("&")
                if len(parts) < 2:
                    continue
                cat, vid = parts[0], parts[1]
                if cat not in AVE_CLASS_TO_IDX:
                    continue
                vpath = os.path.join(self.video_dir, f"{vid}.mp4")
                if not os.path.isfile(vpath):
                    continue
                self.samples.append(
                    {
                        "video_id": vid,
                        "path": vpath,
                        "category": cat,
                        "label": AVE_CLASS_TO_IDX[cat],
                        "caption": f"a video and sound of {cat.lower()}.",
                    }
                )

        if max_samples is not None and max_samples < len(self.samples):
            # Deterministic uniform striding across all classes
            import numpy as np
            idxs = np.linspace(0, len(self.samples) - 1, max_samples, dtype=int)
            self.samples = [self.samples[i] for i in idxs]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.samples[idx]
        path = str(item["path"])
        vid = load_video_tensor(
            path,
            num_frames=self.num_frames,
            corruption=self.video_corruption,
            severity=self.video_severity,
        )
        if self.audio_mode == "imagebind":
            aud, has_audio = load_imagebind_audio_tensor(
                path,
                corruption=self.audio_corruption,
                severity=self.audio_severity,
            )
        else:
            aud, has_audio = load_audio_tensor(
                path,
                corruption=self.audio_corruption,
                severity=self.audio_severity,
                deterministic=self.deterministic_audio,
            )
        return {
            "mod_a": vid,          # (3, 8, 224, 224) Video
            "mod_b": aud,          # (3, 112, 1036) Audio mel-spectrogram
            "label": int(item["label"]),
            "caption": str(item["caption"]),
            "sample_id": str(item["video_id"]),
            "has_audio": bool(has_audio),
        }
