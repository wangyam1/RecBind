"""Official MSR-VTT (Tri-Modal Video + Audio + Text Retrieval) dataset loader.

Direct HuggingFace download from `AlexZigma/msr-vtt` (`data/MSR-VTT.ZIP`, `data/test_videos.zip`,
and official train/val/test captions).
Matches LanguageBind Table 1 & Table 6:
- `V -> T`, `T -> V`, `A -> T`, `A + V -> T`, `T -> A + V`
- Emergent `V <-> A` cross-modal retrieval
"""

from __future__ import annotations

import json
import os
import zipfile
from typing import Dict, List, Optional

import numpy as np
from torch.utils.data import Dataset

from ..backbones.preprocessing import load_audio_tensor, load_video_tensor


def prepare_msrvtt_dataset(cache_dir: str, repo_id: str = "AlexZigma/msr-vtt", download_train: bool = True) -> str:
    """Downloads MSR-VTT videos and caption metadata from HuggingFace."""
    from huggingface_hub import hf_hub_download

    root = os.path.join(cache_dir, "MSRVTT")
    os.makedirs(root, exist_ok=True)

    needed = [
        "data/test_videos.zip",
        "data/test_videodatainfo.json.zip",
        "data/train-00000-of-00001-60e50ff5fbbd1bb5.parquet",
        "data/val-00000-of-00001-01bacdd7064306bc.parquet",
    ]
    if download_train:
        needed.append("data/MSR-VTT.ZIP")

    for fn in needed:
        dst = os.path.join(root, fn)
        if not os.path.isfile(dst):
            hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset", local_dir=root)

    # Extract test videos + test json
    test_marker = os.path.join(root, ".test_extracted_ok")
    if not os.path.isfile(test_marker):
        for zfn in ("data/test_videos.zip", "data/test_videodatainfo.json.zip"):
            with zipfile.ZipFile(os.path.join(root, zfn), "r") as zf:
                zf.extractall(root)
        with open(test_marker, "w", encoding="utf-8") as f:
            f.write("ok\n")

    if download_train:
        train_marker = os.path.join(root, ".train_extracted_ok")
        if not os.path.isfile(train_marker):
            with zipfile.ZipFile(os.path.join(root, "data/MSR-VTT.ZIP"), "r") as zf:
                zf.extractall(root)
            with open(train_marker, "w", encoding="utf-8") as f:
                f.write("ok\n")

    return root


def _index_mp4_files(root: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.endswith(".mp4"):
                vid = os.path.splitext(fn)[0]
                if vid not in mapping:
                    mapping[vid] = os.path.join(dirpath, fn)
    return mapping


class MSRVTTDataset(Dataset):
    """MSR-VTT Video + Audio + Caption tri-modal dataset."""

    def __init__(
        self,
        msrvtt_root: str,
        split: str = "test",
        num_frames: int = 8,
        max_samples: Optional[int] = None,
        video_corruption: Optional[str] = None,
        video_severity: float = 0.0,
        audio_corruption: Optional[str] = None,
        audio_severity: float = 0.0,
        deterministic_audio: bool = True,
    ):
        assert split in ("train", "val", "test")
        self.num_frames = num_frames
        self.video_corruption = video_corruption
        self.video_severity = video_severity
        self.audio_corruption = audio_corruption
        self.audio_severity = audio_severity
        self.deterministic_audio = deterministic_audio

        mp4_index = _index_mp4_files(msrvtt_root)
        self.samples: List[Dict[str, str]] = []

        if split == "test":
            # Parse test_videodatainfo.json (standard 1k-A or official test captions)
            json_cands = []
            for dp, _, files in os.walk(msrvtt_root):
                for fn in files:
                    if fn.endswith(".json") and "videodatainfo" in fn.lower():
                        json_cands.append(os.path.join(dp, fn))
            if not json_cands:
                raise FileNotFoundError(f"Could not find test_videodatainfo.json under {msrvtt_root}")
            with open(json_cands[0], "r", encoding="utf-8") as f:
                meta = json.load(f)
            # First caption per video_id (deterministic 1-to-1 retrieval matching LanguageBind Table 6)
            seen = set()
            for sent in meta.get("sentences", []):
                vid = str(sent["video_id"])
                if vid in seen or vid not in mp4_index:
                    continue
                seen.add(vid)
                self.samples.append({"video_id": vid, "path": mp4_index[vid], "caption": str(sent["caption"])})
        else:
            import pandas as pd
            pq_name = (
                "data/train-00000-of-00001-60e50ff5fbbd1bb5.parquet"
                if split == "train"
                else "data/val-00000-of-00001-01bacdd7064306bc.parquet"
            )
            df = pd.read_parquet(os.path.join(msrvtt_root, pq_name))
            vid_col = "video_id" if "video_id" in df.columns else df.columns[0]
            cap_col = "caption" if "caption" in df.columns else ("sentence" if "sentence" in df.columns else df.columns[-1])
            seen = set()
            for _, row in df.iterrows():
                vid = str(row[vid_col]).replace(".mp4", "")
                if vid in seen or vid not in mp4_index:
                    continue
                seen.add(vid)
                cap = row[cap_col]
                if isinstance(cap, (list, np.ndarray)):
                    cap = str(cap[0])
                self.samples.append({"video_id": vid, "path": mp4_index[vid], "caption": str(cap)})

        if max_samples is not None and max_samples < len(self.samples):
            idxs = np.linspace(0, len(self.samples) - 1, max_samples, dtype=int)
            self.samples = [self.samples[i] for i in idxs]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.samples[idx]
        path = item["path"]
        vid = load_video_tensor(
            path,
            num_frames=self.num_frames,
            corruption=self.video_corruption,
            severity=self.video_severity,
        )
        aud, has_audio = load_audio_tensor(
            path,
            corruption=self.audio_corruption,
            severity=self.audio_severity,
            deterministic=self.deterministic_audio,
        )
        return {
            "mod_a": vid,
            "mod_b": aud,
            "label": idx,
            "caption": item["caption"],
            "sample_id": item["video_id"],
            "has_audio": bool(has_audio),
        }
