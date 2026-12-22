"""Load Rishi's recorded LeRobot episodes (read only)."""
from pathlib import Path

import numpy as np
import pandas as pd

import os
ROOT = Path(os.environ.get("SO101_DATA", Path.home() / ".cache/huggingface/lerobot/rishimadduluri"))
TRAIN = ROOT / "so101_block_in_bowl_20261216_175746"
HELD = ROOT / "so101_test_20261216_175102"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def episodes(root=TRAIN):
    """List of (action, state) arrays in LeRobot units: degrees, gripper 0-100."""
    d = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").rglob("*.parquet"))).sort_values("index")
    return [(np.stack(g["action"]).astype(float), np.stack(g["observation.state"]).astype(float))
            for _, g in d.groupby("episode_index")]
