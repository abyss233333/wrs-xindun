"""Resolve the WRS workcell and its sibling FoundationPose checkout."""

import os
from pathlib import Path
import sys


XINDUN_DIR = Path(__file__).resolve().parent
WRS_ROOT = XINDUN_DIR.parent


def _find_foundationpose_root():
    configured = os.environ.get("FOUNDATIONPOSE_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()

    for parent in WRS_ROOT.parents:
        for candidate in (
            parent / "FoundationPose-main",
            parent / "FoundationPose-main" / "FoundationPose-main",
        ):
            if (candidate / "foundationpose_d435_world_visualize.py").is_file():
                return candidate.resolve()

    return (WRS_ROOT.parents[-1] / "FoundationPose-main" /
            "FoundationPose-main").resolve()


FOUNDATIONPOSE_ROOT = _find_foundationpose_root()
_workspace_parent = FOUNDATIONPOSE_ROOT.parents[
    min(1, len(FOUNDATIONPOSE_ROOT.parents) - 1)
]
POSE_RESULT_ROOT = Path(os.environ.get(
    "FOUNDATIONPOSE_RESULT_ROOT",
    FOUNDATIONPOSE_ROOT / "foundationpose_world_result",
)).expanduser().resolve()
FOUNDATIONPOSE_SCRIPT = FOUNDATIONPOSE_ROOT / "foundationpose_d435_world_visualize.py"

_default_foundationpose_python = (
    _workspace_parent / "conda-envs" / "foundationpose-win" /
    "python.exe"
)
FOUNDATIONPOSE_PYTHON = Path(os.environ.get(
    "FOUNDATIONPOSE_PYTHON",
    str(_default_foundationpose_python
        if _default_foundationpose_python.is_file() else sys.executable),
)).expanduser()
WRS_PYTHON = Path(os.environ.get("WRS_PYTHON", sys.executable)).expanduser()

_sam_parent = _workspace_parent
_default_sam_source = _sam_parent / "sam_seg" / "segment-anything-main" / "segment-anything-main"
_default_sam_checkpoint = _sam_parent / "sam_seg" / "SAM-Tool-main" / "sam_vit_h_4b8939.pth"
SAM_SOURCE_ROOT = Path(os.environ.get(
    "SAM_SOURCE_ROOT",
    str(_default_sam_source if _default_sam_source.is_dir()
        else FOUNDATIONPOSE_ROOT / "third_party" / "segment-anything"),
)).expanduser().resolve()
SAM_CHECKPOINT = Path(os.environ.get(
    "SAM_CHECKPOINT",
    str(_default_sam_checkpoint if _default_sam_checkpoint.is_file()
        else FOUNDATIONPOSE_ROOT / "weights" / "sam_vit_h_4b8939.pth"),
)).expanduser().resolve()
