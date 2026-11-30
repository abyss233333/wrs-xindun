"""Replay the saved 20261114_223002_543994 pose with the existing animation.

Right-click Run in PyCharm. Optional arguments: --check-only, --speed 1.0.
Pose loading, compensation, starting joints and all motions use the shared preview.
"""
import os
import sys
from project_paths import POSE_RESULT_ROOT

POSE_FILE = POSE_RESULT_ROOT / "20261114_223002_543994" / "pose.json"


def main():
    if not POSE_FILE.is_file():
        raise FileNotFoundError(f"Fixed pose file not found: {POSE_FILE}")

    import preview_live_workflow as preview

    def add_shifted_station_models(base):
        # Display offset from the reference: world +X 80 mm, world -Y 10 mm.
        for position in ([.93, .205, 0.], [.93, -.045, 0.], [.93, -.295, 0.]):
            opener = preview.grasp.cm.CollisionModel(
                os.path.join(preview.grasp.SCENE_DIR, "objects", "bottle_openning.stl"))
            opener.set_homomat(preview.homo(position, preview.grasp.rm.rotmat_from_axangle(
                [0, 0, 1], preview.math.pi / 2)))
            opener.set_rgba([.45, .45, .45, 1.])
            opener.attach_to(base)

    original_station_models = preview.add_station_models
    original_argv = sys.argv[:]
    try:
        preview.add_station_models = add_shifted_station_models
        # The final argument fixes the pose input while retaining preview options.
        sys.argv = original_argv + ["--pose-file", str(POSE_FILE)]
        preview.main()
    finally:
        preview.add_station_models = original_station_models
        sys.argv = original_argv


if __name__ == "__main__":
    main()
