"""Estimate one object pose with D435/FoundationPose and show it in WRS."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime


FOUNDATIONPOSE_ROOT = Path(r"D:\FoundationPose-main\FoundationPose-main")
FOUNDATIONPOSE_PYTHON = Path(r"D:\conda-envs\foundationpose-win\python.exe")
WRS_ROOT = Path(r"D:\wrs-fujikoshi-main\wrs-fujikoshi-main")
WRS_PYTHON = Path(r"C:\Users\asus\miniconda3\envs\wrs\python.exe")
DEFAULT_MESH_FILE = WRS_ROOT / "xindun_1110" / "objects" / "cf.STL"
RESULT_ROOT = Path(__file__).resolve().parent / "foundationpose_world_result"

# T_world_camera: D435 color optical coordinates -> the WRS world/base frame.
T_WORLD_CAMERA = [
    [-0.069661, 0.847917, -0.525532, 0.210000],
    [-0.996197, -0.031491, 0.081241, 0.080000],
    [0.052336, 0.529193, 0.846886, 0.600000],
    [0.0, 0.0, 0.0, 1.0],
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture one D435 frame, estimate a known object's pose, and show it with the I5 dual robot."
    )
    parser.add_argument("--mesh-file", type=Path, default=DEFAULT_MESH_FILE)
    parser.add_argument("--estimate-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--visualize-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--pose-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def run_pipeline(mesh_file):
    mesh_file = mesh_file.resolve()
    if not mesh_file.is_file():
        raise FileNotFoundError("目标网格不存在: {}".format(mesh_file))
    if not FOUNDATIONPOSE_PYTHON.is_file():
        raise FileNotFoundError("FoundationPose Python 环境不存在: {}".format(FOUNDATIONPOSE_PYTHON))
    if not WRS_PYTHON.is_file():
        raise FileNotFoundError("WRS Python 环境不存在: {}".format(WRS_PYTHON))

    run_dir = RESULT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=True)
    pose_file = run_dir / "pose.json"
    script_file = Path(__file__).resolve()

    print("启动 FoundationPose + D435 单帧位姿估计。")
    subprocess.run(
        [
            str(FOUNDATIONPOSE_PYTHON), str(script_file),
            "--estimate-only", "--mesh-file", str(mesh_file),
            "--pose-file", str(pose_file), "--output-dir", str(run_dir),
        ],
        cwd=str(FOUNDATIONPOSE_ROOT),
        check=True,
    )

    print("启动 WRS 场景，显示估计物体和 I5 双臂机器人。")
    subprocess.run(
        [
            str(WRS_PYTHON), str(script_file),
            "--visualize-only", "--mesh-file", str(mesh_file),
            "--pose-file", str(pose_file),
        ],
        cwd=str(WRS_ROOT),
        check=True,
    )


def estimate_once(mesh_file, pose_file, output_dir):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(FOUNDATIONPOSE_ROOT))

    import cv2
    import numpy as np
    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from D435test import RealSenseD435, interactive_mask_selection, validate_and_fix_mask
    from estimater import FoundationPose
    from learning.training.predict_pose_refine import PoseRefinePredictor
    from learning.training.predict_score import ScorePredictor

    if not torch.cuda.is_available():
        raise RuntimeError("FoundationPose 需要可用的 CUDA GPU。")

    mesh_file = mesh_file.resolve()
    pose_file = pose_file.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.load(str(mesh_file), force="mesh", process=False)
    extents = np.asarray(mesh.extents, dtype=np.float64)
    print("目标网格: {}".format(mesh_file))
    print("网格尺寸 (m): {}".format(np.array2string(extents, precision=4)))
    if float(extents.max()) > 2.0:
        raise ValueError("网格看起来不是米制尺寸；FoundationPose 网格必须与深度统一使用米。")

    print("加载 FoundationPose 网络和网格。")
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    estimator = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=str(output_dir / "debug"),
        debug=0,
        glctx=glctx,
        diameter_n_sample=2000,
        rotation_grid_min_n_views=20,
        rotation_grid_inplane_step=90,
        rotation_grid_max_n_views=20,
    )

    camera = None
    try:
        print("启动 D435，等待一帧有效的彩色/深度图。")
        camera = RealSenseD435(width=640, height=480, fps=30)
        deadline = time.monotonic() + 20.0
        color_bgr, depth_m = None, None
        while time.monotonic() < deadline:
            color_bgr, depth_m = camera.get_frames()
            if color_bgr is not None and depth_m is not None:
                break
        if color_bgr is None or depth_m is None:
            raise RuntimeError("20 秒内没有收到 D435 有效帧。")

        mask = interactive_mask_selection(color_bgr, depth_m)
        if mask is None:
            raise RuntimeError("没有选择目标区域，已取消估计。")
        mask = validate_and_fix_mask(mask, min_pixels=500)
        mask = ((mask > 0) & np.isfinite(depth_m) & (depth_m > 0)).astype(np.uint8)
        if int(mask.sum()) < 500:
            raise RuntimeError("目标掩码内有效深度少于 500 个像素；请重新选择。")

        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        print("运行 FoundationPose 首帧注册。")
        pose_camera_object = np.asarray(
            estimator.register(
                K=camera.K,
                rgb=color_rgb,
                depth=depth_m,
                ob_mask=mask,
                iteration=2,
            ),
            dtype=np.float64,
        )
        if pose_camera_object.shape != (4, 4) or not np.isfinite(pose_camera_object).all():
            raise RuntimeError("FoundationPose 返回了无效的 4x4 位姿。")

        t_world_camera = np.asarray(T_WORLD_CAMERA, dtype=np.float64)
        pose_world_object = t_world_camera @ pose_camera_object
        payload = {
            "T_world_camera": t_world_camera.tolist(),
            "T_camera_object": pose_camera_object.tolist(),
            "T_world_object": pose_world_object.tolist(),
            "position_world_m": pose_world_object[:3, 3].tolist(),
        }
        pose_file.parent.mkdir(parents=True, exist_ok=True)
        with pose_file.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)

        cv2.imwrite(str(output_dir / "color.png"), color_bgr)
        depth_mm = np.clip(np.rint(depth_m * 1000.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(output_dir / "depth_mm.png"), depth_mm)
        cv2.imwrite(str(output_dir / "mask.png"), mask * 255)
        print("T_camera_object:\n{}".format(pose_camera_object))
        print("T_world_object:\n{}".format(pose_world_object))
        print("物体在 WRS base/world 中的位置 (m): {}".format(payload["position_world_m"]))
        print("本次彩色图、深度图和掩码已保存到: {}".format(output_dir))
    finally:
        if camera is not None:
            camera.stop()
        cv2.destroyAllWindows()


def visualize(mesh_file, pose_file):
    sys.path.insert(0, str(WRS_ROOT))

    import numpy as np
    import modeling.collision_model as cm
    import modeling.geometric_model as gm
    import visualization.panda.world as wd
    from robot_sim.robots.i5.i5_dual_427_2 import I5Dual

    mesh_file = mesh_file.resolve()
    with pose_file.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    pose_world_object = np.asarray(payload["T_world_object"], dtype=np.float64)
    t_world_camera = np.asarray(payload["T_world_camera"], dtype=np.float64)

    base = wd.World(cam_pos=[1.55, 1.45, 1.35], lookat_pos=[0.30, 0.0, 0.30])
    gm.gen_frame(pos=[0, 0, 0], rotmat=np.eye(3), length=0.25, thickness=0.006).attach_to(base)

    robot = I5Dual(enable_cc=True)
    robot.gen_meshmodel(toggle_tcpcs=False, toggle_jntscs=False).attach_to(base)

    obj = cm.CollisionModel(str(mesh_file), cdprimit_type="box", expand_radius=0.001)
    obj.set_pos(pose_world_object[:3, 3])
    obj.set_rotmat(pose_world_object[:3, :3])
    obj.set_rgba([0.95, 0.55, 0.12, 1.0])
    obj.attach_to(base)
    gm.gen_frame(
        pos=pose_world_object[:3, 3],
        rotmat=pose_world_object[:3, :3],
        length=0.12,
        thickness=0.004,
    ).attach_to(base)
    gm.gen_frame(
        pos=t_world_camera[:3, 3],
        rotmat=t_world_camera[:3, :3],
        length=0.10,
        thickness=0.003,
    ).attach_to(base)

    print("物体位姿已经变换到 WRS base/world。")
    print("位置 (m): {}".format(pose_world_object[:3, 3].tolist()))
    print("关闭 Panda3D 窗口退出。")
    base.run()


def main():
    args = parse_args()
    if args.estimate_only:
        if args.pose_file is None or args.output_dir is None:
            raise ValueError("内部估计模式缺少 pose-file 或 output-dir。")
        estimate_once(args.mesh_file, args.pose_file, args.output_dir)
        return
    if args.visualize_only:
        if args.pose_file is None:
            raise ValueError("内部显示模式缺少 pose-file。")
        visualize(args.mesh_file, args.pose_file)
        return
    run_pipeline(args.mesh_file)


if __name__ == "__main__":
    main()
