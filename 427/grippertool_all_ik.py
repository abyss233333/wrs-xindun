"""Dual-arm U2 tool with numerical enumeration of multiple IK solutions.

This is a separate entry point built on ``grippertool.py``.  It keeps the
normal interactive behavior and adds a button to search for all distinct IK
solutions found from a deterministic bank of seeds.  The solutions are
printed in both radians and degrees, and each solution is drawn as a colored
semi-transparent robot snapshot.  A second button clears those snapshots;
the currently displayed robot pose is not changed by the search.
"""

from pathlib import Path
import importlib.util

import numpy as np
import tkinter as tk


BASE_TOOL_PATH = Path(__file__).resolve().with_name("grippertool.py")
_SPEC = importlib.util.spec_from_file_location("_grippertool_base", BASE_TOOL_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"无法加载基础工具: {BASE_TOOL_PATH}")
base = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(base)


ALL_IK_RANDOM_SEED = 20261022
ALL_IK_RANDOM_TRIALS = 128
ALL_IK_DEDUP_TOLERANCE = 1e-4
ALL_IK_GHOST_COLORS = (
    [1.0, 0.25, 0.25, 0.42],
    [0.25, 0.55, 1.0, 0.42],
    [0.25, 0.9, 0.45, 0.42],
    [1.0, 0.7, 0.2, 0.42],
    [0.75, 0.35, 1.0, 0.42],
    [0.2, 0.9, 0.9, 0.42],
)
ALL_IK_COLOR_NAMES = (
    "红色",
    "蓝色",
    "绿色",
    "橙色",
    "紫色",
    "青色",
)


def _wrapped_joint_distance(first, second):
    """Return the Euclidean distance after wrapping revolute angle deltas."""
    delta = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.linalg.norm(delta))


def _append_unique_solution(solutions, candidate_index, joint_values):
    """Append a candidate/solution pair unless that pair is already present."""
    for saved_index, saved_values in solutions:
        if saved_index == candidate_index and _wrapped_joint_distance(
            saved_values, joint_values
        ) <= ALL_IK_DEDUP_TOLERANCE:
            return False
    solutions.append((candidate_index, np.asarray(joint_values, dtype=float).copy()))
    return True


def _seed_bank(scene):
    """Build deterministic and randomized seeds for one arm."""
    robot = scene.robot
    arm_name = scene.arm_name
    ranges = np.asarray(robot.get_jnt_ranges(arm_name), dtype=float)
    lower = ranges[:, 0]
    upper = ranges[:, 1]
    seed_values = []

    def add_seed(values):
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size != len(ranges) or not np.all(np.isfinite(values)):
            return
        values = base.normalize_jnt_values(robot, arm_name, values)
        if np.any(values < lower) or np.any(values > upper):
            return
        if not any(_wrapped_joint_distance(values, saved) <= ALL_IK_DEDUP_TOLERANCE
                   for saved in seed_values):
            seed_values.append(values.copy())

    add_seed(scene.last_solution)
    if scene.custom_seed is not None:
        add_seed(scene.custom_seed)
    add_seed(robot.get_jnt_values(arm_name))
    add_seed(np.zeros(len(ranges), dtype=float))
    add_seed((lower + upper) * 0.5)
    add_seed(np.where(np.abs(lower) > np.abs(upper), lower, upper))
    add_seed(np.where(np.abs(lower) > np.abs(upper), upper, lower))

    rng = np.random.default_rng(ALL_IK_RANDOM_SEED)
    for _ in range(ALL_IK_RANDOM_TRIALS):
        add_seed(rng.uniform(lower, upper))
    return seed_values


class SnapshotLinkVisual:
    """Render a fixed copy of robot links at one IK solution."""

    def __init__(self, base_world, chains, rgba):
        self.models = []
        for chain in chains:
            for link in chain.lnks:
                collision_model = link["collision_model"]
                if collision_model is None:
                    continue
                model = collision_model.copy()
                model.set_rgba(rgba)
                model.attach_to(base_world)
                model.set_pose(link["gl_pos"], link["gl_rotmat"])
                self.models.append(model)

    def detach(self):
        for model in self.models:
            model.detach()
        self.models.clear()


def _arm_visual_chains(robot, arm_name):
    if arm_name == "lft_arm":
        hand = robot.lft_hnd
        arm = robot.lft_arm
    else:
        hand = robot.rgt_hnd
        arm = robot.rgt_arm
    return [arm.jlc, hand.coupling, hand.lft, hand.rgt]


class AllIKInteractiveGraspScene(base.InteractiveGraspScene):
    """Base grasp scene plus an asynchronous all-IK request."""

    def __init__(self, *args, **kwargs):
        self.base_world = args[0]
        super().__init__(*args, **kwargs)
        self.current_pose_values = None
        self.all_ik_requested = False
        self.all_ik_solutions = []
        self.all_ik_visuals = []

    def request_pose(self, values):
        if self.current_pose_values is not None and values != self.current_pose_values:
            self.clear_all_ik_visuals()
        self.current_pose_values = values.copy()
        return super().request_pose(values)

    def request_seed(self, seed_values):
        status = super().request_seed(seed_values)
        if self.current_pose_values is not None:
            self.pending_values = self.current_pose_values.copy()
        return status

    def request_all_ik(self):
        self.all_ik_requested = True
        return (
            f"{base.ARM_LABELS[self.arm_name]} 已请求搜索全部 IK，"
            "将在下一帧输出结果"
        )

    def clear_all_ik_visuals(self):
        """Remove all ghost robot poses generated by the all-IK search."""
        for visual in self.all_ik_visuals:
            visual.detach()
        self.all_ik_visuals.clear()
        self.all_ik_solutions = []
        return f"{base.ARM_LABELS[self.arm_name]} 已清除全部 IK 显示"

    def _world_grasps_for_current_pose(self):
        if self.current_pose_values is None:
            return None
        values = self.current_pose_values
        object_pos = np.array(
            [values["tx"], values["ty"], values["tz"]], dtype=float
        )
        object_rotmat = base.rm.rotmat_from_euler(
            *np.radians([values["alpha"], values["beta"], values["gamma"]])
        )
        return [
            base.transform_grasp(grasp, object_pos, object_rotmat)
            for grasp in self.grasps
        ]

    def solve_all_ik(self):
        """Search all grasp candidates from many seeds and print unique IKs."""
        world_grasps = self._world_grasps_for_current_pose()
        if world_grasps is None:
            return f"{base.ARM_LABELS[self.arm_name]} 尚未完成初始位姿更新"

        self.clear_all_ik_visuals()
        seeds = _seed_bank(self)
        solutions = []
        attempts = 0
        for candidate_index, grasp_info in enumerate(world_grasps):
            _, jaw_pos, jaw_rotmat, _, _ = grasp_info
            for seed in seeds:
                attempts += 1
                solution = self.robot.tracik(
                    tgt_pos=jaw_pos,
                    tgt_rotmat=jaw_rotmat,
                    component_name=self.arm_name,
                    seed_jnt_values=seed,
                    solver_type="Distance",
                )
                if solution is None:
                    continue
                solution = base.normalize_jnt_values(
                    self.robot, self.arm_name, solution
                )
                if not self.robot.is_jnt_values_in_ranges(
                    self.arm_name, solution
                ):
                    continue
                _append_unique_solution(solutions, candidate_index, solution)

        self.all_ik_solutions = solutions
        current_joints = self.robot.get_jnt_values(self.arm_name).copy()
        current_width = self.robot.get_hnd_on_manipulator(
            self.arm_name
        ).get_jawwidth()
        try:
            for solution_index, (candidate_index, joint_values) in enumerate(
                solutions
            ):
                self.robot.fk(self.arm_name, joint_values)
                grasp_width = min(
                    float(world_grasps[candidate_index][0]),
                    self.robot.get_hnd_on_manipulator(
                        self.arm_name
                    ).jawwidth_rng[1],
                )
                self.robot.jaw_to(self.arm_name, grasp_width)
                rgba = ALL_IK_GHOST_COLORS[
                    solution_index % len(ALL_IK_GHOST_COLORS)
                ]
                self.all_ik_visuals.append(
                    SnapshotLinkVisual(
                        self.base_world,
                        _arm_visual_chains(self.robot, self.arm_name),
                        rgba,
                    )
                )
        finally:
            self.robot.fk(self.arm_name, current_joints)
            self.robot.jaw_to(self.arm_name, current_width)

        label = base.ARM_LABELS[self.arm_name]
        print("\n" + "=" * 78)
        print(f"{label} 当前物体位姿的全部 IK 搜索结果")
        print(f"尝试次数: {attempts}，独立解数量: {len(solutions)}")
        print(
            "颜色循环顺序:",
            "，".join(
                f"{name}={rgba}"
                for name, rgba in zip(ALL_IK_COLOR_NAMES, ALL_IK_GHOST_COLORS)
            ),
        )
        for result_index, (candidate_index, joint_values) in enumerate(solutions):
            color_index = result_index % len(ALL_IK_GHOST_COLORS)
            color_name = ALL_IK_COLOR_NAMES[color_index]
            rgba = ALL_IK_GHOST_COLORS[color_index]
            print(
                f"解 {result_index}: 抓取姿态 {candidate_index}，"
                f"图中颜色={color_name}，RGBA={rgba}"
            )
            print("  关节角（弧度）:", np.array2string(joint_values, precision=8))
            print(
                "  关节角（角度）:",
                np.array2string(np.degrees(joint_values), precision=5),
            )
        print("=" * 78)
        return f"{label} 已找到 {len(solutions)} 组独立 IK，已在图中显示，详情已输出到终端"

    def update_pending(self):
        status = super().update_pending()
        if self.all_ik_requested:
            self.all_ik_requested = False
            all_ik_status = self.solve_all_ik()
            return all_ik_status if status is None else f"{status}；{all_ik_status}"
        return status


class AllIKControlWindow(base.ObjectPoseControlWindow):
    """Base pose/seed window plus a button for all-IK enumeration."""

    def __init__(self, root, pose_callback, arm_name, initial_pos, **kwargs):
        scene = getattr(pose_callback, "__self__", None)
        self.all_ik_callback = getattr(scene, "request_all_ik", None)
        self.clear_all_ik_callback = getattr(scene, "clear_all_ik_visuals", None)
        super().__init__(root, pose_callback, arm_name, initial_pos, **kwargs)
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=(0, 5))
        tk.Button(
            button_frame,
            text="求解当前所有 IK",
            width=18,
            command=self.solve_all_ik,
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            button_frame,
            text="清除全部 IK 显示",
            width=18,
            command=self.clear_all_ik_visuals,
        ).pack(side=tk.LEFT, padx=4)

    def solve_all_ik(self):
        if self.all_ik_callback is None:
            self.status_var.set("当前窗口未连接全部 IK 回调")
            return
        status = self.all_ik_callback()
        if status:
            self.status_var.set(str(status))

    def clear_all_ik_visuals(self):
        if self.clear_all_ik_callback is None:
            self.status_var.set("当前窗口未连接清除 IK 回调")
            return
        status = self.clear_all_ik_callback()
        if status:
            self.status_var.set(str(status))


def main(lft_grasp_info_list=None, rgt_grasp_info_list=None):
    """Run the new all-IK tool with the same optional per-arm inputs."""
    original_scene = base.InteractiveGraspScene
    original_window = base.ObjectPoseControlWindow
    base.InteractiveGraspScene = AllIKInteractiveGraspScene
    base.ObjectPoseControlWindow = AllIKControlWindow
    try:
        return base.main(lft_grasp_info_list, rgt_grasp_info_list)
    finally:
        base.InteractiveGraspScene = original_scene
        base.ObjectPoseControlWindow = original_window


if __name__ == "__main__":
    main()
