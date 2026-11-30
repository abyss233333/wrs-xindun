"""Interactively move U2 and solve TracIK with the dual I5 workcell.

The saved PGIA140 grasp poses use the same five-field format as the other WRS
grasp tools: ``[jaw_width, jaw_pos, jaw_rotmat, hand_pos, hand_rotmat]``.
Each arm has its own U2, grasp candidates, and control window.  Its candidates
can be loaded from a separately configured pickle or passed directly to main.
Both windows describe their object pose in the world frame and update the
shared dual-arm robot scene independently.  Each window also accepts a custom
six-joint IK seed in radians for the next solve.
"""

from pathlib import Path
import pickle
import sys
import tkinter as tk

import numpy as np

# Import trac_ik before Panda3D (direct.task); loading the pytracik native
# module after Panda3D can cause an access violation.
import trac_ik
from direct.task import Task

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # Append rather than insert so a same-named trac_ik in the repo root does
    # not shadow the pip-installed package from site-packages.
    sys.path.append(str(REPO_ROOT))

import basis.robot_math as rm
import modeling.collision_model as cm
import modeling.geometric_model as gm
import visualization.panda.world as wd
from robot_sim.end_effectors.gripper.PGIA140.PGIA140 import PGIA140
from robot_sim.robots.i5.i5_dual_427 import I5Dual


OBJECT_PATH = Path(__file__).resolve().parent.parent / "xindun_1110" / "objects" / "cf.STL"
# Configure the two displayed workpieces independently, e.g. U2_lft.STL and
# U2_rgt.STL.  Both default to the existing model until separate meshes are
# available.
LFT_OBJECT_PATH = OBJECT_PATH
RGT_OBJECT_PATH = OBJECT_PATH
# Configure these independently, e.g. PGIA140_U2_lft.pickle and
# PGIA140_U2_rgt.pickle.  Both default to the existing file so this script
# still runs before separate files have been saved.
LFT_GRASP_PATH = Path(__file__).resolve().parent / "PGIA140_cf.pickle"
RGT_GRASP_PATH = Path(__file__).resolve().parent / "PGIA140_cf.pickle"

ARM_LABELS = {"lft_arm": "左臂", "rgt_arm": "右臂"}
OBJECT_PATH_BY_ARM = {
    "lft_arm": LFT_OBJECT_PATH,
    "rgt_arm": RGT_OBJECT_PATH,
}
# Separate targets let both arms solve without placing their hands on the
# same grasp.  The saved jaw center is 22 mm below the object-local origin.
OBJECT_POSITIONS = {
    "lft_arm": np.array([0.5, 0.2, 0.2]),
    "rgt_arm": np.array([0.5, -0.2, 0.2]),
}
OBJECT_ROTMAT = np.eye(3)


class ObjectPoseControlWindow:
    """Tkinter controls for one arm's independent U2 target."""

    _CONTROL_DEFINITIONS = (
        ("X 旋转 alpha (度)", "alpha", -180.0, 180.0, 1.0, 0.0, ".1f"),
        ("Y 旋转 beta (度)", "beta", -180.0, 180.0, 1.0, 0.0, ".1f"),
        ("Z 旋转 gamma (度)", "gamma", -180.0, 180.0, 1.0, 0.0, ".1f"),
        ("X 平移 tx (米)", "tx", -0.5, 1.2, 0.001, 0.0, ".3f"),
        ("Y 平移 ty (米)", "ty", -0.8, 0.8, 0.001, 0.0, ".3f"),
        ("Z 平移 tz (米)", "tz", -0.1, 1.0, 0.001, 0.0, ".3f"),
    )

    def __init__(
        self,
        root,
        pose_callback,
        arm_name,
        initial_pos,
        seed_callback=None,
        initial_seed=None,
        joint_values_callback=None,
    ):
        self.root = root
        self.pose_callback = pose_callback
        self.seed_callback = seed_callback
        self.joint_values_callback = joint_values_callback
        self.arm_name = arm_name
        initial_translation = dict(zip(("tx", "ty", "tz"), initial_pos))
        self._control_definitions = tuple(
            (label, name, lower, upper, resolution,
             float(initial_translation.get(name, initial)), value_format)
            for label, name, lower, upper, resolution, initial, value_format
            in self._CONTROL_DEFINITIONS
        )
        self._syncing = False
        self._sliders = {}
        self._entries = {}
        self._formats = {}
        self._last_emitted_values = None
        self._seed_entries = []

        root.title(f"I5 {ARM_LABELS[arm_name]} U2 抓取位姿控制")
        root.geometry("560x520")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", root.withdraw)

        tk.Label(
            root,
            text=f"{ARM_LABELS[arm_name]}：调整对应 U2 的世界位姿",
            font=("Arial", 11, "bold"),
        ).pack(pady=(8, 3))
        tk.Label(
            root,
            text="位姿滑块实时重新计算 TracIK；输入框按 Enter 生效",
            fg="#444444",
        ).pack(pady=(0, 3))

        for label, name, lower, upper, resolution, initial, value_format in self._control_definitions:
            self._create_slider_and_entry(
                label, name, lower, upper, resolution, initial, value_format
            )

        seed_frame = tk.LabelFrame(
            root, text="自定义 IK Seed（6 个关节，单位：弧度）"
        )
        seed_frame.pack(fill=tk.X, padx=8, pady=(6, 2))
        seed_values = (
            np.zeros(6, dtype=float)
            if initial_seed is None
            else np.asarray(initial_seed, dtype=float).reshape(-1)
        )
        if seed_values.size != 6:
            raise ValueError("IK seed 必须包含 6 个关节值")
        for index, value in enumerate(seed_values):
            tk.Label(seed_frame, text=f"J{index + 1}").grid(
                row=0, column=index, padx=3, pady=(3, 0)
            )
            entry = tk.Entry(seed_frame, width=9, justify=tk.RIGHT)
            entry.insert(0, f"{float(value):.6f}")
            entry.bind("<Return>", lambda _event: self.apply_seed())
            entry.grid(row=1, column=index, padx=3, pady=(0, 4))
            self._seed_entries.append(entry)

        seed_button_frame = tk.Frame(root)
        seed_button_frame.pack(pady=(2, 4))
        tk.Button(
            seed_button_frame,
            text="应用自定义 Seed",
            width=16,
            command=self.apply_seed,
        ).pack(side=tk.LEFT, padx=5)
        tk.Button(
            seed_button_frame,
            text="输出 Seed",
            width=10,
            command=self.print_seed,
        ).pack(side=tk.LEFT, padx=5)

        button_frame = tk.Frame(root)
        button_frame.pack(pady=8)
        tk.Button(
            button_frame,
            text="重置位姿",
            width=10,
            command=self.reset,
        ).pack(side=tk.LEFT, padx=5)
        tk.Button(
            button_frame,
            text="输出当前值",
            width=10,
            command=self.print_values,
        ).pack(side=tk.LEFT, padx=5)
        tk.Button(
            button_frame,
            text="输出当前关节角",
            width=14,
            command=self.print_current_joint_values,
        ).pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(master=root, value="等待位姿更新")
        tk.Label(root, textvariable=self.status_var, fg="#176b2c").pack(pady=(0, 6))

    def get_seed_values(self):
        return np.array([float(entry.get()) for entry in self._seed_entries], dtype=float)

    def set_seed_values(self, seed_values):
        values = np.asarray(seed_values, dtype=float).reshape(-1)
        if values.size != len(self._seed_entries):
            raise ValueError("IK seed 必须包含 6 个关节值")
        for entry, value in zip(self._seed_entries, values):
            entry.delete(0, tk.END)
            entry.insert(0, f"{float(value):.6f}")

    def apply_seed(self):
        try:
            seed_values = self.get_seed_values()
        except (TypeError, ValueError):
            self.status_var.set("Seed 输入无效：请输入 6 个数字")
            return
        if not np.all(np.isfinite(seed_values)):
            self.status_var.set("Seed 输入无效：不能包含 NaN 或无穷大")
            return
        if self.seed_callback is None:
            self.status_var.set("当前窗口未连接 IK Seed 回调")
            return
        status = self.seed_callback(seed_values)
        if status:
            self.status_var.set(str(status))

    def print_seed(self):
        try:
            seed_values = self.get_seed_values()
        except (TypeError, ValueError):
            self.status_var.set("Seed 输入无效：请输入 6 个数字")
            return
        print(f"{ARM_LABELS[self.arm_name]} 自定义 IK seed（弧度）:", seed_values)

    def print_current_joint_values(self):
        if self.joint_values_callback is None:
            self.status_var.set("当前窗口未连接关节角回调")
            return
        status = self.joint_values_callback()
        if status:
            self.status_var.set(str(status))

    def _create_slider_and_entry(
        self, label, name, lower, upper, resolution, initial, value_format
    ):
        frame = tk.Frame(self.root)
        frame.pack(pady=2)
        tk.Label(frame, text=label, width=22, anchor="w").pack(side=tk.LEFT)

        slider = tk.Scale(
            frame,
            from_=lower,
            to=upper,
            resolution=resolution,
            orient=tk.HORIZONTAL,
            length=200,
            showvalue=False,
            command=lambda value, control_name=name: self._slider_changed(
                control_name, value
            ),
        )
        self._sliders[name] = slider
        self._formats[name] = value_format
        self._syncing = True
        try:
            slider.set(initial)
        finally:
            self._syncing = False
        slider.pack(side=tk.LEFT, padx=5)

        entry = tk.Entry(frame, width=9, justify=tk.RIGHT)
        entry.pack(side=tk.LEFT, padx=5)
        entry.bind(
            "<Return>",
            lambda _event, control_name=name: self._entry_changed(control_name),
        )
        self._entries[name] = entry
        self._set_entry(name, initial)

    def _set_entry(self, name, value):
        entry = self._entries[name]
        entry.delete(0, tk.END)
        entry.insert(0, format(float(value), self._formats[name]))

    def _slider_changed(self, name, value):
        if self._syncing:
            return
        numeric_value = float(value)
        self._set_entry(name, numeric_value)
        self._emit_pose()

    def _entry_changed(self, name):
        try:
            numeric_value = float(self._entries[name].get())
        except ValueError:
            self._set_entry(name, self._sliders[name].get())
            return
        if not np.isfinite(numeric_value):
            self._set_entry(name, self._sliders[name].get())
            return

        lower = float(self._sliders[name].cget("from"))
        upper = float(self._sliders[name].cget("to"))
        numeric_value = min(max(numeric_value, lower), upper)
        self._syncing = True
        try:
            self._sliders[name].set(numeric_value)
            self._set_entry(name, self._sliders[name].get())
        finally:
            self._syncing = False
        self._emit_pose()

    def _emit_pose(self):
        values = self.get_values()
        values["arm_name"] = self.arm_name
        if values == self._last_emitted_values:
            return
        self._last_emitted_values = values.copy()
        status = self.pose_callback(values)
        if status:
            self.status_var.set(str(status))

    def get_values(self):
        return {
            name: float(self._sliders[name].get())
            for _, name, *_ in self._control_definitions
        }

    def reset(self):
        self._syncing = True
        try:
            for _, name, _, _, _, initial, _ in self._control_definitions:
                self._sliders[name].set(initial)
                self._set_entry(name, initial)
        finally:
            self._syncing = False
        self._emit_pose()

    def print_values(self):
        values = self.get_values()
        values["arm_name"] = self.arm_name
        print("U2 当前位姿与求解机械臂:", values)
        self.print_seed()


def load_grasps(path):
    with path.open("rb") as file:
        data = pickle.load(file)
    if not isinstance(data, dict) or "box" not in data:
        raise ValueError(f"抓取文件缺少 'box' 数据: {path}")
    if not data["box"]:
        raise ValueError(f"抓取文件中没有候选姿态: {path}")
    grasps = []
    for index, grasp in enumerate(data["box"]):
        if len(grasp) != 5:
            raise ValueError(f"抓取姿态 {index} 不是五字段格式: {path}")
        grasps.append(grasp)
    return grasps


def transform_grasp(grasp_info, obj_pos, obj_rotmat):
    """Transform an object-local PGIA140 grasp into the world frame."""
    jaw_width, jaw_pos, jaw_rotmat, hand_pos, hand_rotmat = grasp_info
    return [
        float(jaw_width),
        obj_pos + obj_rotmat.dot(np.asarray(jaw_pos, dtype=float)),
        obj_rotmat.dot(np.asarray(jaw_rotmat, dtype=float)),
        obj_pos + obj_rotmat.dot(np.asarray(hand_pos, dtype=float)),
        obj_rotmat.dot(np.asarray(hand_rotmat, dtype=float)),
    ]


def normalize_jnt_values(robot, component_name, jnt_values):
    """Wrap revolute IK results into the simulator's joint ranges."""
    values = np.asarray(jnt_values, dtype=float).copy()
    ranges = np.asarray(robot.get_jnt_ranges(component_name), dtype=float)
    if values.shape != (len(ranges),):
        return values
    turns = np.arange(-8, 9, dtype=float) * (2.0 * np.pi)
    for index, (lower, upper) in enumerate(ranges):
        if not np.isfinite(values[index]):
            continue
        candidates = values[index] + turns
        in_range = (lower <= candidates) & (candidates <= upper)
        if np.any(in_range):
            values[index] = candidates[np.flatnonzero(in_range)[0]]
    return values


def solve_first_ik(
    robot, component_name, world_grasps, seed_jnt_values=None, preferred_index=None
):
    """Return an in-range solution, trying the previous grasp first."""
    seed = (
        robot.get_jnt_values(component_name)
        if seed_jnt_values is None
        else np.asarray(seed_jnt_values, dtype=float).copy()
    )
    candidate_order = list(range(len(world_grasps)))
    if preferred_index is not None and 0 <= preferred_index < len(world_grasps):
        candidate_order.remove(preferred_index)
        candidate_order.insert(0, preferred_index)

    for index in candidate_order:
        grasp_info = world_grasps[index]
        _, jaw_pos, jaw_rotmat, _, _ = grasp_info
        solution = robot.tracik(
            tgt_pos=jaw_pos,
            tgt_rotmat=jaw_rotmat,
            component_name=component_name,
            seed_jnt_values=seed,
            solver_type="Distance",
        )
        if solution is not None:
            solution = normalize_jnt_values(robot, component_name, solution)
        if solution is not None and robot.is_jnt_values_in_ranges(component_name, solution):
            return index, np.asarray(solution, dtype=float)
    return None, None


class CachedLinkVisual:
    """Keep link meshes attached while updating their FK poses."""

    def __init__(self, base, chains, rgba=None):
        self.bindings = []
        for chain in chains:
            for link in chain.lnks:
                if link["collision_model"] is None:
                    continue
                model = link["collision_model"].copy()
                model.set_rgba(link["rgba"] if rgba is None else rgba)
                model.attach_to(base)
                self.bindings.append((link, model))
        self.update()

    def update(self):
        for link, model in self.bindings:
            model.set_pose(link["gl_pos"], link["gl_rotmat"])

    def set_rgba(self, rgba):
        for _, model in self.bindings:
            model.set_rgba(rgba)


def robot_visual_chains(robot):
    """Return every visible chain belonging to the dual I5."""
    return [
        robot.base_stand,
        robot.base_stand2,
        robot.lft_arm.jlc,
        robot.rgt_arm.jlc,
        robot.lft_hnd.coupling,
        robot.lft_hnd.lft,
        robot.lft_hnd.rgt,
        robot.rgt_hnd.coupling,
        robot.rgt_hnd.lft,
        robot.rgt_hnd.rgt,
    ]


class InteractiveGraspScene:
    """Keep one arm's target, pending request, and IK solution independent."""

    def __init__(self, base, workpiece, robot, grasps, arm_name):
        self.workpiece = workpiece
        self.robot = robot
        self.grasps = grasps
        self.arm_name = arm_name
        self.pending_values = None
        self.current_pose_values = None
        self.selected_index = None
        self.last_solution = robot.get_jnt_values(arm_name).copy()
        self.custom_seed = None
        self.grasp_visuals = []
        for grasp in grasps:
            gripper = PGIA140(enable_cc=False)
            gripper.jaw_to(min(float(grasp[0]), gripper.jawwidth_rng[1]))
            visual = CachedLinkVisual(
                base,
                [gripper.coupling, gripper.lft, gripper.rgt],
                rgba=[0.1, 0.5, 1.0, 0.25],
            )
            self.grasp_visuals.append((gripper, visual))

        self.tcp_frame = gm.GeometricModel(gm.gen_mycframe(length=0.09).objpdnp)
        self.tcp_frame.attach_to(base)
        self._update_tcp_frame()
        self.target_frame = gm.GeometricModel(gm.gen_frame(length=0.12).objpdnp)
        self.target_frame.attach_to(base)
        self.target_frame.objpdnp.hide()

    def _update_tcp_frame(self):
        pos, rotmat = self.robot.get_gl_tcp(self.arm_name)
        self.tcp_frame.set_pos(pos)
        self.tcp_frame.set_rotmat(rotmat)

    def request_pose(self, values):
        self.current_pose_values = values.copy()
        self.pending_values = self.current_pose_values.copy()

    def request_seed(self, seed_values):
        seed_values = np.asarray(seed_values, dtype=float).reshape(-1)
        if seed_values.size != 6 or not np.all(np.isfinite(seed_values)):
            return f"{ARM_LABELS[self.arm_name]} Seed 必须是 6 个有限数字"
        self.custom_seed = seed_values.copy()
        if self.current_pose_values is not None:
            # Re-queue the current pose so applying a seed immediately triggers
            # IK at the existing object pose, without requiring a slider move.
            self.pending_values = self.current_pose_values.copy()
            return (
                f"{ARM_LABELS[self.arm_name]} 已设置自定义 Seed，"
                "当前位姿将立即重新求解"
            )
        return f"{ARM_LABELS[self.arm_name]} 已设置自定义 Seed；下一次 IK 将使用它"

    def print_current_joint_values(self):
        joint_values = np.asarray(
            self.robot.get_jnt_values(self.arm_name), dtype=float
        )
        joint_degrees = np.degrees(joint_values)
        print(f"{ARM_LABELS[self.arm_name]} 当前关节角（弧度）:", joint_values)
        print(f"{ARM_LABELS[self.arm_name]} 当前关节角（角度）:", joint_degrees)
        return f"{ARM_LABELS[self.arm_name]} 当前关节角已输出（弧度/角度）"

    def update_pending(self):
        if self.pending_values is None:
            return None
        values = self.pending_values
        self.pending_values = None
        object_pos = np.array([values["tx"], values["ty"], values["tz"]], dtype=float)
        object_rotmat = rm.rotmat_from_euler(
            *np.radians([values["alpha"], values["beta"], values["gamma"]])
        )
        self.workpiece.set_pose(object_pos, object_rotmat)
        world_grasps = [
            transform_grasp(grasp, object_pos, object_rotmat) for grasp in self.grasps
        ]
        previous_index = self.selected_index
        index, solution = solve_first_ik(
            self.robot,
            self.arm_name,
            world_grasps,
            seed_jnt_values=(
                self.last_solution if self.custom_seed is None else self.custom_seed
            ),
            preferred_index=previous_index,
        )
        seed_was_custom = self.custom_seed is not None
        self.custom_seed = None
        if solution is not None:
            self.selected_index = index
        if solution is not None:
            self.robot.fk(self.arm_name, solution)
            width = min(float(world_grasps[index][0]),
                        self.robot.get_hnd_on_manipulator(self.arm_name).jawwidth_rng[1])
            self.robot.jaw_to(self.arm_name, width)
            self.last_solution = solution.copy()
            self._update_tcp_frame()

        for candidate, (gripper, visual) in enumerate(self.grasp_visuals):
            width = min(float(world_grasps[candidate][0]), gripper.jawwidth_rng[1])
            gripper.jaw_to(width)
            if candidate == index:
                hand = self.robot.get_hnd_on_manipulator(self.arm_name)
                gripper.fix_to(hand.pos, hand.rotmat)
                visual.set_rgba([0.1, 0.9, 0.1, 1.0])
            else:
                gripper.fix_to(world_grasps[candidate][3], world_grasps[candidate][4])
                visual.set_rgba([0.1, 0.5, 1.0, 0.25])
            visual.update()

        if index is None:
            self.target_frame.objpdnp.hide()
            if previous_index is None:
                seed_note = "（已使用自定义 Seed）" if seed_was_custom else ""
                return f"{ARM_LABELS[self.arm_name]} 当前 U2 位姿无可用 TracIK 解{seed_note}，保留上一次有效姿态"
            seed_note = "（已使用自定义 Seed）" if seed_was_custom else ""
            return (
                f"{ARM_LABELS[self.arm_name]} 当前 U2 位姿的原姿态 {previous_index} "
                f"及其他候选均无可用 TracIK 解{seed_note}，保留上一次有效姿态"
            )
        _, jaw_pos, jaw_rotmat, _, _ = world_grasps[index]
        self.target_frame.set_pos(jaw_pos)
        self.target_frame.set_rotmat(jaw_rotmat)
        self.target_frame.objpdnp.show()
        tcp_pos, _ = self.robot.get_gl_tcp(self.arm_name)
        error = np.linalg.norm(tcp_pos - jaw_pos)
        if previous_index is not None and index != previous_index:
            seed_note = "，使用了自定义 Seed" if seed_was_custom else ""
            return (
                f"{ARM_LABELS[self.arm_name]} TracIK 成功：已从姿态 {previous_index} "
                f"切换到姿态 {index}{seed_note}，TCP误差 {error:.1e} m"
            )
        seed_note = "，使用了自定义 Seed" if seed_was_custom else ""
        return f"{ARM_LABELS[self.arm_name]} TracIK 成功：姿态 {index}{seed_note}，TCP误差 {error:.1e} m"


def main(lft_grasp_info_list=None, rgt_grasp_info_list=None):
    """Use each arm's supplied grasps, or load its configured pickle.

    Pass ``lft_grasp_info_list`` and ``rgt_grasp_info_list`` independently.
    Leaving either as None loads only that arm's corresponding grasp file.
    """
    if lft_grasp_info_list is None:
        lft_grasp_info_list = load_grasps(LFT_GRASP_PATH)
        print(f"左臂 pickle: {LFT_GRASP_PATH}")
    if rgt_grasp_info_list is None:
        rgt_grasp_info_list = load_grasps(RGT_GRASP_PATH)
        print(f"右臂 pickle: {RGT_GRASP_PATH}")
    grasp_info_by_arm = {
        "lft_arm": list(lft_grasp_info_list),
        "rgt_arm": list(rgt_grasp_info_list),
    }
    for arm_name, grasps in grasp_info_by_arm.items():
        if not grasps:
            raise ValueError(f"{ARM_LABELS[arm_name]} 没有候选抓取姿态")

    control_root = tk.Tk()
    control_root.withdraw()

    base = wd.World(
        cam_pos=[1.25, 1.25, 0.95],
        lookat_pos=[0.45, 0.0, 0.3],
        auto_cam_rotate=False,
    )
    gm.gen_frame(length=0.25).attach_to(base)

    robot = I5Dual(enable_cc=False)
    robot_visual = CachedLinkVisual(base, robot_visual_chains(robot))
    scenes = {}
    control_windows = {}
    # Use one Tk interpreter; the second panel is a Toplevel of the first.
    for index, arm_name in enumerate(ARM_LABELS):
        window_root = control_root if index == 0 else tk.Toplevel(control_root)
        window_root.withdraw()
        object_path = OBJECT_PATH_BY_ARM[arm_name]
        print(f"{ARM_LABELS[arm_name]} STL: {object_path}")
        workpiece = cm.CollisionModel(str(object_path), cdprimit_type="box", expand_radius=0.001)
        workpiece.set_pos(OBJECT_POSITIONS[arm_name])
        workpiece.set_rotmat(OBJECT_ROTMAT)
        workpiece.set_rgba([0.9, 0.75, 0.35, 1.0] if index == 0 else [0.35, 0.75, 0.9, 1.0])
        workpiece.attach_to(base)
        scene = InteractiveGraspScene(
            base, workpiece, robot, grasp_info_by_arm[arm_name], arm_name
        )
        scenes[arm_name] = scene
        control_window = ObjectPoseControlWindow(
            window_root,
            scene.request_pose,
            arm_name,
            OBJECT_POSITIONS[arm_name],
            seed_callback=scene.request_seed,
            initial_seed=scene.last_solution,
            joint_values_callback=scene.print_current_joint_values,
        )
        window_root.geometry(f"560x520+{40 + index * 580}+60")
        control_windows[arm_name] = control_window
        control_window._emit_pose()
        window_root.deiconify()

    def update_tk(_task):
        try:
            control_root.update_idletasks()
            control_root.update()
        except tk.TclError:
            return Task.done
        updated = False
        for arm_name, scene in scenes.items():
            status = scene.update_pending()
            if status is not None:
                control_windows[arm_name].status_var.set(status)
                updated = True
        if updated:
            robot_visual.update()
        return Task.cont

    base.taskMgr.add(update_tk, "update_i5_dual_u2_pose_control_window")
    base.run()

    try:
        control_root.destroy()
    except tk.TclError:
        pass


if __name__ == "__main__":
    main()
