"""GUI pick-and-place demo for the U4 workpiece and the I5 dual robot.

The two pose panels edit the object's pick pose and place pose.  The TracIK
button solves both TCP poses and displays them in Panda3D; the animation button
then uses manipulation.pick_place_tracik_multi_ik to plan and play the complete
Cartesian TracIK trajectory, starting at pre-grasp.

Run with::

    python chenchen/427/pick_place_u4_tracik_pengzhuang.py
"""

from pathlib import Path
import pickle
import sys
import tkinter as tk

import numpy as np

# trac_ik (pytracik) 必须在 Panda3D 之前加载，否则 Windows 上会 access violation。
import trac_ik
from direct.task import Task

# 本脚本位于 <仓库根>/427/，所以仓库根是 parents[1]。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # 用 append：不要用仓库根下同名的 trac_ik 顶掉已安装的包。
    sys.path.append(str(REPO_ROOT))

import basis.robot_math as rm
import modeling.collision_model as cm
import modeling.geometric_model as gm
import visualization.panda.world as wd
from manipulation.pick_place_tracik_multi_ik import TracIKMultiIKPickPlacePlanner
from robot_sim.end_effectors.gripper.PGIA140.PGIA140 import PGIA140
from robot_sim.robots.i5.i5_dual_427 import I5Dual


SCRIPT_DIR = Path(__file__).resolve().parent
OBJECT_PATH = SCRIPT_DIR / "meshes" / "U2.STL"
GRASP_PICKLE_PATH = SCRIPT_DIR / "PGIA140_U4.pickle"
ARM_NAME, HAND_NAME = "rgt_arm", "rgt_hnd"
START_OBJECT_POS = np.array([0.50, -0.20, 0.20], dtype=float)
START_OBJECT_ROTMAT = np.eye(3)
GOAL_OBJECT_POS = np.array([0.62, -0.20, 0.20], dtype=float)
GOAL_OBJECT_ROTMAT = np.eye(3)
# The planner defines approach as ``grasp - direction * distance`` and
# departure as ``grasp + direction * distance``.  Opposite directions make
# the two pre-grasp (and two pre-place) waypoints the same physical pose:
# pre-grasp -> grasp -> pre-grasp -> pre-place -> place -> pre-place.
PICK_APPROACH_DIRECTION = np.array([0.0, 0.0, -1.0])
PICK_APPROACH_DISTANCE = 0.05
PICK_DEPART_DIRECTION = np.array([0.0, 0.0, 1.0])
PICK_DEPART_DISTANCE = 0.05
PLACE_APPROACH_DIRECTION = np.array([0.0, 0.0, -1.0])
PLACE_APPROACH_DISTANCE = 0.05
PLACE_DEPART_DIRECTION = np.array([0.0, 0.0, 1.0])
PLACE_DEPART_DISTANCE = 0.05
PATH_GRANULARITY = 0.01
# Cartesian TracIK samples normally move only a few hundredths of a radian
# between adjacent points.  Reject a candidate with a larger cyclic step: it
# is an IK branch switch, even if its total length happens to be shorter.
MAX_CONTINUOUS_JOINT_STEP = 0.5
ANIMATION_INTERVAL = 0.02
ALL_IK_RANDOM_SEED = 20261022
ALL_IK_RANDOM_TRIALS = 128
ALL_IK_DEDUP_TOLERANCE = 1e-3
ALL_IK_GHOST_COLORS = (
    [1.0, 0.25, 0.25, 0.42],
    [0.25, 0.55, 1.0, 0.42],
    [0.25, 0.9, 0.45, 0.42],
    [1.0, 0.7, 0.2, 0.42],
    [0.75, 0.35, 1.0, 0.42],
    [0.2, 0.9, 0.9, 0.42],
)
ALL_IK_COLOR_NAMES = ("红色", "蓝色", "绿色", "橙色", "紫色", "青色")


class CachedChainVisual:
    """Keep copied link meshes attached while FK or a gripper pose changes."""

    def __init__(self, base, chains, rgba=None):
        self.bindings = []
        for chain in chains:
            for link in chain.lnks:
                model = link["collision_model"]
                if model is None:
                    continue
                visual = model.copy()
                visual.set_rgba(link["rgba"] if rgba is None else rgba)
                visual.attach_to(base)
                self.bindings.append((link, visual))
        self.update()

    def update(self):
        for link, visual in self.bindings:
            visual.set_pose(link["gl_pos"], link["gl_rotmat"])

    def show(self):
        for _, visual in self.bindings:
            visual.objpdnp.show()

    def hide(self):
        for _, visual in self.bindings:
            visual.objpdnp.hide()


class SnapshotLinkVisual:
    """Render an independent, fixed copy of an arm at one IK solution."""

    def __init__(self, base, chains, rgba):
        self.models = []
        for chain in chains:
            for link in chain.lnks:
                collision_model = link["collision_model"]
                if collision_model is None:
                    continue
                model = collision_model.copy()
                model.set_rgba(rgba)
                model.attach_to(base)
                model.set_pose(link["gl_pos"], link["gl_rotmat"])
                self.models.append(model)

    def detach(self):
        for model in self.models:
            model.detach()
        self.models.clear()


class PoseEditor:
    """Sliders and entry boxes following the style of grippertool.py."""

    DEFINITIONS = (
        ("X 位置 tx (米)", "tx", -0.5, 1.2, 0.001, ".3f"),
        ("Y 位置 ty (米)", "ty", -0.8, 0.8, 0.001, ".3f"),
        ("Z 位置 tz (米)", "tz", -0.1, 1.0, 0.001, ".3f"),
        ("X 旋转 alpha (度)", "alpha", -180.0, 180.0, 1.0, ".1f"),
        ("Y 旋转 beta (度)", "beta", -180.0, 180.0, 1.0, ".1f"),
        ("Z 旋转 gamma (度)", "gamma", -180.0, 180.0, 1.0, ".1f"),
    )

    def __init__(self, parent, title, initial_pos, on_change):
        self.on_change = on_change
        self._syncing = False
        self._sliders, self._entries, self._formats = {}, {}, {}
        initial_pos = np.asarray(initial_pos, dtype=float)
        initial = {"tx": initial_pos[0], "ty": initial_pos[1], "tz": initial_pos[2],
                   "alpha": 0.0, "beta": 0.0, "gamma": 0.0}
        self.frame = tk.LabelFrame(parent, text=title)
        self.frame.pack(fill=tk.X, padx=8, pady=(5, 2))
        self._syncing = True
        try:
            for label, name, lower, upper, resolution, value_format in self.DEFINITIONS:
                self._create_control(label, name, lower, upper, resolution,
                                     initial[name], value_format)
        finally:
            self._syncing = False

    def _create_control(self, label, name, lower, upper, resolution, initial, value_format):
        row = tk.Frame(self.frame)
        row.pack(fill=tk.X, pady=1)
        tk.Label(row, text=label, width=20, anchor="w").pack(side=tk.LEFT)
        slider = tk.Scale(row, from_=lower, to=upper, resolution=resolution,
                          orient=tk.HORIZONTAL, length=185, showvalue=False,
                          command=lambda value, n=name: self._slider_changed(n, value))
        entry = tk.Entry(row, width=9, justify=tk.RIGHT)
        entry.bind("<Return>", lambda _event, n=name: self._entry_changed(n))
        self._sliders[name], self._entries[name], self._formats[name] = slider, entry, value_format
        slider.set(initial)
        slider.pack(side=tk.LEFT, padx=3)
        entry.pack(side=tk.LEFT, padx=3)
        self._set_entry(name, initial)

    def _set_entry(self, name, value):
        self._entries[name].delete(0, tk.END)
        self._entries[name].insert(0, format(float(value), self._formats[name]))

    def _slider_changed(self, name, value):
        self._set_entry(name, float(value))
        if not self._syncing:
            self.on_change(self.get_values())

    def _entry_changed(self, name):
        try:
            value = float(self._entries[name].get())
        except (TypeError, ValueError):
            self._set_entry(name, self._sliders[name].get())
            return
        value = min(max(value, float(self._sliders[name].cget("from"))),
                    float(self._sliders[name].cget("to")))
        self._syncing = True
        try:
            self._sliders[name].set(value)
            self._set_entry(name, value)
        finally:
            self._syncing = False
        self.on_change(self.get_values())

    def get_values(self):
        return {name: float(slider.get()) for name, slider in self._sliders.items()}


class SeedEditor:
    """Six-joint seed controls shared by the pick and place windows."""

    def __init__(self, parent, initial_seed, status_var, apply_callback,
                 print_current_callback, solve_all_callback, clear_all_callback):
        self.status_var = status_var
        self.apply_callback = apply_callback
        self.print_current_callback = print_current_callback
        self._entries = []
        frame = tk.LabelFrame(parent, text="自定义 IK Seed（6 个关节，单位：弧度）")
        frame.pack(fill=tk.X, padx=8, pady=(5, 2))
        for index, value in enumerate(np.asarray(initial_seed, dtype=float).reshape(-1)):
            tk.Label(frame, text=f"J{index + 1}").grid(
                row=0, column=index, padx=4, pady=(3, 0)
            )
            entry = tk.Entry(frame, width=10, justify=tk.RIGHT)
            entry.insert(0, f"{float(value):.6f}")
            entry.bind("<Return>", lambda _event: self.apply_seed())
            entry.grid(row=1, column=index, padx=4, pady=(0, 4))
            self._entries.append(entry)

        buttons = tk.Frame(parent)
        buttons.pack(pady=(2, 4))
        tk.Button(buttons, text="应用自定义 Seed", width=15,
                  command=self.apply_seed).pack(side=tk.LEFT, padx=3)
        tk.Button(buttons, text="输出 Seed", width=10,
                  command=self.print_seed).pack(side=tk.LEFT, padx=3)
        tk.Button(buttons, text="输出当前关节角", width=15,
                  command=self.print_current_joints).pack(side=tk.LEFT, padx=3)
        tk.Button(buttons, text="求解当前所有 IK", width=15,
                  command=solve_all_callback).pack(side=tk.LEFT, padx=3)
        tk.Button(buttons, text="清除全部 IK", width=12,
                  command=clear_all_callback).pack(side=tk.LEFT, padx=3)

    def get_seed_values(self):
        return np.array([float(entry.get()) for entry in self._entries], dtype=float)

    def set_seed_values(self, values):
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size != len(self._entries):
            raise ValueError("IK seed 必须包含 6 个关节值")
        for entry, value in zip(self._entries, values):
            entry.delete(0, tk.END)
            entry.insert(0, f"{float(value):.6f}")

    def apply_seed(self):
        try:
            values = self.get_seed_values()
        except (TypeError, ValueError):
            self.status_var.set("Seed 输入无效：请输入 6 个数字")
            return
        if values.size != 6 or not np.all(np.isfinite(values)):
            self.status_var.set("Seed 输入无效：必须是 6 个有限数字")
            return
        self.apply_callback(values)

    def print_seed(self):
        try:
            values = self.get_seed_values()
        except (TypeError, ValueError):
            self.status_var.set("Seed 输入无效：请输入 6 个数字")
            return
        print("自定义 IK seed（弧度）:", values)
        print("自定义 IK seed（角度）:", np.degrees(values))

    def print_current_joints(self):
        self.print_current_callback()


class PlanningSeedEditor:
    """Separate planning seed, used only when this endpoint's switch is on."""

    def __init__(self, parent, initial_seed, status_var, copy_seed_callback,
                 mode_changed_callback):
        self.status_var = status_var
        self.copy_seed_callback = copy_seed_callback
        self.enabled = tk.BooleanVar(master=parent, value=False)
        self._entries = []
        frame = tk.LabelFrame(parent, text="路径规划专用 Seed（6 个关节，单位：弧度）")
        frame.pack(fill=tk.X, padx=8, pady=(5, 2))
        tk.Checkbutton(
            frame, text="仅使用此 Seed 解出的 IK 规划（关闭时保持多解搜索）",
            variable=self.enabled, command=mode_changed_callback,
        ).grid(row=0, column=0, columnspan=6, sticky="w", padx=3)
        for index, value in enumerate(np.asarray(initial_seed, dtype=float)):
            tk.Label(frame, text=f"J{index + 1}").grid(row=1, column=index)
            entry = tk.Entry(frame, width=10, justify=tk.RIGHT)
            entry.insert(0, f"{float(value):.6f}")
            entry.grid(row=2, column=index, padx=4, pady=(0, 4))
            self._entries.append(entry)
        tk.Button(frame, text="复制上方 Seed", command=self.copy_seed).grid(
            row=3, column=0, columnspan=2, padx=4, pady=(0, 3), sticky="w")
        tk.Label(frame, text="开启后直接读取本组输入，无需点击“应用”",
                 fg="#444444").grid(row=3, column=2, columnspan=4, sticky="w")

    def get_seed_values(self):
        return np.array([float(entry.get()) for entry in self._entries], dtype=float)

    def copy_seed(self):
        try:
            seed = self.copy_seed_callback()
        except (TypeError, ValueError):
            self.status_var.set("复制失败：上方 Seed 必须为 6 个数字")
            return
        for entry, value in zip(self._entries, seed):
            entry.delete(0, tk.END)
            entry.insert(0, f"{float(value):.6f}")
        self.status_var.set("已复制上方 Seed 到规划输入框")


def load_grasps(path):
    with path.open("rb") as file:
        data = pickle.load(file)
    grasps = data.get("box") if isinstance(data, dict) else data
    if not isinstance(grasps, (list, tuple)) or not grasps:
        raise ValueError(f"{path} 中没有可用的抓取姿态")
    if any(len(grasp) != 5 for grasp in grasps):
        raise ValueError("抓取姿态必须是 WRS 五元组")
    return list(grasps)


def object_pose_from_values(values):
    pos = np.array([values["tx"], values["ty"], values["tz"]], dtype=float)
    rotmat = rm.rotmat_from_euler(*np.radians([values["alpha"], values["beta"], values["gamma"]]))
    return pos, rotmat


def tcp_pose(obj_pos, obj_rotmat, grasp):
    _, jaw_pos, jaw_rotmat, _, _ = grasp
    return (obj_pos + obj_rotmat.dot(np.asarray(jaw_pos, dtype=float)),
            obj_rotmat.dot(np.asarray(jaw_rotmat, dtype=float)))


def hand_pose(obj_pos, obj_rotmat, grasp):
    _, _, _, hand_pos, hand_rotmat = grasp
    return (obj_pos + obj_rotmat.dot(np.asarray(hand_pos, dtype=float)),
            obj_rotmat.dot(np.asarray(hand_rotmat, dtype=float)))


class PickPlaceGui:
    def __init__(self, root, goal_window, base, robot, robot_visual,
                 goal_robot, goal_robot_visual, object_model, goal_model, grasps):
        self.root, self.base, self.robot = root, base, robot
        self.goal_window = goal_window
        self.robot_visual, self.object_model, self.goal_model = robot_visual, object_model, goal_model
        self.goal_robot, self.goal_robot_visual = goal_robot, goal_robot_visual
        self.grasps = grasps
        self.planner = TracIKMultiIKPickPlacePlanner(
            self.robot, component_name=ARM_NAME, granularity=PATH_GRANULARITY,
            random_trials=ALL_IK_RANDOM_TRIALS, random_seed=ALL_IK_RANDOM_SEED,
            dedup_tolerance=ALL_IK_DEDUP_TOLERANCE,
            max_joint_step=MAX_CONTINUOUS_JOINT_STEP)
        # Every animation run starts from the same known robot state.  The
        # previous run ends at the place-retreat pose, which is a poor TracIK
        # seed for planning the next run.
        self.initial_conf = self.robot.get_jnt_values(ARM_NAME).copy()
        self.initial_jawwidth = self.robot.get_jawwidth(HAND_NAME)
        self.pick_seed = self.initial_conf.copy()
        self.place_seed = self.initial_conf.copy()
        self.start_pos, self.start_rotmat = START_OBJECT_POS.copy(), START_OBJECT_ROTMAT.copy()
        self.goal_pos, self.goal_rotmat = GOAL_OBJECT_POS.copy(), GOAL_OBJECT_ROTMAT.copy()
        self.path_data = None
        # Endpoint IK pair used by the most recent successful plan.
        self.selected_candidates = None
        self.animation_running = False
        self.animation_index = 0
        self.collision_check_enabled = False
        self.task_name = "u4_pick_place_animation"
        self.all_ik_visuals = {"start": [], "goal": []}
        self.all_ik_solutions = {"start": [], "goal": []}
        self.pending_all_ik = None
        self.all_ik_search = None

        # gen_frame returns StaticGeometricModel; wrap it so the frame can be
        # moved with set_pos/set_rotmat just like the frames in grippertool.py.
        self.start_frame = gm.GeometricModel(gm.gen_frame(length=0.12).objpdnp)
        self.start_frame.attach_to(base)
        self.pick_pre_frame = gm.GeometricModel(
            gm.gen_frame(length=0.09, alpha=0.55,
                         plotname="u4_pick_pre_frame").objpdnp)
        self.pick_pre_frame.attach_to(base)
        self.goal_frame = gm.GeometricModel(gm.gen_frame(length=0.12).objpdnp)
        self.goal_frame.attach_to(base)
        self.place_pre_frame = gm.GeometricModel(
            gm.gen_frame(length=0.09, alpha=0.55,
                         plotname="u4_place_pre_frame").objpdnp)
        self.place_pre_frame.attach_to(base)
        self.goal_hand = PGIA140(enable_cc=False)
        self.goal_hand_visual = CachedChainVisual(
            base, [self.goal_hand.coupling, self.goal_hand.lft, self.goal_hand.rgt],
            rgba=[0.15, 0.35, 1.0, 0.45])
        self._update_previews()

        self.status_var = tk.StringVar(master=root, value="请修改位姿，或点击“TracIK 解可视化”")
        tk.Label(root, text="抓取位置与姿态",
                 font=("Arial", 11, "bold")).pack(pady=(7, 2))
        tk.Label(root, text="位置单位：米；旋转单位：度",
                 fg="#444444").pack(pady=(0, 2))
        tk.Label(root, textvariable=self.status_var, fg="#176b2c",
                 wraplength=600).pack(pady=(2, 4))
        PoseEditor(root, "抓取位置与姿态（起点）", self.start_pos,
                    lambda values: self._pose_changed("start", values))
        self.pick_seed_editor = SeedEditor(
            root, self.pick_seed, self.status_var,
            lambda values: self._apply_seed("start", values),
            self.print_current_joint_values,
            lambda: self.request_all_ik("start"),
            lambda: self.clear_all_ik_visuals("start"))
        self.pick_planning_seed_editor = PlanningSeedEditor(
            root, self.pick_seed, self.status_var,
            self.pick_seed_editor.get_seed_values,
            lambda: self._planning_mode_changed("start"))
        tk.Label(goal_window, text="放置位置与姿态",
                 font=("Arial", 11, "bold")).pack(pady=(7, 2))
        tk.Label(goal_window, text="位置单位：米；旋转单位：度",
                 fg="#444444").pack(pady=(0, 2))
        PoseEditor(goal_window, "放置位置与姿态（终点）", self.goal_pos,
                    lambda values: self._pose_changed("goal", values))
        self.goal_status_var = tk.StringVar(master=goal_window, value="放置位姿已与场景同步")
        self.place_seed_editor = SeedEditor(
            goal_window, self.place_seed, self.goal_status_var,
            lambda values: self._apply_seed("goal", values),
            self.print_current_joint_values,
            lambda: self.request_all_ik("goal"),
            lambda: self.clear_all_ik_visuals("goal"))
        self.place_planning_seed_editor = PlanningSeedEditor(
            goal_window, self.place_seed, self.goal_status_var,
            self.place_seed_editor.get_seed_values,
            lambda: self._planning_mode_changed("goal"))
        goal_buttons = tk.Frame(goal_window)
        goal_buttons.pack(pady=7)
        tk.Button(goal_buttons, text="TracIK 解可视化", width=18,
                  command=self.visualize_tracik).pack(side=tk.LEFT, padx=5)
        tk.Button(goal_buttons, text="清除解显示", width=12,
                  command=self.clear_solution_visuals).pack(side=tk.LEFT, padx=5)
        buttons = tk.Frame(root)
        buttons.pack(pady=7)
        tk.Button(buttons, text="TracIK 解可视化", width=18,
                  command=self.visualize_tracik).pack(side=tk.LEFT, padx=5)
        tk.Button(buttons, text="开始动画", width=14,
                  command=self.start_animation).pack(side=tk.LEFT, padx=5)
        tk.Button(buttons, text="清除解显示", width=12,
                  command=self.clear_solution_visuals).pack(side=tk.LEFT, padx=5)

        tk.Label(goal_window, textvariable=self.goal_status_var, fg="#176b2c",
                 wraplength=420).pack(pady=(5, 2))

    def _status_for(self, which):
        return self.status_var if which == "start" else self.goal_status_var

    def _seed_for(self, which):
        return self.pick_seed if which == "start" else self.place_seed

    def _planning_seed_editor_for(self, which):
        return (self.pick_planning_seed_editor if which == "start"
                else self.place_planning_seed_editor)

    def _planning_mode_changed(self, which):
        editor = self._planning_seed_editor_for(which)
        if self.animation_running:
            editor.enabled.set(not editor.enabled.get())
            self._status_for(which).set("请等待动画结束后切换规划模式")
            return
        self.cancel_all_ik_search()
        self.path_data = None
        self.selected_candidates = None
        label = "抓取" if which == "start" else "放置"
        if editor.enabled.get():
            self._status_for(which).set(
                f"{label}单解规划已开启：使用下方规划 Seed；无解或碰撞时不切换其他解")
        else:
            self._status_for(which).set(f"{label}已恢复原有的多解搜索规划")

    def _planning_seed_for(self, which):
        editor = self._planning_seed_editor_for(which)
        if not editor.enabled.get():
            return self._seed_for(which).copy()
        label = "抓取" if which == "start" else "放置"
        try:
            seed = editor.get_seed_values()
        except (TypeError, ValueError):
            raise ValueError(f"{label}规划 Seed 必须输入 6 个数字") from None
        ranges = np.asarray(self.robot.get_jnt_ranges(ARM_NAME), dtype=float)
        if seed.shape != (len(ranges),) or not np.all(np.isfinite(seed)):
            raise ValueError(f"{label}规划 Seed 必须为 6 个有限数字")
        seed = self.planner.normalize_jnt_values(seed)
        if not self.robot.is_jnt_values_in_ranges(ARM_NAME, seed):
            raise ValueError(f"{label}规划 Seed 超出关节范围")
        return seed

    def _apply_seed(self, which, seed_values):
        ranges = np.asarray(self.robot.get_jnt_ranges(ARM_NAME), dtype=float)
        if seed_values.size != len(ranges):
            self._status_for(which).set("Seed 维度与机械臂关节数不一致")
            return
        seed_values = self.planner.normalize_jnt_values(seed_values)
        if (not np.all(np.isfinite(seed_values))
                or np.any(seed_values < ranges[:, 0])
                or np.any(seed_values > ranges[:, 1])):
            self._status_for(which).set("Seed 无效；归一化后仍超出关节范围")
            return
        if which == "start":
            self.pick_seed = seed_values.copy()
            self.pick_seed_editor.set_seed_values(seed_values)
        else:
            self.place_seed = seed_values.copy()
            self.place_seed_editor.set_seed_values(seed_values)
        self.cancel_all_ik_search()
        self._status_for(which).set("自定义 Seed 已应用，正在重新显示抓取和放置解……")
        self.root.after(10, self.visualize_tracik)

    def print_current_joint_values(self):
        joint_values = np.asarray(self.robot.get_jnt_values(ARM_NAME), dtype=float)
        print("当前关节角（弧度）:", joint_values)
        print("当前关节角（角度）:", np.degrees(joint_values))
        self.status_var.set("当前关节角已输出到终端（弧度/角度）")
        self.goal_status_var.set("当前关节角已输出到终端（弧度/角度）")

    def _pose_changed(self, which, values):
        pos, rotmat = object_pose_from_values(values)
        if which == "start":
            self.start_pos, self.start_rotmat = pos, rotmat
        else:
            self.goal_pos, self.goal_rotmat = pos, rotmat
        self.cancel_all_ik_search()
        self.clear_all_ik_visuals(which)
        self.path_data = None
        self.selected_candidates = None
        self.goal_robot_visual.hide()
        self.goal_hand_visual.show()
        self._hide_pose_frames()
        self._update_previews()
        if which == "start":
            self.status_var.set("抓取位姿已更新，请点击“TracIK 解可视化”")
        else:
            self.goal_status_var.set("放置位姿已更新")
            self.status_var.set("放置位姿已更新，请点击“TracIK 解可视化”")

    def _update_previews(self):
        self.object_model.set_pose(self.start_pos, self.start_rotmat)
        self.goal_model.set_pose(self.goal_pos, self.goal_rotmat)
        self.start_frame.set_pos(self.start_pos)
        self.start_frame.set_rotmat(self.start_rotmat)
        self.goal_frame.set_pos(self.goal_pos)
        self.goal_frame.set_rotmat(self.goal_rotmat)
        hand_pos, hand_rotmat = hand_pose(self.goal_pos, self.goal_rotmat, self.grasps[0])
        self.goal_hand.fix_to(hand_pos, hand_rotmat)
        self.goal_hand_visual.update()

    def visualize_tracik(self):
        try:
            start_seed = self._planning_seed_for("start")
            goal_seed = self._planning_seed_for("goal")
            start_tcp, start_rot = tcp_pose(self.start_pos, self.start_rotmat, self.grasps[0])
            start_conf = self.planner.solve_ik(start_tcp, start_rot, start_seed)
            if start_conf is None:
                self.status_var.set("抓取位姿没有有效的 TracIK 解")
                self.goal_status_var.set("TracIK 求解失败：抓取位姿无解")
                return
            goal_tcp, goal_rot = tcp_pose(self.goal_pos, self.goal_rotmat, self.grasps[0])
            goal_conf = self.planner.solve_ik(goal_tcp, goal_rot, goal_seed)
            if goal_conf is None:
                self.status_var.set("放置位姿没有有效的 TracIK 解")
                self.goal_status_var.set("TracIK 求解失败：放置位姿无解")
                return
            self._visualize_selected_candidates(
                {"grasp_id": 0, "conf": start_conf,
                 "tcp_pos": start_tcp, "tcp_rotmat": start_rot},
                {"grasp_id": 0, "conf": goal_conf,
                 "tcp_pos": goal_tcp, "tcp_rotmat": goal_rot})
            self.status_var.set("TracIK 求解成功：场景中同时显示抓取解和放置解")
            self.goal_status_var.set("TracIK 求解成功：已显示两套机器人姿态")
        except Exception as exc:
            self.status_var.set(f"TracIK 求解失败：{exc}")
            self.goal_status_var.set("TracIK 求解失败")

    def _visualize_selected_candidates(self, start_candidate, goal_candidate):
        """Display the endpoint IK pair selected for the planned trajectory."""
        grasp_id = int(start_candidate["grasp_id"])
        grasp = self.grasps[grasp_id]
        start_tcp = np.asarray(start_candidate["tcp_pos"], dtype=float).copy()
        start_rot = np.asarray(start_candidate["tcp_rotmat"], dtype=float).copy()
        goal_tcp = np.asarray(goal_candidate["tcp_pos"], dtype=float).copy()
        goal_rot = np.asarray(goal_candidate["tcp_rotmat"], dtype=float).copy()
        start_conf = np.asarray(start_candidate["conf"], dtype=float)
        goal_conf = np.asarray(goal_candidate["conf"], dtype=float)

        self.robot.fk(ARM_NAME, start_conf)
        self.robot.jaw_to(HAND_NAME, float(grasp[0]))
        self.robot_visual.update()
        self.goal_robot.fk(ARM_NAME, goal_conf)
        self.goal_robot.jaw_to(HAND_NAME, float(grasp[0]))
        self.goal_robot_visual.update()
        self.goal_robot_visual.show()
        self.goal_hand_visual.hide()

        self.start_frame.set_pos(start_tcp)
        self.start_frame.set_rotmat(start_rot)
        self.pick_pre_frame.set_pos(
            start_tcp - PICK_APPROACH_DIRECTION * PICK_APPROACH_DISTANCE
        )
        self.pick_pre_frame.set_rotmat(start_rot)
        self.goal_frame.set_pos(goal_tcp)
        self.goal_frame.set_rotmat(goal_rot)
        self.place_pre_frame.set_pos(
            goal_tcp - PLACE_APPROACH_DIRECTION * PLACE_APPROACH_DISTANCE
        )
        self.place_pre_frame.set_rotmat(goal_rot)
        for frame in (self.start_frame, self.pick_pre_frame,
                      self.goal_frame, self.place_pre_frame):
            frame.objpdnp.show()

    def clear_solution_visuals(self):
        self.cancel_all_ik_search()
        self.selected_candidates = None
        self._hide_pose_frames()
        self.goal_robot_visual.hide()
        self.goal_hand_visual.show()
        self.clear_all_ik_visuals("start", update_status=False)
        self.clear_all_ik_visuals("goal", update_status=False)
        self.status_var.set("已清除坐标系显示")
        self.goal_status_var.set("已清除 TracIK 解显示")

    def clear_all_ik_visuals(self, which, update_status=True):
        if self.pending_all_ik == which:
            self.pending_all_ik = None
        if self.all_ik_search is not None and self.all_ik_search["which"] == which:
            self.cancel_all_ik_search()
        for visual in self.all_ik_visuals[which]:
            visual.detach()
        self.all_ik_visuals[which].clear()
        self.all_ik_solutions[which].clear()
        if update_status:
            self._status_for(which).set("已清除该位姿的全部 IK 显示")

    def request_all_ik(self, which):
        if self.animation_running:
            self._status_for(which).set("动画播放中，暂不能搜索 IK")
            return
        if self.all_ik_search is not None:
            self.cancel_all_ik_search()
        self.pending_all_ik = which
        self._status_for(which).set("已请求搜索当前位姿的全部 IK，将在场景更新时开始")

    def cancel_all_ik_search(self):
        self.pending_all_ik = None
        search = self.all_ik_search
        if search is None:
            return
        self.robot.fk(ARM_NAME, search["saved_joints"])
        self.robot.jaw_to(HAND_NAME, search["saved_width"])
        self.robot_visual.update()
        self.all_ik_search = None

    def _begin_all_ik_search(self, which):
        target_pos, target_rotmat = (
            (self.start_pos, self.start_rotmat)
            if which == "start" else (self.goal_pos, self.goal_rotmat)
        )
        targets = [
            tcp_pose(target_pos, target_rotmat, grasp)
            for grasp in self.grasps
        ]
        seeds = self.planner.build_seed_pool([
            self._seed_for(which), self.robot.get_jnt_values(ARM_NAME),
            self.initial_conf])

        self.clear_all_ik_visuals(which, update_status=False)
        self.all_ik_search = {
            "which": which,
            "attempts": self.planner.iter_ik_candidates(targets, seeds),
            "seeds": seeds,
            "next_attempt": 0,
            "attempt_count": len(targets) * len(seeds),
            "solutions": [],
            "saved_joints": np.asarray(self.robot.get_jnt_values(ARM_NAME), dtype=float).copy(),
            "saved_width": float(self.robot.get_jawwidth(HAND_NAME)),
        }
        self._status_for(which).set(
            f"正在搜索当前位姿的 IK：0/{len(targets) * len(seeds)} 次尝试"
        )

    def _advance_all_ik_search(self):
        search = self.all_ik_search
        if search is None:
            return
        which = search["which"]
        try:
            for _ in range(4):
                if search["next_attempt"] >= search["attempt_count"]:
                    break
                candidate = next(search["attempts"])
                search["next_attempt"] += 1
                if candidate is None:
                    continue
                candidate_index = candidate["grasp_id"]
                solution = candidate["conf"]
                search["solutions"].append((candidate_index, solution.copy()))
                self.robot.fk(ARM_NAME, solution)
                self.robot.jaw_to(
                    HAND_NAME,
                    min(float(self.grasps[candidate_index][0]),
                        self.robot.get_hnd_on_manipulator(ARM_NAME).jawwidth_rng[1]))
                rgba = ALL_IK_GHOST_COLORS[
                    (len(search["solutions"]) - 1) % len(ALL_IK_GHOST_COLORS)]
                self.all_ik_visuals[which].append(SnapshotLinkVisual(
                    self.base,
                    [self.robot.rgt_arm.jlc, self.robot.rgt_hnd.coupling,
                     self.robot.rgt_hnd.lft, self.robot.rgt_hnd.rgt], rgba))
        finally:
            self.robot.fk(ARM_NAME, search["saved_joints"])
            self.robot.jaw_to(HAND_NAME, search["saved_width"])
            self.robot_visual.update()

        if search["next_attempt"] < search["attempt_count"]:
            self._status_for(which).set(
                f"正在搜索当前位姿的 IK：{search['next_attempt']}/{search['attempt_count']} 次尝试；"
                f"已找到 {len(search['solutions'])} 个不同解")
            return

        solutions = search["solutions"]
        self.all_ik_solutions[which] = [
            (candidate_index, solution.copy())
            for candidate_index, solution in solutions
        ]
        self.all_ik_search = None
        label = "抓取" if which == "start" else "放置"
        print(f"\n{label}位姿：尝试 {search['attempt_count']} 次（"
              f"{len(self.grasps)} 个抓取候选 × {len(search['seeds'])} 个 seed），"
              f"找到 {len(solutions)} 个独立 IK 解")
        for index, (candidate_index, solution) in enumerate(solutions):
            color_index = index % len(ALL_IK_GHOST_COLORS)
            print(f"解 {index}（抓取候选 {candidate_index}，"
                  f"{ALL_IK_COLOR_NAMES[color_index]}）弧度:", solution)
            print(f"解 {index}（角度）:", np.degrees(solution))
        self._status_for(which).set(
            f"{label}位姿搜索完成：找到 {len(solutions)} 个独立 IK，"
            "场景中已用彩色半透明机器人显示")

    def update_all_ik(self):
        if self.pending_all_ik is not None:
            which = self.pending_all_ik
            self.pending_all_ik = None
            self.cancel_all_ik_search()
            self._begin_all_ik_search(which)
        self._advance_all_ik_search()

    def _planning_progress(self, message):
        self.status_var.set(message)
        self.root.update_idletasks()

    def _plan_best_trajectory(self):
        """Pass scene inputs to the reusable planner and return its result."""
        return self.planner.gen_pick_and_place_motion(
            hndname=HAND_NAME, objcm=self.object_model,
            original_grasp_info_list=self.grasps,
            start_obj_pos=self.start_pos, start_obj_rotmat=self.start_rotmat,
            goal_obj_pos=self.goal_pos, goal_obj_rotmat=self.goal_rotmat,
            obstacle_list=[], start_grasp_seed=self._planning_seed_for("start"),
            place_grasp_seed=self._planning_seed_for("goal"),
            pick_approach_direction=PICK_APPROACH_DIRECTION,
            pick_approach_distance=PICK_APPROACH_DISTANCE,
            pick_depart_direction=PICK_DEPART_DIRECTION,
            pick_depart_distance=PICK_DEPART_DISTANCE,
            place_approach_direction=PLACE_APPROACH_DIRECTION,
            place_approach_distance=PLACE_APPROACH_DISTANCE,
            place_depart_direction=PLACE_DEPART_DIRECTION,
            place_depart_distance=PLACE_DEPART_DISTANCE,
            progress_callback=self._planning_progress,
            start_seed_only=self.pick_planning_seed_editor.enabled.get(),
            place_seed_only=self.place_planning_seed_editor.enabled.get(),
        )

    def _hide_pose_frames(self):
        for frame in (self.start_frame, self.pick_pre_frame,
                      self.goal_frame, self.place_pre_frame):
            frame.objpdnp.hide()

    def _enable_complete_self_collision_check(self):
        """Validate and retain the I5 collision checker for the animation.

        ``I5Dual.enable_cc`` registers the stands, both arms, both hands,
        cross-arm pairs, and the configured non-adjacent self-collision pairs.
        Do not add broad extra mesh pairs here: those pairs overlap in the
        simplified I5 collision geometry and would mark every valid trajectory
        as colliding.  The important part for playback is that the existing
        checker is present and is queried at every displayed waypoint.
        """
        checker = getattr(self.robot, "cc", None)
        self.collision_check_enabled = (
            checker is not None and bool(getattr(checker, "all_cdelements", ()))
        )
        return self.collision_check_enabled

    def _check_animation_self_collision(self, index):
        """Check the currently displayed animation pose before rendering it."""
        if not self.collision_check_enabled or getattr(self.robot, "cc", None) is None:
            self.animation_running = False
            self.status_var.set("动画已停止：碰撞检测器未启用")
            return True
        if self.robot.is_collided(obstacle_list=[]):
            self.animation_running = False
            self.status_var.set(
                f"动画已停止：第 {index + 1} 个轨迹点检测到机器人自碰撞"
            )
            return True
        return False

    def start_animation(self):
        if self.animation_running:
            self.status_var.set("动画正在播放中")
            return
        if self.all_ik_search is not None or self.pending_all_ik is not None:
            self.status_var.set("IK 搜索正在进行，请完成或取消搜索后再播放动画")
            return
        display_conf = np.asarray(self.robot.get_jnt_values(ARM_NAME), dtype=float).copy()
        display_jawwidth = float(self.robot.get_jawwidth(HAND_NAME))
        try:
            self.goal_robot_visual.hide()
            # Plan from a repeatable seed. Playback starts at the first
            # planned waypoint (pre-grasp), so there is no extra transition
            # from whatever pose happened to be visible before the run.
            self.robot.fk(ARM_NAME, self.initial_conf.copy())
            self.robot.jaw_to(HAND_NAME, self.initial_jawwidth)
            pick_mode = ("单解" if self.pick_planning_seed_editor.enabled.get()
                         else "多解搜索")
            place_mode = ("单解" if self.place_planning_seed_editor.enabled.get()
                          else "多解搜索")
            self.status_var.set(
                f"正在规划（抓取：{pick_mode}；放置：{place_mode}），并检查碰撞……")
            self.root.update_idletasks()
            plan_result = self._plan_best_trajectory()
            if not self._enable_complete_self_collision_check():
                raise RuntimeError("无法启用机器人自碰撞检测")
            if plan_result is None:
                self.status_var.set(
                    f"未找到无碰撞连续轨迹（抓取：{pick_mode}；放置：{place_mode}）"
                )
                self.robot.fk(ARM_NAME, display_conf)
                self.robot.jaw_to(HAND_NAME, display_jawwidth)
                self.robot_visual.update()
                return
            (self.path_data, start_candidate, goal_candidate,
             joint_gap) = plan_result
            self.selected_candidates = (start_candidate, goal_candidate)
            # Refresh both endpoint previews as soon as a feasible path is
            # found, so the GUI reflects the exact pair used for animation.
            self._visualize_selected_candidates(start_candidate, goal_candidate)
            self.status_var.set(
                f"已找到可行路径，已显示选中的抓取/放置 IK（端点差值 {joint_gap:.3f} rad）"
            )
            self.goal_status_var.set("已自动更新为动画实际使用的放置 IK")
            # Put the visible scene directly at the first pre-grasp waypoint
            # before scheduling the animation task.  The generated path is
            # already ordered as pre-grasp -> grasp -> pre-grasp -> ... .
            first_conf = np.asarray(self.path_data[0][0], dtype=float)
            first_jawwidth = float(self.path_data[1][0])
            first_obj_pose = np.asarray(self.path_data[2][0], dtype=float)
            self.robot.fk(ARM_NAME, first_conf)
            self.robot.jaw_to(HAND_NAME, first_jawwidth)
            self.robot_visual.update()
            self.object_model.set_homomat(first_obj_pose)
            self.animation_index, self.animation_running = 0, True
            self.base.taskMgr.remove(self.task_name)
            self.base.taskMgr.doMethodLater(ANIMATION_INTERVAL, self._animation_update,
                                            self.task_name, appendTask=True)
            self.status_var.set(f"动画开始：{len(self.path_data[0])} 个轨迹点")
        except Exception as exc:
            self.animation_running = False
            self.robot.fk(ARM_NAME, display_conf)
            self.robot.jaw_to(HAND_NAME, display_jawwidth)
            self.robot_visual.update()
            self.status_var.set(f"动画规划失败：{exc}")

    def _animation_update(self, task):
        conf_list, jaw_list, obj_list, _ = self.path_data
        if self.animation_index >= len(conf_list):
            self.animation_running = False
            return Task.done
        i = self.animation_index
        self.robot.fk(ARM_NAME, np.asarray(conf_list[i], dtype=float))
        self.robot.jaw_to(HAND_NAME, float(jaw_list[i])) 
        if self._check_animation_self_collision(i):
            self.robot_visual.update()
            return Task.done
        self.robot_visual.update()
        self.object_model.set_homomat(np.asarray(obj_list[i], dtype=float))
        self.animation_index += 1
        if self.animation_index >= len(conf_list):
            self.animation_running = False
            self.status_var.set("抓取放置动画完成")
            return Task.done
        return task.again


def main():
    if not OBJECT_PATH.is_file():
        raise FileNotFoundError(f"找不到工件模型：{OBJECT_PATH}")
    if not GRASP_PICKLE_PATH.is_file():
        raise FileNotFoundError(f"找不到抓取姿态文件：{GRASP_PICKLE_PATH}")
    grasps = load_grasps(GRASP_PICKLE_PATH)
    print(f"读取到 {len(grasps)} 个抓取姿态：{GRASP_PICKLE_PATH}")

    root = tk.Tk()
    root.withdraw()
    root.title("I5 U4 TracIK 抓取控制")
    root.geometry("620x650+20+50")
    root.resizable(False, False)
    goal_window = tk.Toplevel(root)
    goal_window.withdraw()
    goal_window.title("I5 U4 TracIK 放置控制")
    goal_window.geometry("620x600+660+50")
    goal_window.resizable(False, False)

    def hide_control_windows():
        root.withdraw()
        goal_window.withdraw()

    root.protocol("WM_DELETE_WINDOW", hide_control_windows)
    goal_window.protocol("WM_DELETE_WINDOW", hide_control_windows)
    base = wd.World(cam_pos=[1.15, 1.05, 0.8], lookat_pos=[0.5, -0.1, 0.25],
                    auto_cam_rotate=False)
    gm.gen_frame(length=0.2).attach_to(base)
    robot = I5Dual(enable_cc=True)
    robot_visual = CachedChainVisual(base, [robot.base_stand, robot.base_stand2,
        robot.lft_arm.jlc, robot.rgt_arm.jlc, robot.lft_hnd.coupling, robot.lft_hnd.lft,
        robot.lft_hnd.rgt, robot.rgt_hnd.coupling, robot.rgt_hnd.lft, robot.rgt_hnd.rgt])
    goal_robot = I5Dual(enable_cc=False)
    goal_robot_visual = CachedChainVisual(
        base,
        [goal_robot.rgt_arm.jlc,
         goal_robot.rgt_hnd.coupling, goal_robot.rgt_hnd.lft, goal_robot.rgt_hnd.rgt],
        rgba=[0.25, 0.65, 1.0, 0.35])
    goal_robot_visual.hide()
    object_model = cm.CollisionModel(str(OBJECT_PATH), cdprimit_type="box", expand_radius=0.001)
    object_model.set_rgba([0.9, 0.68, 0.28, 1.0])
    object_model.set_pose(START_OBJECT_POS, START_OBJECT_ROTMAT)
    object_model.attach_to(base)
    goal_model = object_model.copy()
    goal_model.set_rgba([0.15, 0.4, 1.0, 0.35])
    goal_model.set_pose(GOAL_OBJECT_POS, GOAL_OBJECT_ROTMAT)
    goal_model.attach_to(base)
    gui = PickPlaceGui(root, goal_window, base, robot, robot_visual, goal_robot,
                       goal_robot_visual, object_model, goal_model, grasps)

    def update_tk(_task):
        try:
            root.update_idletasks()
            root.update()
        except tk.TclError:
            return Task.done
        gui.update_all_ik()
        return Task.cont

    base.taskMgr.add(update_tk, "u4_pick_place_gui")
    root.deiconify()
    goal_window.deiconify()
    base.run()
    try:
        root.destroy()
    except tk.TclError:
        pass


if __name__ == "__main__":
    main()
