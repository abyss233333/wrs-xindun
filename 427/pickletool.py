from pathlib import Path
import pickle

import tkinter as tk

import numpy as np
from direct.task import Task

import basis.robot_math as rm
import modeling.collision_model as cm
import modeling.geometric_model as gm
import visualization.panda.world as wd
from robot_sim.end_effectors.gripper.PGIA140 import PGIA140


class GripperControlWindow:
    """Tkinter controls for the PGIA140 pose and jaw width."""

    _CONTROL_DEFINITIONS = (
        ("X 旋转 alpha (度)", "alpha", -180.0, 180.0, 1.0, 0.0, ".1f"),
        ("Y 旋转 beta (度)", "beta", -180.0, 180.0, 1.0, 0.0, ".1f"),
        ("Z 旋转 gamma (度)", "gamma", -180.0, 180.0, 1.0, 0.0, ".1f"),
        ("X 平移 tx (米)", "tx", -0.5, 0.5, 0.001, 0.0, ".3f"),
        ("Y 平移 ty (米)", "ty", -0.5, 0.5, 0.001, 0.0, ".3f"),
        ("Z 平移 tz (米)", "tz", -0.5, 0.5, 0.001, 0.0, ".3f"),
    )

    def __init__(self, root, pose_callback, save_callback, jawwidth_rng, initial_jawwidth):
        self.root = root
        self.pose_callback = pose_callback
        self.save_callback = save_callback
        self._control_definitions = self._CONTROL_DEFINITIONS + (
            ("夹爪宽度 jaw (米)", "jaw_width", float(jawwidth_rng[0]),
             float(jawwidth_rng[1]), 0.001, float(initial_jawwidth), ".3f"),
        )
        self._syncing = False
        self._sliders = {}
        self._entries = {}
        self._formats = {}

        root.title("PGIA140 手抓位姿与宽度控制")
        root.geometry("540x380")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", root.withdraw)

        tk.Label(
            root,
            text="调整 PGIA140 手抓的世界位姿与夹爪宽度",
            font=("Arial", 11, "bold"),
        ).pack(pady=(8, 3))
        tk.Label(
            root,
            text="滑块实时生效；也可以在右侧输入框输入数值后按 Enter",
            fg="#444444",
        ).pack(pady=(0, 5))

        for label, name, lower, upper, resolution, initial, value_format in self._control_definitions:
            self._create_slider_and_entry(
                label, name, lower, upper, resolution, initial, value_format
            )

        button_frame = tk.Frame(root)
        button_frame.pack(pady=8)
        tk.Button(
            button_frame,
            text="重置位姿/宽度",
            width=10,
            command=self.reset,
        ).pack(side=tk.LEFT, padx=5)
        tk.Button(
            button_frame,
            text="保存当前抓取",
            width=12,
            command=self.save_current,
        ).pack(side=tk.LEFT, padx=5)
        tk.Button(
            button_frame,
            text="输出当前值",
            width=10,
            command=self.print_values,
        ).pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(value="尚未保存抓取姿态")
        tk.Label(root, textvariable=self.status_var, fg="#176b2c").pack(pady=(0, 6))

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
            length=190,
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
        self.pose_callback(self.get_values())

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
        print("PGIA140 当前位姿与宽度:", values)

    def save_current(self):
        try:
            saved_count, save_path = self.save_callback(self.get_values())
        except Exception as exc:
            self.status_var.set(f"保存失败: {exc}")
            return
        self.status_var.set(f"已保存 {saved_count} 个抓取姿态: {save_path}")


def main():
    """Interactively adjust a PGIA140 gripper's pose and width around U2."""
    # Keep Tkinter responsive by updating it from a Panda3D task below.
    control_root = tk.Tk()
    control_root.withdraw()

    base = wd.World(
        cam_pos=[0.8, 0.8, 0.6],
        lookat_pos=[0.0, 0.0, 0.0],
        auto_cam_rotate=False,
    )
    gm.gen_frame().attach_to(base)

    mesh_path = Path(__file__).resolve().parent.parent / "xindun_1110" / "objects" / "cf.STL"
    workpiece = cm.CollisionModel(str(mesh_path))
    workpiece.set_rgba([0.9, 0.75, 0.35, 1.0])
    workpiece.attach_to(base)

    # gripper = dh60.Dh60(
    #     pos=np.zeros(3),
    #     rotmat=np.eye(3),
    #     enable_cc=True,
    # )

    gripper = PGIA140.PGIA140(
        pos=np.zeros(3),
        rotmat=np.eye(3),
        enable_cc=True,
    )

    gripper.open()
    gripper_model = gripper.gen_meshmodel(rgba=[0.2, 0.2, 0.2, 1.0])
    gripper_model.attach_to(base)

    save_path = Path(__file__).resolve().parent / "PGIA140_cf.pickle"
    saved_grasp_info_list = []
    saved_gripper_visuals = []

    def add_saved_gripper_visual(grasp_info):
        """Keep a green copy of a saved PGIA140 pose in the scene."""
        jaw_width, _, _, hand_pos, hand_rotmat = grasp_info
        saved_gripper = PGIA140.PGIA140(
            pos=np.asarray(hand_pos, dtype=float),
            rotmat=np.asarray(hand_rotmat, dtype=float),
            enable_cc=False,
        )
        saved_gripper.jaw_to(float(jaw_width))
        saved_model = saved_gripper.gen_meshmodel(rgba=[0.1, 0.85, 0.1, 1.0])
        saved_model.attach_to(base)
        saved_gripper_visuals.append((saved_gripper, saved_model))

    if save_path.exists():
        try:
            with save_path.open("rb") as file:
                saved_data = pickle.load(file)
            saved_grasp_info_list = list(saved_data.get("box", []))
            for saved_grasp in saved_grasp_info_list:
                add_saved_gripper_visual(saved_grasp)
        except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError) as exc:
            print(f"无法加载已有抓取文件 {save_path}: {exc}")
            saved_grasp_info_list = []

    def update_gripper_pose(values):
        nonlocal gripper_model

        position = np.array([values["tx"], values["ty"], values["tz"]])
        rotation = rm.rotmat_from_euler(
            np.radians(values["alpha"]),
            np.radians(values["beta"]),
            np.radians(values["gamma"]),
        )

        gripper.jaw_to(float(values["jaw_width"]))
        gripper.fix_to(position, rotation)
        gripper_model.detach()
        gripper_model = gripper.gen_meshmodel(rgba=[0.2, 0.2, 0.2, 1.0])
        gripper_model.attach_to(base)

    def save_current_grasp(values):
        """Append the current pose and persist it in the standard grasp format."""
        update_gripper_pose(values)
        hand_pos = gripper.pos.copy()
        hand_rotmat = gripper.rotmat.copy()
        jaw_center_pos = hand_pos + hand_rotmat.dot(gripper.jaw_center_pos)
        jaw_center_rotmat = hand_rotmat.dot(gripper.jaw_center_rotmat)
        grasp_info = [
            float(gripper.get_jawwidth()),
            jaw_center_pos.copy(),
            jaw_center_rotmat.copy(),
            hand_pos.copy(),
            hand_rotmat.copy(),
        ]

        saved_grasp_info_list.append(grasp_info)
        try:
            with save_path.open("wb") as file:
                pickle.dump({"box": saved_grasp_info_list}, file, protocol=4)
        except Exception:
            saved_grasp_info_list.pop()
            raise

        add_saved_gripper_visual(grasp_info)
        return len(saved_grasp_info_list), save_path

    control_window = GripperControlWindow(
        control_root, update_gripper_pose, save_current_grasp,
        jawwidth_rng=gripper.jawwidth_rng,
        initial_jawwidth=gripper.get_jawwidth(),
    )
    if saved_grasp_info_list:
        control_window.status_var.set(
            f"已加载 {len(saved_grasp_info_list)} 个抓取姿态（绿色模型）"
        )
    control_root.deiconify()

    def update_tk(_task):
        try:
            control_root.update_idletasks()
            control_root.update()
        except tk.TclError:
            return Task.done
        return Task.cont

    base.taskMgr.add(update_tk, "update_gripper_control_window")
    base.run()

    try:
        control_root.destroy()
    except tk.TclError:
        pass


if __name__ == "__main__":
    main()
