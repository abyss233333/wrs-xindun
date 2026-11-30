"""Animate the FK sequence executed by ``main_new(1)cc.py``.

This is a single-file version of the previous ``cartoonall_new.py`` +
``cartoonall_new_cc.py`` pair: the generic recorder/replayer framework and the
``main_new(1)cc`` replay customization are merged here, so this file has no
local helper-module dependency.

Workflow:

1. execute ``main_new(1)cc.py`` through the first left-hand grasp, with
   ``World.run`` disabled, and record successful FK and gripper events;
2. reset the scene to the recorded initial state (holding the pipette);
3. replay this run's recorded joint actions and gripper events together, so a
   new object pose cannot be paired with an older JSON trajectory.

Set ``WRS_HEADLESS=1`` for a background validation run without entering the

Panda3D event loop.
"""

import contextlib
import io
import os
import runpy
import sys

import numpy as np


SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCENE_DIR, ".."))
for _import_dir in (SCENE_DIR, REPO_DIR):
    if _import_dir not in sys.path:
        sys.path.insert(0, _import_dir)

from robot_sim.robots.i5.i5_dual_427_2 import I5Dual


MAIN_PROCESS_PATH = os.path.join(SCENE_DIR, "main_new(1)cc.py")
FRAME_INTERVAL = 0.04
FRAME_REPEAT = 2
NODE_STEPS = 16
NODE_PAUSE_FRAMES = 3
HEADLESS = os.environ.get("WRS_HEADLESS", "0") == "1"

# The right hand already holds the pipette before the first recorded FK step.
# Keep its initial world pose in sync with main_new(1)cc.py: the source places
# the pipette at ``i5.rgt_arm.get_gl_tcp()`` after the initial right-arm FK.
PIPETTE_POS = np.array([0.49999985, -0.20000008, 0.21600005], dtype=float)
PIPETTE_ROTMAT = np.array([
    [9.39692616e-01, -3.42020154e-01, -1.49011612e-08],
    [-1.49011612e-08, -1.19209290e-07, 1.00000012e+00],
    [-3.42020154e-01, -9.39692676e-01, -1.19209290e-07],
], dtype=float)
PIPETTE_JAWWIDTH = 0.03


class _NoopMeshModel:
    """Prevent duplicate static meshes while loading the process file."""

    def attach_to(self, _parent):
        return self


def _load_main_scene():
    """Execute ``main_new(1)cc.py`` once and record the FK/hold sequence."""
    import visualization.panda.world as world_module

    with open(MAIN_PROCESS_PATH, encoding="utf-8") as stream:
        source = stream.read()
    original_run = world_module.World.run
    original_mesh = I5Dual.gen_meshmodel
    original_fk = I5Dual.fk
    original_hold = I5Dual.hold
    original_release = I5Dual.release
    original_jaw_to = I5Dual.jaw_to
    original_cwd = os.getcwd()
    steps = []
    source_configurations = []
    events = []
    initial_joints = {}
    initial_jawwidths = {}
    initial_objects = {}
    output = io.StringIO()

    def tracked_fk(self, component_name="lft_arm", jnt_values=np.zeros(6)):
        if component_name in ("lft_arm", "rgt_arm"):
            if getattr(self, "_suppress_fk_recording", False):
                return original_fk(self, component_name, jnt_values)
            if component_name not in initial_joints:
                initial_joints[component_name] = np.asarray(
                    self.get_jnt_values(component_name), dtype=float).copy()
                initial_jawwidths[component_name] = self.get_hnd_on_manipulator(
                    component_name).get_jawwidth()
            result = original_fk(self, component_name, jnt_values)
            if result == "succ":
                steps.append((component_name,
                              np.asarray(jnt_values, dtype=float).copy()))
                source_configurations.append(jnt_values)
            return result
        return original_fk(self, component_name, jnt_values)

    def tracked_hold(self, hand_name, objcm, jawwidth=None):
        object_id = id(objcm)
        if object_id not in initial_objects:
            initial_objects[object_id] = (
                objcm, np.asarray(objcm.get_pos(), dtype=float).copy(),
                np.asarray(objcm.get_rotmat(), dtype=float).copy())
        events.append((len(steps), "hold", hand_name, objcm, jawwidth))
        return original_hold(self, hand_name, objcm, jawwidth)

    def tracked_release(self, hand_name, objcm, jawwidth=None):
        events.append((len(steps), "release", hand_name, objcm, jawwidth))
        return original_release(self, hand_name, objcm, jawwidth)

    def tracked_jaw_to(self, hand_name="lft_hnd", jawwidth=0.0,
                       both_jawwidth=None):
        result = original_jaw_to(self, hand_name, jawwidth, both_jawwidth)
        events.append((len(steps), "jaw_to", hand_name, None, jawwidth))
        return result

    world_module.World.run = lambda self: None
    I5Dual.gen_meshmodel = lambda self, *args, **kwargs: _NoopMeshModel()
    I5Dual.fk = tracked_fk
    I5Dual.hold = tracked_hold
    I5Dual.release = tracked_release
    I5Dual.jaw_to = tracked_jaw_to
    try:
        # The process file loads pickle files through a relative ./pickle path.
        os.chdir(SCENE_DIR)
        with contextlib.redirect_stdout(output):
            namespace = runpy.run_path(MAIN_PROCESS_PATH, run_name="__main__")
    finally:
        os.chdir(original_cwd)
        world_module.World.run = original_run
        I5Dual.gen_meshmodel = original_mesh
        I5Dual.fk = original_fk
        I5Dual.hold = original_hold
        I5Dual.release = original_release
        I5Dual.jaw_to = original_jaw_to
        if output.getvalue().strip():
            print(output.getvalue().strip())
    if "i5" not in namespace or "base" not in namespace:
        raise RuntimeError("main_new(1)cc.py did not create the expected scene")
    if not steps:
        raise RuntimeError("main_new(1)cc.py produced no FK motion steps")
    if set(initial_joints) != {"lft_arm", "rgt_arm"}:
        raise RuntimeError(
            f"Could not capture both initial arm states: {initial_joints}")
    namespace["_new_steps"] = steps
    namespace["_new_source_configurations"] = source_configurations
    namespace["_new_events"] = events
    namespace["_new_initial_joints"] = initial_joints
    namespace["_new_initial_jawwidths"] = initial_jawwidths
    namespace["_new_initial_objects"] = initial_objects
    return namespace


def _load_scene_for_replay():
    """Keep joint waypoints and gripper events from the same pose/planning run."""
    namespace = _load_main_scene()
    # Keep the original downstream release/regrasp behavior. Their old fixed
    # indices 23/25 move when the preceding grasp gains RRTC/descent waypoints.
    # Match the actual FK arguments by identity, not by similar joint values.
    source_configurations = namespace.pop("_new_source_configurations")
    # 后续开瓶流程已在主流程中注释，此处暂不加入放下/再抓取事件。
    # for target_name, action, jawwidth in (
    #         ("config_1_lft_21", "release", None),
    #         ("config_1_lft_23", "hold", namespace["cf_list"][0][0])):
    #     target = namespace[target_name]
    #     indices = [index for index, joints in enumerate(source_configurations, 1)
    #                if joints is target]
    #     if len(indices) != 1:
    #         raise RuntimeError(f"Could not locate downstream replay waypoint: {target_name}")
    #     namespace["_new_events"].append(
    #         (indices[0], action, "lft_arm", namespace["culture_flask"], jawwidth))
    namespace["_new_events"].sort(key=lambda event: event[0])
    namespace["_new_initial_joints"] = {
        "lft_arm": np.asarray(namespace["lft_start"], dtype=float).copy(),
        "rgt_arm": np.asarray(namespace["rgt_start"], dtype=float).copy(),
    }
    return namespace


def _reset_scene(namespace):
    """Return the loaded scene to the state immediately before the first FK."""
    robot = namespace["i5"]
    base = namespace["base"]
    initial_objects = namespace["_new_initial_objects"]
    events = namespace["_new_events"]

    object_values = [value[0] for value in initial_objects.values()]
    for hand in ("lft_arm", "rgt_arm"):
        for obj in object_values:
            robot.release(hand, obj)
    for obj, position, rotation in initial_objects.values():
        obj.set_pos(position.copy())
        obj.set_rotmat(rotation.copy())
        obj.attach_to(base)
    for arm, joints in namespace["_new_initial_joints"].items():
        if robot.fk(arm, joints.copy()) != "succ":
            raise RuntimeError(f"Could not reset {arm}")
    # The first hold is the right-hand pipette before any arm motion.
    pipette_gun = namespace.get("pipette_gun")
    for index, action, hand, obj, jawwidth in events:
        # Keep the right-hand pipette at its initial table pose during replay.
        if (index == 0 and action == "hold" and
                not (hand.startswith("rgt") and obj is pipette_gun)):
            robot.hold(hand, obj, jawwidth)
    robot.get_oih_list()


def _reset_scene_with_pipette(namespace):
    """Reset the scene, then start the animation holding the pipette."""
    _reset_scene(namespace)
    robot = namespace["i5"]
    base = namespace["base"]
    # The shared reset helper also replays source hold events. Remove those
    # attachments so the animation can apply each event at its real step.
    for _index, _action, hand, obj, _jawwidth in namespace["_new_events"]:
        if obj is None:
            continue
        for arm in ("lft_arm", "rgt_arm"):
            robot.release(arm, obj)
        initial = namespace["_new_initial_objects"].get(id(obj))
        if initial is not None:
            _, position, rotation = initial
            obj.set_pos(position.copy())
            obj.set_rotmat(rotation.copy())
            obj.attach_to(base)

    pipette_gun = namespace["pipette_gun"]
    pipette_gun.set_pos(PIPETTE_POS.copy())
    pipette_gun.set_rotmat(PIPETTE_ROTMAT.copy())
    pipette_gun.attach_to(namespace["base"])
    robot.hold("rgt_arm", pipette_gun, PIPETTE_JAWWIDTH)
    robot.jaw_to("lft_hnd", namespace["_new_initial_jawwidths"]["lft_arm"])
    robot.get_oih_list()


class NewProcessAnimation:
    """Play the recorded FK sequence while leaving the idle arm fixed."""

    def __init__(self, namespace):
        from direct.gui.OnscreenText import OnscreenText
        from panda3d.core import TextNode

        self.base = namespace["base"]
        self.robot = namespace["i5"]
        self.steps = namespace["_new_steps"]
        self.events = namespace["_new_events"]
        self.pipette_gun = namespace.get("pipette_gun")
        self.initial_joints = namespace["_new_initial_joints"]
        self.left_conf = self.initial_joints["lft_arm"].copy()
        self.right_conf = self.initial_joints["rgt_arm"].copy()
        self.step_index = 0
        self.current_path = None
        self.path_index = 0
        self.current_arm = None
        self.pause_remaining = 0
        self.frame_hold = 0
        self.finished = False
        self.meshmodel = None
        self.status = OnscreenText(
            text=f"main_new(1)cc: 0/{len(self.steps)} FK steps",
            pos=(-1.28, 0.92), scale=0.045, fg=(0.1, 0.1, 0.1, 1),
            bg=(1, 1, 1, 0.8), align=TextNode.ALeft, mayChange=True)
        self._render_robot()

    def _apply_conf(self):
        if self.robot.fk("lft_arm", self.left_conf) != "succ":
            raise RuntimeError("Replay left-arm FK failed")
        if self.robot.fk("rgt_arm", self.right_conf) != "succ":
            raise RuntimeError("Replay right-arm FK failed")
        self.robot.get_oih_list()

    def _render_robot(self):
        if self.meshmodel is not None:
            self.meshmodel.detach()
        self.meshmodel = self.robot.gen_meshmodel()
        self.meshmodel.attach_to(self.base)

    def _apply_events(self, step_count):
        for index, action, hand, obj, jawwidth in self.events:
            if index != step_count:
                continue
            if (action == "hold" and hand.startswith("rgt") and
                    obj is self.pipette_gun):
                continue
            if not (index == 0 and action == "hold"):
                if action == "jaw_to":
                    self.robot.jaw_to(hand, jawwidth)
                else:
                    getattr(self.robot, action)(hand, obj, jawwidth)
        self.robot.get_oih_list()

    def _start_step(self):
        if self.step_index >= len(self.steps):
            self.finished = True
            return False
        arm, target = self.steps[self.step_index]
        start = self.left_conf if arm == "lft_arm" else self.right_conf
        self.current_arm = arm
        self.current_path = np.linspace(start, target, NODE_STEPS + 1)
        self.path_index = 1
        return True

    def update(self, task):
        if self.finished:
            return task.done
        if self.frame_hold:
            self.frame_hold -= 1
            return task.again
        if self.pause_remaining:
            self.pause_remaining -= 1
            self._apply_conf()
            self._render_robot()
            self.frame_hold = FRAME_REPEAT - 1
            return task.again
        if self.current_path is None and not self._start_step():
            self.status.setText(f"Complete: {len(self.steps)} FK steps")
            print(f"Complete: {len(self.steps)} FK steps")
            return task.done

        conf = np.asarray(self.current_path[self.path_index], dtype=float)
        if self.current_arm == "lft_arm":
            self.left_conf = conf.copy()
        else:
            self.right_conf = conf.copy()
        self._apply_conf()
        self._render_robot()
        self.frame_hold = FRAME_REPEAT - 1
        self.path_index += 1
        if self.path_index >= len(self.current_path):
            self.step_index += 1
            self.current_path = None
            self._apply_events(self.step_index)
            self.pause_remaining = NODE_PAUSE_FRAMES
            self.status.setText(
                f"main_new(1)cc: {self.step_index}/{len(self.steps)} FK steps")
        return task.again


def main():
    namespace = _load_scene_for_replay()
    _reset_scene_with_pipette(namespace)
    controller = NewProcessAnimation(namespace)
    print(f"Loaded {len(namespace['_new_steps'])} FK steps from {MAIN_PROCESS_PATH}")
    if HEADLESS:
        # Without the Panda3D event loop, drive the same callback directly.
        # This keeps background validation equivalent to the visible animation.
        class _HeadlessTask:
            again = object()
            done = object()

        task = _HeadlessTask()
        updates = 0
        while not controller.finished:
            result = controller.update(task)
            updates += 1
            if result is task.done:
                break
            if updates > 100000:
                raise RuntimeError("Headless animation did not finish")
        print(f"Complete: {len(namespace['_new_steps'])} FK steps ({updates} updates)")
    else:
        namespace["base"].taskMgr.doMethodLater(
            FRAME_INTERVAL, controller.update, "main_new(1)cc_animation",
            appendTask=True)
        namespace["base"].run()


if __name__ == "__main__":
    # Continue recording when an IK target has no six-joint solution.
    original_fk = I5Dual.fk

    def fk_skip_unreachable(self, component_name="lft_arm", jnt_values=None):
        if (component_name in ("lft_arm", "rgt_arm") and
                (jnt_values is None or not hasattr(jnt_values, "size") or
                 jnt_values.size != 6)):
            print(f"Skipping unreachable {component_name} waypoint "
                  "(IK returned no 6-joint solution)")
            return "out_of_rng"
        return original_fk(self, component_name, jnt_values)

    I5Dual.fk = fk_skip_unreachable
    try:
        main()
    finally:
        I5Dual.fk = original_fk
