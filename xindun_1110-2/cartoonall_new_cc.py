"""Animate the FK sequence executed by ``main_new(1)cc.py``.

This is a single-file version of the previous ``cartoonall_new.py`` +
``cartoonall_new_cc.py`` pair: the generic recorder/replayer framework and the
``main_new(1)cc`` JSON replay customization are merged here, so this file has no
local helper-module dependency.

Workflow:

1. load the saved endpoints, then execute ``main_new(1)cc.py`` with ``World.run``
   disabled, using those endpoints to construct the scene and record events;
2. reset the scene to the recorded initial state (holding the pipette);
3. replay the joint actions stored in ``main_new(1)cc_fk_actions.json`` with a
   small visual interpolation between waypoints.

Set ``WRS_HEADLESS=1`` for a background validation run without entering the
Panda3D event loop.
"""

import ast
import contextlib
import io
import json
import os
import runpy
import sys

import numpy as np


SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCENE_DIR, "..", ".."))
for _import_dir in (SCENE_DIR, REPO_DIR):
    if _import_dir not in sys.path:
        sys.path.insert(0, _import_dir)

from robot_sim.robots.i5.i5_dual_427 import I5Dual


MAIN_PROCESS_PATH = os.path.join(SCENE_DIR, "main_new(1)cc.py")
FK_ACTIONS_PATH = os.path.join(SCENE_DIR, os.environ.get(
    "WRS_ACTIONS_FILE", "linear_actions.json"))
FRAME_INTERVAL = 0.04
FRAME_REPEAT = 2
NODE_STEPS = 16
NODE_PAUSE_FRAMES = 3
LINEAR_POINTS_PER_FRAME = int(os.environ.get("WRS_LINEAR_POINTS_PER_FRAME", "5"))
if LINEAR_POINTS_PER_FRAME < 1:
    raise ValueError("WRS_LINEAR_POINTS_PER_FRAME must be a positive integer")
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


def _load_main_scene(json_steps):
    """Build the scene using the saved endpoints, without re-solving IK."""
    import visualization.panda.world as world_module

    with open(MAIN_PROCESS_PATH, encoding="utf-8") as stream:
        source = stream.read()
    original_run = world_module.World.run
    original_mesh = I5Dual.gen_meshmodel
    original_fk = I5Dual.fk
    original_tracik = I5Dual.tracik
    original_hold = I5Dual.hold
    original_release = I5Dual.release
    original_cwd = os.getcwd()
    steps = []
    events = []
    initial_joints = {}
    initial_objects = {}
    output = io.StringIO()

    def tracked_fk(self, component_name="lft_arm", jnt_values=np.zeros(6)):
        if component_name in ("lft_arm", "rgt_arm"):
            if component_name not in initial_joints:
                initial_joints[component_name] = np.asarray(
                    self.get_jnt_values(component_name), dtype=float).copy()
            result = original_fk(self, component_name, jnt_values)
            if result == "succ":
                steps.append((component_name,
                              np.asarray(jnt_values, dtype=float).copy()))
            return result
        return original_fk(self, component_name, jnt_values)

    def recorded_tracik(self, *args, **kwargs):
        # Each active source TRAC-IK call is followed by its matching FK.
        # Use the validated saved endpoint for scene construction only.
        index = len(steps)
        arm = kwargs.get("component_name", "lft_arm")
        if index >= len(json_steps) or json_steps[index][0] != arm:
            raise RuntimeError(f"Saved action does not match scene IK at step {index + 1}")
        return json_steps[index][1].copy()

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

    world_module.World.run = lambda self: None
    I5Dual.gen_meshmodel = lambda self, *args, **kwargs: _NoopMeshModel()
    I5Dual.fk = tracked_fk
    I5Dual.tracik = recorded_tracik
    I5Dual.hold = tracked_hold
    I5Dual.release = tracked_release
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
        I5Dual.tracik = original_tracik
        I5Dual.hold = original_hold
        I5Dual.release = original_release

    if output.getvalue().strip():
        print(output.getvalue().strip())
    if "i5" not in namespace or "base" not in namespace:
        raise RuntimeError("main_new(1)cc.py did not create the expected scene")
    if not steps:
        raise RuntimeError("main_new(1)cc.py produced no FK motion steps")
    if len(steps) != len(json_steps):
        raise RuntimeError("Scene FK calls do not match saved action count")
    if set(initial_joints) != {"lft_arm", "rgt_arm"}:
        raise RuntimeError(
            f"Could not capture both initial arm states: {initial_joints}")
    namespace["_new_steps"] = steps
    namespace["_new_events"] = events
    namespace["_new_initial_joints"] = initial_joints
    namespace["_new_initial_objects"] = initial_objects
    return namespace


def _load_scene_with_json_actions(actions_path=FK_ACTIONS_PATH):
    """Load the scene, then replace the recorded steps with the JSON actions."""
    with open(actions_path, encoding="utf-8") as stream:
        payload = json.load(stream)

    if payload.get("source_file") != os.path.basename(MAIN_PROCESS_PATH):
        raise RuntimeError("FK JSON does not match the configured process file")
    if abs(float(payload.get("grasp_z_offset_m", 0)) -
           float(os.environ.get("WRS_GRASP_Z_OFFSET_M", "0"))) > 1e-9:
        raise RuntimeError("动作文件与 WRS_GRASP_Z_OFFSET_M 不一致")

    json_steps = []
    for action in payload.get("actions", []):
        arm = action.get("arm")
        joints = np.asarray(action.get("jnt_values_rad"), dtype=float)
        if (arm not in ("lft_arm", "rgt_arm") or joints.shape != (6,)
                or not np.all(np.isfinite(joints))):
            raise RuntimeError(f"Invalid FK action in JSON: {action}")
        json_steps.append((arm, joints))

    # Validate saved action order before using the endpoints for scene loading.
    source_tree = ast.parse(
        open(MAIN_PROCESS_PATH, encoding="utf-8").read())
    source_calls = []
    for node in sorted(ast.walk(source_tree),
                       key=lambda item: getattr(item, "lineno", -1)):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "fk"
                and len(node.args) >= 1
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in ("lft_arm", "rgt_arm")):
            source_calls.append((node.lineno, node.args[0].value))
    json_calls = [
        (action.get("source_line"), action.get("arm"))
        for action in payload.get("actions", [])
    ]
    json_calls.extend(
        (call.get("source_line"), call.get("arm"))
        for call in payload.get("failed_fk_calls", [])
    )
    if ([arm for _, arm in sorted(json_calls)]
            != [arm for _, arm in source_calls]):
        raise RuntimeError(
            "FK JSON arm order does not match active FK calls in the process")

    namespace = _load_main_scene(json_steps)

    namespace["_new_steps"] = json_steps
    namespace["_action_data"] = payload.get("actions", [])
    # The process pauses with the flask in the left hand, releases it after
    # step 23, and grasps it again after step 25 for the next motion segment.
    culture_flask = namespace.get("culture_flask")
    if culture_flask is None:
        raise RuntimeError("main_new(1)cc.py did not create culture_flask")
    replay_events = [event for event in namespace["_new_events"]
                     if event[3] is not culture_flask]
    object_events = payload.get("object_events")
    if object_events is None:
        # Legacy source data used while regenerating the action file.
        object_events = [
            {"after_step": 3, "action": "hold", "arm": "lft_arm", "object": "culture_flask", "jawwidth_m": 0.075},
            {"after_step": 23, "action": "release", "arm": "lft_arm", "object": "culture_flask", "jawwidth_m": None},
            {"after_step": 25, "action": "hold", "arm": "lft_arm", "object": "culture_flask", "jawwidth_m": 0.075},
        ]
    for event in object_events:
        if (event.get("object") != "culture_flask" or event.get("arm") != "lft_arm"
                or event.get("action") not in ("hold", "release")
                or not isinstance(event.get("after_step"), int)
                or not 0 <= event["after_step"] <= len(json_steps)):
            raise RuntimeError(f"Invalid object event: {event}")
        replay_events.append((event["after_step"], event["action"], event["arm"],
                              culture_flask, event.get("jawwidth_m")))
    namespace["_new_events"] = sorted(replay_events, key=lambda event: event[0])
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
    robot.get_oih_list()


class NewProcessAnimation:
    """Play the recorded FK sequence while leaving the idle arm fixed."""

    def __init__(self, namespace):
        from direct.gui.OnscreenText import OnscreenText
        from panda3d.core import TextNode

        self.base = namespace["base"]
        self.robot = namespace["i5"]
        self.steps = namespace["_new_steps"]
        self.actions = namespace["_action_data"]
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
                getattr(self.robot, action)(hand, obj, jawwidth)
        self.robot.get_oih_list()

    def _start_step(self):
        if self.step_index >= len(self.steps):
            self.finished = True
            return False
        arm, target = self.steps[self.step_index]
        start = self.left_conf if arm == "lft_arm" else self.right_conf
        self.current_arm = arm
        action = self.actions[self.step_index]
        if action.get("motion_type") == "linear":
            self.current_path = np.asarray(action.get("path_jnt_values_rad"), dtype=float)
            if (self.current_path.ndim != 2 or self.current_path.shape[0] < 2
                    or self.current_path.shape[1] != 6
                    or not np.all(np.isfinite(self.current_path))
                    or not np.allclose(self.current_path[0], start, atol=0.01)
                    or not np.allclose(self.current_path[-1], target, atol=1e-8)):
                raise RuntimeError(f"Invalid linear path at step {self.step_index + 1}")
        else:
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

        stride = (LINEAR_POINTS_PER_FRAME
                  if self.actions[self.step_index].get("motion_type") == "linear"
                  else 1)
        display_index = min(self.path_index + stride - 1, len(self.current_path) - 1)
        conf = np.asarray(self.current_path[display_index], dtype=float)
        if self.current_arm == "lft_arm":
            self.left_conf = conf.copy()
        else:
            self.right_conf = conf.copy()
        self._apply_conf()
        self._render_robot()
        self.frame_hold = FRAME_REPEAT - 1
        self.path_index = display_index + 1
        if self.path_index >= len(self.current_path):
            self.step_index += 1
            self.current_path = None
            self._apply_events(self.step_index)
            self.pause_remaining = NODE_PAUSE_FRAMES
            self.status.setText(
                f"main_new(1)cc: {self.step_index}/{len(self.steps)} FK steps")
        return task.again


def main():
    namespace = _load_scene_with_json_actions()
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
