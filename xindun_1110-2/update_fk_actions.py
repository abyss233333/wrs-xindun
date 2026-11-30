"""Run the process script and export its FK/gripper actions to JSON."""

import argparse
import contextlib
import inspect
import io
import json
import os
import runpy
import sys
import tempfile

import numpy as np


SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCENE_DIR, "..", ".."))
for _import_dir in (SCENE_DIR, REPO_DIR):
    if _import_dir not in sys.path:
        sys.path.insert(0, _import_dir)

from robot_sim.robots.i5.i5_dual_427 import I5Dual


MAIN_PROCESS_PATH = os.path.join(SCENE_DIR, "main_new(1)cc.py")
DEFAULT_OUTPUT_PATH = os.path.join(SCENE_DIR, "main_new(1)cc_fk_actions.json")


class _NoopMeshModel:
    def attach_to(self, _parent):
        return self


def _source_line():
    caller = inspect.currentframe().f_back.f_back
    return caller.f_lineno


def _arm_name(name):
    if name in ("lft_arm", "lft_hnd"):
        return "lft_arm"
    if name in ("rgt_arm", "rgt_hnd"):
        return "rgt_arm"
    return None


def _record_process():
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
    actions = []
    failed_calls = []
    gripper_events = []
    gripper_depth = 0
    output = io.StringIO()

    def tracked_fk(self, component_name="lft_arm", jnt_values=np.zeros(6)):
        arm = _arm_name(component_name)
        if arm is None:
            return original_fk(self, component_name, jnt_values)

        line = _source_line()
        try:
            joints = np.asarray(jnt_values, dtype=float)
        except (TypeError, ValueError):
            joints = np.asarray([], dtype=float)

        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            failed_calls.append({"source_line": line, "arm": arm})
            return "out_of_rng"

        result = original_fk(self, component_name, joints)
        if result == "succ":
            actions.append({
                "step": len(actions) + 1,
                "source_line": line,
                "arm": arm,
                "jnt_values_rad": joints.tolist(),
            })
        else:
            failed_calls.append({
                "source_line": line,
                "arm": arm,
                "status": str(result),
            })
        return result

    def add_gripper_event(line, hand_name, jawwidth):
        arm = _arm_name(hand_name)
        if arm is None or jawwidth is None:
            return
        gripper_events.append({
            "after_step": len(actions),
            "source_line": line,
            "arm": arm,
            "action": "jaw_to",
            "jawwidth_m": float(jawwidth),
        })

    def tracked_jaw_to(self, hand_name="lft_hnd", jawwidth=0.0,
                       both_jawwidth=None):
        nonlocal gripper_depth
        result = original_jaw_to(self, hand_name, jawwidth, both_jawwidth)
        if gripper_depth:
            return result

        line = _source_line()
        arm = _arm_name(hand_name)
        if arm is not None:
            add_gripper_event(line, arm, jawwidth)
        elif hand_name in ("both", "both_hnd", "both_arm"):
            widths = both_jawwidth if both_jawwidth is not None else (jawwidth, jawwidth)
            add_gripper_event(line, "lft_arm", widths[0])
            add_gripper_event(line, "rgt_arm", widths[1])
        return result

    def tracked_hold(self, hand_name, objcm, jawwidth=None):
        nonlocal gripper_depth
        line = _source_line()
        gripper_depth += 1
        try:
            result = original_hold(self, hand_name, objcm, jawwidth)
        finally:
            gripper_depth -= 1
        add_gripper_event(line, hand_name, jawwidth)
        return result

    def tracked_release(self, hand_name, objcm, jawwidth=None):
        nonlocal gripper_depth
        line = _source_line()
        gripper_depth += 1
        try:
            result = original_release(self, hand_name, objcm, jawwidth)
        finally:
            gripper_depth -= 1
        add_gripper_event(line, hand_name, jawwidth)
        return result

    world_module.World.run = lambda self: None
    I5Dual.gen_meshmodel = lambda self, *args, **kwargs: _NoopMeshModel()
    I5Dual.fk = tracked_fk
    I5Dual.hold = tracked_hold
    I5Dual.release = tracked_release
    I5Dual.jaw_to = tracked_jaw_to
    try:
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
        raise RuntimeError("Process script did not create the expected scene")
    if not actions:
        raise RuntimeError("Process script produced no successful FK actions")

    gripper_events.sort(key=lambda event: (event["after_step"], event["source_line"]))
    payload = {
        "source_file": os.path.basename(MAIN_PROCESS_PATH),
        "grasp_z_offset_m": float(os.environ.get("WRS_GRASP_Z_OFFSET_M", "0")),
        "joint_units": "radian",
        "joint_order": "I5Dual component joint order",
        "successful_fk_action_count": len(actions),
        "failed_fk_call_count": len(failed_calls),
        "source_fk_call_count": len(actions) + len(failed_calls),
        "gripper_events": gripper_events,
        "actions": actions,
        "failed_fk_calls": failed_calls,
    }
    return payload


def _write_json_atomic(path, payload):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", newline="\n", dir=os.path.dirname(path),
                prefix=".fk_actions_", suffix=".tmp", delete=False) as stream:
            temp_path = stream.name
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        try:
            os.replace(temp_path, path)
        except OSError as exc:
            # Some workspace filesystems reject rename (Windows error 650).
            # Only create a new destination; never overwrite an existing file.
            if getattr(exc, 'winerror', None) != 650 or os.path.exists(path):
                raise
            with open(temp_path, 'r', encoding='utf-8') as source:
                contents = source.read()
            with open(path, 'x', encoding='utf-8', newline='\n') as destination:
                destination.write(contents)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def main():
    parser = argparse.ArgumentParser(
        description="Run main_new(1)cc.py and refresh its FK actions JSON.")
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT_PATH,
        help="JSON destination (defaults to main_new(1)cc_fk_actions.json).")
    args = parser.parse_args()
    args.output = os.path.abspath(args.output)

    payload = _record_process()
    _write_json_atomic(args.output, payload)
    print(
        f"Updated {os.path.abspath(args.output)}: "
        f"{payload['successful_fk_action_count']} successful FK actions, "
        f"{payload['failed_fk_call_count']} failed calls, "
        f"{len(payload['gripper_events'])} gripper events.")
    if payload["failed_fk_call_count"]:
        print("Some FK calls failed; see failed_fk_calls in the JSON.")


if __name__ == "__main__":
    main()
