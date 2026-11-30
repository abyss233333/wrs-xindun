"""Preview the complete workcell workflow with one saved FoundationPose pose."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from contextlib import contextmanager

import numpy as np
from unittest.mock import patch

import real_grasp as grasp
import preview_live_workflow as preview
from preview_live_workflow import animation_actions, show_animation
import workcell_followup
from project_paths import POSE_RESULT_ROOT


POSE_FILE = POSE_RESULT_ROOT / "20261117_005020_438451" / "pose.json"

LEFT_START = np.array([
    0.44462849, 0.02638729, 1.59294087,
    1.33750434, 2.58590077, -1.28399963,
])
RIGHT_START_FIXED = np.array([
    -0.76378101, -0.55498721, -1.79941327,
    0.01021574, -2.0996724, 0.40663958,
])
OPENER_WORLD_X_OFFSET = 0.075
CACHE_VERSION = 3
CACHE_PLAN_REVISION = 1
RIGHT_CACHE_FILE = Path(__file__).with_name(
    "right_arm_offline_20261117_005020_438451.json"
)
_COLLISION_CHECK_ENABLED = [False]


@contextmanager
def _collision_check_scope():
    previous = _COLLISION_CHECK_ENABLED[0]
    _COLLISION_CHECK_ENABLED[0] = True
    try:
        yield
    finally:
        _COLLISION_CHECK_ENABLED[0] = previous


@contextmanager
def _selective_collision_policy():
    """Keep collision checks only for the initial paired move and left RRTC."""
    original_check = workcell_followup.check_configuration
    original_collides = workcell_followup.collides_with_obstacles
    original_simultaneous = workcell_followup.check_simultaneous_collision
    original_object_collision = grasp.I5Dual.is_object_collided

    def check_configuration(robot, target, arm, q, label, obstacles=None,
                            ignore_obstacle_pairs=()):
        if _COLLISION_CHECK_ENABLED[0]:
            return original_check(robot, target, arm, q, label, obstacles,
                                  ignore_obstacle_pairs)
        if robot.fk(arm, q) != "succ":
            raise RuntimeError(label + "：关节超出范围。")
        robot.get_oih_list()

    def collides_with_obstacles(robot, obstacles, otherrobot_list=None,
                                ignore_obstacle_pairs=()):
        if not _COLLISION_CHECK_ENABLED[0]:
            return False
        return original_collides(robot, obstacles, otherrobot_list,
                                 ignore_obstacle_pairs)

    def is_object_collided(robot, *args, **kwargs):
        if not _COLLISION_CHECK_ENABLED[0]:
            return False
        return original_object_collision(robot, *args, **kwargs)

    def check_simultaneous_collision(robot, target, left_action, right_action):
        if (left_action.get("label") != "左臂到高位点"
                or right_action.get("label") != "右臂让位"):
            return None
        with _collision_check_scope():
            return original_simultaneous(robot, target, left_action, right_action)

    with patch.object(workcell_followup, "check_configuration",
                      side_effect=check_configuration), \
            patch.object(workcell_followup, "collides_with_obstacles",
                         side_effect=collides_with_obstacles), \
            patch.object(workcell_followup, "check_simultaneous_collision",
                         side_effect=check_simultaneous_collision), \
            patch.object(grasp.I5Dual, "is_object_collided",
                         is_object_collided):
        yield


def _array_key(values):
    values = np.asarray(values, dtype=np.float64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _load_right_cache():
    if not RIGHT_CACHE_FILE.is_file():
        return None
    try:
        with RIGHT_CACHE_FILE.open("r", encoding="utf-8") as stream:
            cache = json.load(stream)
        required = {
            "version", "right_start", "move_vel",
            "move_acc", "sample_period", "opener_world_x_offset",
            "clearance", "actions", "samples",
        }
        if not required.issubset(cache):
            return None
        if (cache["version"] not in (2, CACHE_VERSION)
                or (cache["version"] == CACHE_VERSION
                    and cache.get("planner_revision") != CACHE_PLAN_REVISION)
                or not np.allclose(cache["right_start"], RIGHT_START_FIXED,
                                   atol=1e-9, rtol=0)
                or not np.isclose(cache["move_vel"], grasp.MOVE_VEL)
                or not np.isclose(cache["move_acc"], grasp.MOVE_ACC)
                or not np.isclose(cache["sample_period"],
                                  workcell_followup.SAMPLE_PERIOD)
                or not np.isclose(cache["opener_world_x_offset"],
                                  OPENER_WORLD_X_OFFSET)):
            return None
        if not isinstance(cache["actions"], dict) or not isinstance(
                cache["samples"], dict):
            return None
        if not set(map(str, range(9, 22))).issubset(cache["actions"]):
            return None
        clearance_path = np.asarray(cache["clearance"].get("path"), dtype=float)
        if (clearance_path.ndim != 2 or clearance_path.shape[1] != 6
                or len(clearance_path) == 0 or not np.isfinite(clearance_path).all()
                or _array_key(clearance_path[[0, -1]]) not in cache["samples"]):
            return None
        for entry in cache["actions"].values():
            path = np.asarray(entry.get("path"), dtype=float)
            if (path.ndim != 2 or path.shape[1] != 6 or len(path) == 0
                    or not np.isfinite(path).all()
                    or _array_key(path) not in cache["samples"]):
                return None
        return cache
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _finite_path(value, label):
    path = np.asarray(value, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 6 or len(path) == 0
            or not np.isfinite(path).all()):
        raise RuntimeError("右臂离线 JSON 的 {} 不是有效 Nx6 关节路径。".format(label))
    return path


def _validate_cached_path(robot, target, action, path):
    """Apply the same simulated configuration/collision checks to cached joints."""
    arm = action["arm"]
    current = np.asarray(robot.get_jnt_values(arm), dtype=float)
    if not np.allclose(current, path[0], atol=1e-6, rtol=0):
        raise RuntimeError("右臂离线 JSON 起点与当前仿真关节角不一致；请重新生成缓存。")
    obstacles = action.get("obstacles", [])
    ignored = action.get("ignore_obstacle_pairs", ())
    workcell_followup.check_configuration(
        robot, target, arm, path[0], action["label"], obstacles, ignored)
    for first, second in zip(path[:-1], path[1:]):
        if np.array_equal(first, second):
            continue
        count = max(1, int(np.ceil(np.max(np.abs(second - first)) / .02)))
        # The previous edge already checked this edge's starting waypoint.
        for sample in np.linspace(first, second, count + 1)[1:]:
            workcell_followup.check_configuration(
                robot, target, arm, sample, action["label"], obstacles, ignored)
    actual = workcell_followup.tcp_pose(robot, arm)
    goal = action["target"]
    if (np.linalg.norm(actual[:3, 3] - goal[:3, 3]) > .001
            or workcell_followup.rotation_error(actual[:3, :3], goal[:3, :3]) > .002):
        raise RuntimeError("右臂离线 JSON 的 {} 终点 TCP 与目标不一致。".format(
            action["label"]))


def _make_offline_wrappers(cache, recorded_paths, recorded_samples):
    original_solve_path = workcell_followup.solve_path
    original_timed_samples = workcell_followup.timed_samples
    original_clearance = workcell_followup.plan_right_clearance
    sample_cache = {}

    def solve_path(robot, target, action):
        if (action["arm"] == "lft_arm"
                and action.get("planner") == "rrtc"):
            with _collision_check_scope():
                path = np.asarray(
                    original_solve_path(robot, target, action), dtype=float)
            return path
        if action["arm"] == "rgt_arm" and cache is not None:
            step = action.get("step")
            if step is None:
                return np.asarray(original_solve_path(robot, target, action), dtype=float)
            entry = cache["actions"].get(str(step))
            if entry is None:
                raise RuntimeError("右臂离线 JSON 缺少步骤 {}。".format(step))
            path = _finite_path(entry["path"], "步骤 {}".format(step))
            _validate_cached_path(robot, target, action, path)
            return path.copy()
        path = np.asarray(original_solve_path(robot, target, action), dtype=float)
        if action["arm"] == "rgt_arm":
            step = action.get("step")
            if step is not None:
                recorded_paths[str(step)] = path.copy()
        return path

    def timed_samples(path, vel, acc):
        path = np.asarray(path, dtype=float)
        key = _array_key(path)
        settings = (float(vel), float(acc), float(workcell_followup.SAMPLE_PERIOD))
        sample_key = (key, settings)
        if sample_key in sample_cache:
            return sample_cache[sample_key].copy()
        cache_matches = (cache is not None and settings == (
            float(cache["move_vel"]), float(cache["move_acc"]),
            float(cache["sample_period"])))
        if cache_matches and key in cache["samples"]:
            samples = _finite_path(cache["samples"][key], "时间采样")
            if (not np.allclose(samples[0], path[0], atol=1e-6, rtol=0)
                    or not np.allclose(samples[-1], path[-1], atol=1e-6, rtol=0)):
                raise RuntimeError("右臂离线 JSON 时间采样与几何路径端点不一致。")
        else:
            samples = np.asarray(original_timed_samples(path, vel, acc), dtype=float)
            recorded_samples[key] = samples.copy()
        sample_cache[sample_key] = samples.copy()
        return samples.copy()

    def plan_right_clearance(robot, target, obstacles=None):
        if cache is None or not cache["clearance"].get("path"):
            action = original_clearance(robot, target, obstacles)
            recorded_paths["clearance"] = np.asarray(action["path"], dtype=float).copy()
            return action
        path = _finite_path(cache["clearance"]["path"], "让位")
        target_pose = workcell_followup.right_clearance_target(
            workcell_followup.tcp_pose(robot, "rgt_arm"))
        action = dict(arm="rgt_arm", kind="joint", event=None,
                      label="右臂向世界 -Y 让位，夹爪朝下",
                      target=target_pose,
                      obstacles=[] if obstacles is None else list(obstacles))
        _validate_cached_path(robot, target, action, path)
        return action | {"path": path.copy()}

    return original_solve_path, original_timed_samples, original_clearance, \
        solve_path, timed_samples, plan_right_clearance


def _save_right_cache(path, recorded_paths, recorded_samples, plan):
    actions = {}
    for step, value in recorded_paths.items():
        if step != "clearance":
            actions[step] = {"path": np.asarray(value).tolist()}
    merged_samples = {}
    for action in plan.get("followup", []):
        if action.get("arm") == "rgt_arm":
            merged_samples[_array_key(action["path"])] = np.asarray(
                action["samples"], dtype=float).tolist()
    all_samples = {key: np.asarray(value).tolist()
                   for key, value in recorded_samples.items()}
    all_samples.update(merged_samples)
    cache = {
        "version": CACHE_VERSION,
        "planner_revision": CACHE_PLAN_REVISION,
        "pose_file": os.path.relpath(POSE_FILE, Path(__file__).resolve().parent),
        "right_start": RIGHT_START_FIXED.tolist(),
        "move_vel": float(grasp.MOVE_VEL),
        "move_acc": float(grasp.MOVE_ACC),
        "sample_period": float(workcell_followup.SAMPLE_PERIOD),
        "opener_world_x_offset": OPENER_WORLD_X_OFFSET,
        "clearance": {"path": np.asarray(recorded_paths["clearance"]).tolist()},
        "actions": actions,
        "samples": all_samples,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(cache, stream, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)
    return cache


def _remember_left_samples(plan, path, vel, acc):
    """Reuse valid offline/local samples before timing a joined left path."""
    path = np.asarray(path, dtype=float)
    settings = (float(vel), float(acc), float(workcell_followup.SAMPLE_PERIOD))
    if plan.get("left_sample_settings") != settings:
        plan["left_merged_samples"] = {}
        plan["left_sample_settings"] = settings
    prepared = plan["left_merged_samples"]
    key = _array_key(path)
    if key not in prepared:
        prepared[key] = np.asarray(
            workcell_followup.timed_samples(path, vel, acc), dtype=float)
    return prepared[key].copy()


def _merge_left_pair(plan, parts, vel, acc):
    """Preserve the existing 22+23 and 26+27 groups and their final events."""
    steps = tuple(part["step"] for part in parts)
    if (steps not in ((22, 23), (26, 27))
            or any(part["arm"] != "lft_arm" for part in parts)
            or parts[0]["event"] is not None):
        raise ValueError("左臂合并分组或夹爪事件不匹配。")
    merged = dict(parts[0])
    merged["steps"] = steps
    merged["label"] = "连续执行参考步骤 {}-{}".format(*steps)
    merged["path"] = workcell_followup.concatenate_joint_paths(
        *(part["path"] for part in parts))
    merged["samples"] = _remember_left_samples(plan, merged["path"], vel, acc)
    merged["target"] = parts[-1]["target"]
    merged["event"] = parts[-1]["event"]
    merged["obstacles"] = []
    for part in parts:
        for obstacle in part.get("obstacles", []):
            if all(obstacle is not other for other in merged["obstacles"]):
                merged["obstacles"].append(obstacle)
    return merged


def _check_merged_left_samples(robot, target, parts, samples):
    """Keep the original linear-segment sample checks after timing once.

    RRTC/path segments retain solve_path's planning and dense geometric checks;
    do not add another full time-sample pass for them. Linear segments keep
    their own obstacle/contact rules, including checks around their boundaries.
    """
    samples = np.asarray(samples, dtype=float)
    boundaries = [0]
    for part in parts[:-1]:
        offset = boundaries[-1]
        distance = np.max(np.abs(samples[offset:] - part["path"][-1]), axis=1)
        boundaries.append(offset + int(np.argmin(distance)))
    boundaries.append(len(samples) - 1)
    for part, first, last in zip(parts, boundaries[:-1], boundaries[1:]):
        if part["kind"] != "linear":
            continue
        for q in samples[max(0, first - 1):min(len(samples), last + 2)]:
            workcell_followup.check_configuration(
                robot, target, "lft_arm", q, part["label"],
                part.get("obstacles"), part.get("ignore_obstacle_pairs", ()))
    robot.fk("lft_arm", parts[-1]["path"][-1])
    robot.get_oih_list()


def _reverse_opener_ascent(robot, target, descent, ascent):
    """Reuse only the immediate 6->7 or 28->29 geometric path, in reverse."""
    if (ascent["step"], descent["step"]) not in ((6, 7), (28, 29)):
        raise ValueError("只允许复用对应的开瓶上升路径。")
    path = np.asarray(ascent["path"], dtype=float)[::-1].copy()
    start = np.asarray(robot.get_jnt_values("lft_arm"), dtype=float).copy()
    if not np.allclose(start, path[0], atol=1e-6, rtol=0):
        raise RuntimeError(descent["label"] + "：当前关节角与上升终点不一致。")
    start_tcp = workcell_followup.tcp_pose(robot, "lft_arm")
    goal = descent["target"]
    delta = goal[:3, 3] - start_tcp[:3, 3]
    length2 = float(delta @ delta)
    try:
        for q in path:
            workcell_followup.check_configuration(
                robot, target, "lft_arm", q, descent["label"],
                descent.get("obstacles"), descent.get("ignore_obstacle_pairs", ()))
            actual = workcell_followup.tcp_pose(robot, "lft_arm")
            fraction = (float((actual[:3, 3] - start_tcp[:3, 3]) @ delta) / length2
                        if length2 > 1e-12 else 0.)
            nearest = start_tcp[:3, 3] + np.clip(fraction, 0., 1.) * delta
            if (np.linalg.norm(actual[:3, 3] - nearest) > .001
                    or workcell_followup.rotation_error(
                        actual[:3, :3], goal[:3, :3]) > .002):
                raise RuntimeError(descent["label"] + "：倒序路径不符合原下降直线或姿态。")
        if (np.linalg.norm(actual[:3, 3] - goal[:3, 3]) > .001
                or workcell_followup.rotation_error(
                    actual[:3, :3], goal[:3, :3]) > .002):
            raise RuntimeError(descent["label"] + "：倒序路径终点与原目标不一致。")
    except Exception:
        robot.fk("lft_arm", start)
        robot.get_oih_list()
        raise
    return path


def _build_followup_left_once(plan, vel, acc, right_cache=None,
                              recorded_paths=None):
    """Local-only timing/reuse changes; keep the existing right-cache hooks."""
    robot, target = plan["robot"], plan["target"]
    actions = workcell_followup.station_actions(plan, check_opener_collisions=False)
    ready, by_step = [], {}
    plan["left_merged_samples"] = {}
    try:
        workcell_followup.check_grasp_transfers(plan)
        approach = workcell_followup.build_grasp_approach_path(plan)
        _remember_left_samples(plan, approach, vel, acc)
        robot.fk("lft_arm", plan["descent"][-1])
        target.set_homomat(plan["object_pose"])
        workcell_followup.apply_event(robot, target, "hold")
        lift = np.asarray(plan["descent"])[::-1].copy()
        for q in lift:
            workcell_followup.check_configuration(
                robot, target, "lft_arm", q, "夹住后返回预抓取点")

        index = 0
        while index < len(actions):
            action = actions[index]
            step = action["step"]
            if step in (22, 26):
                parts = actions[index:index + 2]
                if tuple(part["step"] for part in parts) != (step, step + 1):
                    raise RuntimeError("左臂原合并步骤不再相邻，请核对动作表。")
                for part in parts:
                    if part.get("planner") == "rrtc":
                        print("规划 RRTC：步骤 {}/29。".format(part["step"]), flush=True)
                    part["path"] = np.asarray(workcell_followup.solve_path(robot, target, part))
                    robot.fk("lft_arm", part["path"][-1])
                    robot.get_oih_list()
                    by_step[part["step"]] = part
                merged = _merge_left_pair(plan, parts, vel, acc)
                _check_merged_left_samples(robot, target, parts, merged["samples"])
                workcell_followup.apply_event(robot, target, merged["event"])
                ready.append(merged)
                index += 2
                continue

            if action.get("planner") == "rrtc":
                print("规划 RRTC：步骤 {}/29。".format(step), flush=True)

            if step in (7, 29):
                action["path"] = _reverse_opener_ascent(
                    robot, target, action, by_step[step - 1])
            else:
                action["path"] = np.asarray(workcell_followup.solve_path(robot, target, action))
            by_step[step] = action
            if step == 5:
                # The renderer already executes lift+5 as one path. Do not
                # compute a separate step-5 time profile that it would discard.
                combined = workcell_followup.concatenate_joint_paths(lift, action["path"])
                _remember_left_samples(plan, combined, vel, acc)
                # The lift waypoints above and step 5's RRTC path have already
                # passed their original checks; no extra merged-sample pass.
            else:
                action["samples"] = workcell_followup.timed_samples(action["path"], vel, acc)
                if action["kind"] == "linear":
                    for q in action["samples"]:
                        workcell_followup.check_configuration(
                            robot, target, action["arm"], q, action["label"],
                            action.get("obstacles"), action.get("ignore_obstacle_pairs", ()))
            robot.fk(action["arm"], action["path"][-1])
            robot.get_oih_list()
            workcell_followup.apply_event(robot, target, action["event"])
            ready.append(action)
            if (step == 21
                    and (right_cache is None
                         or "return_home" not in right_cache["actions"])):
                return_path = np.vstack((
                    robot.get_jnt_values("rgt_arm"), RIGHT_START_FIXED))
                recorded_paths["return_home"] = return_path.copy()
                recorded_samples[_array_key(return_path)] = np.asarray(
                    workcell_followup.timed_samples(
                        return_path, vel, acc), dtype=float)
                _save_right_cache(
                    RIGHT_CACHE_FILE, recorded_paths, recorded_samples, plan)
            index += 1

        step8, step9 = by_step[8], by_step[9]
        robot.fk("lft_arm", step8["samples"][0])
        robot.fk("rgt_arm", step9["samples"][0])
        workcell_followup.check_simultaneous_collision(robot, target, step8, step9)
        # Left groups are already merged, so the shared merger passes them
        # through. Right groups keep their original cache/timing/sync behavior.
        followup = workcell_followup.merge_followup_actions(ready, vel, acc)
        step_paths = {step: np.asarray(action["path"], dtype=float).copy()
                      for step, action in by_step.items()}
        plan["followup_step_paths"] = step_paths
        robot.fk("lft_arm", step_paths[29][-1])
        robot.fk("rgt_arm", step_paths[21][-1])
        robot.get_oih_list()
        cached_return_path = None
        if (right_cache is not None
                and "return_home" in right_cache["actions"]):
            cached_return_path = _finite_path(
                right_cache["actions"]["return_home"]["path"], "右臂回位")
            right_start = robot.get_jnt_values("rgt_arm").copy()
            right_home = RIGHT_START_FIXED.copy()
            if (not np.allclose(cached_return_path[0], right_start,
                                atol=1e-6, rtol=0)
                    or not np.allclose(cached_return_path[-1], right_home,
                                       atol=1e-6, rtol=0)):
                raise RuntimeError("右臂离线 JSON 回位路径与当前起点或固定初始角不一致。")
            try:
                robot.fk("rgt_arm", right_home)
                return_target = workcell_followup.tcp_pose(robot, "rgt_arm")
                robot.fk("rgt_arm", right_start)
                _validate_cached_path(
                    robot, target,
                    dict(arm="rgt_arm", label="右臂直接返回固定初始关节角",
                         target=return_target, obstacles=[]),
                    cached_return_path)
            finally:
                robot.fk("rgt_arm", right_start)
                robot.get_oih_list()
        workcell_followup.append_return_home_actions(
            plan, followup, step_paths, vel, acc,
            left_home=LEFT_START, right_home=RIGHT_START_FIXED)
        right_return = next(action for action in followup
                            if action.get("step") == 33)
        if cached_return_path is not None:
            right_return["path"] = cached_return_path.copy()
            right_return["samples"] = np.asarray(
                workcell_followup.timed_samples(
                    cached_return_path, vel, acc), dtype=float)
        if recorded_paths is not None:
            recorded_paths["return_home"] = np.asarray(
                right_return["path"], dtype=float).copy()
        plan["followup"] = followup
    finally:
        workcell_followup.reset_scene(plan)
    return plan


def build_animation_with_left_samples(plan):
    """Use the shared animation scheduler without retiming the four left groups."""
    original_timed_samples = preview.timed_samples
    prepared = plan["left_merged_samples"]

    def timed_samples(path, vel, acc):
        samples = prepared.get(_array_key(path))
        if samples is not None:
            if not (np.isclose(vel, grasp.MOVE_VEL) and np.isclose(acc, grasp.MOVE_ACC)):
                raise ValueError("左臂整段时间采样的速度或加速度不匹配。")
            return samples.copy()
        return original_timed_samples(path, vel, acc)

    with patch.object(preview, "timed_samples", side_effect=timed_samples):
        return animation_actions(plan)


def build_shifted_followup_plan(plan, right_cache=None, recorded_paths=None):
    original_station_actions = workcell_followup.station_actions

    def shifted_station_actions(current_plan, check_opener_collisions=True):
        actions = original_station_actions(
            current_plan, check_opener_collisions=check_opener_collisions)
        opener_steps = {5, 6, 7, 27, 28, 29}
        for action in actions:
            if action["step"] in opener_steps:
                action["target"] = action["target"].copy()
                action["target"][0, 3] += OPENER_WORLD_X_OFFSET
        return actions

    with patch.object(workcell_followup, "station_actions",
                      side_effect=shifted_station_actions):
        return _build_followup_left_once(
            plan, grasp.MOVE_VEL, grasp.MOVE_ACC,
            right_cache=right_cache, recorded_paths=recorded_paths)


def main():
    if not POSE_FILE.is_file():
        raise FileNotFoundError("固定 pose 文件不存在: {}".format(POSE_FILE))
    pose, pose_file = grasp.load_grasp_pose(str(POSE_FILE))
    print("动画使用固定 pose，不启动相机或连接真机。", flush=True)
    planning_start = perf_counter()
    right_cache = _load_right_cache()
    recorded_paths, recorded_samples = {}, {}
    if right_cache is not None:
        recorded_paths["clearance"] = np.asarray(
            right_cache["clearance"]["path"], dtype=float)
        recorded_paths.update({
            step: np.asarray(entry["path"], dtype=float)
            for step, entry in right_cache["actions"].items()
        })
        recorded_samples.update({
            key: np.asarray(value, dtype=float)
            for key, value in right_cache["samples"].items()
        })
    wrappers = _make_offline_wrappers(
        right_cache, recorded_paths, recorded_samples)
    if right_cache is None:
        print("未找到有效的右臂离线 JSON；本次先完成一次离线规划并保存。", flush=True)
    else:
        print("找到有效的右臂离线 JSON；本次跳过右臂路径求解。", flush=True)
    with _selective_collision_policy(), \
            patch.object(workcell_followup, "solve_path", side_effect=wrappers[3]), \
            patch.object(workcell_followup, "timed_samples", side_effect=wrappers[4]), \
            patch.object(workcell_followup, "plan_right_clearance",
                         side_effect=wrappers[5]), \
            patch.object(preview, "timed_samples", side_effect=wrappers[4]):
        plan = grasp.build_grasp_plan(
            LEFT_START.copy(), pose, pose_file, RIGHT_START_FIXED.copy())
        build_shifted_followup_plan(plan, right_cache, recorded_paths)
        print("规划耗时：{:.2f} 秒。".format(
            perf_counter() - planning_start), flush=True)
        if (right_cache is None
                or "return_home" not in right_cache["actions"]):
            if "clearance" not in recorded_paths:
                raise RuntimeError("未记录右臂让位路径，无法生成离线 JSON。")
            _save_right_cache(RIGHT_CACHE_FILE, recorded_paths, recorded_samples, plan)
            print("右臂离线 JSON 已保存。", flush=True)
        actions = build_animation_with_left_samples(plan)
    show_animation(plan, actions, speed=1.0)


if __name__ == "__main__":
    main()
