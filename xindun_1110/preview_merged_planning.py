"""Independent simulation: time-parameterize each merged follow-up group once.

Right-click Run loads the saved 20261117_005020_438451 pose and opens the animation.
--pose-file PATH overrides the saved pose.json; no camera capture is started.
--baseline uses the original planner for comparison; --check-only hides the GUI.
This entry point never connects to a robot or a serial gripper.

Only timing of the five existing follow-up merge groups is reorganized. Their
geometric paths still come from workcell_followup.solve_path. No IK/RRTC path
cache, reverse-path reuse, target change, or extra merge is introduced here.
"""

import argparse
import time
from pathlib import Path

import numpy as np

import real_grasp as grasp
import preview_live_workflow as preview
import workcell_followup as workflow
from project_paths import POSE_RESULT_ROOT


DEFAULT_POSE_FILE = POSE_RESULT_ROOT / "20261117_005020_438451" / "pose.json"
MERGE_GROUPS = ((11, 12), (17, 18, 19), (20, 21), (22, 23), (26, 27))
LEFT_START = np.array([
    0.44462849, 0.02638729, 1.59294087,
    1.33750434, 2.58590077, -1.28399963,
])
RIGHT_START = np.array([
    -0.76378101, -0.55498721, -1.79941327,
    0.01021574, -2.0996724, 0.40663958,
])


def action_groups(actions):
    """Use exactly the same consecutive groups as the current shared planner."""
    index = 0
    while index < len(actions):
        group = next((steps for steps in MERGE_GROUPS
                      if tuple(a["step"] for a in
                               actions[index:index + len(steps)]) == steps), None)
        count = len(group) if group else 1
        parts = actions[index:index + count]
        if any(a["arm"] != parts[0]["arm"] for a in parts):
            raise ValueError("不能把不同机械臂的路径合并成一条关节路径。")
        if any(a["event"] is not None for a in parts[:-1]):
            raise ValueError("合并路径不能跨过开合爪事件。")
        yield parts
        index += count


def sample_ranges(parts, samples):
    """Locate ordered segment boundaries, overlapping checks around each join.

    All samples are checked. The samples immediately around a join are checked
    under BOTH adjacent collision policies. In particular, step 23/26's table
    contact exception is not propagated to the entire merged group. This uses
    the same nearest-joint-waypoint convention as the existing 20/21 trigger.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 6 or len(samples) == 0:
        raise ValueError("时间采样必须是非空 Nx6 关节数组。")
    boundaries = [0]
    for part in parts[:-1]:
        offset = boundaries[-1]
        endpoint = np.asarray(part["path"][-1], dtype=float)
        nearest = int(np.argmin(np.max(np.abs(samples[offset:] - endpoint), axis=1)))
        boundaries.append(offset + nearest)
    boundaries.append(len(samples) - 1)
    return [(max(0, first - 1), min(len(samples), last + 2))
            for first, last in zip(boundaries[:-1], boundaries[1:])]


def time_group_once(parts, vel, acc):
    """Keep the shared merger, including its step-20 synchronization marker."""
    if len(parts) == 1:
        result = dict(parts[0])
        result["samples"] = workflow.timed_samples(result["path"], vel, acc)
        return result
    merged = workflow.merge_followup_actions(parts, vel, acc)
    if len(merged) != 1 or tuple(merged[0].get("steps", ())) != tuple(
            part["step"] for part in parts):
        raise RuntimeError("共享合并规则已变化，请先核对本独立动画的分组。")
    return merged[0]


def validate_group(plan, parts, merged):
    """Validate final playback samples using each source segment's own rules."""
    robot, target = plan["robot"], plan["target"]
    samples = merged["samples"]
    for part, (first, stop) in zip(parts, sample_ranges(parts, samples)):
        # Original single path actions already have dense edge checks inside
        # solve_path. Keep their existing check scope. For a merged path, also
        # check the final timed samples because its spline crosses the joins.
        if len(parts) > 1 or part["kind"] == "linear":
            for q in samples[first:stop]:
                workflow.check_configuration(
                    robot, target, part["arm"], q, part["label"],
                    part.get("obstacles"), part.get("ignore_obstacle_pairs", ()))
    last = parts[-1]
    if robot.fk(last["arm"], last["path"][-1]) != "succ":
        raise RuntimeError(last["label"] + "：终点关节超限。")
    robot.get_oih_list()


def build_followup_plan_once(plan, vel, acc):
    """Plan original geometry, then time and check each execution group once."""
    robot, target = plan["robot"], plan["target"]
    actions = workflow.station_actions(plan, check_opener_collisions=True)
    # Same opener target offset as preview_live_workflow.main.
    for action in actions:
        if action["step"] in (5, 6, 7, 27, 28, 29):
            action["target"] = action["target"].copy()
            action["target"][0, 3] += 0.075

    stats = dict(geometry_seconds=0., timing_seconds=0.,
                 sample_checks_seconds=0., transfer_checks_seconds=0.,
                 parallel_checks_seconds=0., timing_calls=0,
                 original_timing_calls=len(actions) + len(MERGE_GROUPS),
                 groups=[])
    merged_actions = []
    try:
        started = time.perf_counter()
        workflow.check_grasp_transfers(plan)
        robot.fk("lft_arm", plan["descent"][-1])
        target.set_homomat(plan["object_pose"])
        workflow.apply_event(robot, target, "hold")
        for q in plan["descent"][::-1]:
            workflow.check_configuration(
                robot, target, "lft_arm", q, "夹住后返回预抓取点")
        stats["transfer_checks_seconds"] = time.perf_counter() - started

        for parts in action_groups(actions):
            geometry_started = time.perf_counter()
            for part in parts:
                print(f"规划参考步骤 {part['step']}/29：{part['label']}", flush=True)
                part["path"] = np.asarray(workflow.solve_path(robot, target, part))
                # Previously the per-step timed-sample check also left FK at
                # the endpoint. Set it explicitly before solving the next IK.
                if robot.fk(part["arm"], part["path"][-1]) != "succ":
                    raise RuntimeError(part["label"] + "：终点关节超限。")
                robot.get_oih_list()
            geometry_seconds = time.perf_counter() - geometry_started

            timing_started = time.perf_counter()
            merged = time_group_once(parts, vel, acc)
            timing_seconds = time.perf_counter() - timing_started
            stats["timing_calls"] += 1
            # Steps 8 and 9 remain separate and need their own timed samples
            # for the unchanged dual-arm simultaneous collision check below.
            if len(parts) == 1:
                parts[0]["samples"] = merged["samples"]

            checks_started = time.perf_counter()
            validate_group(plan, parts, merged)
            checks_seconds = time.perf_counter() - checks_started
            workflow.apply_event(robot, target, parts[-1]["event"])
            merged_actions.append(merged)
            stats["geometry_seconds"] += geometry_seconds
            stats["timing_seconds"] += timing_seconds
            stats["sample_checks_seconds"] += checks_seconds
            stats["groups"].append(dict(
                steps=tuple(part["step"] for part in parts),
                geometry_seconds=geometry_seconds,
                timing_seconds=timing_seconds, checks_seconds=checks_seconds))

        started = time.perf_counter()
        step8 = next(a for a in actions if a["step"] == 8)
        step9 = next(a for a in actions if a["step"] == 9)
        robot.fk("lft_arm", step8["samples"][0])
        robot.fk("rgt_arm", step9["samples"][0])
        workflow.check_simultaneous_collision(robot, target, step8, step9)
        stats["parallel_checks_seconds"] = time.perf_counter() - started
        plan["followup"] = merged_actions
        plan["merged_planning_stats"] = stats
    finally:
        workflow.reset_scene(plan)
    return plan


def print_timings(plan, initial_seconds, followup_seconds, animation_seconds, total):
    print("\n规划耗时（不含识别、模块导入和动画播放）：", flush=True)
    print(f"  初始抓取规划：{initial_seconds:.3f} s")
    print(f"  后续步骤规划：{followup_seconds:.3f} s")
    print(f"  动画轨迹组装：{animation_seconds:.3f} s")
    print(f"  完整规划合计：{total:.3f} s")
    stats = plan.get("merged_planning_stats")
    if stats is None:
        return
    print("  后续规划细分：")
    print(f"    几何路径 IK/RRTC（含原有路径检查）：{stats['geometry_seconds']:.3f} s")
    print(f"    时间采样：{stats['timing_seconds']:.3f} s")
    print(f"    最终采样碰撞检查：{stats['sample_checks_seconds']:.3f} s")
    print(f"    初始转移复核：{stats['transfer_checks_seconds']:.3f} s")
    print(f"    步骤 8/9 同步复核：{stats['parallel_checks_seconds']:.3f} s")
    print(f"  后续时间采样调用：{stats['timing_calls']} 次；"
          f"原流程同一范围为 {stats['original_timing_calls']} 次。")
    print("  各组耗时：步骤 / 几何规划 / 时间采样 / 采样检查")
    for group in stats["groups"]:
        label = "+".join(str(step) for step in group["steps"])
        print(f"    {label:>8}: {group['geometry_seconds']:.3f} / "
              f"{group['timing_seconds']:.3f} / {group['checks_seconds']:.3f} s")
    print("RRTC 耗时会波动；减少采样调用不代表总耗时按相同比例减少。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-file", default=str(DEFAULT_POSE_FILE),
                        help="已有原始 pose.json；默认读取 20261117_005020_438451，不启动相机。")
    parser.add_argument("--check-only", action="store_true", help="只规划检查，不打开窗口。")
    parser.add_argument("--speed", type=float, default=1., help="动画播放倍率。")
    parser.add_argument("--baseline", action="store_true", help="使用原规划方式，对比耗时。")
    args = parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed 必须为正数")
    pose, pose_file = grasp.load_grasp_pose(args.pose_file)
    mode = "原版对照" if args.baseline else "合并组只计算一次时间采样"
    print(f"独立仿真：{mode}；不连接机械臂或夹爪。", flush=True)
    started = time.perf_counter()
    plan = grasp.build_grasp_plan(LEFT_START.copy(), pose, pose_file, RIGHT_START.copy())
    initial_end = time.perf_counter()
    if args.baseline:
        workflow.build_followup_plan(
            plan, grasp.MOVE_VEL, grasp.MOVE_ACC,
            check_opener_collisions=True, opener_target_world_x_offset=0.075)
    else:
        build_followup_plan_once(plan, grasp.MOVE_VEL, grasp.MOVE_ACC)
    followup_end = time.perf_counter()
    # Reuse the existing animation's event and dual-arm synchronization logic.
    # Already merged follow-up groups are passed through without retiming.
    actions = preview.animation_actions(plan)
    animation_end = time.perf_counter()
    grasp.print_plan(plan, LEFT_START)
    print_timings(plan, initial_end - started, followup_end - initial_end,
                  animation_end - followup_end, animation_end - started)
    if not args.check_only:
        preview.show_animation(plan, actions, args.speed)


if __name__ == "__main__":
    main()
