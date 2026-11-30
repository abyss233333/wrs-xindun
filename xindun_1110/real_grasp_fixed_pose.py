"""Plan and execute a left-arm grasp from a fixed, measured object pose.

Default mode plans from the configured start joints without connecting to
hardware. Pass --execute to read live joints and run after typing EXECUTE.
"""

import argparse
import math
import os
import sys

import numpy as np


SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCENE_DIR, ".."))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from robot_sim.robots.i5.i5_dual_427_2 import I5Dual
import modeling.collision_model as cm
import motion.probabilistic.rrt_connect as rrtc
import basis.robot_math as rm


TARGET_MESH = os.path.join(REPO_DIR, "xindun_1110", "objects", "cf.STL")
LEFT_ROBOT_IP = os.environ.get("XINDUN_LEFT_ROBOT_IP", "192.168.110.12")
ROBOT_PORT = int(os.environ.get("XINDUN_ROBOT_PORT", "30004"))
GRIPPER_PORT = os.environ.get("XINDUN_GRIPPER_PORT", "com10")
GRIPPER_ID = 2
GRIPPER_BAUDRATE = 115200

MOVE_VEL = 0.3
MOVE_ACC = 1.0
SIM_GRIPPER_OPENING = 0.10
GRASP_OFFSET_OBJECT = np.array([0.0, 0.0, 0.025])
PREGRASP_CLEARANCE = 0.06
HIGH_APPROACH = 0.30
DESCENT_STEP = 0.01

CONFIGURED_START = np.array([
    -5.57630884 + 2 * math.pi,
    -5.99696722 + 2 * math.pi,
    -3.9449993 + 2 * math.pi,
    -5.38125836 + 2 * math.pi,
    -3.721296 + 2 * math.pi,
    -0.12433301,
])


def fixed_object_pose():
    pose = np.eye(4)
    pose[:3, :3] = rm.rotmat_from_axangle([0.0, 0.0, 1.0], -math.pi / 2.0)
    pose[:3, 3] = [0.874, 0.150, -0.045]
    return pose


def find_collision_free_ik(robot, position, rotation, seed, obstacles, label):
    seeds = [np.asarray(seed, dtype=float)]
    rng = np.random.default_rng(20261113)
    seeds.extend(rng.uniform(-math.pi, math.pi, size=6) for _ in range(64))
    saved_conf = robot.get_jnt_values("lft_arm").copy()
    try:
        for candidate in seeds:
            conf = robot.tracik(
                tgt_pos=position,
                tgt_rotmat=rotation,
                component_name="lft_arm",
                solver_type="Distance",
                seed_jnt_values=candidate,
            )
            if conf is None or not robot.is_jnt_values_in_ranges("lft_arm", conf):
                continue
            robot.fk("lft_arm", conf)
            if not robot.is_collided(obstacle_list=obstacles):
                return conf
    finally:
        robot.fk("lft_arm", saved_conf)
    raise RuntimeError("{}: no collision-free IK solution found".format(label))


def plan_rrtc(robot, start, goal, obstacles, label):
    planner = rrtc.RRTConnect(robot)
    path = planner.plan(
        component_name="lft_arm",
        start_conf=start,
        goal_conf=goal,
        obstacle_list=obstacles,
        ext_dist=0.30,
        max_iter=12000,
        max_time=60.0,
        smoothing_iterations=80,
    )
    if path is None:
        raise RuntimeError("{}: RRTC planning failed".format(label))
    for conf in path[1:]:
        if robot.fk("lft_arm", conf) != "succ":
            raise RuntimeError("{}: path contains an out-of-range joint pose".format(label))
    return path


def build_grasp_plan(start_joints):
    if not os.path.isfile(TARGET_MESH):
        raise FileNotFoundError("Target mesh not found: {}".format(TARGET_MESH))

    robot = I5Dual()
    robot.lft_hnd.jawwidth_rng = [0.0, SIM_GRIPPER_OPENING]
    for finger in (robot.lft_hnd.lft, robot.lft_hnd.rgt):
        finger.jnts[1]["motion_rng"] = [0.0, SIM_GRIPPER_OPENING / 2.0]
    robot.jaw_to("lft_hnd", SIM_GRIPPER_OPENING)

    start_joints = np.asarray(start_joints, dtype=float).reshape(-1)
    if start_joints.shape != (6,) or not np.isfinite(start_joints).all():
        raise ValueError("Left-arm start state must contain 6 finite joint values")
    if not robot.is_jnt_values_in_ranges("lft_arm", start_joints):
        raise ValueError("Left-arm start joints are outside the I5Dual model limits")
    if robot.fk("lft_arm", start_joints) != "succ":
        raise RuntimeError("Could not load start joints into the I5Dual model")

    object_pose = fixed_object_pose()
    target = cm.CollisionModel(TARGET_MESH)
    target.set_pos(object_pose[:3, 3])
    target.set_rotmat(object_pose[:3, :3])
    obstacles = [target]

    jaw_to_object = np.eye(4)
    jaw_to_object[:3, :3] = rm.rotmat_from_axangle([1.0, 0.0, 0.0], math.pi)
    jaw_to_object[:3, 3] = GRASP_OFFSET_OBJECT
    jaw_to_world = object_pose @ jaw_to_object
    grasp_pos = jaw_to_world[:3, 3]
    grasp_rot = jaw_to_world[:3, :3]
    pregrasp_pos = grasp_pos + np.array([0.0, 0.0, PREGRASP_CLEARANCE])
    hover_pos = grasp_pos + np.array([0.0, 0.0, HIGH_APPROACH])

    hover_conf = find_collision_free_ik(
        robot, hover_pos, grasp_rot, start_joints, obstacles, "high approach")
    hover_path = plan_rrtc(
        robot, start_joints, hover_conf, obstacles, "RRTC to high approach")

    pregrasp_conf = find_collision_free_ik(
        robot, pregrasp_pos, grasp_rot, hover_conf, obstacles, "pregrasp")
    pregrasp_path = plan_rrtc(
        robot, hover_conf, pregrasp_conf, obstacles, "RRTC to pregrasp")

    descent_count = max(2, int(np.ceil(PREGRASP_CLEARANCE / DESCENT_STEP)))
    descent = [pregrasp_conf]
    previous_conf = pregrasp_conf
    for index in range(1, descent_count + 1):
        target_pos = pregrasp_pos + (grasp_pos - pregrasp_pos) * (index / descent_count)
        conf = robot.tracik(
            tgt_pos=target_pos,
            tgt_rotmat=grasp_rot,
            component_name="lft_arm",
            solver_type="Distance",
            seed_jnt_values=previous_conf,
        )
        if conf is None or not robot.is_jnt_values_in_ranges("lft_arm", conf):
            raise RuntimeError("Descent IK failed at step {}".format(index))
        if robot.fk("lft_arm", conf) != "succ":
            raise RuntimeError("Descent path contains an out-of-range joint pose")
        if robot.is_collided(obstacle_list=[]):
            raise RuntimeError("Robot self-collision detected during descent")
        if robot.is_object_collided(target, contact_hand="lft_arm"):
            raise RuntimeError(
                "Robot body collides with the target during descent: {}".format(
                    robot.last_collision_pairs))
        descent.append(conf.copy())
        previous_conf = conf

    return {
        "object_pose": object_pose,
        "object_pos": object_pose[:3, 3].copy(),
        "grasp_pos": grasp_pos.copy(),
        "pregrasp_pos": pregrasp_pos.copy(),
        "hover_pos": hover_pos.copy(),
        "hover_path": hover_path,
        "pregrasp_path": pregrasp_path,
        "descent": descent,
    }


def print_plan(plan, start_joints, live_start):
    print("Pose source: fixed measured world pose (no camera or compensation)")
    print("Object position (m): {}".format(plan["object_pos"].tolist()))
    print("Object rotation: Rz(-pi/2)")
    print("Start joints are {}".format("live robot state" if live_start else "configured preview values"))
    print("Start joints (rad): {}".format(np.asarray(start_joints).tolist()))
    print("High approach (m): {}".format(plan["hover_pos"].tolist()))
    print("Pregrasp (m): {}".format(plan["pregrasp_pos"].tolist()))
    print("Grasp (m): {}".format(plan["grasp_pos"].tolist()))
    print("RRTC points: high={}, pregrasp={}; descent IK points={}".format(
        len(plan["hover_path"]), len(plan["pregrasp_path"]), len(plan["descent"]) - 1))
    print("Motion parameters: vel={}, acc={}".format(MOVE_VEL, MOVE_ACC))


def execute_grasp(plan, arm, gripper):
    print("Step 1/3: moving to the high approach point")
    for joints in plan["hover_path"][1:]:
        arm.move_jnts(joints, vel=MOVE_VEL, acc=MOVE_ACC)

    print("Opening the left gripper")
    gripper.open_g()

    print("Step 2/3: moving to pregrasp")
    for joints in plan["pregrasp_path"][1:]:
        arm.move_jnts(joints, vel=MOVE_VEL, acc=MOVE_ACC)

    print("Step 3/3: descending to the grasp point")
    for joints in plan["descent"][1:]:
        arm.move_jnts(joints, vel=MOVE_VEL, acc=MOVE_ACC)

    print("Closing the left gripper; ending at the grasp pose")
    gripper.close_g()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="connect to the left arm and execute after typing EXECUTE",
    )
    parser.add_argument(
        "--gripper-port",
        default=GRIPPER_PORT,
        help="PGIA140 serial port (default: %(default)s)",
    )
    args = parser.parse_args()

    arm = None
    gripper_initialized = False
    try:
        if args.execute:
            from AUBO.aubo_robot import AUBO

            arm = AUBO(robot_ip=LEFT_ROBOT_IP, robot_port=ROBOT_PORT)
            start_joints = arm.get_jnt_values()
            live_start = True
        else:
            start_joints = CONFIGURED_START.copy()
            live_start = False

        plan = build_grasp_plan(start_joints)
        print_plan(plan, start_joints, live_start)
        if not args.execute:
            print("Offline plan only. No robot or gripper was connected.")
            print("Run with --execute to read live joints and request execution.")
            return

        print("Confirm the workspace is clear, the fixed pose matches the robot world frame, and the emergency stop is available.")
        if input("Type EXECUTE to move the robot: ").strip() != "EXECUTE":
            print("Cancelled; no motion or gripper command was sent.")
            return

        from real_grasp import close_gripper_serial, get_real_gripper_class

        gripper_class = get_real_gripper_class()
        try:
            gripper = gripper_class(
                port=args.gripper_port,
                baudrate=GRIPPER_BAUDRATE,
                force=100,
                speed=100,
                id=GRIPPER_ID,
            )
            gripper_initialized = True
        except Exception:
            close_gripper_serial()
            raise

        execute_grasp(plan, arm, gripper)
        print("Grasp sequence finished. The robot remains at the grasp pose.")
    finally:
        try:
            if gripper_initialized:
                from real_grasp import close_gripper_serial

                close_gripper_serial()
        finally:
            if arm is not None:
                arm.disconnect()


if __name__ == "__main__":
    main()
