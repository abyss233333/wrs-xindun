import math
import json
import os
import sys

_SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_DIR = os.path.abspath(os.path.join(_SCENE_DIR, ".."))
for _import_dir in (_SCENE_DIR, _REPO_DIR):
    if _import_dir not in sys.path:
        sys.path.insert(0, _import_dir)

import numpy as np
from robot_sim.robots.i5.i5_dual_427_2 import I5Dual
import modeling.collision_model as cm
import modeling.geometric_model as gm
import motion.probabilistic.rrt_connect as rrtc
import visualization.panda.world as wd
import basis.robot_math as rm
from project_paths import POSE_RESULT_ROOT


SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
OBJECT_DIR = os.path.join(SCENE_DIR, "objects")
# The real left gripper has been modified. 100 mm is the simulation opening
# (90 mm cf body plus 5 mm clearance per side), not a measured hardware limit.
LFT_OPEN_WIDTH = 0.10


def put_object(name, pos, rotmat, color=None, attach_to=None):
    """Load a scene mesh, place it at the configured pose, and attach it."""
    mesh_path = os.path.join(OBJECT_DIR, f"{name}.stl")
    if not os.path.exists(mesh_path):
        mesh_path = os.path.join(OBJECT_DIR, f"{name}.STL")
    obj = cm.CollisionModel(mesh_path)
    obj.set_pos(np.asarray(pos, dtype=float))
    obj.set_rotmat(np.asarray(rotmat, dtype=float))
    if color is not None:
        obj.set_rgba(color)
    if attach_to is not None:
        obj.attach_to(attach_to)
    return obj


def make_homo(pos, rotmat):
    homo = np.eye(4)
    homo[:3, :3] = rotmat
    homo[:3, 3] = pos
    return homo


def load_latest_object_pose():
    pose_file = os.environ.get("XINDUN_POSE_FILE")
    result_root = str(POSE_RESULT_ROOT)
    if pose_file is None:
        if not os.path.isdir(result_root):
            raise FileNotFoundError(
                "FoundationPose 结果目录不存在；先运行位姿估计，或设置 XINDUN_POSE_FILE。")
        candidates = []
        for root, _, files in os.walk(result_root):
            if "pose.json" in files:
                path = os.path.join(root, "pose.json")
                candidates.append((os.path.getmtime(path), path))
        if not candidates:
            raise FileNotFoundError("没有找到 FoundationPose 的 pose.json。")
        pose_file = max(candidates)[1]
    with open(pose_file, "r", encoding="utf-8") as stream:
        payload = json.load(stream)
    pose = np.asarray(payload.get("T_world_object"), dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("pose.json 中的 T_world_object 必须是有限的 4x4 矩阵。")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("T_world_object 不是合法齐次变换矩阵。")
    print("使用 FoundationPose 位姿: {}".format(os.path.abspath(pose_file)))
    print("目标物体位置 (WRS base/world, m): {}".format(pose[:3, 3].tolist()))
    return pose, os.path.abspath(pose_file)


def plan_rrtc(robot, start_conf, goal_conf, obstacles, label):
    planner = rrtc.RRTConnect(robot)
    previous_suppression = getattr(robot, "_suppress_fk_recording", False)
    robot._suppress_fk_recording = True
    try:
        path = planner.plan(
            component_name="lft_arm", start_conf=start_conf, goal_conf=goal_conf,
            obstacle_list=obstacles, ext_dist=0.30, max_iter=12000, max_time=60.0,
            smoothing_iterations=80,
        )
    finally:
        robot._suppress_fk_recording = previous_suppression
    if path is None:
        raise RuntimeError("{} 的 RRTC 规划失败。".format(label))
    print("{}: {} 个关节路点".format(label, len(path)))
    for conf in path[1:]:
        if robot.fk("lft_arm", conf) != "succ":
            raise RuntimeError("{} 路径包含越界关节配置。".format(label))
    return path


def solve_collision_free_ik(robot, position, rotation, seed_conf, obstacles, label):
    seeds = [np.asarray(seed_conf, dtype=float)]
    rng = np.random.default_rng(20261113)
    seeds.extend(rng.uniform(-math.pi, math.pi, size=6) for _ in range(64))
    saved_conf = robot.get_jnt_values("lft_arm").copy()
    previous_suppression = getattr(robot, "_suppress_fk_recording", False)
    robot._suppress_fk_recording = True
    try:
        for seed in seeds:
            conf = robot.tracik(
                tgt_pos=position, tgt_rotmat=rotation,
                component_name="lft_arm", solver_type="Distance",
                seed_jnt_values=seed,
            )
            if conf is None:
                continue
            if not robot.is_jnt_values_in_ranges("lft_arm", conf):
                continue
            robot.fk("lft_arm", conf)
            if not robot.is_collided(obstacle_list=obstacles):
                return conf
    finally:
        robot.fk("lft_arm", saved_conf)
        robot._suppress_fk_recording = previous_suppression
    raise RuntimeError("{} 没有找到无碰撞的逆运动学解。".format(label))


if __name__ == '__main__':
    base = wd.World(cam_pos=[-2, 4, 1.5], lookat_pos=[0, 0, 0])
    gm.gen_frame(length=1).attach_to(base)
    i5 = I5Dual()
    i5.lft_hnd.jawwidth_rng = [0.0, LFT_OPEN_WIDTH]
    for finger in (i5.lft_hnd.lft, i5.lft_hnd.rgt):
        finger.jnts[1]['motion_rng'] = [0.0, LFT_OPEN_WIDTH / 2.0]

    rgt_start = np.array([-0.70687932, -0.28622089, -2.3381843, -0.90192553, -2.56188762, -6.1588563+math.pi*2])
    lft_start = np.array([-5.57630884+math.pi*2, -5.99696722+math.pi*2, -3.9449993+math.pi*2, -5.38125836+math.pi*2, -3.721296+math.pi*2, -0.12433301])


    i5.fk('rgt_arm', rgt_start)

    # =====================================放置物体==========================================
    pg_pos, _ = i5.rgt_arm.get_gl_tcp()
    pipette_gun = put_object("pipette_gun", pg_pos,
                             np.dot(rm.rotmat_from_axangle([1, 0, 0], -math.pi/2),rm.rotmat_from_axangle([0, 0, 1], math.pi/180*20)),
                             color=np.array([1.0, 0.80, 0.10, 1.0]), attach_to=base)
    print(pipette_gun.get_pos())
    print(pipette_gun.get_rotmat())
    i5.hold('rgt_arm', pipette_gun, 0.03)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()

    # ====================================================第一步：换液=====================================================

    # ============================左臂接近培养瓶============================
    # cf.STL: close along the 90 mm object-local Y dimension, with TCP Z down.
    # Retain the original 25 mm grasp height and object-relative transform.
    cf_list = [[0.09, np.array([0.0, 0.0, 0.025]),
                rm.rotmat_from_axangle([1, 0, 0], math.pi)]]
    T_jaw_cf = make_homo(cf_list[0][1], cf_list[0][2])   # 夹爪中心 → 物体

    pose_world_flask, pose_file = load_latest_object_pose()
    cf_pos, cf_rot = pose_world_flask[:3, 3], pose_world_flask[:3, :3]
    # Keep the original 60 mm approach/retreat offset relative to the object.
    cf_pre_pos = cf_pos + np.array([0.0, 0.0, 0.06])
    culture_flask = put_object("cf", cf_pos, cf_rot,
                               color=np.array([0.90, 0.75, 0.35, 1.0]), attach_to=base)

    # Use the same configured starting pose as the real robot playback.
    i5.fk("lft_arm", lft_start)

    # Step 1: RRTC to a high waiting pose, then open the gripper.
    T_cf_wo_2 = make_homo(cf_pos, cf_rot)
    T_jaw_wo_2 = T_cf_wo_2 @ T_jaw_cf
    grasp_pos = T_jaw_wo_2[:3, 3]
    grasp_rot = T_jaw_wo_2[:3, :3]
    hover_pos = grasp_pos + np.array([0.0, 0.0, 0.30])
    hover_conf = solve_collision_free_ik(
        i5, hover_pos, grasp_rot, lft_start, [culture_flask], "高位等待点")
    plan_rrtc(i5, lft_start, hover_conf, [culture_flask], "左臂到高位等待点")
    i5.jaw_to("lft_hnd", LFT_OPEN_WIDTH)

    # Step 2: RRTC from the high waiting pose to the pregrasp pose.
    T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)
    T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf
    pregrasp_pos = T_jaw_wo_1[:3, 3]
    pregrasp_conf = solve_collision_free_ik(
        i5, pregrasp_pos, grasp_rot, hover_conf, [culture_flask], "预抓取点")
    plan_rrtc(i5, hover_conf, pregrasp_conf, [culture_flask], "左臂到预抓取位")

    # Step 3: descend vertically in small Cartesian increments and close at the grasp pose.
    descent_count = max(2, int(np.ceil(np.linalg.norm(pregrasp_pos - grasp_pos) / 0.01)))
    previous_conf = pregrasp_conf
    for index in range(1, descent_count + 1):
        target_pos = pregrasp_pos + (grasp_pos - pregrasp_pos) * (index / descent_count)
        conf = i5.tracik(
            tgt_pos=target_pos, tgt_rotmat=grasp_rot,
            component_name="lft_arm", solver_type="Distance",
            seed_jnt_values=previous_conf,
        )
        if conf is None:
            raise RuntimeError("下降路径第 {} 步的 TRAC-IK 求解失败。".format(index))
        if i5.fk("lft_arm", conf) != "succ":
            raise RuntimeError("下降路径包含越界关节配置。")
        if i5.is_collided(obstacle_list=[]):
            raise RuntimeError("下降路径发生机器人自身碰撞。")
        if i5.is_object_collided(culture_flask):
            raise RuntimeError("下探时张开的夹爪或机械臂与目标物体碰撞。")
        previous_conf = conf
    config_1_lft_2 = previous_conf
    i5.hold("lft_arm", culture_flask, cf_list[0][0])
    i5.gen_meshmodel().attach_to(base)
    base.run()

    # 后续抬升、开瓶和换液暂时停用；动画停在夹住物块的姿态。
    # 原流程保留在下方，需要恢复时取消这段注释。
    # T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    # T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    # config_1_lft_2_extra = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_1[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                                  seed_jnt_values=config_1_lft_2)
    # i5.fk('lft_arm', config_1_lft_2_extra)



    # # ============================左臂靠近到开瓶机============================
    # bottle_openers = [
    #     put_object("bottle_openning", np.array([.85, .215, 0]),
    #                rm.rotmat_from_axangle([0, 0, 1], math.pi/2), color=[.35, .35, .35, 1], attach_to=base),
    #     put_object("bottle_openning", np.array([0.85, -.035, 0.0]),
    #                rm.rotmat_from_axangle([0, 0, 1], math.pi/2), color=[.35, .35, .35, 1], attach_to=base),
    #     put_object("bottle_openning", np.array([0.85, -0.285, 0.0]),
    #                rm.rotmat_from_axangle([0, 0, 1], math.pi/2), color=[.35, .35, .35, 1], attach_to=base),
    # ]
    # T_cf_wo_3 = make_homo(np.array([.8, .2, .20]),
    #                       np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))


    # T_jaw_wo_3 = T_cf_wo_3 @ T_jaw_cf
    # config_1_lft_3 = i5.tracik(tgt_pos=T_jaw_wo_3[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_3[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_2)
    # i5.fk('lft_arm', config_1_lft_3)
    # # i5.gen_meshmodel().attach_to(base)
    # # base.run()

    # # ============================左臂到开瓶机开瓶============================
    # T_cf_wo_4 = make_homo(np.array([.8, .2, .25]),
    #                       np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    # T_jaw_wo_4 = T_cf_wo_4 @ T_jaw_cf
    # config_1_lft_4 = i5.tracik(tgt_pos=T_jaw_wo_4[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_4[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_3)
    # i5.fk('lft_arm', config_1_lft_4)
    # # i5.gen_meshmodel().attach_to(base)
    # # base.run()



    # # T_cf_wo_3 = make_homo(np.array([.8, .2, .15]),
    # #                       rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2))

    # T_cf_wo_3 = make_homo(np.array([.8, .2, .20]),
    #                       np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    # T_jaw_wo_3 = T_cf_wo_3 @ T_jaw_cf
    # config_1_lft_4_extra = i5.tracik(tgt_pos=T_jaw_wo_3[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_3[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_2)
    # i5.fk('lft_arm', config_1_lft_4_extra)
    # # i5.gen_meshmodel().attach_to(base)
    # # base.run()


    # # ============================左臂把培养瓶移动到合适的位置============================
    # T_cf_wo_5 = make_homo(np.array([.6, .0, .2]),
    #                       rm.rotmat_from_axangle([0, 0, 1], math.pi))


    # T_jaw_wo_5 = T_cf_wo_5 @ T_jaw_cf
    # config_1_lft_5 = i5.tracik(tgt_pos=T_jaw_wo_5[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_5[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_4_extra)
    # i5.fk('lft_arm', config_1_lft_5)
    # print(config_1_lft_5)
    # # i5.gen_meshmodel().attach_to(base)
    # # base.run()




    # ####ccccc





    # # ============================右臂把移液枪移到培养瓶处取废液============================
    # # T_cf_wo_7 = make_homo(np.array([.628, -.18, .34]), np.eye(3))
    # # T_jaw_wo_7 = T_cf_wo_7 @ T_jaw_cf
    # # config_1_lft_7 = i5.tracik(tgt_pos=T_jaw_wo_7[:3, 3],
    # #                            tgt_rotmat=T_jaw_wo_7[:3, :3],
    # #                            component_name='rgt_arm',
    # #                            solver_type="Distance",
    # #                            seed_jnt_values=i5.rgt_arm.get_jnt_values())
    # # i5.fk('rgt_arm', config_1_lft_7)
    # pos77 = np.array([ 0.5       , -0.17603508-0.05*math.cos(math.pi/18*2),  0.25247232+0.05*math.sin(math.pi/18*2)])
    # rotmat77 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
    #    [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
    #    [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]),rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # # gm.gen_frame(pos77, rotmat77, 1).attach_to(base)
    # xxxxxr = np.array([-1.35739975, -0.41230409, -1.95445237,-0.27639284, -1.06731817, -0.56475339])
    # config_1_lft_7 = i5.tracik(tgt_pos=pos77,
    #                            tgt_rotmat=rotmat77,
    #                            component_name='rgt_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=xxxxxr)




    # i5.fk('rgt_arm', config_1_lft_7)

    # # print(i5.get_gl_tcp('rgt_arm'))
    # # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # # base.run()


    # pos88 = np.array([ 0.5       , -0.17603508,  0.25247232])
    # rotmat88 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
    #    [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
    #    [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]),rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_8 = i5.tracik(tgt_pos=pos88,
    #                            tgt_rotmat=rotmat88,
    #                            component_name='rgt_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_7)
    # i5.fk('rgt_arm', config_1_lft_8)

    # i5.gen_meshmodel(rgba=[1, 0, 0, 1]).attach_to(base)
    # base.run()


    # pos99 = np.array([ 0.5       , -0.17603508-0.05*math.cos(math.pi/18*2),  0.25247232+0.05*math.sin(math.pi/18*2)])
    # rotmat99 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
    #    [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
    #    [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]),rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))

    # config_1_lft_9 = i5.tracik(tgt_pos=pos99,
    #                            tgt_rotmat=rotmat99,
    #                            component_name='rgt_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_8)
    # i5.fk('rgt_arm', config_1_lft_9)
    # print(config_1_lft_9)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()




    # pos1010 = np.array([ 0.51199956, -0.27600033,  0.283     ])
    # rotmat1010 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08,  1.53146318e-07],
    #    [-5.10702430e-08,  1.00000000e+00, -2.15828124e-07],
    #    [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_10 = i5.tracik(tgt_pos=pos1010,
    #                             tgt_rotmat=rotmat1010,
    #                             component_name='rgt_arm',
    #                             solver_type="Distance",
    #                             seed_jnt_values=np.array([-1.0623905,  -0.35759657, -2.56458994, -1.83039921, -2.19300138, -0.60797279]))
    # i5.fk('rgt_arm', config_1_lft_10)

    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # # base.run()

    # pos1111 = np.array([ 0.51199956, -0.27600033,  0.183     ])
    # rotmat1111 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08,  1.53146318e-07],
    #    [-5.10702430e-08,  1.00000000e+00, -2.15828124e-07],
    #    [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_11 = i5.tracik(tgt_pos=pos1111,
    #                             tgt_rotmat=rotmat1111,
    #                             component_name='rgt_arm',
    #                             solver_type="Distance",
    #                             seed_jnt_values=np.array([-1.0623905,  -0.35759657, -2.56458994, -1.83039921, -2.19300138, -0.60797279]))
    # print(config_1_lft_11)
    # i5.fk('rgt_arm', config_1_lft_11)
    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()


    # pos1212 = np.array([ 0.51199956, -0.27600033,  0.283     ])
    # rot1212 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08, 1.53146318e-07],
    #           [-5.10702430e-08, 1.00000000e+00, -2.15828124e-07],
    #           [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_12 = i5.tracik(tgt_pos=pos1212,
    #                             tgt_rotmat=rot1212,
    #                             component_name='rgt_arm',
    #                             solver_type="Distance",
    #                             seed_jnt_values=config_1_lft_11)
    # i5.fk('rgt_arm', config_1_lft_12)
    # # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # # base.run()


    # pos1313 = np.array([ 0.51199956, -0.37600033,  0.283     ])
    # rot1313 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08, 1.53146318e-07],
    #           [-5.10702430e-08, 1.00000000e+00, -2.15828124e-07],
    #           [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_13 = i5.tracik(tgt_pos=pos1313,
    #                             tgt_rotmat=rot1313,
    #                             component_name='rgt_arm',
    #                             solver_type="Distance",
    #                             seed_jnt_values=config_1_lft_12)
    # i5.fk('rgt_arm', config_1_lft_13)
    # # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # # base.run()


    # pos1414 = np.array([ 0.51199956, -0.37600033,  0.183     ])
    # rot1414 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08, 1.53146318e-07],
    #           [-5.10702430e-08, 1.00000000e+00, -2.15828124e-07],
    #           [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_14 = i5.tracik(tgt_pos=pos1414,
    #                             tgt_rotmat=rot1414,
    #                             component_name='rgt_arm',
    #                             solver_type="Distance",
    #                             seed_jnt_values=config_1_lft_13)
    # i5.fk('rgt_arm', config_1_lft_14)



    # pos1515 = np.array([ 0.51199956, -0.37600033,  0.283     ])
    # rot1515 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08, 1.53146318e-07],
    #           [-5.10702430e-08, 1.00000000e+00, -2.15828124e-07],
    #           [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_15 = i5.tracik(tgt_pos=pos1515,
    #                             tgt_rotmat=rot1515,
    #                             component_name='rgt_arm',
    #                             solver_type="Distance",
    #                             seed_jnt_values=config_1_lft_14)
    # i5.fk('rgt_arm', config_1_lft_15)
    # # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # # base.run()

    # pos1616 = np.array([ 0.5       , -0.17603508-0.05*math.cos(math.pi/18*2),  0.25247232+0.05*math.sin(math.pi/18*2)])
    # rotmat1616 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
    #    [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
    #    [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_16 = i5.tracik(tgt_pos=pos1616,
    #                            tgt_rotmat=rotmat1616,
    #                            component_name='rgt_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_15)


    # i5.fk('rgt_arm', config_1_lft_16)
    # # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # # base.run()




    # pos1717 = np.array([ 0.5       , -0.17603508,  0.25247232])
    # rotmat1717 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
    #    [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
    #    [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_17 = i5.tracik(tgt_pos=pos1717,
    #                            tgt_rotmat=rotmat1717,
    #                            component_name='rgt_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_16)
    # i5.fk('rgt_arm', config_1_lft_17)
    # # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # # base.run()





    # pos1818 = np.array([ 0.5       , -0.17603508-0.05*math.cos(math.pi/18*2),  0.25247232+0.05*math.sin(math.pi/18*2)])
    # rotmat1818 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
    #    [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
    #    [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_18 = i5.tracik(tgt_pos=pos1818,
    #                            tgt_rotmat=rotmat1818,
    #                            component_name='rgt_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_17)


    # i5.fk('rgt_arm', config_1_lft_18)


    # pos1919 = np.array([ 0.51199956, -0.27600033,  0.283     ])
    # rotmat1919 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08,  1.53146318e-07],
    #    [-5.10702430e-08,  1.00000000e+00, -2.15828124e-07],
    #    [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # config_1_lft_19 = i5.tracik(tgt_pos=pos1919,
    #                             tgt_rotmat=rotmat1919,
    #                             component_name='rgt_arm',
    #                             solver_type="Distance",
    #                             seed_jnt_values=np.array([-1.0623905,  -0.35759657, -2.56458994, -1.83039921, -2.19300138, -0.60797279]))
    # i5.fk('rgt_arm', config_1_lft_19)
    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()


    # T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    # T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    # config_1_lft_20 = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_1[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=np.array([ 1.08049462,  0.16419302,  2.12082236,  1.1847064,   2.34234584, -1.21176968]))
    # i5.fk('lft_arm', config_1_lft_20)
    # i5.gen_meshmodel().attach_to(base)
    # # base.run()


    # T_cf_wo_2 = make_homo(cf_pos, cf_rot)
    # T_jaw_wo_2 = T_cf_wo_2 @ T_jaw_cf
    # config_1_lft_21 = i5.tracik(tgt_pos=T_jaw_wo_2[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_2[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_20)
    # i5.fk('lft_arm', config_1_lft_21)

    # # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # # base.run()


    # T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    # T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    # config_1_lft_22 = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_1[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_21)
    # i5.fk('lft_arm', config_1_lft_22)
    # # i5.gen_meshmodel().attach_to(base)
    # # base.run()


    # T_cf_wo_2 = make_homo(cf_pos, cf_rot)
    # T_jaw_wo_2 = T_cf_wo_2 @ T_jaw_cf
    # config_1_lft_23 = i5.tracik(tgt_pos=T_jaw_wo_2[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_2[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_22)
    # i5.fk('lft_arm', config_1_lft_23)

    # T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    # T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    # config_1_lft_24 = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_1[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_23)
    # i5.fk('lft_arm', config_1_lft_24)



    # T_cf_wo_3 = make_homo(np.array([.8, .2, .20]),
    #                       np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    # T_jaw_wo_3 = T_cf_wo_3 @ T_jaw_cf
    # config_1_lft_25 = i5.tracik(tgt_pos=T_jaw_wo_3[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_3[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_24)
    # i5.fk('lft_arm', config_1_lft_25)


    # T_cf_wo_4 = make_homo(np.array([.8, .2, .25]),
    #                       np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    # T_jaw_wo_4 = T_cf_wo_4 @ T_jaw_cf
    # config_1_lft_26 = i5.tracik(tgt_pos=T_jaw_wo_4[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_4[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_25)
    # i5.fk('lft_arm', config_1_lft_26)
    # # i5.gen_meshmodel().attach_to(base)
    # # base.run()

    # T_cf_wo_3 = make_homo(np.array([.8, .2, .20]),
    #                       np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    # T_jaw_wo_3 = T_cf_wo_3 @ T_jaw_cf
    # config_1_lft_27 = i5.tracik(tgt_pos=T_jaw_wo_3[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_3[:3, :3],
    #                            component_name='lft_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=config_1_lft_26)
    # i5.fk('lft_arm', config_1_lft_27)

















    # ######ccccc
