import math
import os
import pickle
from pathlib import Path
from typing import Literal

import numpy as np

import basis.robot_math as rm
import modeling.collision_model as cm
import modeling.model_collection as mc
import robot_sim._kinematics.jlchain as jl
# import robot_sim.end_effectors.gripper.dh76.dh76 as hnd
import robot_sim.robots.i5.i5_dual_427_2 as rz
import robot_sim.end_effectors.gripper.PGIA140.PGIA140 as hnd
import robot_sim.manipulators.i5.i5 as rbt
import robot_sim.robots.robot_interface as ri
from trac_ik import TracIK
import motion.probabilistic.rrt_connect as rrtc
import time

# pickel/list arm start_object_pos start_object_rot goal_object_pos goal_object_rot start_approach_direction start_leave_direction end_approach_direction end_leave_directon distance type
def gen_pick_and_place_motion(robot,
                              arm,
                              hnd,
                              object,
                              grasp_info,
                              start_object_pos,
                              start_object_rot,
                              start_jnt_lft,
                              goal_object_pos,
                              goal_object_rot,
                              # goal_conf,
                              start_approach_direction,
                              start_leave_direction,
                              end_approach_direction,
                              end_leave_directon,
                              distance,
                              approach_jawwidth=None,
                              depart_jawwidth=None,
                              ad_granularity=.007,
                              use_rrt=True,
                              obstacle_list=[],
                              use_incremental=False):
    object.set_pos(start_object_pos)
    object.set_rotmat(start_object_rot)

    robot.jaw_to(hnd, jawwidth=grasp_info[0])

    start_zero_to_object = rm.homomat_from_posrot(start_object_pos, start_object_rot)
    object_to_jaw = rm.homomat_from_posrot(grasp_info[1],grasp_info[2])
    start_zero_to_jaw = np.dot(start_zero_to_object,object_to_jaw)
    goal_conf_1 = robot.tracik(start_zero_to_jaw[:3, 3] - start_approach_direction*distance, start_zero_to_jaw[:3, :3], arm, seed_jnt_values=start_jnt_lft)

    # 第一步：rrtc
    planner = rrtc.RRTConnect(robot)
    path = planner.plan(component_name=arm, start_conf=start_jnt_lft, goal_conf=goal_conf_1,
                        obstacle_list=[], ext_dist=0.1, max_iter=2000, max_time=15, smoothing_iterations=100)
    if path is None:
        print("path_len = None")
        raise RuntimeError("planning failed, see message above")
    else:
        print("path_len =", len(path))

    # 第二步：直线
    cartesian_path1 = np.linspace(start_zero_to_jaw[:3, 3] - start_approach_direction*distance, start_zero_to_jaw[:3, 3], 150)
    line1_conf_start = path[-1]
    path_list1 = []
    for i in cartesian_path1:
        line1_conf = robot.tracik(i, start_zero_to_jaw[:3, :3], arm, seed_jnt_values=line1_conf_start)
        path_list1.append(line1_conf)
        line1_conf_start = line1_conf
    print('//')
    print(path_list1)
    print('//')
    path.extend(path_list1)
    grasp_raw_idx = len(path) - 1

    # 第三步：直线
    line2_conf_start = path[-1]
    path_list2 = []
    cartesian_path2 = np.linspace(start_zero_to_jaw[:3,3],start_zero_to_jaw[:3,3]+start_leave_direction*distance, 150)
    for i in cartesian_path2:
        line2_conf =robot.tracik(i, start_zero_to_jaw[:3,:3],arm,seed_jnt_values = line2_conf_start)
        path_list2.append(line2_conf)
        line2_conf_start = line2_conf
    print('//')
    print(path_list2)
    print('//')
    path.extend(path_list2)

    # 第四步：rrtc
    planner1 = rrtc.RRTConnect(robot)
    zero_to_object_rrtc2 = rm.homomat_from_posrot(goal_object_pos, goal_object_rot)
    # gm.gen_frame(goal_object_pos,goal_object_rot).attach_to(base)
    goal_jaw_pos_rrtc2 = np.dot(zero_to_object_rrtc2, object_to_jaw)[:3,3]
    goal_jaw_rot_rrtc2 = np.dot(zero_to_object_rrtc2, object_to_jaw)[:3,:3]
    # gm.gen_frame(goal_jaw_pos_rrtc2, goal_jaw_rot_rrtc2).attach_to(base)
    goal_conf_2 = robot.tracik(goal_jaw_pos_rrtc2,goal_jaw_rot_rrtc2,arm,seed_jnt_values=line2_conf)
    print("goal_conf_2 = ",goal_conf_2)
    # robot.fk(arm, goal_conf_2)
    # collided, contact_points = robot.is_collided(toggle_contact_points=True)
    # print("goal collided:", collided)
    # print("tcp:", np.round(robot.get_gl_tcp(arm)[0], 4))
    # for i in range(1, 7):
    #     print(f"  lnk{i} pos:", np.round(robot.lft_arm.lnks[i]['gl_pos'], 4))
    # for p in contact_points:
    #     print("  contact:", np.round(p, 4))
    # robot.show_cdprimit()
    # base.run()
    path1 = planner1.plan(component_name=arm, start_conf=line2_conf, goal_conf=goal_conf_2,
                          obstacle_list=[], ext_dist=0.1, max_iter=2000, max_time=15, smoothing_iterations=100)
    if path1 is None:
        print("path1_len = None")
        raise RuntimeError("planning failed, see message above")
    else:
        print("path1_len =", len(path1))
    path.extend(path1)

    # 第三次直线
    line3_conf_start = path[-1]
    path_list3 = []
    robot.fk(arm, goal_conf_2)
    c = robot.get_gl_tcp(arm)
    print(c[0] + np.array([0.05, 0, 0]))
    cartesian_path3 = np.linspace(c[0], c[0] + end_approach_direction*distance, 150)
    for i in cartesian_path3:
        line3_conf = robot.tracik(i, c[1], arm, seed_jnt_values=line3_conf_start)
        path_list3.append(line3_conf)
        line3_conf_start = line3_conf
    print(line3_conf)
    print('//')
    print(path_list3)
    print('//')
    path.extend(path_list3)

    # 第四次直线
    line4_conf_start = path[-1]
    path_list4 = []
    cartesian_path4 = np.linspace(c[0]+end_approach_direction*distance,c[0]+end_leave_directon*distance, 150)
    for i in cartesian_path4:
        line4_conf = robot.tracik(i, c[1], arm, seed_jnt_values=line4_conf_start)
        path_list4.append(line4_conf)
        line4_conf_start = line4_conf
    print('//')
    print(path_list4)
    print('//')
    path.extend(path_list4)

    dense_path = []
    raw2dense = {}
    for i in range(len(path) - 1):
        raw2dense[i] = len(dense_path)
        dense_path.extend(planner._extend_conf(path[i], path[i + 1], 0.01))
    if not dense_path:
        dense_path = path
    raw2dense[len(path) - 1] = len(dense_path) - 1
    grasp_idx = raw2dense[grasp_raw_idx]
    print("dense_path_len =", len(dense_path), "grasp_idx =", grasp_idx)

    anim_state = {'t0': time.time(), 'idx': -1, 'holding': False,
                  'meshmodel': robot.gen_meshmodel()}
    anim_state['meshmodel'].attach_to(base)

    def update_animation(task):
        idx = int((time.time() - anim_state['t0']) / 0.01)
        if idx >= len(dense_path):
            idx = len(dense_path) - 1
        if idx != anim_state['idx']:
            anim_state['idx'] = idx
            robot.fk(arm, dense_path[idx])
            if idx >= grasp_idx and not anim_state['holding']:
                robot.jaw_to(hnd, jawwidth=jaw_width)
                object.detach()
                robot.hold(hnd, flask_cm, jawwidth=jaw_width)
                anim_state['holding'] = True
                print("grasped at idx", idx)
            anim_state['meshmodel'].detach()
            anim_state['meshmodel'] = robot.gen_meshmodel()
            anim_state['meshmodel'].attach_to(base)
        return task.cont
    base.taskMgr.add(update_animation, "update_animation")


if __name__ == '__main__':
    import time
    import math
    import sys
    import numpy as np
    import os
    import basis.robot_math as rm
    import visualization.panda.world as wd
    import modeling.geometric_model as gm

    base = wd.World(cam_pos=[4, 3, 1], lookat_pos=[0, 0, 0.0])
    gm.gen_frame().attach_to(base)
    this_dir, this_filename = os.path.split(__file__)

    robot = rz.I5Dual(enable_cc=True)

    confxxx= np.array([1.24405645 ,- 0.5328483  , 1.91676323  ,3.0209546   ,1.17882897 ,- 1.96504525])
    robot.fk('lft_arm',confxxx)
    robot.gen_meshmodel().attach_to(base)
    base.run()

    # 放置培养瓶
    flask_cm = cm.CollisionModel(os.path.join(this_dir, "meshes", "culture_flask1.STL"), cdprimit_type="box", expand_radius=0.0)
    flask_bmin, flask_bmax = flask_cm.objtrm.bounds
    flask_pos = np.array([robot._table_edge_x + 0.65,0.25,-flask_bmin[2]])
    print(flask_pos)
    flask_rotmat = rm.rotmat_from_axangle(np.array([0, 0, 1]),math.pi)
    zero_to_flask = rm.homomat_from_posrot(flask_pos,flask_rotmat)
    flask_cm.set_pos(flask_pos)
    flask_cm.set_rotmat(flask_rotmat)
    gm.gen_frame(flask_pos,flask_rotmat).attach_to(base)
    flask_cm.attach_to(base)

    # 放置开瓶机
    bottleopen1_cm = cm.CollisionModel(os.path.join(this_dir, 'meshes', "bottle_openning.stl"), cdprimit_type="box",
                                       expand_radius=0.0)
    bottleopen1_pos = np.array([0.995, 0.25, 0.0])
    bottleopen1_rotmat = rm.rotmat_from_axangle(np.array([0, 0, 1]), math.pi / 2)
    bottleopen1_cm.set_pos(bottleopen1_pos)
    bottleopen1_cm.set_rotmat(bottleopen1_rotmat)
    gm.gen_frame(bottleopen1_pos, bottleopen1_rotmat).attach_to(base)
    bottleopen1_cm.attach_to(base)
    bottleopen2_cm = cm.CollisionModel(os.path.join(this_dir,'meshes',"bottle_openning.stl"),cdprimit_type="box", expand_radius=0.0)
    bottleopen2_pos = np.array([0.995,0.0,0.0])
    bottleopen2_rotmat = rm.rotmat_from_axangle(np.array([0, 0, 1]),math.pi/2)
    bottleopen2_cm.set_pos(bottleopen2_pos)
    bottleopen2_cm.set_rotmat(bottleopen2_rotmat)
    gm.gen_frame(bottleopen2_pos,bottleopen2_rotmat).attach_to(base)
    bottleopen2_cm.attach_to(base)
    bottleopen3_cm = cm.CollisionModel(os.path.join(this_dir,'meshes',"bottle_openning.stl"),cdprimit_type="box", expand_radius=0.0)
    bottleopen3_pos = np.array([0.995,-0.25,0.0])
    bottleopen3_rotmat = rm.rotmat_from_axangle(np.array([0, 0, 1]),math.pi/2)
    bottleopen3_cm.set_pos(bottleopen3_pos)
    bottleopen3_cm.set_rotmat(bottleopen3_rotmat)
    gm.gen_frame(bottleopen3_pos,bottleopen3_rotmat).attach_to(base)
    bottleopen3_cm.attach_to(base)

    # 读取预计算的抓取位姿
    pickle_path = (Path(__file__).resolve().parents[3] /
                   "427" / "culture_flask1_U1.pickle")
    with open(pickle_path, "rb") as f:
        grasp_data = pickle.load(f)
    print("pickle keys:", list(grasp_data.keys()))
    grasp_info_list = grasp_data.get("box", [])
    print(f"共 {len(grasp_info_list)} 组抓取位姿")

    # 抓取位姿是在物块位于原点、无旋转时记录的，需要变换到世界系
    gl_jaw_posrot_list = []
    for idx, grasp_info in enumerate(grasp_info_list):
        jaw_width, jaw_center_pos, jaw_center_rotmat, hand_pos, hand_rotmat = grasp_info
        print(grasp_info)
        # gl_jaw_pos = flask_rotmat.dot(jaw_center_pos) + flask_pos
        # gl_jaw_rotmat = flask_rotmat.dot(jaw_center_rotmat)
        # gl_hand_pos = flask_rotmat.dot(hand_pos) + flask_pos
        # gl_hand_rotmat = flask_rotmat.dot(hand_rotmat)
        # print(f"[{idx}] jaw_width={jaw_width:.5f} "
        #       f"gl_jaw_pos={np.round(gl_jaw_pos, 4)}")
        # gm.gen_frame(gl_jaw_pos, gl_jaw_rotmat).attach_to(base)

    # 示例：拿第一组做逆解（实际用时换成当前关节角作为种子）
    # if gl_jaw_posrot_list:
    #     target_pos, target_rotmat = gl_jaw_posrot_list[0]
    #     target_jnt = robot.ik("lft_arm", target_pos, target_rotmat,
    #                           seed_jnt_values=n
    #         # gl_jaw_posrot_list.append((gl_jaw_pos, gl_jaw_rotmat))p.zeros(6))
    #     print("target_jnt:", target_jnt)

    gen_pick_and_place_motion(robot = robot,
                              arm = 'lft_arm',
                              hnd= "lft_hnd",
                              object = flask_cm,
                              grasp_info = grasp_info,
                              start_object_pos = flask_pos ,
                              start_object_rot = flask_rotmat,
                              start_jnt_lft = np.array([2.6246, 0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0]),
                              goal_object_pos = np.array([0.85, 0.25, 0.2]),
                              goal_object_rot = rm.rotmat_from_axangle(np.array([0.0, 1.0, 0.0]),-math.pi / 2) @ rm.rotmat_from_axangle(np.array([0.0, 0.0, 1.0]), -math.pi/2),
                              # goal_conf=np.array([-2.42194811, 0.05122271, -1.79606538, 0.76977166, 1.51386255, -1.36796384]),
                              start_approach_direction = -np.eye(3)[2],
                              start_leave_direction = np.eye(3)[2],
                              end_approach_direction = np.eye(3)[0],
                              end_leave_directon = -np.eye(3)[0],
                              distance = 0.1,
                              approach_jawwidth=None,
                              depart_jawwidth=None,
                              ad_granularity=.007,
                              use_rrt=True,
                              obstacle_list=[],
                              use_incremental=False)
    base.run()
    # start_jnt_lft = np.array([2.6246, 0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0])
    # # jnt1 = np.array([0.72179874, 0.03410257, 2.42201605, 1.25843843, 2.55565332, 2.25649352])
    # # [0.72179874 0.03410257 2.42201605 1.25843843 2.55565332 2.25649352]
    # start_jnt_rgt= np.array([0.230893266889286, 0.1740404736994836, 0.15525519565793824, 0.18783215049444854, 0.18858277167646345, 0.6367832695870834])
    # robot.fk('lft_arm', start_jnt_lft)
    # robot.fk('rgt_arm', start_jnt_rgt)
    # robot.jaw_to("both_hnd", jawwidth=jaw_width)
    # start_posrot = robot.get_gl_tcp('lft_arm')
    # gm.gen_frame(start_posrot[0], start_posrot[1]).attach_to(base)
    #
    # flask_to_jaw = rm.homomat_from_posrot(jaw_center_pos,jaw_center_rotmat)
    # C = np.dot(zero_to_flask,flask_to_jaw)
    # gm.gen_frame(C[:3,3]+np.array([0,0,0.1]),C[:3,:3]).attach_to(base)
    # goal_conf_1 = robot.tracik( C[:3,3]+np.array([0,0,0.1]), C[:3,:3],'lft_arm',seed_jnt_values = start_jnt_lft)
    # print(goal_conf_1)
    #
    # # 第一步：rrtc
    # planner = rrtc.RRTConnect(robot)
    # path = planner.plan(component_name='lft_arm', start_conf=start_jnt_lft, goal_conf=goal_conf_1,
    # obstacle_list=[], ext_dist = 0.1,max_iter=2000,max_time = 15,smoothing_iterations = 100)
    # if path is None:
    #   print("path_len = None")
    #   raise RuntimeError("planning failed, see message above")
    # else:
    #   print("path_len =", len(path))
    #
    # # 第二步：直线
    # cartesian_path1 = np.linspace(C[:3,3]+np.array([0,0,0.1]), C[:3,3], 150)
    # xxx1 = path[-1]
    # path_list1 = []
    # for i in cartesian_path1:
    #     xx1 =robot.tracik(i, C[:3,:3],'lft_arm',seed_jnt_values = xxx1)
    #     path_list1.append(xx1)
    #     xxx1 = xx1
    # print('//')
    # print(path_list1)
    # print('//')
    # path.extend(path_list1)
    # grasp_raw_idx = len(path) - 1
    #
    # # 第三步：直线
    # xxx2 = path[-1]
    # path_list2 = []
    # cartesian_path2 = np.linspace(C[:3,3],C[:3,3]+np.array([0,0,0.1]), 150)
    # for i in cartesian_path2:
    #     xx2 =robot.tracik(i, C[:3,:3],'lft_arm',seed_jnt_values = xxx2)
    #     path_list2.append(xx2)
    #     xxx2 = xx2
    # print('//')
    # print(path_list2)
    # print('//')
    # path.extend(path_list2)
    #
    # # 第四步：rrtc
    # planner1 = rrtc.RRTConnect(robot)
    # # goal_conf1 = np.array([-2.67556629,0.47338647,-1.77672154,0.34513041,1.29542306,-1.23701426 ])
    # goal_conf_2 = np.array([-2.42194811,0.05122271,-1.79606538,0.76977166,1.51386255,-1.36796384])
    # # [0.915262 - 2.34702142 - 1.45678278  1.41750657  1.45841091  1.67550659]
    # path1 = planner1.plan(component_name='lft_arm', start_conf=goal_conf_1, goal_conf=goal_conf_2,
    #                     obstacle_list=[], ext_dist=0.1, max_iter=2000, max_time=15, smoothing_iterations=100)
    # if path1 is None:
    #     print("path1_len = None")
    #     raise RuntimeError("planning failed, see message above")
    # else:
    #     print("path1_len =", len(path1))
    # path.extend(path1)
    #
    # # 第三次直线
    # xxx3 = path[-1]
    # path_list3 = []
    # robot.fk('lft_arm',goal_conf_2)
    # c = robot.get_gl_tcp('lft_arm')
    # print(c[0]+np.array([0.05,0,0]))
    # cartesian_path3 = np.linspace(c[0],c[0]+np.array([0.1,0,0]), 150)
    # for i in cartesian_path3:
    #     xx3 =robot.tracik(i, c[1],'lft_arm',seed_jnt_values = xxx3)
    #     path_list3.append(xx3)
    #     xxx3 = xx3
    # print(xx3)
    # print('//')
    # print(path_list3)
    # print('//')
    # path.extend(path_list3)
    #
    # # 第四次直线
    # xxx4 = path[-1]
    # path_list4 = []
    # cartesian_path4 = np.linspace(c[0]+np.array([0.1,0,0]),c[0]+np.array([-0.1,0,0]), 150)
    # for i in cartesian_path4:
    #     xx4 = robot.tracik(i, c[1], 'lft_arm', seed_jnt_values=xxx4)
    #     path_list4.append(xx4)
    #     xxx4 = xx4
    # print('//')
    # print(path_list4)
    # print('//')
    # path.extend(path_list4)
    #
    # dense_path = []
    # raw2dense = {}
    # for i in range(len(path) - 1):
    #     raw2dense[i] = len(dense_path)
    #     dense_path.extend(planner._extend_conf(path[i], path[i + 1], 0.01))
    # if not dense_path:
    #     dense_path = path
    # raw2dense[len(path) - 1] = len(dense_path) - 1
    # grasp_idx = raw2dense[grasp_raw_idx]
    # print("dense_path_len =", len(dense_path), "grasp_idx =", grasp_idx)
    #
    # anim_state = {'t0': time.time(), 'idx': -1, 'holding': False,
    #               'meshmodel': robot.gen_meshmodel()}
    # anim_state['meshmodel'].attach_to(base)
    #
    # def update_animation(task):
    #     idx = int((time.time() - anim_state['t0']) / 0.01)
    #     if idx >= len(dense_path):
    #         idx = len(dense_path) - 1
    #     if idx != anim_state['idx']:
    #         anim_state['idx'] = idx
    #         robot.fk('lft_arm', dense_path[idx])
    #         if idx >= grasp_idx and not anim_state['holding']:
    #             robot.jaw_to("lft_hnd", jawwidth=jaw_width)
    #             flask_cm.detach()
    #             robot.hold("lft_hnd", flask_cm, jawwidth=jaw_width)
    #             anim_state['holding'] = True
    #             print("grasped at idx", idx)
    #         anim_state['meshmodel'].detach()
    #         anim_state['meshmodel'] = robot.gen_meshmodel()
    #         anim_state['meshmodel'].attach_to(base)
    #     return task.cont
    # base.taskMgr.add(update_animation, "update_animation")

    
    seed = jnt1
    for i in cartesian_path:
        q = robot.trac_ik("lft_arm", i, real_tgr_rotmat, seed_jnt_values=seed)
        if q is None:
            print("逆解失败，跳过这个点")
            continue
        jnt_path.append(q)
        seed = q
    print(f"路径总长 {len(jnt_path)} 个关节角节点")

    base.run()