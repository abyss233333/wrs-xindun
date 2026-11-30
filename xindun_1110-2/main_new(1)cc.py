import math
import os
import sys

_SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_DIR = os.path.abspath(os.path.join(_SCENE_DIR, "..", ".."))
for _import_dir in (_SCENE_DIR, _REPO_DIR):
    if _import_dir not in sys.path:
        sys.path.insert(0, _import_dir)

import numpy as np
import grasping.planning.antipodal as gpa
import modeling.collision_model as cm
import modeling.geometric_model as gm
import motion.probabilistic.rrt_connect as rrtc
import visualization.panda.world as wd
from robot_sim.robots.i5.i5_dual_427 import I5Dual
import basis.robot_math as rm


SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
OBJECT_DIR = os.path.join(SCENE_DIR, "objects")
PICKLE_DIR = os.path.join(SCENE_DIR, "pickle")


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


if __name__ == '__main__':
    base = wd.World(cam_pos=[-2, 4, 1.5], lookat_pos=[0, 0, 0])
    gm.gen_frame(length=1).attach_to(base)
    i5 = I5Dual()

    rgt_start = np.array([-0.70687932, -0.28622089, -2.3381843, -0.90192553, -2.56188762, -6.1588563+math.pi*2])
    lft_start = np.array([-5.57630884+math.pi*2, -5.99696722+math.pi*2, -3.9449993+math.pi*2, -5.38125836+math.pi*2, -3.721296+math.pi*2, -0.12433301])


    i5.fk('rgt_arm', rgt_start)

    # =====================================放置物体==========================================
    table = put_object("table", np.array([1.8, 0, -0.01]), rm.rotmat_from_axangle([0, 0, 1], math.pi/2),
                       color=[.35, .35, .35, 1], attach_to=base)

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
    cf_list = gpa.load_pickle_file('box', './pickle', 'PGIA140_culture_flask.pickle')
    T_jaw_cf = make_homo(cf_list[0][1], cf_list[0][2])   # 夹爪中心 → 物体

    cf_pos, cf_pre_pos = np.array([.6, .3, -.06]), np.array([.6, .3, .0])
    cf_rot = rm.rotmat_from_axangle([0, 0, 1], math.pi)
    # Experimental grasp offset: move the TCP along world Z at the bottle's
    # original pose, without moving the bottle itself.  The adjusted grasp
    # transform follows the bottle when it is rotated later in the process.
    grasp_z_offset = float(os.environ.get("WRS_GRASP_Z_OFFSET_M", "0"))
    if not np.isfinite(grasp_z_offset) or abs(grasp_z_offset) > 0.05:
        raise ValueError("WRS_GRASP_Z_OFFSET_M must be finite and within +/-0.05 m")
    T_jaw_cf[:3, 3] += cf_rot.T @ np.array([0., 0., grasp_z_offset])
    culture_flask = put_object("culture_flask", cf_pos, cf_rot,
                               color=np.array([0.90, 0.75, 0.35, 1.0]), attach_to=base)

    T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    config_1_lft_1 = None
    for _attempt in range(3):
        config_1_lft_1 = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
                                   tgt_rotmat=T_jaw_wo_1[:3, :3],
                                   component_name='lft_arm',
                                   solver_type="Distance",
                                   seed_jnt_values=lft_start)
        if config_1_lft_1 is not None:
            break
    if config_1_lft_1 is None:
        raise RuntimeError("左臂预抓取位姿逆运动学无解：请检查目标位姿、机器人模型及关节范围。")
    i5.fk('lft_arm', config_1_lft_1)
    print(config_1_lft_1)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()

    # ============================左臂抓住培养瓶============================
    T_cf_wo_2 = make_homo(cf_pos, cf_rot)
    T_jaw_wo_2 = T_cf_wo_2 @ T_jaw_cf
    config_1_lft_2 = i5.tracik(tgt_pos=T_jaw_wo_2[:3, 3],
                               tgt_rotmat=T_jaw_wo_2[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_1)
    i5.fk('lft_arm', config_1_lft_2)
    i5.hold('lft_arm', culture_flask, cf_list[0][0])
    # i5.gen_meshmodel().attach_to(base)
    # base.run()



    T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    config_1_lft_2_extra = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
                               tgt_rotmat=T_jaw_wo_1[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                                     seed_jnt_values=config_1_lft_2)
    i5.fk('lft_arm', config_1_lft_2_extra)



    # ============================左臂靠近到开瓶机============================
    bottle_openers = [
        put_object("bottle_openning", np.array([.85, .215, 0]),
                   rm.rotmat_from_axangle([0, 0, 1], math.pi/2), color=[.35, .35, .35, 1], attach_to=base),
        put_object("bottle_openning", np.array([0.85, -.035, 0.0]),
                   rm.rotmat_from_axangle([0, 0, 1], math.pi/2), color=[.35, .35, .35, 1], attach_to=base),
        put_object("bottle_openning", np.array([0.85, -0.285, 0.0]),
                   rm.rotmat_from_axangle([0, 0, 1], math.pi/2), color=[.35, .35, .35, 1], attach_to=base),
    ]
    T_cf_wo_3 = make_homo(np.array([.8, .2, .20]),
                          np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))


    T_jaw_wo_3 = T_cf_wo_3 @ T_jaw_cf
    config_1_lft_3 = i5.tracik(tgt_pos=T_jaw_wo_3[:3, 3],
                               tgt_rotmat=T_jaw_wo_3[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_2)
    i5.fk('lft_arm', config_1_lft_3)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()

    # ============================左臂到开瓶机开瓶============================
    T_cf_wo_4 = make_homo(np.array([.8, .2, .25]),
                          np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    T_jaw_wo_4 = T_cf_wo_4 @ T_jaw_cf
    config_1_lft_4 = i5.tracik(tgt_pos=T_jaw_wo_4[:3, 3],
                               tgt_rotmat=T_jaw_wo_4[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_3)
    i5.fk('lft_arm', config_1_lft_4)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()



    # T_cf_wo_3 = make_homo(np.array([.8, .2, .15]),
    #                       rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2))

    T_cf_wo_3 = make_homo(np.array([.8, .2, .20]),
                          np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    T_jaw_wo_3 = T_cf_wo_3 @ T_jaw_cf
    config_1_lft_4_extra = i5.tracik(tgt_pos=T_jaw_wo_3[:3, 3],
                               tgt_rotmat=T_jaw_wo_3[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_2)
    i5.fk('lft_arm', config_1_lft_4_extra)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()


    # ============================左臂把培养瓶移动到合适的位置============================
    T_cf_wo_5 = make_homo(np.array([.6, .0, .2]),
                          rm.rotmat_from_axangle([0, 0, 1], math.pi))


    T_jaw_wo_5 = T_cf_wo_5 @ T_jaw_cf
    config_1_lft_5 = i5.tracik(tgt_pos=T_jaw_wo_5[:3, 3],
                               tgt_rotmat=T_jaw_wo_5[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_4_extra)
    i5.fk('lft_arm', config_1_lft_5)
    print(config_1_lft_5)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()




########ccccc





    # ============================右臂把移液枪移到培养瓶处取废液============================
    # T_cf_wo_7 = make_homo(np.array([.628, -.18, .34]), np.eye(3))
    # T_jaw_wo_7 = T_cf_wo_7 @ T_jaw_cf
    # config_1_lft_7 = i5.tracik(tgt_pos=T_jaw_wo_7[:3, 3],
    #                            tgt_rotmat=T_jaw_wo_7[:3, :3],
    #                            component_name='rgt_arm',
    #                            solver_type="Distance",
    #                            seed_jnt_values=i5.rgt_arm.get_jnt_values())
    # i5.fk('rgt_arm', config_1_lft_7)
    pos77 = np.array([ 0.5       , -0.17603508-0.05*math.cos(math.pi/18*2),  0.25247232+0.05*math.sin(math.pi/18*2)])
    rotmat77 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
       [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
       [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]),rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    # gm.gen_frame(pos77, rotmat77, 1).attach_to(base)
    xxxxxr = np.array([-1.35739975, -0.41230409, -1.95445237,-0.27639284, -1.06731817, -0.56475339])
    config_1_lft_7 = i5.tracik(tgt_pos=pos77,
                               tgt_rotmat=rotmat77,
                               component_name='rgt_arm',
                               solver_type="Distance",
                               seed_jnt_values=xxxxxr)




    i5.fk('rgt_arm', config_1_lft_7)

    # print(i5.get_gl_tcp('rgt_arm'))
    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()


    pos88 = np.array([ 0.5       , -0.17603508,  0.25247232])
    rotmat88 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
       [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
       [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]),rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_8 = i5.tracik(tgt_pos=pos88,
                               tgt_rotmat=rotmat88,
                               component_name='rgt_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_7)
    i5.fk('rgt_arm', config_1_lft_8)

    i5.gen_meshmodel(rgba=[1, 0, 0, 1]).attach_to(base)
    base.run()


    pos99 = np.array([ 0.5       , -0.17603508-0.05*math.cos(math.pi/18*2),  0.25247232+0.05*math.sin(math.pi/18*2)])
    rotmat99 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
       [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
       [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]),rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))

    config_1_lft_9 = i5.tracik(tgt_pos=pos99,
                               tgt_rotmat=rotmat99,
                               component_name='rgt_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_8)
    i5.fk('rgt_arm', config_1_lft_9)
    print(config_1_lft_9)
    i5.gen_meshmodel().attach_to(base)
    base.run()




    pos1010 = np.array([ 0.51199956, -0.27600033,  0.283     ])
    rotmat1010 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08,  1.53146318e-07],
       [-5.10702430e-08,  1.00000000e+00, -2.15828124e-07],
       [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_10 = i5.tracik(tgt_pos=pos1010,
                                tgt_rotmat=rotmat1010,
                                component_name='rgt_arm',
                                solver_type="Distance",
                                seed_jnt_values=np.array([-1.0623905,  -0.35759657, -2.56458994, -1.83039921, -2.19300138, -0.60797279]))
    i5.fk('rgt_arm', config_1_lft_10)

    i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()

    pos1111 = np.array([ 0.51199956, -0.27600033,  0.183     ])
    rotmat1111 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08,  1.53146318e-07],
       [-5.10702430e-08,  1.00000000e+00, -2.15828124e-07],
       [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_11 = i5.tracik(tgt_pos=pos1111,
                                tgt_rotmat=rotmat1111,
                                component_name='rgt_arm',
                                solver_type="Distance",
                                seed_jnt_values=np.array([-1.0623905,  -0.35759657, -2.56458994, -1.83039921, -2.19300138, -0.60797279]))
    print(config_1_lft_11)
    i5.fk('rgt_arm', config_1_lft_11)
    i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    base.run()


    pos1212 = np.array([ 0.51199956, -0.27600033,  0.283     ])
    rot1212 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08, 1.53146318e-07],
              [-5.10702430e-08, 1.00000000e+00, -2.15828124e-07],
              [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_12 = i5.tracik(tgt_pos=pos1212,
                                tgt_rotmat=rot1212,
                                component_name='rgt_arm',
                                solver_type="Distance",
                                seed_jnt_values=config_1_lft_11)
    i5.fk('rgt_arm', config_1_lft_12)
    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()


    pos1313 = np.array([ 0.51199956, -0.37600033,  0.283     ])
    rot1313 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08, 1.53146318e-07],
              [-5.10702430e-08, 1.00000000e+00, -2.15828124e-07],
              [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_13 = i5.tracik(tgt_pos=pos1313,
                                tgt_rotmat=rot1313,
                                component_name='rgt_arm',
                                solver_type="Distance",
                                seed_jnt_values=config_1_lft_12)
    i5.fk('rgt_arm', config_1_lft_13)
    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()


    pos1414 = np.array([ 0.51199956, -0.37600033,  0.183     ])
    rot1414 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08, 1.53146318e-07],
              [-5.10702430e-08, 1.00000000e+00, -2.15828124e-07],
              [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_14 = i5.tracik(tgt_pos=pos1414,
                                tgt_rotmat=rot1414,
                                component_name='rgt_arm',
                                solver_type="Distance",
                                seed_jnt_values=config_1_lft_13)
    i5.fk('rgt_arm', config_1_lft_14)



    pos1515 = np.array([ 0.51199956, -0.37600033,  0.283     ])
    rot1515 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08, 1.53146318e-07],
              [-5.10702430e-08, 1.00000000e+00, -2.15828124e-07],
              [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_15 = i5.tracik(tgt_pos=pos1515,
                                tgt_rotmat=rot1515,
                                component_name='rgt_arm',
                                solver_type="Distance",
                                seed_jnt_values=config_1_lft_14)
    i5.fk('rgt_arm', config_1_lft_15)
    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()

    pos1616 = np.array([ 0.5       , -0.17603508-0.05*math.cos(math.pi/18*2),  0.25247232+0.05*math.sin(math.pi/18*2)])
    rotmat1616 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
       [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
       [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_16 = i5.tracik(tgt_pos=pos1616,
                               tgt_rotmat=rotmat1616,
                               component_name='rgt_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_15)


    i5.fk('rgt_arm', config_1_lft_16)
    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()




    pos1717 = np.array([ 0.5       , -0.17603508,  0.25247232])
    rotmat1717 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
       [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
       [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_17 = i5.tracik(tgt_pos=pos1717,
                               tgt_rotmat=rotmat1717,
                               component_name='rgt_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_16)
    i5.fk('rgt_arm', config_1_lft_17)
    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()





    pos1818 = np.array([ 0.5       , -0.17603508-0.05*math.cos(math.pi/18*2),  0.25247232+0.05*math.sin(math.pi/18*2)])
    rotmat1818 = np.dot(np.array([[-1.00000000e+00,  1.21936308e-08,  2.68852327e-08],
       [ 2.94343220e-08,  3.42020136e-01,  9.39692623e-01],
       [ 2.26297397e-09,  9.39692623e-01, -3.42020136e-01]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_18 = i5.tracik(tgt_pos=pos1818,
                               tgt_rotmat=rotmat1818,
                               component_name='rgt_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_17)


    i5.fk('rgt_arm', config_1_lft_18)


    pos1919 = np.array([ 0.51199956, -0.27600033,  0.283     ])
    rotmat1919 = np.dot(np.array([[-1.00000000e+00, -5.10702099e-08,  1.53146318e-07],
       [-5.10702430e-08,  1.00000000e+00, -2.15828124e-07],
       [-1.53146307e-07, -2.15828132e-07, -1.00000000e+00]]), rm.rotmat_from_axangle([0, 1, 0], -math.pi/180*20))
    config_1_lft_19 = i5.tracik(tgt_pos=pos1919,
                                tgt_rotmat=rotmat1919,
                                component_name='rgt_arm',
                                solver_type="Distance",
                                seed_jnt_values=np.array([-1.0623905,  -0.35759657, -2.56458994, -1.83039921, -2.19300138, -0.60797279]))
    i5.fk('rgt_arm', config_1_lft_19)
    i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    base.run()


    T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    config_1_lft_20 = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
                               tgt_rotmat=T_jaw_wo_1[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=np.array([ 1.08049462,  0.16419302,  2.12082236,  1.1847064,   2.34234584, -1.21176968]))
    i5.fk('lft_arm', config_1_lft_20)
    i5.gen_meshmodel().attach_to(base)
    # base.run()


    T_cf_wo_2 = make_homo(cf_pos, cf_rot)
    T_jaw_wo_2 = T_cf_wo_2 @ T_jaw_cf
    config_1_lft_21 = i5.tracik(tgt_pos=T_jaw_wo_2[:3, 3],
                               tgt_rotmat=T_jaw_wo_2[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_20)
    i5.fk('lft_arm', config_1_lft_21)

    # i5.gen_meshmodel(rgba=[0, 1, 0, 1]).attach_to(base)
    # base.run()


    T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    config_1_lft_22 = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
                               tgt_rotmat=T_jaw_wo_1[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_21)
    i5.fk('lft_arm', config_1_lft_22)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()


    T_cf_wo_2 = make_homo(cf_pos, cf_rot)
    T_jaw_wo_2 = T_cf_wo_2 @ T_jaw_cf
    config_1_lft_23 = i5.tracik(tgt_pos=T_jaw_wo_2[:3, 3],
                               tgt_rotmat=T_jaw_wo_2[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_22)
    i5.fk('lft_arm', config_1_lft_23)

    T_cf_wo_1 = make_homo(cf_pre_pos, cf_rot)    # 物体 → 世界
    T_jaw_wo_1 = T_cf_wo_1 @ T_jaw_cf            # 夹爪中心 → 世界，物体 → 世界 @ 夹爪 → 物体
    config_1_lft_24 = i5.tracik(tgt_pos=T_jaw_wo_1[:3, 3],
                               tgt_rotmat=T_jaw_wo_1[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_23)
    i5.fk('lft_arm', config_1_lft_24)



    T_cf_wo_3 = make_homo(np.array([.8, .2, .20]),
                          np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    T_jaw_wo_3 = T_cf_wo_3 @ T_jaw_cf
    config_1_lft_25 = i5.tracik(tgt_pos=T_jaw_wo_3[:3, 3],
                               tgt_rotmat=T_jaw_wo_3[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_24)
    i5.fk('lft_arm', config_1_lft_25)


    T_cf_wo_4 = make_homo(np.array([.8, .2, .25]),
                          np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    T_jaw_wo_4 = T_cf_wo_4 @ T_jaw_cf
    config_1_lft_26 = i5.tracik(tgt_pos=T_jaw_wo_4[:3, 3],
                               tgt_rotmat=T_jaw_wo_4[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_25)
    i5.fk('lft_arm', config_1_lft_26)
    # i5.gen_meshmodel().attach_to(base)
    # base.run()

    T_cf_wo_3 = make_homo(np.array([.8, .2, .20]),
                          np.dot(rm.rotmat_from_axangle([0, 0, 1], math.pi) @ rm.rotmat_from_axangle([1, 0, 0], math.pi/2),rm.rotmat_from_axangle([0, 1, 0], math.pi/2)))
    T_jaw_wo_3 = T_cf_wo_3 @ T_jaw_cf
    config_1_lft_27 = i5.tracik(tgt_pos=T_jaw_wo_3[:3, 3],
                               tgt_rotmat=T_jaw_wo_3[:3, :3],
                               component_name='lft_arm',
                               solver_type="Distance",
                               seed_jnt_values=config_1_lft_26)
    i5.fk('lft_arm', config_1_lft_27)

















##########ccccc
