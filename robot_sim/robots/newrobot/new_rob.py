import os
import math
import numpy as np
import visualization.panda.world as wd
import modeling.geometric_model as gm
import modeling.collision_model as cm
import trimesh
import robot_sim.manipulators.fx_RIZON4.RIZON4 as rbt
# 从你的机械臂模块导入 RIZON4
import robot_sim.robots.RIZON4.Rizon4 as new_rob


if __name__ == '__main__':
    base = wd.World(cam_pos=[2, 2, 1.5], lookat_pos=[0.4, 0, 0.3])
    gm.gen_frame().attach_to(base)

    robot_s = new_rob.RIZON4(enable_cc=True)
    robot_s.hnd.jaw_to(.06)

    # ============ 生成小方块 STL ============
    this_dir, this_filename = os.path.split(__file__)
    box_stl_path = os.path.join(this_dir, "small_box.stl")
    if not os.path.exists(box_stl_path):
        mesh = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
        mesh.export(box_stl_path)
    object_box = cm.CollisionModel(box_stl_path)
    object_box.set_rgba([0.9, 0.2, 0.2, 1])
    object_box.set_pos(np.array([0.5, 0.0,0.0]))
    object_box.attach_to(base)
    abcxxx = np.array([0, 0, 0, math.pi / 2, 0, 0, 0])
    robot_s.fk('arm', abcxxx)
    robot_s.gen_meshmodel().attach_to(base)
    # robot_s.show_cdprimit()
    base.run()
