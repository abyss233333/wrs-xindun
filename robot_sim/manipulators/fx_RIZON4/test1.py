import os
import math
import numpy as np
import basis.robot_math as rm
import robot_sim._kinematics.jlchain as jl
import robot_sim.manipulators.manipulator_interface as mi
import modeling.collision_model as cm
import time
import visualization.panda.world as wd
import modeling.geometric_model as gm

base = wd.World(cam_pos=[2.5, 0, 1.5], lookat_pos=[0, 0, 0.5])
gm.gen_frame().attach_to(base)
this_dir, this_filename = os.path.split(__file__)
link0 = cm.CollisionModel(os.path.join(this_dir, "meshes", "link0.stl"))
link0.attach_to(base)
# oldromat = link0.get_rotmat()
# oldpos = link0.get_pos()
# print(oldromat)
# print(oldpos)
# link0.set_pos(np.array([0.1, 0.1, 0.1]))
# link0.set_rotmat(rm.rotmat_from_euler(-math.pi/2, 0, 0))
pos = [0.1, 0.1, 0.1]
rot = rm.rotmat_from_axangle(np.array([1, 0, 0]),-math.pi/2)
trans = rm.homomat_from_posrot(pos,rot)
link0.set_pos(trans[:3,3])
link0.set_rotmat(trans[:3,:3])
current_pos = np.array([0.1, 0.1, 0.1] ,dtype = np.float64)
velocity = np.array(object=[0.0, 0.01, 0.0], dtype=np.float64)
def update_link0_position(task):
    global current_pos
    current_pos += velocity
    if current_pos[1] > 0.5 or current_pos[1] < 0.01:
        velocity[1] = -velocity[1]
    link0.set_pos(current_pos)
    return task.cont
base.taskMgr.add(update_link0_position, "update_link0_position")
base.run()