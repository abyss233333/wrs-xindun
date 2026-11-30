import os
import math
import numpy as np
import visualization.panda.world as wd
import modeling.geometric_model as gm
import modeling.collision_model as cm
import trimesh
import robot_sim.manipulators.fx_RIZON4.RIZON4 as rbt
import basis.robot_math as rm
import robot_sim.end_effectors.gripper.ag160_95.ag160 as hnd

def jaw_center_to_base(newpos, newrot, gripper):
    grriper.fix_to(np.array([0,0,0]), np.eye(3))
    A = rm.homomat_from_posrot(pos=newpos, rot=newrot)
    JC = rm.homomat_from_posrot(pos=gripper.get_jaw_center_pos(),
                                rot=gripper.get_jaw_center_rotmat())
    B = A @ np.linalg.inv(JC)
    return A, B


if __name__ == '__main__':
     base = wd.World(cam_pos=[2, 2, 1.5], lookat_pos=[0.4, 0, 0.3])
     gm.gen_frame().attach_to(base)

     this_dir, this_filename = os.path.split(__file__)
     box_stl_path = os.path.join(this_dir, "small_box.stl")
     object_box = cm.CollisionModel(box_stl_path)
     object_box.set_pos(np.array([0.0, 0.0,0.0]))

     newpos = np.array([0.01, 0.01, 0.01])
     for i in range(16):
          newrot = rm.rotmat_from_euler(0, (i+1)*2*math.pi/16, 0)
          gm.gen_frame(pos=newpos, rotmat=newrot).attach_to(base)
          grriper =hnd.Ag160(enable_cc=True)
          print(grriper.get_jaw_center_pos())
          print(grriper.get_jaw_center_rotmat())
          gm.gen_frame(pos=grriper.get_jaw_center_pos(),rotmat=grriper.get_jaw_center_rotmat()).attach_to(base)
          A, B = jaw_center_to_base(newpos, newrot, grriper)
          rot_B = B[:3, :3]
          pos_B = B[:3, 3]
          gm.gen_frame(pos=pos_B,rotmat=rot_B).attach_to(base)
          grriper.fix_to(pos_B,rot_B)
          grriper.gen_meshmodel(rgba=[0,1,0,0.3]).attach_to(base)
          object_box.attach_to(base)
     base.run()


