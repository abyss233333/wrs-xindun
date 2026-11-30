import os
import math
import numpy as np
import basis.robot_math as rm
import robot_sim._kinematics.jlchain as jl
import robot_sim.manipulators.manipulator_interface as mi
import modeling.collision_model as cm

class RIZON4(mi.ManipulatorInterface):
    def __init__(self, pos=np.zeros(3), rotmat=np.eye(3), homeconf=np.zeros(7), name='rizon4', enable_cc=True):
        super().__init__(pos=pos, rotmat=rotmat, name=name)
        this_dir, this_filename = os.path.split(__file__)
        self.jlc = jl.JLChain(pos=pos, rotmat=rotmat, homeconf=homeconf, name=name)

        # joint1
        self.jlc.jnts[1]['loc_pos'] = np.array([0.0, 0.0, 0.155])
        self.jlc.jnts[1]['loc_rotmat'] = rm.rotmat_from_euler(ai=0.0, aj=0.0, ak=3.141592653589793)
        self.jlc.jnts[1]['loc_motionax'] = np.array([0, 0, 1])  # 默认轴

        # joint2
        self.jlc.jnts[2]['loc_pos'] = np.array([0.0, 0.03, 0.21])
        self.jlc.jnts[2]['loc_rotmat'] = rm.rotmat_from_euler(ai=0.0, aj=0.0, ak=0.0)
        self.jlc.jnts[2]['loc_motionax'] = np.array([0, 1, 0])  # YAML 指定轴

        # joint3
        self.jlc.jnts[3]['loc_pos'] = np.array([0.0, 0.035, 0.205])
        self.jlc.jnts[3]['loc_rotmat'] = rm.rotmat_from_euler(ai=0.0, aj=0.0, ak=0.0)
        self.jlc.jnts[3]['loc_motionax'] = np.array([0, 0, 1])  # 默认轴

        # joint4
        self.jlc.jnts[4]['loc_pos'] = np.array([-0.02, -0.03, 0.19])
        self.jlc.jnts[4]['loc_rotmat'] = rm.rotmat_from_euler(ai=0.0, aj=0.0, ak=3.141592653589793)
        self.jlc.jnts[4]['loc_motionax'] = np.array([0, 1, 0])  # YAML 指定轴

        # joint5
        self.jlc.jnts[5]['loc_pos'] = np.array([-0.02, 0.025, 0.195])
        self.jlc.jnts[5]['loc_rotmat'] = rm.rotmat_from_euler(ai=0.0, aj=0.0, ak=3.141592653589793)
        self.jlc.jnts[5]['loc_motionax'] = np.array([0, 0, 1])  # 默认轴

        # joint6
        self.jlc.jnts[6]['loc_pos'] = np.array([0.0, 0.03, 0.19])
        self.jlc.jnts[6]['loc_rotmat'] = rm.rotmat_from_euler(ai=0.0, aj=0.0, ak=0.0)
        self.jlc.jnts[6]['loc_motionax'] = np.array([0, 1, 0])  # YAML 指定轴

        # joint7
        self.jlc.jnts[7]['loc_pos'] = np.array([-0.015, 0.073, 0.11])
        self.jlc.jnts[7]['loc_rotmat'] = rm.rotmat_from_euler(ai=0.0, aj=-1.5707963267948966, ak=0.0)  # pitch = -pi/2
        self.jlc.jnts[7]['loc_motionax'] = np.array([0, 0, 1])  # 默认轴

        # (可选) 如果需要处理 link7_to_flange，可以在 jnts[8] 里加一个固定关节
        # 但在 WRS 里，通常只要把末端执行器直接挂载到 jnts[7] 的坐标系即可
        # self.jlc.jnts[8]['loc_pos'] = np.array([0.0, 0.0, 0.081])
        # self.jlc.jnts[8]['loc_rotmat'] = rm.rotmat_from_euler(ai=0.0, aj=0.0, ak=3.141592653589793)

        # links
        self.jlc.lnks[0]['name'] = "base"
        self.jlc.lnks[0]['loc_pos'] = np.zeros(3)
        self.jlc.lnks[0]['com'] = np.array([0.0, -0.0008, 0.0883])  # 来自 YAML origin
        self.jlc.lnks[0]['mass'] = 3.863
        self.jlc.lnks[0]['mesh_file'] = os.path.join(this_dir, "meshes", "link0_visual.stl")
        self.jlc.lnks[0]['rgba'] = [0.22, 0.22, 0.22, 1]

        # lnks[1] -> 肩部 (link1)
        self.jlc.lnks[1]['name'] = "shoulder"
        self.jlc.lnks[1]['loc_pos'] = np.zeros(3)
        self.jlc.lnks[1]['com'] = np.array([0.0002, 0.004, 0.1451])
        self.jlc.lnks[1]['mass'] = 3.85
        self.jlc.lnks[1]['mesh_file'] = os.path.join(this_dir, "meshes", "link1_visual.stl")
        self.jlc.lnks[1]['rgba'] = [0.22, 0.22, 0.22, 1]

        # lnks[2] -> 大臂 (link2)
        self.jlc.lnks[2]['name'] = "upperarm"
        self.jlc.lnks[2]['loc_pos'] = np.zeros(3)
        self.jlc.lnks[2]['com'] = np.array([0.0, 0.0356, 0.0946])
        self.jlc.lnks[2]['mass'] = 2.904
        self.jlc.lnks[2]['mesh_file'] = os.path.join(this_dir, "meshes", "link2_visual.stl")
        self.jlc.lnks[2]['rgba'] = [0.22, 0.22, 0.22, 1]

        # lnks[3] -> 小臂 (link3)
        self.jlc.lnks[3]['name'] = "forearm"
        self.jlc.lnks[3]['loc_pos'] = np.zeros(3)
        self.jlc.lnks[3]['com'] = np.array([-0.0123, -0.0021, 0.1368])
        self.jlc.lnks[3]['mass'] = 2.381
        self.jlc.lnks[3]['mesh_file'] = os.path.join(this_dir, "meshes", "link3_visual.stl")
        self.jlc.lnks[3]['rgba'] = [0.22, 0.22, 0.22, 1]

        # lnks[4] -> 腕部1 (link4)
        self.jlc.lnks[4]['name'] = "wrist1"
        self.jlc.lnks[4]['loc_pos'] = np.zeros(3)
        self.jlc.lnks[4]['com'] = np.array([-0.0129, 0.0309, 0.1047])
        self.jlc.lnks[4]['mass'] = 2.381
        self.jlc.lnks[4]['mesh_file'] = os.path.join(this_dir, "meshes", "link4_visual.stl")
        self.jlc.lnks[4]['rgba'] = [0.7, 0.7, 0.7, 1]

        # lnks[5] -> 腕部2 (link5)
        self.jlc.lnks[5]['name'] = "wrist2"
        self.jlc.lnks[5]['loc_pos'] = np.zeros(3)
        self.jlc.lnks[5]['com'] = np.array([0.0003, 0.0024, 0.1365])
        self.jlc.lnks[5]['mass'] = 2.336
        self.jlc.lnks[5]['mesh_file'] = os.path.join(this_dir, "meshes", "link5_visual.stl")
        self.jlc.lnks[5]['rgba'] = [0.7, 0.7, 0.7, 1]

        # lnks[6] -> 腕部3 (link6)
        self.jlc.lnks[6]['name'] = "wrist3"
        self.jlc.lnks[6]['loc_pos'] = np.zeros(3)
        self.jlc.lnks[6]['com'] = np.array([0.0193, 0.0595, 0.0726])
        self.jlc.lnks[6]['mass'] = 2.251
        self.jlc.lnks[6]['mesh_file'] = os.path.join(this_dir, "meshes", "link6_visual.stl")
        self.jlc.lnks[6]['rgba'] = [0.7, 0.7, 0.7, 1]

        # lnks[7] -> 末端法兰 (link7)
        self.jlc.lnks[7]['name'] = "flange"
        self.jlc.lnks[7]['loc_pos'] = np.zeros(3)
        self.jlc.lnks[7]['com'] = np.array([0.0003, 0.0008, 0.025])
        self.jlc.lnks[7]['mass'] = 0.774
        self.jlc.lnks[7]['mesh_file'] = os.path.join(this_dir, "meshes", "link7_visual.stl")
        self.jlc.lnks[7]['rgba'] = [0.7, 0.7, 0.7, 1]
        self.jlc.reinitialize()

        self.init_jnts = np.array([0,0,0,0,0,0,0])
        # self.logo_02 = jl.JLChain(pos=self.jlc.jnts[4]['gl_posq'],
        #                           rotmat=self.jlc.jnts[4]['gl_rotmatq'],
        #                           homeconf=np.zeros(0),
        #                           name='logo_02')
        # self.logo_02.lnks[0]['collision_model'] = cm.CollisionModel(
        #     os.path.join(this_dir, "meshes", "logo_02.stl"))
        # self.logo_02.lnks[0]['rgba'] = [1, 0, 0, 1]
        # self.logo_02.gen_meshmodel().attach_to(base)
        # self.logo_02.reinitialize()

        # collision checker
        if enable_cc:
            self.enable_cc()

    def enable_cc(self):
        super().enable_cc()
        # 1. 把 Rizon4 的所有连杆加入碰撞检测列表 (0 到 7)
        self.cc.add_cdlnks(self.jlc, [0, 1, 2, 3, 4, 5, 6, 7])

        # 2. 设置活跃的碰撞连杆 (所有连杆)
        activelist = [self.jlc.lnks[0],
                      self.jlc.lnks[1],
                      self.jlc.lnks[2],
                      self.jlc.lnks[3],
                      self.jlc.lnks[4],
                      self.jlc.lnks[5],
                      self.jlc.lnks[6],
                      self.jlc.lnks[7]]
        self.cc.set_active_cdlnks(activelist)

        # 3. 配置碰撞对 (极其关键！这里避开了相邻的连杆)
        # 基座 (link0) 可能撞到：小臂(link2)、腕部1(4)、腕部2(5)、腕部3(6)、法兰(7)
        # 忽略 link1 (因为 link0 和 link1 是直接连着的)
        self.cc.set_cdpair([self.jlc.lnks[0]],
                           [self.jlc.lnks[2], self.jlc.lnks[4], self.jlc.lnks[5], self.jlc.lnks[6], self.jlc.lnks[7]])

        # 肩部 (link1) 可能撞到：腕部1(4)、腕部2(5)、腕部3(6)、法兰(7)
        # 忽略 link0, link2 (直接相邻)
        self.cc.set_cdpair([self.jlc.lnks[1]],
                           [self.jlc.lnks[4], self.jlc.lnks[5], self.jlc.lnks[6], self.jlc.lnks[7]])

        # 大臂 (link2) 可能撞到：腕部2(5)、腕部3(6)、法兰(7)
        # 忽略 link1, link3 (直接相邻)
        self.cc.set_cdpair([self.jlc.lnks[2]],
                           [self.jlc.lnks[5], self.jlc.lnks[6], self.jlc.lnks[7]])

        # 小臂 (link3) 可能撞到：腕部3(6)、法兰(7)
        # 忽略 link2, link4 (直接相邻)
        self.cc.set_cdpair([self.jlc.lnks[3]],
                           [self.jlc.lnks[6], self.jlc.lnks[7]])

        # 腕部1 (link4) 可能撞到：法兰(7)
        # 忽略 link3, link5 (直接相邻)
        self.cc.set_cdpair([self.jlc.lnks[4]],
                           [self.jlc.lnks[7]])

if __name__ == '__main__':
    import time
    import visualization.panda.world as wd
    import modeling.geometric_model as gm

    base = wd.World(cam_pos=[2.5, 0, 1.5], lookat_pos=[0, 0, 0.5])
    gm.gen_frame().attach_to(base)
    this_dir, this_filename = os.path.split(__file__)
    # link0 = cm.CollisionModel(os.path.join(this_dir, "meshes", "link0.stl"))
    # link0.attach_to(base)
    manipulator_instance = RIZON4(enable_cc=True)
    manipulator_meshmodel = manipulator_instance.gen_meshmodel()
    manipulator_meshmodel.attach_to(base)
    # manipulator_meshmodel.show_cdprimit()
    manipulator_instance.gen_stickmodel(toggle_jntscs=True).attach_to(base)
    base.run()