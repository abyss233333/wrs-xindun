import os
import math
import numpy as np
import modeling.collision_model as cm
import modeling.model_collection as mc
import robot_sim._kinematics.jlchain as jl
import robot_sim.manipulators.i5.i5 as rbt
# import robot_sim.end_effectors.gripper.robotiq140.robotiq140 as hnd
# import robot_sim.end_effectors.gripper.ag145.ag145 as hnd
import robot_sim.end_effectors.gripper.dh76.dh76 as hnd
import robot_sim.robots.robot_interface as ri
from panda3d.core import CollisionNode, CollisionBox, Point3
import motion.probabilistic.rrt_connect as rrtc
import copy
# import robot_sim.manipulators.machinetool.machinetool_gripper as machine
import basis.robot_math as rm


class i5(ri.RobotInterface):

    def __init__(self, pos=np.zeros(3), rotmat=np.eye(3), name="ur5e_conveyorbelt", enable_cc=True):
        super().__init__(pos=pos, rotmat=rotmat, name=name)
        this_dir, this_filename = os.path.split(__file__)

        # base stand1 桌子
        self.base_stand = jl.JLChain(pos=pos,
                                     rotmat=rotmat,
                                     homeconf=np.zeros(0),
                                     name='base_stand')

        self.base_stand.lnks[0]['collision_model'] = cm.CollisionModel(
            os.path.join(this_dir, "meshes", "wholetable.STL"),
            cdprimit_type="box", expand_radius=-0.005,
            userdefined_cdprimitive_fn=self._base_combined_cdnp)  # expand_radius外轮廓往内/外 +/-，可以往内一点点，不然很容易误判碰撞
        self.base_stand.lnks[0]['rgba'] = [.35, .35, .35, 1]
        self.base_stand.reinitialize()

        # basestand2
        self.base_stand2 = jl.JLChain(pos=pos,
                                      rotmat=rotmat,
                                      homeconf=np.zeros(0),
                                      name='base_stand2')

        self.base_stand2.lnks[0]['collision_model'] = cm.CollisionModel(
            os.path.join(this_dir, "meshes", "connect.stl"),  # stl文件
            cdprimit_type="box", expand_radius=-0.005,
            userdefined_cdprimitive_fn=self._base_combined_cdnp)   #-0.005
        self.base_stand2.lnks[0]['rgba'] = [.35, .35, .35, 1]
        self.base_stand2.reinitialize()
        # machine
        # self.machine = machine.MachineTool(pos = pos + np.array([0,-0.7,-0.82]), rotmat=rm.rotmat_from_axangle(np.array([0,0,1]), np.pi), name = 'machine', enable_cc=False)
        # self.machine.door_to(0.99)

        # 少了创建相机

        # arm
        arm_homeconf = np.zeros(6)
        # arm_homeconf[0] = math.pi / 2
        # arm_homeconf[1] = -math.pi * 1 / 3
        # arm_homeconf[2] = math.pi * 1 / 3
        # arm_homeconf[3] = -math.pi * 0 / 2
        # arm_homeconf[4] = -math.pi * 0 / 2
        self.arm = rbt.i5(pos=pos + [0.13747, -0.03748, 0.015],  # 机械臂相对于桌子的位置?有点忘记了。。。
                          rotmat=rm.rotmat_from_euler(0, 0, -math.pi / 2),
                          homeconf=arm_homeconf,
                          name='arm', enable_cc=False)

        # gripper
        self.hnd = hnd.Dh76(pos=self.arm.jnts[-1]['gl_posq'],
                            rotmat=self.arm.jnts[-1]['gl_rotmatq'],
                            name='hnd', enable_cc=False)

        # tool center point
        self.arm.jlc.tcp_jnt_id = -1
        self.arm.jlc.tcp_loc_pos = self.hnd.jaw_center_pos
        self.arm.jlc.tcp_loc_rotmat = self.hnd.jaw_center_rotmat
        # a list of detailed information about objects in hand, see CollisionChecker.add_objinhnd
        self.oih_infos = []
        # collision detection
        if enable_cc:
            self.enable_cc()
        # component map
        self.manipulator_dict['arm'] = self.arm
        self.manipulator_dict['hnd'] = self.arm
        self.hnd_dict['hnd'] = self.hnd
        self.hnd_dict['arm'] = self.hnd

    @staticmethod
    def _base_combined_cdnp(name, radius):
        collision_node = CollisionNode(name)
        collision_primitive_c0 = CollisionBox(Point3(-0.1, 0.0, 0.14 - 0.82),
                                              x=.35 + radius, y=.3 + radius, z=.14 + radius)
        collision_node.addSolid(collision_primitive_c0)
        collision_primitive_c1 = CollisionBox(Point3(0.0, 0.0, -.3),
                                              x=.112 + radius, y=.112 + radius, z=.3 + radius)
        collision_node.addSolid(collision_primitive_c1)
        return collision_node

        # 碰撞检测

    def enable_cc(self):
        # TODO when pose is changed, oih info goes wrong
        super().enable_cc()
        self.cc.add_cdlnks(self.base_stand, [0])
        self.cc.add_cdlnks(self.base_stand2, [0])
        self.cc.add_cdlnks(self.arm, [0, 1, 2, 3, 4, 5, 6])
        self.cc.add_cdlnks(self.hnd.lft, [0, 1])
        self.cc.add_cdlnks(self.hnd.rgt, [1])
        activelist = [
            self.base_stand.lnks[0],
            self.base_stand2.lnks[0],
            # self.machine.base.lnks[0],
            # self.machine.base.lnks[1],
            # self.machine.base.lnks[2],
            # self.machine.base.lnks[3],
            # self.machine.fingerhigh.lnks[0],
            self.arm.lnks[1],
            self.arm.lnks[2],
            self.arm.lnks[3],
            self.arm.lnks[4],
            self.arm.lnks[5],
            self.arm.lnks[6],
            self.hnd.lft.lnks[0],
            self.hnd.lft.lnks[1],
            self.hnd.rgt.lnks[1]
        ]
        self.cc.set_active_cdlnks(activelist)
        fromlist = [
            self.base_stand.lnks[0],
            self.base_stand2.lnks[0],
            # self.machine.base.lnks[0],
            # self.machine.base.lnks[1],
            # self.machine.base.lnks[2],
            # self.machine.base.lnks[3],
            # self.machine.fingerhigh.lnks[0],
            self.arm.lnks[1]]
        intolist = [self.arm.lnks[2],
                    self.arm.lnks[3],
                    self.arm.lnks[4],
                    self.arm.lnks[5],
                    self.arm.lnks[6],
                    self.hnd.lft.lnks[0],
                    self.hnd.lft.lnks[1],
                    self.hnd.rgt.lnks[1]
                    ]

        self.cc.set_cdpair(fromlist, intolist)
        for oih_info in self.oih_infos:
            objcm = oih_info['collision_model']
            self.hold(objcm)

    def fix_to(self, pos, rotmat):
        self.pos = pos
        self.rotmat = rotmat
        self.base_stand.fix_to(pos=pos, rotmat=rotmat)
        self.arm.fix_to(pos=self.base_stand.jnts[-1]['gl_posq'], rotmat=self.base_stand.jnts[-1]['gl_rotmatq'])
        self.hnd.fix_to(pos=self.arm.jnts[-1]['gl_posq'], rotmat=self.arm.jnts[-1]['gl_rotmatq'])

        # self.machine.fix_to(pos=self.arm.jnts[-1]['gl_posq'], rotmat=self.arm.jnts[-1]['gl_rotmatq'])
        # update objects in hand if available
        for obj_info in self.oih_infos:
            gl_pos, gl_rotmat = self.arm.cvt_loc_tcp_to_gl(obj_info['rel_pos'], obj_info['rel_rotmat'])
            obj_info['gl_pos'] = gl_pos
            obj_info['gl_rotmat'] = gl_rotmat


    def fk(self, component_name='arm', jnt_values=np.zeros(6)):
        """
        :param jnt_values: 7 or 3+7, 3=agv, 7=arm, 1=grpr; metrics: meter-radian
        :param component_name: 'arm', 'agv', or 'all'
        :return:
        author: weiwei
        date: 20201208toyonaka
        """

        def update_oih(component_name='arm'):
            for obj_info in self.oih_infos:
                gl_pos, gl_rotmat = self.cvt_loc_tcp_to_gl(component_name, obj_info['rel_pos'], obj_info['rel_rotmat'])
                obj_info['gl_pos'] = gl_pos
                obj_info['gl_rotmat'] = gl_rotmat

        def update_component(component_name, jnt_values):
            status = self.manipulator_dict[component_name].fk(jnt_values=jnt_values)
            self.hnd_dict[component_name].fix_to(
                pos=self.manipulator_dict[component_name].jnts[-1]['gl_posq'],
                rotmat=self.manipulator_dict[component_name].jnts[-1]['gl_rotmatq'])
            update_oih(component_name=component_name)
            return status

        if component_name in self.manipulator_dict:
            if not isinstance(jnt_values, np.ndarray) or jnt_values.size != 6:
                raise ValueError("An 1x6 npdarray must be specified to move the arm!")
            return update_component(component_name, jnt_values)
        else:
            raise ValueError("The given component name is not supported!")

    def get_jnt_values(self, component_name):
        if component_name in self.manipulator_dict:
            return self.manipulator_dict[component_name].get_jnt_values()
        else:
            raise ValueError("The given component name is not supported!")

    def rand_conf(self, component_name):
        if component_name in self.manipulator_dict:
            return super().rand_conf(component_name)
        else:
            raise NotImplementedError

    def jaw_to(self, hnd_name='hnd', jawwidth=0.0):  # 抓取物体时，可自动调整夹爪开合宽度
        self.hnd.jaw_to(jawwidth)

    def hold(self, hnd_name, objcm, jawwidth=None):
        """
        the objcm is added as a part of the robot_s to the cd checker
        :param jawwidth:
        :param objcm:
        :return:
        """
        if hnd_name not in self.hnd_dict:
            raise ValueError("Hand name does not exist!")
        if jawwidth is not None:
            self.hnd_dict[hnd_name].jaw_to(jawwidth)
        rel_pos, rel_rotmat = self.manipulator_dict[hnd_name].cvt_gl_to_loc_tcp(objcm.get_pos(), objcm.get_rotmat())
        intolist = [
            self.arm.lnks[1],
            self.arm.lnks[2],
            self.arm.lnks[3],
            self.arm.lnks[4]]
        self.oih_infos.append(self.cc.add_cdobj(objcm, rel_pos, rel_rotmat, intolist))
        return rel_pos, rel_rotmat

    def get_oih_list(self):
        return_list = []
        for obj_info in self.oih_infos:
            objcm = obj_info['collision_model']
            objcm.set_pos(obj_info['gl_pos'])
            objcm.set_rotmat(obj_info['gl_rotmat'])
            return_list.append(objcm)
        return return_list

    def release(self, hnd_name, objcm, jawwidth=None):
        """
        the objcm is added as a part of the robot_s to the cd checker
        :param jawwidth:
        :param objcm:
        :return:
        """
        if hnd_name not in self.hnd_dict:
            raise ValueError("Hand name does not exist!")
        if jawwidth is not None:
            self.hnd_dict[hnd_name].jaw_to(jawwidth)
        for obj_info in self.oih_infos:
            if obj_info['collision_model'] is objcm:
                self.cc.delete_cdobj(obj_info)
                self.oih_infos.remove(obj_info)
                break

    def gen_stickmodel(self,
                       tcp_jnt_id=None,
                       tcp_loc_pos=None,
                       tcp_loc_rotmat=None,
                       toggle_tcpcs=False,
                       toggle_jntscs=False,
                       toggle_connjnt=False,
                       name='xarm7_shuidi_mobile_stickmodel'):
        stickmodel = mc.ModelCollection(name=name)
        self.base_stand.gen_stickmodel(tcp_jnt_id=tcp_jnt_id,
                                       tcp_loc_pos=tcp_loc_pos,
                                       tcp_loc_rotmat=tcp_loc_rotmat,
                                       toggle_tcpcs=False,
                                       toggle_jntscs=toggle_jntscs,
                                       toggle_connjnt=toggle_connjnt).attach_to(stickmodel)
        self.base_stand2.gen_stickmodel(tcp_jnt_id=tcp_jnt_id,
                                        tcp_loc_pos=tcp_loc_pos,
                                        tcp_loc_rotmat=tcp_loc_rotmat,
                                        toggle_tcpcs=False,
                                        toggle_jntscs=toggle_jntscs,
                                        toggle_connjnt=toggle_connjnt).attach_to(stickmodel)
        self.arm.gen_stickmodel(tcp_jnt_id=tcp_jnt_id,
                                tcp_loc_pos=tcp_loc_pos,
                                tcp_loc_rotmat=tcp_loc_rotmat,
                                toggle_tcpcs=toggle_tcpcs,
                                toggle_jntscs=toggle_jntscs,
                                toggle_connjnt=toggle_connjnt).attach_to(stickmodel)
        self.hnd.gen_stickmodel(toggle_tcpcs=False,
                                toggle_jntscs=toggle_jntscs).attach_to(stickmodel)
        # self.machine.gen_stickmodel(toggle_tcpcs=False,
        #                            toggle_jntscs=toggle_jntscs).attach_to(stickmodel)
        return stickmodel

    def gen_meshmodel(self,
                      tcp_jnt_id=None,
                      tcp_loc_pos=None,
                      tcp_loc_rotmat=None,
                      toggle_tcpcs=False,
                      toggle_jntscs=False,
                      rgba=None,
                      is_machine=None,
                      is_robot=True,
                      name='xarm_shuidi_mobile_meshmodel'):
        meshmodel = mc.ModelCollection(name=name)
        if is_robot:
            self.base_stand.gen_meshmodel(tcp_jnt_id=tcp_jnt_id,
                                          tcp_loc_pos=tcp_loc_pos,
                                          tcp_loc_rotmat=tcp_loc_rotmat,
                                          toggle_tcpcs=False,
                                          toggle_jntscs=toggle_jntscs).attach_to(meshmodel)
            self.base_stand2.gen_meshmodel(tcp_jnt_id=tcp_jnt_id,
                                           tcp_loc_pos=tcp_loc_pos,
                                           tcp_loc_rotmat=tcp_loc_rotmat,
                                           toggle_tcpcs=False,
                                           toggle_jntscs=toggle_jntscs).attach_to(meshmodel)
            self.arm.gen_meshmodel(tcp_jnt_id=tcp_jnt_id,
                                   tcp_loc_pos=tcp_loc_pos,
                                   tcp_loc_rotmat=tcp_loc_rotmat,
                                   toggle_tcpcs=toggle_tcpcs,
                                   toggle_jntscs=toggle_jntscs,
                                   rgba=rgba).attach_to(meshmodel)
            self.hnd.gen_meshmodel(toggle_tcpcs=False,
                                   toggle_jntscs=toggle_jntscs,
                                   rgba=rgba).attach_to(meshmodel)
        # if is_machine:
        #   self.machine.gen_meshmodel(toggle_tcpcs=False,
        #                               toggle_jntscs=toggle_jntscs,
        #                              rgba=rgba).attach_to(meshmodel)

        for obj_info in self.oih_infos:
            objcm = obj_info['collision_model']
            objcm.set_pos(obj_info['gl_pos'])
            objcm.set_rotmat(obj_info['gl_rotmat'])
            objcm.copy().attach_to(meshmodel)
        return meshmodel

# if __name__ == '__main__':
#     import time
#     import basis.robot_math as rm
#     import visualization.panda.world as wd
#     import modeling.geometric_model as gm
#
#     base = wd.World(cam_pos=[4, 3, 1], lookat_pos=[0, 0, .0])
#     folder = os.path.dirname(__file__)
#
#     gm.gen_frame().attach_to(base)
#     robot_s = i5(enable_cc=True)
#
#     robot_s.hnd.jaw_to(.076)
#     robot_s.gen_meshmodel(toggle_tcpcs=True, toggle_jntscs=False).attach_to(base)
#     tgt_pos = np.array([.25, .2, .15])
#     tgt_rotmat = rm.rotmat_from_axangle([0, 1, 0], math.pi * 2 / 3)
#     robot_s.show_cdprimit()
#
#
#     test_pos = np.array([0.733, 0.063, 0.18])
#     gm.gen_sphere(pos=test_pos, radius=0.01, rgba=[1, 0, 0, 1], subdivisions=3).attach_to(base)
#     test_rot = rm.rotmat_from_axangle([1, 0, 0], np.pi).dot(rm.rotmat_from_axangle([0, 0, 1], np.pi*90/180))
#     gm.gen_frame(test_pos, test_rot).attach_to(base)
#     seed_jnt = np.array([1.71127459e-01, 1.82249335e-01, 5.43805745e-01, -1.58542253e-05,
#                          8.44677978e-01, 1.71138133e-01])
#
#     # conf = robot_s.tracik("arm", urdf_file, 'base_link', 'link_6', test_pos, test_rot, seed_jnt)
#     conf = robot_s.ik("arm", test_pos, test_rot, seed_jnt)
#     robot_s.fk('arm', conf)
#     robot_s.gen_meshmodel().attach_to(base)
#     base.run()

# if __name__ == '__main__':
#     import time
#     import numpy as np
#     import os
#     import basis.robot_math as rm
#     import visualization.panda.world as wd
#     import modeling.geometric_model as gm
#
#     base = wd.World(cam_pos=[4, 3, 1], lookat_pos=[0, 0, .0])
#     folder = os.path.dirname(__file__)
#
#     gm.gen_frame().attach_to(base)
#     robot_s = i5(enable_cc=True)
#     robot_s.jaw_to(.076)
#     robot_s.gen_meshmodel(toggle_tcpcs=False, toggle_jntscs=False).attach_to(base)
#
#     component_name = 'arm'
#     jnt_values_bk = robot_s.get_jnt_values(component_name='arm')  # 备份初始关节
#
#     #直线起点/终点
#     gm.gen_sphere(pos=np.array([0, 0, 0]), radius=0.01, rgba=[1, 0, 0, 1], subdivisions=3).attach_to(base)
#
#     goal_tcp_pos = np.array([.25, .2, .15])  # 你目标位置
#
#     gm.gen_sphere(pos=goal_tcp_pos, radius = 0.01, rgba = [1, 0, 0, 1], subdivisions = 3).attach_to(base)
#     direction = np.array([0, 0, -1])         # 直线方向
#     distance = 0.1                          # 直线长度
#     start_tcp_pos = goal_tcp_pos - direction * distance
#
#     gm.gen_sphere(pos=start_tcp_pos, radius=0.01, rgba=[1, 0, 0, 1], subdivisions=3).attach_to(base)
#
#     tgt_rot = rm.rotmat_from_axangle([1, 0, 0], np.pi).dot(
#         rm.rotmat_from_axangle([0, 0, 1], np.pi * 90 / 180))
#
#     num_points = 4
#     line_points = np.linspace(start_tcp_pos, goal_tcp_pos, num=num_points)
#     pos_list = line_points.tolist()
#     print(pos_list)
#     rotmat_list = [tgt_rot for _ in range(num_points)]  # 全程姿态不变
#
#
#     jnt_values_list = []
#     obstacle_list = [robot_s.base_stand.lnks[0]['collision_model']]
#     seed_jnt_values = jnt_values_bk
#
#     for (pos, rotmat) in zip(pos_list, rotmat_list):
#         jnt_values = robot_s.ik(component_name='arm', tcp_loc_pos=pos, tcp_loc_rotmat=rotmat,seed_jnt_values=seed_jnt_values)
#         if jnt_values is None:
#             print("IK 无解")
#             robot_s.fk(component_name, jnt_values_bk)
#         else:
#             robot_s.fk(component_name, jnt_values)
#             cd_result, ct_points = robot_s.is_collided(obstacle_list, toggle_contact_points=True)
#             if cd_result:
#                 print("中间姿态碰撞！")
#         jnt_values_list.append(jnt_values)
#         seed_jnt_values = jnt_values
#
#     robot_s.fk(component_name, jnt_values_bk)
#
#     print(jnt_values_list)
#     total = len(jnt_values_list)
#     for idx, jnt in enumerate(jnt_values_list):
#         if jnt is None:
#             continue
#         robot_s.fk(component_name, jnt)
#         alpha = 0.1 + (idx / (total - 1)) * 0.8
#         rgba = [0, 1, 0, alpha]
#         robot_s.gen_meshmodel(rgba=rgba, toggle_tcpcs=False, toggle_jntscs=False).attach_to(base)
#
#
#     robot_s.fk(component_name, jnt_values_list[-1])
#     robot_s.gen_meshmodel().attach_to(base)
#     gm.gen_frame(pos=goal_tcp_pos, rotmat=tgt_rot).attach_to(base)
#
#     base.run()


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
    folder = os.path.dirname(__file__)

    gm.gen_frame().attach_to(base)

    robot_s = i5(enable_cc=True)
    robot_s.hnd.jaw_to(.076)
    component_name = 'arm'
    robot_s.gen_meshmodel().attach_to(base)
    base.run()
    jnt_values_bk = robot_s.get_jnt_values(component_name=component_name)

    goal_tcp_pos = np.array([0.7, 0.4, 0.15])

    tgt_rot = rm.rotmat_from_axangle([1, 0, 0], np.pi).dot(
        rm.rotmat_from_axangle([0, 0, 1], np.pi * 90 / 180)
    )

    direction = np.array([0, 0, 1])   # 竖直向上
    distance = 0.3                   # 向上总长度
    num_points = 4
    top_tcp_pos = goal_tcp_pos + direction * distance
    line_points = np.linspace(goal_tcp_pos, top_tcp_pos, num=num_points)
    pos_list = [p for p in line_points]
    rotmat_list = [tgt_rot for _ in range(num_points)]

    print("待求解的 TCP 点：")
    for i, p in enumerate(pos_list):
        print(f"point {i}: {p}")

    jnt_values_list = []
    seed_jnt_values = jnt_values_bk

    obstacle_list = [robot_s.base_stand.lnks[0]['collision_model']]

    for i, (pos, rotmat) in enumerate(zip(pos_list, rotmat_list)):
        jnt_values = robot_s.ik(
            component_name=component_name,
            tgt_pos=pos,
            tgt_rotmat=rotmat,
            seed_jnt_values=seed_jnt_values
        )

        if jnt_values is None:
            print(f"point {i} IK 无解，程序直接结束，不进行显示。")
            robot_s.fk(component_name, jnt_values_bk)
            sys.exit(0)

        # 临时 fk 到该解，检查碰撞（可选）
        robot_s.fk(component_name, jnt_values)
        cd_result, ct_points = robot_s.is_collided(
            obstacle_list=obstacle_list,
            toggle_contact_points=True
        )
        if cd_result:
            print(f"point {i} 发生碰撞！")
            # 如果你希望“碰撞也直接退出不显示”，把下面两行取消注释
            # robot_s.fk(component_name, jnt_values_bk)
            # sys.exit(0)

        jnt_values_list.append(jnt_values)
        seed_jnt_values = jnt_values

    # ---------------------------
    # 全部成功后再统一可视化
    # ---------------------------
    robot_s.fk(component_name, jnt_values_bk)
    robot_s.gen_meshmodel(toggle_tcpcs=False, toggle_jntscs=False).attach_to(base)

    # 可视化目标点
    gm.gen_sphere(
        pos=goal_tcp_pos,
        radius=0.01,
        rgba=[1, 0, 0, 1],
        subdivisions=3
    ).attach_to(base)
    gm.gen_frame(pos=goal_tcp_pos, rotmat=tgt_rot).attach_to(base)

    # 可视化采样点
    for p in pos_list:
        gm.gen_sphere(
            pos=p,
            radius=0.008,
            rgba=[0, 0, 1, 1],
            subdivisions=3
        ).attach_to(base)

    # 可视化每个 IK 姿态
    total = len(jnt_values_list)
    for idx, jnt in enumerate(jnt_values_list):
        robot_s.fk(component_name, jnt)
        alpha = 0.8 - (idx / max(total - 1, 1)) * 0.6
        rgba = [0, 1, 0, alpha]
        robot_s.gen_meshmodel(
            rgba=rgba,
            toggle_tcpcs=False,
            toggle_jntscs=False
        ).attach_to(base)

    # 最终停在最后一个点
    robot_s.fk(component_name, jnt_values_list[0])
    robot_s.gen_meshmodel(toggle_tcpcs=True, toggle_jntscs=False).attach_to(base)

    base.run()
