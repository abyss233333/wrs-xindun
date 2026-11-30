import os
import math
import numpy as np
import modeling.collision_model as cm
import modeling.model_collection as mc
import robot_sim._kinematics.jlchain as jl
import robot_sim.manipulators.fx_RIZON4.RIZON4 as rbt
# import robot_sim.end_effectors.gripper.robotiq140.robotiq140 as hnd
import robot_sim.end_effectors.gripper.ag160_95.ag160 as hnd
# import robot_sim.end_effectors.gripper.dh60.dh60 as hnd
import robot_sim.robots.robot_interface as ri
from panda3d.core import CollisionNode, CollisionBox, Point3
import copy
import trimesh
import robot_sim.manipulators.machinetool.machinetool_gripper as machine
import basis.robot_math as rm

class RIZON4(ri.RobotInterface):

    def __init__(self, pos=np.zeros(3), rotmat=np.eye(3), name="ur5e_conveyorbelt", enable_cc=True):
        super().__init__(pos=pos, rotmat=rotmat, name=name)
        this_dir, this_filename = os.path.split(__file__)

        # base plate
        self.base_stand = jl.JLChain(pos=pos,
                                     rotmat=rotmat,
                                     homeconf=np.zeros(0),
                                     name='base_stand')

        self.base_stand.lnks[0]['collision_model'] = cm.CollisionModel(
            os.path.join(this_dir, "meshes", "wholetable.stl"),
            cdprimit_type="box", expand_radius=.005,
            userdefined_cdprimitive_fn=self._base_combined_cdnp)
        self.base_stand.lnks[0]['rgba'] = [.35, .35, .35, 1]
        self.base_stand.reinitialize()

        # arm
        arm_homeconf = np.zeros(7)
        self.arm = rbt.RIZON4(pos=pos,
                            rotmat=self.base_stand.jnts[-1]['gl_rotmatq'],
                            homeconf=arm_homeconf,
                            name='arm', enable_cc=False)

        # 法兰盘相对 arm 末端关节(jnts[-1])的固定变换: 末端原点在法兰内部, 需前移到法兰面
        self.flange_loc_pos = np.array([0.0, 0.0, 0.081])
        self.flange_loc_rotmat = rm.rotmat_from_euler(ai=0.0, aj=0.0, ak=math.pi)
        gl_flange_pos, gl_flange_rotmat = self._gl_flange_pose(
            self.arm.jnts[-1]['gl_posq'], self.arm.jnts[-1]['gl_rotmatq'])

        # gripper
        self.hnd = hnd.Ag160(pos=gl_flange_pos,
                            rotmat=gl_flange_rotmat,
                            name='hnd', enable_cc=False)

        # brand
        self.brand =  cm.CollisionModel(os.path.join(this_dir, "meshes", "logo_01.stl"))
        self.brand.set_rgba([1, 0, 0, 1])
        self.brand.set_pos(self.arm.jnts[2]['gl_posq'])
        self.brand.set_rotmat(self.arm.jnts[2]['gl_rotmatq'])

        self.brand_arm = cm.CollisionModel(os.path.join(this_dir, "meshes", "logo_02.stl"))
        self.brand_arm.set_rgba([1, 0, 0, 1])
        self.brand_arm.set_pos(self.arm.jnts[4]['gl_posq'])
        self.brand_arm.set_rotmat(self.arm.jnts[4]['gl_rotmatq'])

        # tool center point
        self.arm.jlc.tcp_jnt_id = -1
        self.arm.jlc.tcp_loc_pos = self.flange_loc_rotmat.dot(self.hnd.jaw_center_pos) + self.flange_loc_pos
        self.arm.jlc.tcp_loc_rotmat = self.flange_loc_rotmat.dot(self.hnd.jaw_center_rotmat)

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

    def enable_cc(self):
        # TODO when pose is changed, oih info goes wrong
        super().enable_cc()
        self.cc.add_cdlnks(self.base_stand, [0])
        #self.cc.add_cdlnks(self.machine.base, [0,1,2,3])
        #self.cc.add_cdlnks(self.machine.fingerhigh, [0])
        self.cc.add_cdlnks(self.arm, [1, 2, 3, 4, 5, 6, 7])
        self.cc.add_cdlnks(self.hnd.lft_outer, [0, 1, 2])
        self.cc.add_cdlnks(self.hnd.rgt_outer, [1, 2])
        activelist = [self.base_stand.lnks[0],
                      #self.machine.base.lnks[0],
                      #self.machine.base.lnks[1],
                      #self.machine.base.lnks[2],
                      #self.machine.base.lnks[3],
                      #self.machine.fingerhigh.lnks[0],
                      self.arm.lnks[1],
                      self.arm.lnks[2],
                      self.arm.lnks[3],
                      self.arm.lnks[4],
                      self.arm.lnks[5],
                      self.arm.lnks[6],
                      self.arm.lnks[7],
                      self.hnd.lft_outer.lnks[0],
                      self.hnd.lft_outer.lnks[1],
                      self.hnd.lft_outer.lnks[2],
                      self.hnd.rgt_outer.lnks[1],
                      self.hnd.rgt_outer.lnks[2]
                      ]
        self.cc.set_active_cdlnks(activelist)
        fromlist = [self.base_stand.lnks[0],
                    #self.machine.base.lnks[0],
                    #self.machine.base.lnks[1],
                    #self.machine.base.lnks[2],
                    #self.machine.base.lnks[3],
                    #self.machine.fingerhigh.lnks[0],
                    self.arm.lnks[1]]
        intolist = [self.arm.lnks[3],
                    self.arm.lnks[4],
                    self.arm.lnks[5],
                    self.arm.lnks[6],
                    self.arm.lnks[7],
                    self.hnd.lft_outer.lnks[0],
                    self.hnd.lft_outer.lnks[1],
                    self.hnd.lft_outer.lnks[2],
                    self.hnd.rgt_outer.lnks[1],
                    self.hnd.rgt_outer.lnks[2]]
        self.cc.set_cdpair(fromlist, intolist)
        for oih_info in self.oih_infos:
            objcm = oih_info['collision_model']
            self.hold(objcm)

    def _gl_flange_pose(self, jnt_end_pos, jnt_end_rotmat):
        gl_flange_pos = jnt_end_pos + jnt_end_rotmat.dot(self.flange_loc_pos)
        gl_flange_rotmat = jnt_end_rotmat.dot(self.flange_loc_rotmat)
        return gl_flange_pos, gl_flange_rotmat

    def fix_to(self, pos, rotmat):
        self.pos = pos
        self.rotmat = rotmat
        self.base_stand.fix_to(pos=pos, rotmat=rotmat)
        self.arm.fix_to(pos=self.base_stand.jnts[-1]['gl_posq'], rotmat=self.base_stand.jnts[-1]['gl_rotmatq'])
        gl_flange_pos, gl_flange_rotmat = self._gl_flange_pose(
            self.arm.jnts[-1]['gl_posq'], self.arm.jnts[-1]['gl_rotmatq'])
        self.hnd.fix_to(pos=gl_flange_pos, rotmat=gl_flange_rotmat)

        for obj_info in self.oih_infos:
            gl_pos, gl_rotmat = self.arm.cvt_loc_tcp_to_gl(obj_info['rel_pos'], obj_info['rel_rotmat'])
            obj_info['gl_pos'] = gl_pos
            obj_info['gl_rotmat'] = gl_rotmat

    def jaw_center_pos(self):
        return self.machine.jaw_center_pos

    def jaw_center_rot(self):
        return self.machine.jaw_center_rot

    def fk(self, component_name='arm', jnt_values=np.zeros(7)):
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
            manipulator = self.manipulator_dict[component_name]
            gl_flange_pos, gl_flange_rotmat = self._gl_flange_pose(
                manipulator.jnts[-1]['gl_posq'], manipulator.jnts[-1]['gl_rotmatq'])
            self.hnd_dict[component_name].fix_to(pos=gl_flange_pos, rotmat=gl_flange_rotmat)
            self.brand.set_pos(self.manipulator_dict[component_name].jnts[2]['gl_posq'])
            self.brand.set_rotmat(self.manipulator_dict[component_name].jnts[2]['gl_rotmatq'])
            self.brand_arm.set_pos(self.manipulator_dict[component_name].jnts[4]['gl_posq'])
            self.brand_arm.set_rotmat(self.manipulator_dict[component_name].jnts[4]['gl_rotmatq'])
            update_oih(component_name=component_name)
            return status

        if component_name in self.manipulator_dict:
            if not isinstance(jnt_values, np.ndarray) or jnt_values.size != 7:
                raise ValueError("An 1x6 npdarray must be specified to move the arm!")
            return update_component(component_name, jnt_values)
        else:
            raise ValueError("The given component name is not supported!")

    def get_jnt_values(self, component_name):
        if component_name in self.manipulator_dict:
            return self.manipulator_dict[component_name].get_jnt_values()
        else:
            raise ValueError("The given component name is not supported!")

    def get_jnt_init(self, component_name):
        if component_name in self.manipulator_dict:
            return self.arm.init_jnts
        else:
            raise ValueError("The given component name is not supported!")

    def rand_conf(self, component_name):
        if component_name in self.manipulator_dict:
            return super().rand_conf(component_name)
        else:
            raise NotImplementedError

    def jaw_to(self,hand_name, jawwidth=0.0):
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
        intolist = [self.base_stand.lnks[0],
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
            print(jawwidth)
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
        self.arm.gen_stickmodel(tcp_jnt_id=tcp_jnt_id,
                                tcp_loc_pos=tcp_loc_pos,
                                tcp_loc_rotmat=tcp_loc_rotmat,
                                toggle_tcpcs=toggle_tcpcs,
                                toggle_jntscs=toggle_jntscs,
                                toggle_connjnt=toggle_connjnt).attach_to(stickmodel)
        self.hnd.gen_stickmodel(toggle_tcpcs=False,
                                toggle_jntscs=toggle_jntscs).attach_to(stickmodel)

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
            self.arm.gen_meshmodel(tcp_jnt_id=tcp_jnt_id,
                                   tcp_loc_pos=tcp_loc_pos,
                                   tcp_loc_rotmat=tcp_loc_rotmat,
                                   toggle_tcpcs=toggle_tcpcs,
                                   toggle_jntscs=toggle_jntscs,
                                   rgba=rgba).attach_to(meshmodel)
            self.hnd.gen_meshmodel(toggle_tcpcs=False,
                                   toggle_jntscs=toggle_jntscs,
                                   rgba=rgba).attach_to(meshmodel)
            brand = copy.deepcopy(self.brand)
            brand.attach_to(meshmodel)
            brand_arm = copy.deepcopy(self.brand_arm)
            brand_arm.attach_to(meshmodel)
        for obj_info in self.oih_infos:
            objcm = obj_info['collision_model']
            objcm.set_pos(obj_info['gl_pos'])
            objcm.set_rotmat(obj_info['gl_rotmat'])
            objcm.copy().attach_to(meshmodel)
        return meshmodel

    def jaw_center_to_base(self,newpos, newrot, gripper):
        grriper.fix_to(np.array([0, 0, 0]), np.eye(3))
        A = rm.homomat_from_posrot(pos=newpos, rot=newrot)
        JC = rm.homomat_from_posrot(pos=gripper.get_jaw_center_pos(),
                                    rot=gripper.get_jaw_center_rotmat())
        B = A @ np.linalg.inv(JC)
        return A, B


if __name__ == '__main__':
    import time
    import basis.robot_math as rm
    import visualization.panda.world as wd
    import modeling.geometric_model as gm

    base = wd.World(cam_pos=[4, 3, 1], lookat_pos=[0, 0, .0])
    gm.gen_frame().attach_to(base)
    robot_s = RIZON4(enable_cc=True)
    robot_s.hnd.jaw_to(.06)

    # ============ 生成小方块 STL ============
    this_dir, this_filename = os.path.split(__file__)
    box_stl_path = os.path.join(this_dir, "small_box.stl")
    if not os.path.exists(box_stl_path):
        mesh = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
        mesh.export(box_stl_path)
    object_box = cm.CollisionModel(box_stl_path)
    object_box.set_rgba([0.9, 0.2, 0.2, 1])
    object_box.set_pos(np.array([0.8,0.0,0.0]))
    object_box.attach_to(base)

    abcxxx = np.array([0, 0, 0,math.pi/2, 0, 0, 0])
    robot_s.fk('arm', abcxxx)
    robot_s.get_gl_tcp('arm') #获取当前工具中心点（TCP）的全局坐标和姿态
    robot_s.gen_meshmodel().attach_to(base)

    newpos = np.array([0.01, 0.01, 0.01])
    newrot = rm.rotmat_from_euler(0, 3 * math.pi / 4, 0)
    offset = rm.homomat_from_posrot(pos=np.array([0.8, 0.0, 0.0]), rot=np.eye(3))
    c = np.array([0, 0, 0, math.pi / 2, 0, 0, 0])

    for i in range(16):
        newrot = rm.rotmat_from_euler(0, (i + 1) * 2 * math.pi / 16, 0)
        # grriper = hnd.Ag160(enable_cc=True)
        # A, B = robot_s.jaw_center_to_base(newpos, newrot, grriper)
        # C = np.dot(offset, B)
        # rot_C = C[:3, :3]
        # pos_C = C[:3, 3]
        # grriper.fix_to(pos_C, rot_C)
        tgr = rm.homomat_from_posrot(pos=newpos, rot=newrot)
        D = np.dot(offset, tgr)
        rot_D = D[:3, :3]
        pos_D = D[:3, 3]
        jnt = robot_s.ik('arm', pos_D, rot_D,seed_jnt_values=c)
        if jnt is None:
            print(f"[{i}] IK 失败，目标 pos_D = {pos_D}, rot_D =\n{rot_D}")
            continue
        c = jnt
        robot_s.fk('arm', jnt)
        gm.gen_frame(pos=robot_s.hnd.get_jaw_center_pos(), rotmat=robot_s.hnd.get_jaw_center_rotmat()).attach_to(base)
        # gm.gen_frame(pos=pos_C, rotmat=rot_C).attach_to(base)
        gm.gen_frame(pos=pos_D, rotmat=rot_D).attach_to(base)
        # grriper.gen_meshmodel(rgba=[0, 1, 0, 0.3]).attach_to(base)
        robot_s.gen_meshmodel().attach_to(base)
    # gm.gen_frame(pos=robot_s.get_gl_tcp('arm')[0], rotmat=robot_s.get_gl_tcp('arm')[1]).attach_to(base)
    # newpos = np.array([robot_s.get_gl_tcp('arm')[0][0],robot_s.get_gl_tcp('arm')[0][1]-0.5,robot_s.get_gl_tcp('arm')[0][2]-0.5])
    # gm.gen_frame(pos=newpos, rotmat=robot_s.get_gl_tcp('arm')[1]).attach_to(base)
    # a = robot_s.ik('arm',newpos,robot_s.get_gl_tcp('arm')[1],seed_jnt_values=abcxxx)
    # print(a)
    # # robot_s.fk('arm', a)
    # robot_s.get_gl_tcp('arm')
    # robot_s.gen_meshmodel().attach_to(base)
    # b = np.linspace(robot_s.get_gl_tcp('arm')[0], newpos, 10)
    # c = np.array([0, 0, 0,math.pi/2, 0, 0, 0])
    # for i in b:
    #     c = robot_s.ik('arm',i,robot_s.get_gl_tcp('arm')[1],seed_jnt_values=c)
    #     print(c)
    #     robot_s.fk('arm', c)
    #     robot_s.gen_meshmodel().attach_to(base)
    # robot_s.show_cdprimit()
    # robot_s.gen_stickmodel().attach_to(base)
    base.run()









    component_name = 'arm'
    jnt_values = robot_s.ik(component_name, tgt_pos, tgt_rotmat)
    robot_s.fk(component_name, jnt_values=jnt_values)
    robot_s_meshmodel = robot_s.gen_meshmodel(toggle_tcpcs=False)
    robot_s_meshmodel.attach_to(base)
    # robot_s.show_cdprimit()
    robot_s.gen_stickmodel().attach_to(base)
    tic = time.time()
    result = robot_s.is_collided()
    toc = time.time()
    print(result, toc - tic)
    base.run()
