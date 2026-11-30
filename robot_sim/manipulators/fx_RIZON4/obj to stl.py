import trimesh
import os

this_dir, this_filename = os.path.split(__file__)
# 把 meshes 文件夹里的 obj 转成 stl
for i in range(8):
    obj_path = os.path.join(this_dir, "meshes", f"link{i}.obj")
    stl_path = os.path.join(this_dir, "meshes", f"link{i}_visual.stl")

    if os.path.exists(obj_path):
        # 加载 OBJ（Trimesh 会自动处理 mtl 材质文件，但 STL 不支持材质颜色）
        mesh = trimesh.load(obj_path)
        # 导出为 STL
        mesh.export(stl_path)
        print(f"已转换: link{i}.obj -> link{i}_visual.stl")

# base = wd.World(cam_pos=[4, 3, 1], lookat_pos=[0, 0, .0])
#     gm.gen_frame().attach_to(base)
#     robot_s = RIZON4(enable_cc=True)
#     robot_s.hnd.jaw_to(.06)
#     # robot_s.gen_meshmodel(toggle_tcpcs=False, toggle_jntscs=False).attach_to(base)
#     abcxxx = np.array([0, 0, 0,math.pi/2, 0, 0, 0])
#     robot_s.fk('arm', abcxxx)
    robot_s.get_gl_tcp('arm') #获取当前工具中心点（TCP）的全局坐标和姿态
    # start_tcp_pos = robot_s.get_gl_tcp('arm')[0].copy()
    # start_tcp_rotmat = robot_s.get_gl_tcp('arm')[1].copy()
    # newpos = np.array([start_tcp_pos[0], start_tcp_pos[1] - 0.5, start_tcp_pos[2] - 0.5])
    # cartesian_path = np.linspace(start_tcp_pos, newpos, 300)
    # jnt_path = []
    # seed = abcxxx
    # for p in cartesian_path:
    #     q = robot_s.ik('arm', p, start_tcp_rotmat, seed_jnt_values=seed)
    #     if q is None:
    #         print("逆解失败，跳过这个点")
    #         continue
    #     jnt_path.append(q)
    #     seed = q
    # print(f"路径总长 {len(jnt_path)} 个关节角节点")
    # robot_s.fk('arm', abcxxx)
    # current_meshmodel = robot_s.gen_meshmodel()
    # current_meshmodel.attach_to(base)
    # anim_state = {'index': 0, 'meshmodel': current_meshmodel}
    # def update_animation(task):
    #     idx = anim_state['index']
    #     if idx >= len(jnt_path):
    #         print("动画结束")
    #         return task.done
    #     q = jnt_path[idx]
    #     robot_s.fk('arm', q)
    #     anim_state['meshmodel'].detach() #销毁旧模型
    #     anim_state['meshmodel'] = robot_s.gen_meshmodel()
    #     anim_state['meshmodel'].attach_to(base)
    #     anim_state['index'] += 1
    #     return task.cont
    # base.taskMgr.add(update_animation, "update_animation")
    # # robot_s.gen_stickmodel().attach_to(base)
    # base.run()