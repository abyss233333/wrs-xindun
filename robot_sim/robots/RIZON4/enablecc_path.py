import numpy as np
import math
import visualization.panda.world as wd
import modeling.collision_model as cm
import modeling.geometric_model as gm
import basis.robot_math as rm
import robot_sim.robots.RIZON4.Rizon4 as rz
import robot_sim.end_effectors.gripper.ag160_95.ag160 as hnd
import motion.probabilistic.rrt_connect as rrtc
import os

base = wd.World(cam_pos=[1.5, 1.5, 1.0], lookat_pos=[0, 0, .3])
gm.gen_frame(length=.5).attach_to(base)

# 障碍物：必须是 CollisionModel（有碰撞体），同时 attach 到场景便于观察
# 障碍物1：立在机器人正前方的竖板，挡住直线通路
this_dir, _ = os.path.split(__file__)
obstacle = cm.CollisionModel(os.path.join(this_dir, "small_box.stl"))
obstacle.set_pos(np.array([0.4, 0.2, 0.5]))
obstacle.set_rgba([1, 0, 0, .8])
obstacle.attach_to(base)
obstacle_list = [obstacle]

robot_s = rz.RIZON4(enable_cc=True)
robot_s.hnd.jaw_to(0.06)
robot_s.gen_meshmodel().attach_to(base)

start_conf = robot_s.get_jnt_values(component_name="arm")
print("start_conf =", start_conf)

# 设置目标末端位姿
goal_pos = np.array([.55, .35, .55])
goal_rotmat = rm.rotmat_from_euler(ai=0, aj=math.pi / 2, ak=0)

# 生成随机关初始节角种子，挑选一个有解的种子
seed_list = [start_conf,robot_s.get_jnt_init(component_name="arm")]
seed_list += [robot_s.rand_conf(component_name="arm")for _ in range(8)]
print("n_cdelements =", len(robot_s.cc.all_cdelements))
for seed in seed_list:
    goal_conf = robot_s.ik('arm',goal_pos, goal_rotmat,seed)
    if goal_conf is not None:
        print("goal_conf=", goal_conf)
        break
else:
    print("逆解无解，请调整目标位姿 ")
    raise RuntimeError("IK failed, adjust goal_pos / goal_rotmat")

# 检测起点、终点是否在障碍物内
robot_s.fk('arm', start_conf)    
print("collided_at_start =", robot_s.is_collided(obstacle_list=obstacle_list))
robot_s.fk('arm',goal_conf)
print("collided_at_goal =", robot_s.is_collided(obstacle_list=obstacle_list))

robot_s.fk('arm', start_conf)

# 规划路径
planner = rrtc.RRTConnect(robot_s)
path = planner.plan(component_name="arm", start_conf=start_conf, goal_conf=goal_conf,
 obstacle_list=obstacle_list, ext_dist = 0.1,max_iter=2000,max_time = 15,smoothing_iterations = 100)
if path is None:
    print("path_len = None")
    raise RuntimeError("planning failed, see message above")
else:
    print("path_len =", len(path))

# 动画实现
current_meshmodel = robot_s.gen_meshmodel()
current_meshmodel.attach_to(base)
anim_state = {'index':0,'meshmodel':current_meshmodel}
def update_animation(task):
    idx = anim_state["index"] % len(path)
    robot_s.fk('arm',path[idx])
    anim_state["meshmodel"].detach()
    anim_state["meshmodel"] = robot_s.gen_meshmodel()
    anim_state["meshmodel"].attach_to(base)
    anim_state["index"] += 1
    return task.cont
base.taskMgr.add(update_animation, "update_animation")

base.run()