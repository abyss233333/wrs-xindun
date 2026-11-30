import argparse
import json
import os
import sys
import time

repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

import numpy as np
import math



def execute_linear_path(robot, path):
    """待确认驱动的路径 API、时间参数、阻塞及控制器插补语义。"""
    raise NotImplementedError("需要接入并验证 AUBO 路径接口")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='检查规划路径；真机接口验证前禁止执行')
    parser.add_argument('--check', action='store_true', help='只检查动作文件，不连接机器人')
    args = parser.parse_args()

    # 与本文件同目录的规划动作数据。
    scene_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(scene_dir, "linear_actions.json")
    if not os.path.isfile(json_path):
        raise SystemExit("未找到 linear_actions.json；请先运行 plan_linear_actions.py 并解决规划错误。")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    from plan_linear_actions import LINEAR_STEPS
    for action in data.get("actions", []):
        step = action.get("step")
        expected = "linear" if step in LINEAR_STEPS else "joint"
        if action.get("motion_type") != expected:
            raise RuntimeError(f"第 {step} 步应为 {expected} 类型")
        if action.get("step") in LINEAR_STEPS:
            path = np.asarray(action.get("path_jnt_values_rad"), dtype=float)
            if (action.get("motion_type") != "linear" or path.ndim != 2
                    or path.shape[0] < 2 or path.shape[1] != 6
                    or not np.all(np.isfinite(path))):
                raise RuntimeError(f"第 {action.get('step')} 步缺少有效直线路径")
    if len(data.get("actions", [])) != 29:
        raise RuntimeError("动作文件必须包含完整的 29 步")
    if args.check:
        print(f"检查通过：{len(data['actions'])} 个动作；{len(LINEAR_STEPS)} 段直线路径")
        for action in data['actions']:
            print(f"第 {action['step']} 步 {action['arm']}: "
                  f"{'直线路径' if action['motion_type'] == 'linear' else 'move_jnts'}")
        sys.exit(0)

    # The project does not contain the AUBO driver; do not guess a path API.
    raise RuntimeError("尚未验证 AUBO 路径接口，已在连接机器人前停止；请提供 aubo_robot.py")

    import robot_con.PGIA140.PGIA140 as hnd
    import robot_con.AUBO.aubo_robot as rbt

    lft_rbt = rbt.AUBO(robot_ip="192.168.110.12", robot_port=30004)
    rgt_rbt = rbt.AUBO(robot_ip="192.168.110.11", robot_port=30004)

    print(lft_rbt.get_jnt_values())
    print(rgt_rbt.get_jnt_values())

    # Set the two real serial ports before uncommenting these lines.
    lft_hnd = hnd.PGIA140(port = 'com4', baudrate = 115200, force = 100, speed = 100, id=2)
    # rgt_hnd = hnd.PGIA140(
    #     port='com4', baudrate=115200, force=100, speed=100, id=1,
    #     shared_device=lft_hnd.m_gripper.m_device)
    # lft_hnd.open_g()
    # rgt_hnd.open_g()

    vel = 1
    acc = 1

    rgt_start = np.array([-0.70687932, -0.28622089, -2.3381843, -0.90192553, -2.56188762, -6.1588563 + math.pi * 2])
    lft_start = np.array(
        [-5.57630884 + math.pi * 2, -5.99696722 + math.pi * 2, -3.9449993 + math.pi * 2, -5.38125836 + math.pi * 2,
         -3.721296 + math.pi * 2, -0.12433301])

    lft_rbt.move_jnts(lft_start, vel=vel, acc=acc)
    rgt_rbt.move_jnts(rgt_start, vel=vel, acc=acc)
    lft_hnd.open_g()

    # step 1: rgt_arm
    rgt_rbt.move_jnts(data["actions"][0]["jnt_values_rad"], vel=vel, acc=acc)

    # step 2: lft_arm
    lft_rbt.move_jnts(data["actions"][1]["jnt_values_rad"], vel=vel, acc=acc)
    # step 3: lft_arm
    execute_linear_path(lft_rbt, data["actions"][2]["path_jnt_values_rad"])
    lft_hnd.close_g()
    # step 4: lft_arm
    execute_linear_path(lft_rbt, data["actions"][3]["path_jnt_values_rad"])

    # step 5: lft_arm
    lft_rbt.move_jnts(data["actions"][4]["jnt_values_rad"], vel=vel, acc=acc)
    # step 6: lft_arm
    execute_linear_path(lft_rbt, data["actions"][5]["path_jnt_values_rad"])
    # step 7: lft_arm
    execute_linear_path(lft_rbt, data["actions"][6]["path_jnt_values_rad"])
    # step 8: lft_arm
    lft_rbt.move_jnts(data["actions"][7]["jnt_values_rad"], vel=vel, acc=acc)

    # step 9: rgt_arm
    rgt_rbt.move_jnts(data["actions"][8]["jnt_values_rad"], vel=vel, acc=acc)
    # step 10: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][9]["path_jnt_values_rad"])
    # step 11: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][10]["path_jnt_values_rad"])
    # step 12: rgt_arm
    rgt_rbt.move_jnts(data["actions"][11]["jnt_values_rad"], vel=vel, acc=acc)
    # step 13: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][12]["path_jnt_values_rad"])
    # step 14: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][13]["path_jnt_values_rad"])
    # step 15: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][14]["path_jnt_values_rad"])
    # step 16: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][15]["path_jnt_values_rad"])
    # step 17: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][16]["path_jnt_values_rad"])
    # step 18: rgt_arm
    rgt_rbt.move_jnts(data["actions"][17]["jnt_values_rad"], vel=vel, acc=acc)
    # step 19: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][18]["path_jnt_values_rad"])
    # step 20: rgt_arm
    execute_linear_path(rgt_rbt, data["actions"][19]["path_jnt_values_rad"])
    # step 21: rgt_arm
    rgt_rbt.move_jnts(data["actions"][20]["jnt_values_rad"], vel=vel, acc=acc)

    # step 22: lft_arm
    execute_linear_path(lft_rbt, data["actions"][21]["path_jnt_values_rad"])
    # step 23: lft_arm
    execute_linear_path(lft_rbt, data["actions"][22]["path_jnt_values_rad"])
    lft_hnd.open_g()
    # step 24: lft_arm
    execute_linear_path(lft_rbt, data["actions"][23]["path_jnt_values_rad"])
    # step 25: lft_arm
    execute_linear_path(lft_rbt, data["actions"][24]["path_jnt_values_rad"])
    lft_hnd.close_g()
    # step 26: lft_arm
    execute_linear_path(lft_rbt, data["actions"][25]["path_jnt_values_rad"])
    # step 27: lft_arm
    lft_rbt.move_jnts(data["actions"][26]["jnt_values_rad"], vel=vel, acc=acc)
    # step 28: lft_arm
    execute_linear_path(lft_rbt, data["actions"][27]["path_jnt_values_rad"])
    # step 29: lft_arm
    execute_linear_path(lft_rbt, data["actions"][28]["path_jnt_values_rad"])
