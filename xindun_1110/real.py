import json
import os
import sys
import time

repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

import robot_con.PGIA140.PGIA140 as hnd
import robot_con.AUBO.aubo_robot as rbt
import numpy as np
import math



if __name__ == '__main__':
    # 与本文件同目录的 FK 动作数据，整个文件夹搬到别处也不用改路径。
    scene_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(scene_dir, "main_new(1)cc_fk_actions.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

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

    gripper_events = {}
    for event in data.get("gripper_events", []):
        gripper_events.setdefault(int(event["after_step"]), []).append(event)

    def apply_gripper_event(event):
        width = float(event["jawwidth_m"])
        if event["arm"] == "lft_arm":
            if width >= 0.10:
                lft_hnd.open_g()
            else:
                lft_hnd.close_g()

    for event in gripper_events.get(0, []):
        apply_gripper_event(event)
    for index, action in enumerate(data["actions"], start=1):
        arm = action["arm"]
        joints = np.asarray(action["jnt_values_rad"], dtype=float)
        controller = lft_rbt if arm == "lft_arm" else rgt_rbt
        controller.move_jnts(joints, vel=vel, acc=acc)
        for event in gripper_events.get(index, []):
            apply_gripper_event(event)
