import sys
import numpy as np

import robot_sim.robots.i5.i5_dual_427 as rz
import visualization.panda.world as wd
from drivers.devices.dynamixel_sdk.sdk_wrapper import DynamixelMotor

# ──────────────── 需要你改的参数 ────────────────
COM_PORT  = 'COM9'          # 你的串口
BAUD_RATE = 1000000         # sdk_wrapper.py:667 用的就是这个
DXL_ID    = 0

TICK_ZERO = 2048            # ← --calib 跑完填这里
SIGN      = +1.0            # ← --calib 跑完填这里，转反了就 -1
# ───────────────────────────────────────────────

LFT_HOME     = np.array([0.0, 0.0, -np.pi / 2, 0.0, -np.pi / 2, 0.0])
DXL_PER_REV  = 4096.0                   # 12 位编码器，一圈 4096 格
DEG_PER_UNIT = 360.0 / DXL_PER_REV       # 0.0879°
GEAR_RATIO   = 1.0                       # 师兄确认 1:1：舵机输出轴 = 关节轴

J1_LIMIT      = np.pi - 0.02             # 留 0.02 rad 余量，别顶死在限位上
MAX_STEP      = 0.15                     # 单帧最大增量(rad)，防通信抖动把手臂甩飞
MAX_TICK_STEP = 1000                     # 单帧最大 tick 变化，挡住单圈 wrap 造成的瞬移


def tick_to_j1(tick, tick_zero=None, sign=None):
    tick_zero = TICK_ZERO if tick_zero is None else tick_zero
    sign = SIGN if sign is None else sign
    theta = (tick - tick_zero) / DXL_PER_REV * 2.0 * np.pi / GEAR_RATIO
    return float(np.clip(sign * theta, -J1_LIMIT, J1_LIMIT))


def main():
    base = wd.World(cam_pos=[1.4, -1.1, 0.9], lookat_pos=[0.3, 0.0, 0.2])
    robot = rz.I5Dual(enable_cc=True)

    q = LFT_HOME.copy()
    robot.fk('lft_arm', q)
    meshmodel = robot.gen_meshmodel()
    meshmodel.attach_to(base)

    dxl = DynamixelMotor(COM_PORT, baud_rate=BAUD_RATE)
    if dxl.get_dxl_goal_pos(DXL_ID) < 0:
        raise RuntimeError("读不到舵机：检查串口 / 波特率 / 供电 / 是否使能力矩")
    dxl.disable_dxl_torque(DXL_ID)      # 不关力矩你掰不动

    print(f"J1 遥控就绪   TICK_ZERO={TICK_ZERO}  SIGN={SIGN:+.1f}  GEAR_RATIO={GEAR_RATIO}")
    print("手掰舵机 -> 屏幕左臂绕基座转。方向反了就把 SIGN 取反。 Ctrl+C 退出")

    n_frame = 0
    last_tick = None
    try:
        while True:
            tick = dxl.get_dxl_goal_pos(DXL_ID)
            if tick >= 0:
                if last_tick is not None and abs(tick - last_tick) > MAX_TICK_STEP:
                    print(f"[warn] tick 跳变 {last_tick} -> {tick}，忽略这一帧")
                else:
                    target = tick_to_j1(tick)
                    delta = target - q[0]
                    if abs(delta) > MAX_STEP:                   # 限速
                        target = q[0] + np.sign(delta) * MAX_STEP
                    if abs(target - q[0]) > 1e-5:
                        q[0] = target
                        if robot.fk('lft_arm', q) == 'succ':        # 越界就不刷新
                            meshmodel.detach()
                            meshmodel = robot.gen_meshmodel()
                            meshmodel.attach_to(base)
                            n_frame += 1
                last_tick = tick
            base.taskMgr.step()
    except KeyboardInterrupt:
        print(f"\n退出：刷新 {n_frame} 帧，J1 = {q[0]:.4f} rad "
              f"= {np.rad2deg(q[0]):.1f}°")


def calibrate():
    dxl = DynamixelMotor(COM_PORT, baud_rate=BAUD_RATE)
    dxl.disable_dxl_torque(DXL_ID)      # 不关力矩掰不动

    print("=" * 62)
    print("第 1 步：把关节摆成你希望的 J1 = 0 姿态")
    print("        （仿真里的 LFT_HOME 就是 J1 = 0）")
    input("        摆好后按回车 >> ")
    t0 = dxl.get_dxl_goal_pos(DXL_ID)
    if t0 < 0:
        raise RuntimeError("读不到舵机")
    dev = t0 - 2048
    print(f"  TICK_ZERO = {t0}    偏离中点 {dev} 格 = {dev * DEG_PER_UNIT:.1f}°")
    if abs(dev) > 300:
        reach = 180.0 - abs(dev) * DEG_PER_UNIT
        print(f"  [!] 1:1 下这一侧只能到 ±{reach:.1f}°（少 {abs(dev) * DEG_PER_UNIT:.1f}°）")
        print("      → 建议重新对中装配，让机械中位落在 2048 附近")

    print()
    print("第 2 步：把关节往一个方向掰约 30°，再读一次")
    input("        掰好后按回车 >> ")
    t1 = dxl.get_dxl_goal_pos(DXL_ID)
    if t1 < 0:
        raise RuntimeError("读不到舵机")
    s = 1.0 if t1 > t0 else -1.0

    print("=" * 62)
    print("把下面两行填回文件顶部的参数区：")
    print(f"    TICK_ZERO = {t0}")
    print(f"    SIGN      = {s:+.1f}")
    print()
    print(f"（tick {t0} → {t1}，偏 {t1 - t0} 格）")
    print("注意：上面这个 SIGN 只说明「tick 变大还是变小」，不等于转向对错。")
    print("      填进去跑 main，看画面：")
    print(f"        手的转向和左臂一致 → 保留 {s:+.1f}")
    print(f"        反了             → 改成 {-s:+.1f}")


if __name__ == '__main__':
    if '--calib' in sys.argv:
        calibrate()
    else:
        main()