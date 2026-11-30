import time
from drivers.devices.dynamixel_sdk.sdk_wrapper import DynamixelMotor

dxl = DynamixelMotor('COM9', baud_rate=1000000)     # 改成你的口

print("== 扫描存在的 ID ==")
ids = []
for i in range(12):
    p = dxl.get_dxl_pos(i)          # 失败返回 -1
    if p >= 0:
        ids.append(i)
        print(f"  id={i:<3} 位置={p:<6} op_mode={dxl.get_dxl_op_mode(i)}")

if not ids:
    raise SystemExit("一个都没读到 → 波特率或接线问题")

print("\n下面每秒打印一次全部位置，共 15 次")
print(">>> 现在用手去转轴，看哪个 id 的数字在变 <<<\n")

prev = {i: None for i in ids}
for _ in range(15):
    row = []
    for i in ids:
        p = dxl.get_dxl_pos(i)
        mark = ""
        if prev[i] is not None and p != prev[i]:
            mark = f" (Δ{p - prev[i]:+d})"
        prev[i] = p
        row.append(f"id{i}={p}{mark}")
    print("  ".join(row))
    time.sleep(1.0)