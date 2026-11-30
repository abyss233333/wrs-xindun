# xindun_1110 — 细胞培养换液双臂工作站（精简可运行副本）

本文件夹是从 `chenchen/xinduncctest` 整理出的**独立可运行副本**，只保留当前主线链路：
`main_new(1)cc.py`（仿真流程/TRAC-IK 求解）→ `main_new(1)cc_fk_actions.json`（29 步关节动作）
→ `cartoonall_new_cc.py`（仿真动画回放）/ `real.py`（AUBO 真机执行）。

## 文件说明

| 文件 | 来源 | 作用 |
|---|---|---|
| `main_new(1)cc.py` | 保留 | 主流程文件：搭场景、TRAC-IK 求解、记录 29 个 FK 动作与 2 个夹爪事件 |
| `main_new(1)cc_fk_actions.json` | 从属 | 29 条关节动作 + 2 条夹爪事件，仿真与真机的唯一交接数据 |
| `cartoonall_new_cc.py` | 保留 | 仿真动画入口（单文件）：内置“运行流程文件→录制→重置→JSON 回放”完整框架，不再依赖 `cartoonall_new.py` |
| `real.py` | 保留 | 真机执行：按 JSON 逐步驱动 AUBO 双臂 + PGIA140 夹爪 |
| `objects/` | 从属 | `main_new(1)cc.py` 用到的 4 个场景模型：`table`、`pipette_gun`、`culture_flask`、`bottle_openning` |
| `pickle/` | 从属 | 抓取标注 `PGIA140_culture_flask.pickle`（培养瓶夹持位姿与夹爪宽度 0.075） |

> 依赖的 WRS 框架代码、机器人模型、驱动程序都留在仓库里，不在本文件夹内。
> 脚本会按 `__file__/../..` 自动把仓库根目录加入 `sys.path`（与原来层级一致：`chenchen/<本目录>`），
> 所以只要保持放在 `chenchen/` 下，整个文件夹可以整体复制到别处运行。

## 运行方式

在**本文件夹内**执行（`cd` 到本目录）：

```powershell
# 1) 仿真动画——带 Panda3D 窗口
python "cartoonall_new_cc.py"

# 2) 仿真动画——无交互自检（不进入 Panda3D 事件循环，只打印进度验证链路/数据）
$env:WRS_HEADLESS='1'; python "cartoonall_new_cc.py"
#   预期输出：Loaded 29 FK steps ... / Complete: 29 FK steps (N updates)
#   注：HEADLESS 仍会初始化 Panda3D 窗口，但不进入事件循环，跑完自动退出。

# 3) 主流程脚本交互运行（会开窗口并在 base.run() 处暂停查看姿态）
python "main_new(1)cc.py"

# 4) 修改主流程后，重新执行并更新关节动作 JSON
python "update_fk_actions.py"
# 可选：先导出到临时文件检查，不覆盖正式动作数据
python "update_fk_actions.py" --output "actions_check.json"

# 5) 真机执行（务必先确认安全、急停可达、机器人在线）
python "real.py"
```

真机前置条件（与源代码一致，未改动机器人配置）：

- 左臂 AUBO：`192.168.110.12:30004`；右臂 AUBO：`192.168.110.11:30004`
- PGIA140 夹爪：串口 `com4`，左 `id=2`、右 `id=1`（共用一个串口设备）
- 需要 `pyaubo_sdk` 等真机驱动环境；`vel=acc=1`

## 已知注意点

1. `real.py` 中的 JSON 路径已改为**相对本文件目录**解析（原文件硬编码了 `xinduncctest` 的绝对路径）。
2. JSON 是已录制的动作数据：**修改 `main_new(1)cc.py` 后运行 `update_fk_actions.py` 重新生成 JSON**，否则动画和真机仍执行旧动作。
3. `cartoonall_new_cc.py` 启动时会校验 JSON 的 `source_file` 与源码中 `fk(...)` 的臂顺序是否一致，不一致会直接报错。
4. 动画里的移液枪初始位姿是硬编码的（`PIPETTE_POS/PIPETTE_ROTMAT`），用于“一开始就持枪”的状态，
   若 `main_new(1)cc.py` 里移液枪摆放或初始关节改动，需要同步这两个常量。
5. 流程末尾停在第 29 步（左臂回到开瓶机，作为下一循环起点），没有回安全位/初始位的收尾动作。
6. 动画回放为关节空间线性插值（每段 16 帧），不做碰撞检测；真机 `move_jnts` 阻塞式逐步执行。

## 固定姿态直线规划（调试中）

本目录新增 `plan_linear_actions.py`，从原始 29 步动作生成 `linear_actions.json`。它使用 WRS `IncrementalNIK.gen_linear_motion` 处理固定姿态的指定段，并逐点检查逆解、关节跳变、TCP 误差和碰撞。两个机械臂的动作顺序不变；夹持状态按动画中的事件切换。规划完全成功后才写文件，失败不会写入部分结果。旧的 JSON 不受影响。

在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -B "0000_examples/xindun_1110/plan_linear_actions.py"
```

当前环境中，步骤 3 的左手指与 table 的网格碰撞检查未通过。需要检查工作台模型、抓取位置、夹爪模型与 TCP 的标定，确认碰撞原因后再运行。不要通过移除障碍物来绕过检查。若文件夹中存在此前生成的 `linear_actions.json`，本次规划失败时它不会被覆盖，应检查生成时间并避免使用旧文件。

生成成功后，可在同一 PowerShell 中使用新文件回放（默认动画仍读取旧 JSON）：

```powershell
$env:WRS_ACTIONS_FILE='linear_actions.json'
.\.venv\Scripts\python.exe -B "0000_examples/xindun_1110/cartoonall_new_cc.py"
Remove-Item Env:WRS_ACTIONS_FILE
```

`real.py --check` 只检查新数据的结构，不连接设备：

```powershell
.\.venv\Scripts\python.exe -B "0000_examples/xindun_1110/real.py" --check
```

真机路径执行尚未接通：本仓库缺少 `robot_con/AUBO/aubo_robot.py`，无法验证 AUBO 的路径接口、采样周期、插补方式和阻塞语义。`real.py` 会在连接机器人前停止；直线段已标出 `execute_linear_path` 的接入位置，但该函数故意报错。提供实际驱动后才能完成对接和真机验证。关节路径点经控制器执行时，点间轨迹是否为 TCP 直线取决于控制器插补，必须通过反馈轨迹验证。

### 实验：调整瓶身抓取高度

可使用环境变量 `WRS_GRASP_Z_OFFSET_M` 改变夹爪在培养瓶上的抓取点，单位为米，默认 0。正值使原始姿态下夹爪 TCP 向世界 Z 上方移动，瓶子不动；因为改变的是瓶子的抓取变换，后续持瓶姿态也会受影响。预抓取点和抓取点一起变化，下降距离仍为 60 mm。此参数仅用于仿真实验，不代表已确认的有效抓取。

例如测试 10 mm，需使用新的文件名，生成动作和规划时均保持环境变量一致：

```powershell
$env:WRS_GRASP_Z_OFFSET_M='0.01'
.\.venv\Scripts\python.exe -B "0000_examples/xindun_1110/update_fk_actions.py" --output "$PWD\0000_examples\xindun_1110\actions_z10mm_new.json"
$env:WRS_ACTIONS_FILE='actions_z10mm_new.json'
.\.venv\Scripts\python.exe -B "0000_examples/xindun_1110/plan_linear_actions.py" --output "$PWD\0000_examples\xindun_1110\linear_z10mm_new.json"
Remove-Item Env:WRS_ACTIONS_FILE
Remove-Item Env:WRS_GRASP_Z_OFFSET_M
```

当前测试 10 mm 和 20 mm 均在第 3 步报告夹爪手指与桌面网格碰撞，因此没有生成对应的完整直线路径。两个 `actions_z*mm_debug.json` 文件只包含重新计算的关节端点，不是直线路径，也不能用于真机执行。回放有偏移的动作文件时同样必须设置对应的 `WRS_GRASP_Z_OFFSET_M`。

### 桌面碰撞检查设置

根据调试要求，`plan_linear_actions.py` 已不将桌面加入障碍物列表；机器人自身、开瓶机和目标物体的检查仍按脚本执行。规划结果会标记 `table_collision_checked: false`。这只能用于仿真调试，不能作为桌面无碰撞的证据，也不能据此确认真机路径安全。上文关于规划时检查桌面及不要移除桌面的说明已不适用于当前设置。

当前仿真规划已恢复第 6 步，并关闭桌面和三个开瓶器的碰撞检查。动作文件标注 `table_collision_checked` 和 `opener_collision_checked` 为 false；机器人自身及目标物体的检查仍按脚本执行。这些路径不能证明与桌面、开瓶器无碰撞。`real.py` 的真机路径接口仍未接通。
