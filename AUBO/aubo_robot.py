"""AUBO robot controller backed by the bundled RPC SDK.

The SDK examples use ``pyaubo_sdk`` but the Python binding is distributed
separately from the headers and DLLs in this repository.  Importing this
module therefore stays offline-safe; the binding is loaded only when an
``AuboRobot`` instance is created.

Joint values are radians.  Cartesian poses use AUBO's
``[x, y, z, rx, ry, rz]`` convention, where the last three values are a
rotation vector in radians and position is in metres.
"""

from __future__ import annotations

import importlib
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np


_SDK_DLL_DIR_HANDLE = None
_RUNTIME_STATES = {0: "Running", 1: "Retracting", 2: "Pausing", 3: "Paused",
                   4: "Stepping", 5: "Stopping", 6: "Stopped", 7: "Aborting"}
_ROBOT_MODES = {-1: "NoController", 0: "Disconnected", 1: "ConfirmSafety",
                2: "Booting", 3: "PowerOff", 4: "PowerOn", 5: "Idle",
                6: "BrakeReleasing", 7: "BackDrive", 8: "Running",
                9: "Maintaince", 10: "Error", 11: "PowerOffing"}
_SAFETY_MODES = {0: "Undefined", 1: "Normal", 2: "ReducedMode", 3: "Recovery",
                 4: "Violation", 5: "ProtectiveStop", 6: "SafeguardStop",
                 7: "SystemEmergencyStop", 8: "RobotEmergencyStop", 9: "Fault"}


def _enum_name(value: Any, names: dict) -> str:
    """Accept SDK enums, their names, and numeric values from older bindings."""
    if isinstance(value, (int, np.integer)):
        return names.get(int(value), str(value))
    return str(getattr(value, "name", value)).rsplit(".", 1)[-1]


def _load_pyaubo_sdk():
    """Load the external Python binding and make the local SDK DLLs visible."""
    global _SDK_DLL_DIR_HANDLE

    sdk_root = Path(__file__).resolve().parent / "aubo_sdk-0.23.1-Windows_AMD64+71831e1"
    candidates = []
    for env_name in ("AUBO_PYAUBO_DIR", "AUBO_SDK_ROOT"):
        value = os.environ.get(env_name)
        if value:
            candidates.extend((Path(value), Path(value) / "lib"))
    candidates.extend((Path(__file__).resolve().parent, sdk_root, sdk_root / "lib"))

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        candidate_text = str(candidate)
        if candidate_text not in sys.path:
            sys.path.insert(0, candidate_text)
        if hasattr(os, "add_dll_directory") and candidate.name == "lib":
            try:
                _SDK_DLL_DIR_HANDLE = os.add_dll_directory(candidate_text)
            except OSError:
                pass

    try:
        return importlib.import_module("pyaubo_sdk")
    except ImportError as exc:
        raise RuntimeError(
            "pyaubo_sdk is not installed. Install the AUBO Python SDK binding "
            "for this Python version, or set AUBO_PYAUBO_DIR to its directory."
        ) from exc


def _as_vector(values: Iterable[float], size: int, name: str) -> list[float]:
    """Validate and convert an SDK vector without silently changing its shape."""
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size != size:
        raise ValueError(f"{name} must contain exactly {size} values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array.tolist()


def _status_or_raise(result: Any, operation: str) -> Any:
    """Raise for the integer error codes returned by pyaubo_sdk methods."""
    if result is None:
        return result
    if isinstance(result, (int, np.integer)) and not isinstance(result, bool) and int(result) != 0:
        code = int(result)
        meaning = {1: "AUBO_BAD_STATE（控制器状态错误）", 2: "AUBO_QUEUE_FULL（规划队列满）",
                   3: "AUBO_BUSY（上一条指令正在执行）", 4: "AUBO_TIMEOUT（超时）",
                   5: "AUBO_INVL_ARGUMENT（参数无效）",
                   13: "AUBO_REQUEST_IGNORE（本次请求被忽略，请检查 Servo 和控制器状态）"}.get(abs(code), "")
        suffix = f": {meaning}" if meaning else ""
        raise RuntimeError(f"AUBO {operation} failed with error code {code}{suffix}")
    return result


def _rotation_vector_to_matrix(rotation_vector: Sequence[float]) -> np.ndarray:
    """Convert an axis-angle rotation vector to a 3x3 rotation matrix."""
    vector = np.asarray(rotation_vector, dtype=float).reshape(3)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


class AuboRobot:
    """Small, UR-controller-shaped wrapper around the AUBO RPC API.

    ``rpc_client`` and ``sdk_module`` are optional injection points for tests;
    normal use should leave both as ``None``.  Constructing this class connects
    to the robot and starts its RPC runtime, so do it only from an explicit
    hardware-control entry point.
    """

    def __init__(
        self,
        robot_ip: str = "127.0.0.1",
        # The current pyaubo_sdk RpcClient uses the controller's RPC port.
        # Keep the address configurable for controllers with a custom setup.
        robot_port: int = 30004,
        username: str = "aubo",
        password: str = "123456",
        robot_name: Optional[str] = None,
        request_timeout_ms: int = 1000,
        motion_timeout: float = 120.0,
        rpc_client: Any = None,
        sdk_module: Any = None,
        auto_start_runtime: bool = True,
        state_timeout: float = 5.0,
    ):
        if motion_timeout <= 0:
            raise ValueError("motion_timeout must be positive")
        if not math.isfinite(state_timeout) or state_timeout <= 0:
            raise ValueError("state_timeout must be finite and positive")
        self.robot_ip = robot_ip
        self.robot_port = int(robot_port)
        self._username = username
        self._password = password
        self.motion_timeout = float(motion_timeout)
        self.state_timeout = float(state_timeout)
        self._runtime_started = False
        self._servo_mode = False
        self._force_zero = np.zeros(6, dtype=float)
        self._sdk = sdk_module
        self._rpc_client = rpc_client
        self._robot = None
        self._motion_control = None
        self._robot_state = None
        self._io_control = None

        try:
            if self._rpc_client is None:
                self._sdk = self._sdk or _load_pyaubo_sdk()
                self._rpc_client = self._sdk.RpcClient()
            if hasattr(self._rpc_client, "setRequestTimeout"):
                _status_or_raise(
                    self._rpc_client.setRequestTimeout(int(request_timeout_ms)),
                    "setRequestTimeout",
                )
            self._connect(username, password, robot_name, auto_start_runtime)
        except Exception:
            self._close_rpc_client()
            raise

    def _connect(
        self,
        username: str,
        password: str,
        robot_name: Optional[str],
        auto_start_runtime: bool,
    ) -> None:
        if not self._rpc_client.hasConnected():
            _status_or_raise(
                self._rpc_client.connect(self.robot_ip, self.robot_port),
                "connect",
            )
        if not self._rpc_client.hasConnected():
            raise ConnectionError(f"Could not connect to AUBO at {self.robot_ip}:{self.robot_port}")

        if not self._rpc_client.hasLogined():
            _status_or_raise(self._rpc_client.login(username, password), "login")
        if not self._rpc_client.hasLogined():
            raise PermissionError("AUBO RPC login failed")

        names = list(self._rpc_client.getRobotNames())
        if not names:
            raise RuntimeError("AUBO RPC returned no robot names")
        if robot_name is None:
            robot_name = names[0]
        if robot_name not in names:
            raise ValueError(f"Unknown AUBO robot name {robot_name!r}; available names: {names}")
        self.robot_name = robot_name
        self._robot = self._rpc_client.getRobotInterface(robot_name)
        self._motion_control = self._robot.getMotionControl()
        self._robot_state = self._robot.getRobotState()
        self._io_control = self._robot.getIoControl()

        if auto_start_runtime:
            self._start_runtime()

    def _wait_for_runtime(self, expected: str) -> None:
        runtime = self._rpc_client.getRuntimeMachine()
        deadline = time.monotonic() + self.state_timeout
        while True:
            state = _enum_name(runtime.getStatus(), _RUNTIME_STATES)
            if state == expected:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"AUBO runtime 等待 {expected} 超时，当前状态={state}")
            time.sleep(0.02)

    def _start_runtime(self) -> None:
        runtime = self._rpc_client.getRuntimeMachine()
        state = _enum_name(runtime.getStatus(), _RUNTIME_STATES)
        if state == "Running":
            return  # Do not stop a runtime started by another client on disconnect.
        if state in ("Stopping", "Aborting"):
            self._wait_for_runtime("Stopped")
        elif state != "Stopped":
            raise RuntimeError(
                f"AUBO runtime 当前为 {state}，请在示教器确认程序状态后重试；未自动恢复暂停程序")
        _status_or_raise(runtime.start(), "runtime start")
        self._runtime_started = True
        self._wait_for_runtime("Running")

    def get_motion_status(self) -> dict:
        """Read diagnostic state without powering on or clearing any stops."""
        def read(call, names=None):
            try:
                value = call()
                return _enum_name(value, names) if names is not None else value
            except Exception as exc:
                return f"读取失败({exc})"

        state, motion = self._robot_state, self._motion_control
        return {
            "robot_mode": read(lambda: state.getRobotModeType(), _ROBOT_MODES),
            "safety_mode": read(lambda: state.getSafetyModeType(), _SAFETY_MODES),
            "runtime": read(lambda: self._rpc_client.getRuntimeMachine().getStatus(), _RUNTIME_STATES),
            "servo_mode": read(lambda: motion.isServoModeEnabled()),
            "speed_fraction": read(lambda: motion.getSpeedFraction()),
            "exec_id": read(lambda: motion.getExecId()),
            "queue_size": read(lambda: motion.getQueueSize()),
            "trajectory_queue_size": read(lambda: motion.getTrajectoryQueueSize()),
            "steady": read(lambda: state.isSteady()),
        }

    @staticmethod
    def _format_motion_status(status: dict) -> str:
        return ", ".join(f"{key}={value}" for key, value in status.items())

    def _check_motion_ready(self, status: dict) -> None:
        problems = []
        if status["robot_mode"] != "Running":
            problems.append("机械臂未就绪，请检查示教器的上电、刹车和运行模式")
        if status["safety_mode"] not in ("Normal", "ReducedMode"):
            problems.append("安全状态不允许运动，请检查示教器的急停/保护停机信息")
        if status["runtime"] != "Running":
            problems.append("runtime 未处于 Running，请检查程序是否暂停或停止")
        fraction = status["speed_fraction"]
        if isinstance(fraction, (int, float, np.number)) and fraction <= 0:
            problems.append("控制器速度比例为 0，请在示教器检查速度滑条")
        if problems:
            raise RuntimeError("；".join(problems) + "；" + self._format_motion_status(status))

    @property
    def rpc_client(self):
        return self._rpc_client

    @property
    def motion_control(self):
        return self._motion_control

    @property
    def robot_state(self):
        return self._robot_state

    @property
    def rtde_c(self):
        """Compatibility alias for code that expects a controller property."""
        return self._motion_control

    @property
    def rtde_r(self):
        """Compatibility alias for code that expects a receiver property."""
        return self._robot_state

    def _wait_for_motion(
        self,
        timeout: Optional[float] = None,
        previous_exec_id: Optional[int] = None,
        verbose: bool = False,
        target_joints: Optional[Sequence[float]] = None,
        require_motion_start: bool = False,
        operation: str = "MoveJ",
    ) -> None:
        """Wait for the queued motion to finish, with a bounded timeout."""
        timeout = self.motion_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + timeout
        if previous_exec_id is None:
            previous_exec_id = self._motion_control.getExecId()
        active_id = None
        steady_since = None
        last_report = time.monotonic()
        last_status = (previous_exec_id, None, None)
        target = None if target_joints is None else np.asarray(target_joints, dtype=float)
        last_position = self.get_jnt_values() if target is not None else None
        last_progress = time.monotonic()
        max_error = None
        start_deadline = time.monotonic() + self.state_timeout
        motion_started = False

        while time.monotonic() < deadline:
            current_id = self._motion_control.getExecId()
            if active_id is None and current_id != -1 and current_id != previous_exec_id:
                active_id = current_id
            elif target is None and active_id is not None and current_id != active_id:
                return

            # A no-op or a very short motion can finish before a new exec id is
            # observable.  Treat a steady, empty queue as completion after a
            # short grace period, while retaining the normal exec-id check.
            queue_size = getattr(self._motion_control, "getQueueSize", lambda: 1)()
            is_steady = getattr(self._robot_state, "isSteady", lambda: False)()
            last_status = (current_id, queue_size, is_steady)
            if active_id is not None or queue_size > 0 or not is_steady:
                motion_started = True
            if target is not None:
                actual = self.get_jnt_values()
                if actual.shape != target.shape or not np.all(np.isfinite(actual)):
                    raise RuntimeError(f"AUBO 返回了无效的实际关节角，无法确认 {operation} 到位")
                max_error = float(np.max(np.abs(actual - target)))
                if np.max(np.abs(actual - last_position)) > 0.0001:
                    last_position = actual.copy()
                    last_progress = time.monotonic()
                    motion_started = True
                if max_error > 0.01 and time.monotonic() - last_progress >= self.state_timeout:
                    status = self.get_motion_status()
                    raise TimeoutError(
                        f"{operation} 关节在 {self.state_timeout:.1f} 秒内没有变化，"
                        f"距目标最大误差={max_error:.6f} rad；"
                        + self._format_motion_status(status))
            if require_motion_start and not motion_started and time.monotonic() >= start_deadline:
                raise TimeoutError(f"AUBO {operation} 未检测到轨迹启动；"
                                   + self._format_motion_status(self.get_motion_status()))
            if (is_steady and current_id == -1 and queue_size == 0
                    and (target is None or max_error <= 0.01)
                    and (not require_motion_start or motion_started)):
                steady_since = steady_since or time.monotonic()
                if time.monotonic() - steady_since >= 0.1:
                    return
            else:
                steady_since = None
            if time.monotonic() - last_report >= 1.0 and (verbose or target is not None):
                status = self.get_motion_status()
                self._check_motion_ready(status)
                if verbose:
                    error = "" if max_error is None else f", max_joint_error={max_error:.6f} rad"
                    print("等待 AUBO 运动: " + self._format_motion_status(status) + error, flush=True)
                last_report = time.monotonic()
            time.sleep(0.01)

        current_id, queue_size, is_steady = last_status
        raise TimeoutError(
            f"AUBO motion did not finish within {timeout:.1f} seconds "
            f"(exec_id={current_id}, queue_size={queue_size}, steady={is_steady}, "
            f"max_joint_error={max_error}); " + self._format_motion_status(self.get_motion_status())
        )

    def move_jnts(
        self,
        jnt_values: Sequence[float],
        vel: float = 0.5,
        acc: float = 0.5,
        wait: bool = True,
        blend_radius: float = 0.0,
        duration: float = 0.0,
        diagnostic: bool = False,
    ):
        q = _as_vector(jnt_values, 6, "jnt_values")
        status = self.get_motion_status()
        if diagnostic:
            print("AUBO MoveJ 前状态: " + self._format_motion_status(status), flush=True)
        self._check_motion_ready(status)
        # The controller can still be in servo mode after an interrupted session.
        # A new Python instance's cached flag does not describe controller state.
        if status["servo_mode"] is True and diagnostic:
            print("AUBO 正在退出上一次残留的 Servo 模式……", flush=True)
        self.stop_servo(diagnostic=diagnostic)
        previous_exec_id = self._motion_control.getExecId() if wait else None
        if diagnostic:
            print("AUBO 正在发送 moveJoint……", flush=True)
        try:
            result = self._motion_control.moveJoint(q, float(acc), float(vel), float(blend_radius), float(duration))
            _status_or_raise(result, "moveJoint")
        except Exception as exc:
            raise RuntimeError(str(exc) + "；" + self._format_motion_status(self.get_motion_status())) from exc
        if diagnostic:
            print(f"AUBO moveJoint 返回 {result}，指令已接受" + ("，等待实际到位……" if wait else ""), flush=True)
        if wait:
            self._wait_for_motion(previous_exec_id=previous_exec_id, verbose=diagnostic, target_joints=q)
            if diagnostic:
                print("AUBO MoveJ 已到位，实际关节角（弧度）:", self.get_jnt_values().tolist(), flush=True)
        return result

    def moveL(
        self,
        pose: Sequence[float],
        vel: float = 0.3,
        acc: float = 0.3,
        wait: bool = True,
        blend_radius: float = 0.0,
        duration: float = 0.0,
    ):
        target = _as_vector(pose, 6, "pose")
        previous_exec_id = self._motion_control.getExecId() if wait else None
        result = self._motion_control.moveLine(
            target, float(acc), float(vel), float(blend_radius), float(duration)
        )
        _status_or_raise(result, "moveLine")
        if wait:
            self._wait_for_motion(previous_exec_id=previous_exec_id)
        return result

    move_l = moveL

    def _wait_for_motion_idle(self) -> None:
        """Wait for normal motion to release the planner before another command."""
        deadline = time.monotonic() + self.state_timeout
        idle_since = None
        while True:
            status = self.get_motion_status()
            self._check_motion_ready(status)
            trajectory_queue = status["trajectory_queue_size"]
            # Older bindings may omit the interpolation-queue getter.
            trajectory_empty = (not isinstance(trajectory_queue, (int, np.integer))
                                or trajectory_queue == 0)
            if (status["exec_id"] == -1 and status["queue_size"] == 0
                    and status["steady"] is True and trajectory_empty):
                if idle_since is None:
                    idle_since = time.monotonic()
                if time.monotonic() - idle_since >= 0.1:
                    return
            else:
                idle_since = None
            if time.monotonic() >= deadline:
                raise TimeoutError("等待普通运动队列清空超时；"
                                   + self._format_motion_status(status))
            time.sleep(0.02)

    def _set_servo_mode(self, enabled: bool, diagnostic: bool = False) -> None:
        self._servo_mode = bool(self._motion_control.isServoModeEnabled())
        if self._servo_mode == enabled:
            return
        operation = f"setServoMode({str(enabled).lower()})"
        if enabled:
            self._wait_for_motion_idle()
        deadline = time.monotonic() + self.state_timeout
        accepted = False
        busy_reported = False
        while True:
            actual = bool(self._motion_control.isServoModeEnabled())
            self._servo_mode = actual
            if actual == enabled:
                if diagnostic:
                    print(f"AUBO {operation} 已完成", flush=True)
                return
            if not accepted:
                result = self._motion_control.setServoMode(enabled)
                busy = (isinstance(result, (int, np.integer))
                        and not isinstance(result, bool) and abs(int(result)) == 3)
                if busy:
                    if diagnostic and not busy_reported:
                        print(f"AUBO {operation} 返回 {result}（BUSY），等待上一段运动结束……", flush=True)
                        busy_reported = True
                    if enabled:
                        self._check_motion_ready(self.get_motion_status())
                else:
                    try:
                        _status_or_raise(result, operation)
                    except Exception as exc:
                        raise RuntimeError(str(exc) + "；" + self._format_motion_status(self.get_motion_status())) from exc
                    accepted = True
            if time.monotonic() >= deadline:
                status = self.get_motion_status()
                raise TimeoutError(f"AUBO {operation} 在 {self.state_timeout:.1f} 秒内未完成"
                                   + ("（持续返回 AUBO_BUSY）" if not accepted else "")
                                   + "；" + self._format_motion_status(status))
            time.sleep(0.005)

    def servoJ(
        self,
        jnt: Sequence[float],
        time: float = 0.005,
        lookahead_time: float = 0.1,
        gain: float = 200.0,
        wait: bool = True,
        acceleration: float = 0.1,
        velocity: float = 0.2,
    ):
        q = _as_vector(jnt, 6, "jnt")
        if time <= 0:
            raise ValueError("time must be positive")
        self._set_servo_mode(True)
        result = self._motion_control.servoJoint(
            q, float(acceleration), float(velocity), float(time), float(lookahead_time), float(gain)
        )
        _status_or_raise(result, "servoJoint")
        if wait:
            __import__("time").sleep(float(time))
        return result

    def servoL(
        self,
        pose: Sequence[float],
        time: float = 0.005,
        lookahead_time: float = 0.1,
        gain: float = 200.0,
        wait: bool = True,
        acceleration: float = 0.1,
        velocity: float = 0.2,
    ):
        target = _as_vector(pose, 6, "pose")
        if time <= 0:
            raise ValueError("time must be positive")
        self._set_servo_mode(True)
        servo_cartesian = getattr(self._motion_control, "servoCartesion", None)
        if servo_cartesian is None:
            servo_cartesian = getattr(self._motion_control, "servoCartesian", None)
        if servo_cartesian is None:
            raise AttributeError("AUBO SDK does not expose servoCartesion")
        result = servo_cartesian(
            target, float(acceleration), float(velocity), float(time), float(lookahead_time), float(gain)
        )
        _status_or_raise(result, "servoCartesion")
        if wait:
            __import__("time").sleep(float(time))
        return result

    def stop_servo(self, diagnostic: bool = False) -> None:
        """Leave servo mode without stopping a separately queued motion."""
        self._set_servo_mode(False, diagnostic=diagnostic)

    def stop(self, acceleration: float = 1.0, acceleration_rot: float = 1.0) -> None:
        # Send the actual stop first. A failed servo-mode change must never
        # prevent the stop command from reaching the controller.
        errors = []
        stopped = False
        stop_move = getattr(self._motion_control, "stopMove", None)
        if callable(stop_move):
            try:
                _status_or_raise(stop_move(True, True), "stopMove")
                stopped = True
            except Exception as exc:
                errors.append(str(exc))

        # Older bindings expose only motion-type-specific stops. Try them in order so
        # callers do not need to know whether the active command is joint or
        # Cartesian; one may legitimately report BAD_STATE after the other has
        # already stopped the queue.
        fallback_calls = (
            ("stopJoint", lambda: self._motion_control.stopJoint(float(acceleration))),
            ("stopLine", lambda: self._motion_control.stopLine(float(acceleration), float(acceleration_rot))),
        )
        if not stopped:
            for operation, call in fallback_calls:
                try:
                    _status_or_raise(call(), operation)
                    stopped = True
                    break
                except Exception as exc:
                    errors.append(f"{operation}: {exc}")
        servo_error = None
        try:
            self.stop_servo()
        except Exception as exc:
            servo_error = exc
            errors.append(f"退出 Servo 失败: {exc}")
        if not stopped or servo_error is not None:
            prefix = "AUBO 已发送停止命令，但退出 Servo 失败: " if stopped else "AUBO stop failed: "
            raise RuntimeError(prefix + "; ".join(errors))

    def _read_controller_messages(self):
        """Read alarms without consuming or clearing the controller's history."""
        try:
            messages = self._robot.getTrace().peek(20, 0)
            return [
                f"timestamp={msg.timestamp}, level={getattr(msg.level, 'name', msg.level)}, "
                f"code={msg.code}, source={msg.source}, args={list(msg.args)}"
                for msg in messages
            ], None
        except Exception as exc:
            # A missing diagnostic API must never hide the original motion error.
            return [], f"读取控制器告警失败({exc})"

    def _prepare_buffered_path(self, samples: np.ndarray, period: float,
                               diagnostic: bool, max_vels: list,
                               max_accs: list) -> dict:
        """Upload and evaluate a type-2 path buffer without starting motion."""
        motion = self._motion_control
        required = ("pathBufferAlloc", "pathBufferAppend", "pathBufferEval",
                    "pathBufferValid", "movePathBuffer", "pathBufferFree")
        missing = [name for name in required if not callable(getattr(motion, name, None))]
        if missing:
            raise RuntimeError("AUBO SDK 缺少轨迹缓冲接口: " + ", ".join(missing))

        # Buffer evaluation must not overlap a stale host-side Servo stream.
        # The combined GUI path calls this before MoveJ, so any cleanup stays
        # out of the MoveJ -> MovePath handoff.
        self.stop_servo(diagnostic=diagnostic)
        name = "wrs_" + uuid.uuid4().hex[:16]
        buffer = {
            "owner": id(self), "name": name, "samples": samples.copy(),
            "period": float(period), "max_vels": tuple(max_vels),
            "max_accs": tuple(max_accs), "state": "preparing",
        }
        allocated = False
        try:
            _status_or_raise(motion.pathBufferAlloc(name, 2, len(samples)), "pathBufferAlloc")
            allocated = True
            buffer["state"] = "prepared"
            if diagnostic:
                print(f"AUBO 正在上传 MovePath 缓冲轨迹（{len(samples)} 个插值点，"
                      f"周期 {period * 1000:g} ms）……", flush=True)
            # Match the SDK armplay example's ten-point upload batches.
            for offset in range(0, len(samples), 10):
                _status_or_raise(motion.pathBufferAppend(name, samples[offset:offset + 10].tolist()),
                                 f"pathBufferAppend（插值点 {offset + 1}/{len(samples)}）")
            try:
                cycle = self._robot.getRobotConfig().getCycletime()
            except Exception as exc:
                cycle = f"读取失败({exc})"
            eval_context = (f"type=2, points={len(samples)}, period={period:g} s, "
                            f"a={max_accs}, v={max_vels}, controller_cycle={cycle}")
            if diagnostic:
                print("AUBO pathBufferEval 参数: " + eval_context, flush=True)
            previous_messages, _ = self._read_controller_messages()
            try:
                _status_or_raise(motion.pathBufferEval(name, max_accs, max_vels, float(period)),
                                 "pathBufferEval")
                deadline = time.monotonic() + self.motion_timeout
                while not motion.pathBufferValid(name):
                    self._check_motion_ready(self.get_motion_status())
                    if time.monotonic() >= deadline:
                        raise TimeoutError("AUBO pathBufferValid 等待轨迹计算超时")
                    time.sleep(0.02)
            except Exception as eval_exc:
                messages, trace_error = self._read_controller_messages()
                new_messages = [msg for msg in messages if msg not in previous_messages]
                details = trace_error or " | ".join(new_messages) or "未读到新增控制器告警"
                error_type = TimeoutError if isinstance(eval_exc, TimeoutError) else RuntimeError
                raise error_type(f"{eval_exc}；{eval_context}；控制器新增告警: {details}；"
                                 + self._format_motion_status(self.get_motion_status())) from eval_exc
            if diagnostic:
                print("AUBO MovePath 缓冲已准备完成", flush=True)
            return buffer
        except Exception as exc:
            if allocated:
                try:
                    _status_or_raise(motion.pathBufferFree(name), "pathBufferFree")
                    buffer["state"] = "released"
                except Exception as free_exc:
                    buffer["state"] = "orphaned"
                    raise RuntimeError(f"{exc}；释放未执行轨迹缓冲失败: {free_exc}") from exc
            else:
                buffer["state"] = "released"
            raise

    def release_prepared_jntspace_path_buffer(self, buffer: Optional[dict]) -> None:
        """Release a prepared buffer if its motion was never started."""
        if buffer is None or buffer.get("state") != "prepared":
            return
        if buffer.get("owner") != id(self):
            raise ValueError("预上传轨迹缓冲属于另一个 AuboRobot 连接")
        _status_or_raise(self._motion_control.pathBufferFree(buffer["name"]), "pathBufferFree")
        buffer["state"] = "released"

    def prepare_jntspace_path_buffer(
        self,
        samples: Sequence[Sequence[float]],
        control_frequency: float = 0.005,
        vel: float = 0.5,
        acc: float = 0.8,
        toppra_vels: Optional[Sequence[float]] = None,
        toppra_accs: Optional[Sequence[float]] = None,
        diagnostic: bool = False,
    ) -> dict:
        """Pre-upload already interpolated samples so MoveJ can overlap setup."""
        if not math.isfinite(control_frequency) or control_frequency <= 0:
            raise ValueError("control_frequency must be finite and positive")
        points = np.asarray(samples, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 6 or len(points) == 0
                or not np.all(np.isfinite(points))):
            raise ValueError("samples must contain finite 6-joint points")
        max_vels = _as_vector(
            toppra_vels if toppra_vels is not None else [vel] * 6, 6, "toppra_vels")
        max_accs = _as_vector(
            toppra_accs if toppra_accs is not None else [acc] * 6, 6, "toppra_accs")
        if min(max_vels) <= 0 or min(max_accs) <= 0:
            raise ValueError("joint velocity and acceleration limits must be positive")
        return self._prepare_buffered_path(
            points, float(control_frequency), diagnostic, max_vels, max_accs)

    def _execute_buffered_path(self, samples: np.ndarray, period: float, diagnostic: bool,
                               max_vels: list, max_accs: list,
                               motion_idle_verified: bool = False,
                               prepared_buffer: Optional[dict] = None) -> None:
        """Upload recorded samples, then let the controller execute their spline.

        SDK buffer type 2 consumes uniformly sampled joints. It avoids the
        host-side realtime deadlines of servoJoint and does not optimize a new
        path through the sparse waypoints. Each call owns only its unique buffer.
        """
        motion = self._motion_control
        required = ("movePathBuffer", "pathBufferFree")
        missing = [name for name in required if not callable(getattr(motion, name, None))]
        if missing:
            raise RuntimeError("AUBO SDK 缺少轨迹缓冲接口: " + ", ".join(missing))

        self.stop_servo(diagnostic=diagnostic)
        # MoveJ(wait=True) already confirmed the controller is idle. Avoid a
        # second settle wait at the MoveJ -> MovePath handoff, while retaining
        # the physical joint-position check below.
        if not motion_idle_verified:
            self._wait_for_motion_idle()

        def check_start():
            actual = self.get_jnt_values()
            if (actual.shape != (6,) or not np.all(np.isfinite(actual))
                    or np.max(np.abs(actual - samples[0])) > 0.03):
                raise RuntimeError("实际关节角未到达 MovePathBuffer 起点，未执行轨迹")

        if np.max(np.abs(samples - samples[0])) < 1e-9:
            check_start()
            if diagnostic:
                print("AUBO MovePath 无关节位移，已确认位于轨迹起点", flush=True)
            return

        buffer = prepared_buffer
        if buffer is None:
            # For the ordinary MovePath button, fail before uploading if the
            # arm is not already at the planned start. The combined action
            # supplies a pre-uploaded buffer and checks after MoveJ instead.
            check_start()
            buffer = self._prepare_buffered_path(
                samples, period, diagnostic, max_vels, max_accs)
        elif (buffer.get("owner") != id(self) or buffer.get("state") != "prepared"
              or buffer.get("period") != float(period)
              or buffer.get("max_vels") != tuple(max_vels)
              or buffer.get("max_accs") != tuple(max_accs)
              or not np.array_equal(buffer.get("samples"), samples)):
            raise ValueError("预上传轨迹缓冲与当前 MovePath 参数不匹配")
        name = buffer["name"]
        execution_attempted = False
        try:
            # Upload/evaluation can take time. For the combined GUI action it
            # was completed before MoveJ, so MoveJ's arrival check is enough.
            if not motion_idle_verified:
                self._wait_for_motion_idle()
            if motion.isServoModeEnabled():
                raise RuntimeError("AUBO 上传期间进入 Servo 模式，未执行缓冲轨迹")
            check_start()
            previous_exec_id = motion.getExecId()
            execution_attempted = True
            buffer["state"] = "executing"
            _status_or_raise(motion.movePathBuffer(name), "movePathBuffer")
            if diagnostic:
                print("AUBO MovePath 缓冲轨迹已提交，由控制器执行，等待实际到位……", flush=True)
            # A loop can end at its starting pose. An initially empty queue at
            # that pose is not proof that the controller ran the trajectory.
            self._wait_for_motion(previous_exec_id=previous_exec_id, verbose=diagnostic,
                                  target_joints=samples[-1], require_motion_start=True,
                                  operation="MovePathBuffer")
            self._wait_for_motion_idle()
        except Exception as exc:
            cleanup_errors = []
            safe_to_free = not execution_attempted
            if execution_attempted:
                try:
                    self.stop()
                    self._wait_for_motion_idle()
                    safe_to_free = True
                except Exception as stop_exc:
                    cleanup_errors.append(f"停止清理失败: {stop_exc}")
            if safe_to_free and buffer["state"] != "released":
                try:
                    _status_or_raise(motion.pathBufferFree(name), "pathBufferFree")
                    buffer["state"] = "released"
                except Exception as free_exc:
                    cleanup_errors.append(f"释放缓冲失败: {free_exc}")
            elif not safe_to_free:
                buffer["state"] = "orphaned"
                cleanup_errors.append(f"未确认运动已停止，保留轨迹缓冲 {name}")
            if cleanup_errors:
                raise RuntimeError(str(exc) + "；" + "；".join(cleanup_errors)) from exc
            raise
        else:
            try:
                _status_or_raise(motion.pathBufferFree(name), "pathBufferFree")
                buffer["state"] = "released"
            except Exception as exc:
                raise RuntimeError(f"MovePathBuffer 已执行到位，但释放缓冲失败: {exc}") from exc
            if diagnostic:
                print("AUBO MovePathBuffer 已执行到位，轨迹缓冲已释放", flush=True)

    def prepare_jntspace_path(
        self,
        path: Sequence[Sequence[float]],
        interval_time: float = 1.0,
        control_frequency: float = 0.005,
        vel: float = 0.5,
        acc: float = 0.8,
        toppra_vels: Optional[Sequence[float]] = None,
        toppra_accs: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Interpolate a joint path before motion starts.

        This lets a caller prepare TOPPRA samples while the robot is still
        moving with MoveJ, removing the planning/upload pause at the handoff.
        The returned samples are copies and still include the exact endpoints.
        """
        if (not math.isfinite(control_frequency) or control_frequency <= 0
                or not math.isfinite(interval_time) or interval_time <= 0):
            raise ValueError("control_frequency and interval_time must be finite and positive")
        points = np.asarray(path, dtype=float)
        if points.ndim != 2 or points.shape[1] != 6 or len(points) == 0:
            raise ValueError("path must be a non-empty sequence of 6-joint points")
        if not np.all(np.isfinite(points)):
            raise ValueError("path must contain only finite values")
        max_vels = _as_vector(
            toppra_vels if toppra_vels is not None else [vel] * 6,
            6, "toppra_vels")
        max_accs = _as_vector(
            toppra_accs if toppra_accs is not None else [acc] * 6,
            6, "toppra_accs")
        if min(max_vels) <= 0 or min(max_accs) <= 0:
            raise ValueError("joint velocity and acceleration limits must be positive")
        samples = points
        if len(points) > 1:
            try:
                from motion.trajectory.piecewisepoly_toppra import PiecewisePolyTOPPRA
                samples = np.asarray(
                    PiecewisePolyTOPPRA().interpolate_by_max_spdacc(
                        path=points,
                        control_frequency=control_frequency,
                        max_vels=max_vels,
                        max_accs=max_accs,
                        toggle_debug=False,
                    )
                )
            except (ImportError, ModuleNotFoundError):
                segment_count = max(1, int(round(interval_time / control_frequency)))
                samples = np.concatenate(
                    [
                        np.linspace(points[i], points[i + 1], segment_count,
                                    endpoint=False)
                        for i in range(len(points) - 1)
                    ] + [points[-1][None, :]], axis=0)
        samples = np.asarray(samples, dtype=float)
        if (samples.ndim != 2 or samples.shape[1] != 6 or len(samples) == 0
                or not np.all(np.isfinite(samples))):
            raise ValueError("interpolated path must contain finite 6-joint points")
        if (not np.allclose(samples[0], points[0], atol=1e-6, rtol=0)
                or not np.allclose(samples[-1], points[-1], atol=1e-6, rtol=0)):
            raise ValueError("interpolated path endpoints do not match the planned path")
        return samples.copy()

    def move_jntspace_path(
        self,
        path: Sequence[Sequence[float]],
        interval_time: float = 1.0,
        control_frequency: float = 0.005,
        vel: float = 0.5,
        acc: float = 0.8,
        speed_gain: float = 200.0,
        blend: float = 0.0,
        toppra_vels: Optional[Sequence[float]] = None,
        toppra_accs: Optional[Sequence[float]] = None,
        sleep_after_command: bool = True,
        diagnostic: bool = False,
        execution_mode: str = "servo",
        sample_validator=None,
        prepared_samples: Optional[Sequence[Sequence[float]]] = None,
        motion_idle_verified: bool = False,
        prepared_buffer: Optional[dict] = None,
    ):
        """Execute a timed joint path using servo streaming or a recorded buffer.

        ``control_frequency`` is the sample period in seconds. Its 5 ms default
        follows the SDK's servoJoint example; TOPPRA uses the same period.
        ``execution_mode='buffer'`` uploads all samples before execution and
        requires the robot to be at the first point. It ignores servo pacing
        options and never falls back to streaming if buffer execution fails.
        ``prepared_buffer`` may be created before another motion with
        ``prepare_jntspace_path_buffer``; it is consumed and released here.
        ``sample_validator(samples)`` may reject the actual interpolated joint
        path before any buffer upload or servo command. It receives a copy;
        validation cannot change the samples that will be sent to the robot.
        """
        if execution_mode not in ("servo", "buffer"):
            raise ValueError("execution_mode must be 'servo' or 'buffer'")
        if (not math.isfinite(control_frequency) or control_frequency <= 0
                or not math.isfinite(interval_time) or interval_time <= 0):
            raise ValueError("control_frequency and interval_time must be finite and positive")
        points = np.asarray(path, dtype=float)
        if points.ndim != 2 or points.shape[1] != 6 or len(points) == 0:
            raise ValueError("path must be a non-empty sequence of 6-joint points")
        if not np.all(np.isfinite(points)):
            raise ValueError("path must contain only finite values")

        max_vels = _as_vector(toppra_vels if toppra_vels is not None else [vel] * 6, 6, "toppra_vels")
        max_accs = _as_vector(toppra_accs if toppra_accs is not None else [acc] * 6, 6, "toppra_accs")
        if min(max_vels) <= 0 or min(max_accs) <= 0:
            raise ValueError("joint velocity and acceleration limits must be positive")
        samples = (points if prepared_samples is None else
                   np.asarray(prepared_samples, dtype=float).copy())
        if prepared_samples is None and len(points) > 1:
            try:
                from motion.trajectory.piecewisepoly_toppra import PiecewisePolyTOPPRA

                samples = np.asarray(
                    PiecewisePolyTOPPRA().interpolate_by_max_spdacc(
                        path=points,
                        control_frequency=control_frequency,
                        max_vels=max_vels,
                        max_accs=max_accs,
                        toggle_debug=False,
                    )
                )
            except (ImportError, ModuleNotFoundError):
                # Keep the controller usable in a minimal deployment without
                # TOPPRA by linearly sampling each segment at the requested rate.
                segment_count = max(1, int(round(interval_time / control_frequency)))
                samples = np.concatenate(
                    [
                        np.linspace(points[i], points[i + 1], segment_count, endpoint=False)
                        for i in range(len(points) - 1)
                    ]
                    + [points[-1][None, :]],
                    axis=0,
                )

        samples = np.asarray(samples, dtype=float)
        if (samples.ndim != 2 or samples.shape[1] != 6 or len(samples) == 0
                or not np.all(np.isfinite(samples))):
            raise ValueError("interpolated path must contain finite 6-joint points")
        if (not np.allclose(samples[0], points[0], atol=1e-6, rtol=0)
                or not np.allclose(samples[-1], points[-1], atol=1e-6, rtol=0)):
            raise ValueError("interpolated path endpoints do not match the planned path")
        if sample_validator is not None:
            if not callable(sample_validator):
                raise TypeError("sample_validator must be callable")
            validation_samples = samples.copy()
            validation_samples.setflags(write=False)
            validation_result = sample_validator(validation_samples)
            if isinstance(validation_result, (bool, np.bool_)) and not validation_result:
                raise ValueError("Interpolated path rejected by collision validator")
        if execution_mode == "buffer":
            return self._execute_buffered_path(samples, float(control_frequency), diagnostic,
                                               max_vels=max_vels, max_accs=max_accs,
                                               motion_idle_verified=motion_idle_verified,
                                               prepared_buffer=prepared_buffer)

        try:
            self._set_servo_mode(True, diagnostic=diagnostic)
            if diagnostic:
                print(f"AUBO Servo 已开启，开始发送 MovePath（{len(samples)} 个插值点，"
                      f"周期 {control_frequency * 1000:g} ms）", flush=True)
            queue_retries = 0
            for sample_index, q in enumerate(samples, start=1):
                queue_deadline = time.monotonic() + self.state_timeout
                while True:
                    result = self._motion_control.servoJoint(
                        q.tolist(), float(acc), float(vel), float(control_frequency), 0.1, float(speed_gain)
                    )
                    queue_full = (isinstance(result, (int, np.integer))
                                  and not isinstance(result, bool) and abs(int(result)) == 2)
                    if not queue_full:
                        try:
                            _status_or_raise(result, "servoJoint")
                        except Exception as exc:
                            raise RuntimeError(f"{exc}；MovePath 插值点 {sample_index}/{len(samples)}；"
                                               + self._format_motion_status(self.get_motion_status())) from exc
                        break
                    # QUEUE_FULL rejects this point. Wait and resend this exact
                    # point; advancing would silently leave a gap in the path.
                    queue_retries += 1
                    status = self.get_motion_status()
                    self._check_motion_ready(status)
                    if status["servo_mode"] is not True:
                        raise RuntimeError("AUBO 队列等待期间 Servo 模式已退出；"
                                           + self._format_motion_status(status))
                    if time.monotonic() >= queue_deadline:
                        raise TimeoutError(
                            f"AUBO servoJoint 在 {self.state_timeout:.1f} 秒内持续返回 AUBO_QUEUE_FULL；"
                            f"MovePath 插值点 {sample_index}/{len(samples)}；"
                            + self._format_motion_status(status))
                    if diagnostic and queue_retries == 1:
                        print(f"AUBO servoJoint 返回 {result}（QUEUE_FULL），"
                              f"等待后重试当前插值点 {sample_index}/{len(samples)}……", flush=True)
                    # Backpressure must also apply to callers that disable the
                    # normal inter-command sleep. Never catch up with a burst.
                    time.sleep(max(float(control_frequency), 0.005))
                if sleep_after_command:
                    time.sleep(float(control_frequency))
            if diagnostic:
                print(f"AUBO MovePath 轨迹点已全部发送（队列满等待重试 {queue_retries} 次），"
                      "正在退出 Servo……", flush=True)
            self.stop_servo(diagnostic=diagnostic)
        except Exception as exc:
            # Keep the original streaming/mode error if stopping also fails.
            try:
                self.stop()
            except Exception as stop_exc:
                raise RuntimeError(f"{exc}；停止清理失败: {stop_exc}") from exc
            raise
        return None

    def get_jnt_values(self) -> np.ndarray:
        return np.asarray(self._robot_state.getJointPositions(), dtype=float)

    def get_pose(self):
        tcp_pose = _as_vector(self._robot_state.getTcpPose(), 6, "TCP pose")
        return np.asarray(tcp_pose[:3]), _rotation_vector_to_matrix(tcp_pose[3:])

    def getActualTCPPose(self) -> list[float]:
        return _as_vector(self._robot_state.getTcpPose(), 6, "TCP pose")

    def get_torques(self, raw: bool = False) -> np.ndarray:
        getter = getattr(self._robot_state, "getTcpForceSensors", None)
        if getter is None:
            getter = self._robot_state.getTcpForce
        force = np.asarray(_as_vector(getter(), 6, "TCP force"), dtype=float)
        return force if raw else force - self._force_zero

    def zero_torques(self) -> np.ndarray:
        """Set a software force baseline; AUBO's high-level API has no zero call."""
        self._force_zero = self.get_torques(raw=True)
        return self._force_zero.copy()

    def io(self, index: int, level: bool) -> Any:
        return self._io_control.setStandardDigitalOutput(int(index), bool(level))

    def read_io(self, index: int = 0) -> Any:
        return self._io_control.getStandardDigitalInput(int(index))

    def _close_rpc_client(self) -> None:
        if self._runtime_started:
            try:
                self._rpc_client.getRuntimeMachine().stop()
            except Exception:
                pass
            self._runtime_started = False
        if self._rpc_client is None:
            return
        for method_name in ("logout", "disconnect"):
            method = getattr(self._rpc_client, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass

    def disconnect(self) -> None:
        """Stop servo/runtime state and close the RPC session idempotently."""
        if self._servo_mode:
            try:
                self.stop_servo()
            except Exception:
                self._servo_mode = False
        self._close_rpc_client()

    def reconnect(self) -> None:
        self.disconnect()
        if self._rpc_client is None:
            raise RuntimeError("AUBO RPC client is unavailable")
        self._connect(self._username, self._password, getattr(self, "robot_name", None), True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.disconnect()
        return False


# Descriptive aliases for callers migrating from the robot-specific modules.
AUBO_dh50_RPC = AuboRobot
AUBO = AuboRobot


if __name__ == "__main__":
    # robot_ip = os.environ.get("AUBO_ROBOT_IP", "192.168.110.11")
    # robot_port = int(os.environ.get("AUBO_ROBOT_PORT", "30004"))
    # robot = AuboRobot(robot_ip=robot_ip, robot_port=robot_port)


    robot = AuboRobot(robot_ip="192.168.110.12", robot_port=30004)

    try:
        print(robot.get_jnt_values())
        print(robot.getActualTCPPose())
    finally:
        robot.disconnect()
