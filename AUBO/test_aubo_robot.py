"""Offline regression tests; all robot interfaces below are simulated."""

import ast
import contextlib
import io
import queue
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robot_con.AUBO import aubo_robot as aubo


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeRuntime:
    def __init__(self, events):
        self.events = events
        self.status = "Stopped"
        self.pending = []
        self.start_pending = ["Stopped", "Running"]

    def getStatus(self):
        if self.pending:
            self.status = self.pending.pop(0)
        return self.status

    def start(self):
        self.events.append("runtime.start")
        self.pending = list(self.start_pending)
        return 0

    def stop(self):
        self.events.append("runtime.stop")
        self.status = "Stopping"
        self.pending = ["Stopping", "Stopped"]
        return 0


class FakeController:
    def __init__(self):
        self.events = []
        self.runtime = FakeRuntime(self.events)
        self.connected = False
        self.logged_in = False
        self.servo = False
        self.servo_pending = []
        self.disable_stuck = False
        self.servo_mode_results = {True: [], False: []}
        self.servo_mode_default = {True: 0, False: 0}
        self.servo_joint_result = 0
        self.servo_joint_results = []
        self.servo_attempts = []
        self.stop_result = 0
        self.exec_id = -1
        self.queue_size = 0
        self.trajectory_queue_size = 0
        self.mode = "Running"
        self.safety = "Normal"
        self.speed_fraction = 1.0
        self.positions = np.zeros(6)
        self.move_result = 0
        self.motion_stalled = False
        self.buffers = {}
        self.buffer_history = {}
        self.buffer_results = {}
        self.buffer_valid_delay = 0.04
        self.buffer_never_valid = False
        self.buffer_start_delay = 0.04
        self.buffer_never_starts = False
        self.buffer_stalled = False
        self.buffer_wrong_endpoint = False
        self.buffer_motion = None
        self.buffer_steady = True
        self.cycle_time = 0.005
        self.trace_messages = []
        self.eval_messages = []
        self.trace_error = None
        self.robot = SimpleNamespace(
            getMotionControl=lambda: self,
            getRobotState=lambda: self,
            getIoControl=lambda: self,
            getRobotConfig=lambda: self,
            getTrace=lambda: self,
        )

    def hasConnected(self):
        return self.connected

    def hasLogined(self):
        return self.logged_in

    def connect(self, ip, port):
        self.connected = True
        return 0

    def login(self, username, password):
        self.logged_in = True
        return 0

    def logout(self):
        self.events.append("logout")
        self.logged_in = False

    def disconnect(self):
        self.events.append("disconnect")
        self.connected = False

    def getRobotNames(self):
        return ["test_robot"]

    def getRobotInterface(self, name):
        return self.robot

    def getRuntimeMachine(self):
        return self.runtime

    def getRobotModeType(self):
        return self.mode

    def getSafetyModeType(self):
        return self.safety

    def getSpeedFraction(self):
        return self.speed_fraction

    def getCycletime(self):
        return self.cycle_time

    def peek(self, count, last_time):
        if self.trace_error is not None:
            raise self.trace_error
        return self.trace_messages[-count:]

    def getExecId(self):
        self._advance_buffer()
        return self.exec_id

    def getQueueSize(self):
        self._advance_buffer()
        return self.queue_size

    def getTrajectoryQueueSize(self):
        self._advance_buffer()
        return self.trajectory_queue_size

    def isSteady(self):
        self._advance_buffer()
        return self.buffer_steady

    def getJointPositions(self):
        self._advance_buffer()
        return self.positions.tolist()

    def isServoModeEnabled(self):
        if self.servo_pending:
            self.servo = self.servo_pending.pop(0)
        return self.servo

    def setServoMode(self, enabled):
        self.events.append(("servo", enabled))
        results = self.servo_mode_results[enabled]
        result = results.pop(0) if results else self.servo_mode_default[enabled]
        if result:
            return result
        self.servo_pending = ([True] if not enabled and self.disable_stuck else [self.servo, enabled])
        return 0

    def moveJoint(self, q, acc, vel, blend, duration):
        self.events.append("moveJoint")
        if self.servo:
            raise AssertionError("MoveJ must not run in servo mode")
        if not self.move_result and not self.motion_stalled:
            self.positions = np.asarray(q)
        return self.move_result

    def servoJoint(self, q, acc, vel, period, lookahead, gain):
        if not self.servo:
            raise AssertionError("servoJoint must not run before servo mode is enabled")
        self.events.append("servoJoint")
        result = self.servo_joint_results.pop(0) if self.servo_joint_results else self.servo_joint_result
        self.servo_attempts.append((np.array(q), result, period, aubo.time.monotonic()))
        if result:
            return result
        self.positions = np.asarray(q)
        return 0

    def stopMove(self, quick, all_tasks):
        self.events.append("stopMove")
        self.stop_args = (quick, all_tasks)
        if not self.stop_result:
            self._stop_buffer()
        return self.stop_result

    def stopJoint(self, acceleration):
        self.events.append("stopJoint")
        self._stop_buffer()
        return 0

    def _stop_buffer(self):
        self.buffer_motion = None
        self.exec_id = -1
        self.queue_size = self.trajectory_queue_size = 0
        self.buffer_steady = True

    def _advance_buffer(self):
        if self.buffer_motion is None:
            return
        record, start = self.buffer_motion
        elapsed = aubo.time.monotonic() - start
        if elapsed < 0:
            return
        self.exec_id = 42
        self.queue_size = self.trajectory_queue_size = 1
        self.buffer_steady = False
        if self.buffer_stalled:
            return
        samples = np.asarray(record["samples"])
        duration = max(0.06, (len(samples) - 1) * record["period"])
        index = min(len(samples) - 1, int(elapsed / duration * (len(samples) - 1)))
        self.positions = samples[index].copy()
        if elapsed >= duration:
            if self.buffer_wrong_endpoint:
                self.positions += 0.1
            self.events.append("buffer.complete")
            self._stop_buffer()

    def pathBufferAlloc(self, name, kind, size):
        self.events.append(("buffer.alloc", name, kind, size))
        result = self.buffer_results.get("alloc", 0)
        if not result:
            self.buffers[name] = {"samples": [], "size": size, "batches": []}
            self.buffer_history[name] = self.buffers[name]
        return result

    def pathBufferAppend(self, name, samples):
        self.events.append(("buffer.append", name))
        result = self.buffer_results.get("append", 0)
        if not result:
            self.buffers[name]["samples"].extend(samples)
            self.buffers[name]["batches"].append(len(samples))
        return result

    def pathBufferEval(self, name, accelerations, velocities, period):
        self.events.append(("buffer.eval", name, accelerations, velocities, period))
        self.trace_messages.extend(self.eval_messages)
        result = self.buffer_results.get("eval", 0)
        if not result:
            self.buffers[name].update(period=period, evaluated_at=aubo.time.monotonic())
        return result

    def pathBufferValid(self, name):
        record = self.buffers[name]
        return (not self.buffer_never_valid and len(record["samples"]) == record["size"]
                and aubo.time.monotonic() >= record["evaluated_at"] + self.buffer_valid_delay)

    def movePathBuffer(self, name):
        self.events.append(("buffer.execute", name))
        if self.servo:
            raise AssertionError("Buffered execution must not enable Servo")
        result = self.buffer_results.get("execute", 0)
        if not result and not self.buffer_never_starts:
            self.buffer_motion = (self.buffers[name], aubo.time.monotonic() + self.buffer_start_delay)
        return result

    def pathBufferFree(self, name):
        self.events.append(("buffer.free", name))
        if self.buffer_motion is not None:
            raise AssertionError("Must not free an executing buffer")
        result = self.buffer_results.get("free", 0)
        if not result:
            del self.buffers[name]
        return result


class AuboOfflineTestCase(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.time_patch = patch.object(aubo, "time", self.clock)
        self.time_patch.start()
        self.addCleanup(self.time_patch.stop)
        self.rpc = FakeController()

    def connect(self, **kwargs):
        return aubo.AuboRobot(rpc_client=self.rpc, state_timeout=2.0, **kwargs)


class AuboLifecycleTests(AuboOfflineTestCase):
    def test_repeated_sessions_run_movej_and_path(self):
        for value in (0.2, 0.4):
            with self.connect() as robot:
                robot.move_jnts([value] * 6)
                robot.move_jntspace_path([[value + 0.1] * 6])
        self.assertEqual(self.rpc.events.count("moveJoint"), 2)
        self.assertEqual(self.rpc.events.count("servoJoint"), 2)
        self.assertEqual(self.rpc.events.count("runtime.start"), 2)
        self.assertEqual(self.rpc.events.count("runtime.stop"), 2)
        self.assertFalse(self.rpc.servo)
        np.testing.assert_allclose(self.rpc.positions, [0.5] * 6)

    def test_residual_servo_is_disabled_before_movej(self):
        self.rpc.servo = True
        with self.connect() as robot:
            robot.move_jnts([0.2] * 6)
        self.assertLess(self.rpc.events.index(("servo", False)), self.rpc.events.index("moveJoint"))

    def test_waits_for_runtime_start_and_previous_stop(self):
        self.rpc.runtime.status = "Stopping"
        self.rpc.runtime.pending = ["Stopping", "Stopping", "Stopped"]
        with self.connect():
            self.assertEqual(self.rpc.runtime.status, "Running")
            self.assertGreaterEqual(self.clock.now, 0.04)

    def test_running_external_runtime_is_not_restarted_or_stopped(self):
        self.rpc.runtime.status = "Running"
        with self.connect() as robot:
            robot.move_jnts([0.2] * 6)
        self.assertNotIn("runtime.start", self.rpc.events)
        self.assertNotIn("runtime.stop", self.rpc.events)

    def test_paused_runtime_is_not_resumed(self):
        self.rpc.runtime.status = "Paused"
        with self.assertRaisesRegex(RuntimeError, "Paused"):
            self.connect()
        self.assertNotIn("runtime.start", self.rpc.events)
        self.assertFalse(self.rpc.connected)

    def test_runtime_start_timeout_disconnects(self):
        self.rpc.runtime.start_pending = []
        with self.assertRaisesRegex(TimeoutError, "等待 Running 超时"):
            self.connect()
        self.assertFalse(self.rpc.connected)
        self.assertNotIn("moveJoint", self.rpc.events)

    def test_unready_states_do_not_send_movej(self):
        for field, value, message in (
                ("mode", "Idle", "刹车"),
                ("safety", "ProtectiveStop", "ProtectiveStop"),
                ("speed_fraction", 0.0, "速度比例为 0")):
            with self.subTest(field=field):
                self.rpc = FakeController()
                setattr(self.rpc, field, value)
                with self.connect() as robot:
                    with self.assertRaisesRegex(RuntimeError, message):
                        robot.move_jnts([0.2] * 6)
                self.assertNotIn("moveJoint", self.rpc.events)

    def test_servo_disable_must_complete_before_movej(self):
        self.rpc.servo = True
        self.rpc.disable_stuck = True
        with self.connect() as robot:
            with self.assertRaisesRegex(TimeoutError, r"setServoMode\(false\)"):
                robot.move_jnts([0.2] * 6)
        self.assertNotIn("moveJoint", self.rpc.events)

    def test_transient_busy_at_either_transition_does_not_replay_path(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                self.rpc = FakeController()
                self.rpc.servo_mode_results[enabled] = [-3, 3, 0]
                output = io.StringIO()
                with self.connect() as robot, contextlib.redirect_stdout(output):
                    robot.move_jnts([0.2] * 6)
                    robot.move_jntspace_path([[0.2] * 6], diagnostic=True)
                self.assertEqual(self.rpc.events.count("moveJoint"), 1)
                self.assertEqual(self.rpc.events.count("servoJoint"), 1)
                self.assertEqual(self.rpc.events.count(("servo", enabled)), 3)
                self.assertNotIn("stopMove", self.rpc.events)
                self.assertFalse(self.rpc.servo)
                mode = str(enabled).lower()
                self.assertIn(f"setServoMode({mode}) 返回 -3（BUSY）", output.getvalue())
                self.assertIn(f"setServoMode({mode}) 已完成", output.getvalue())

    def test_persistent_busy_times_out_with_transition_name(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                self.rpc = FakeController()
                self.rpc.servo = not enabled
                self.rpc.servo_mode_default[enabled] = -3
                with self.connect() as robot:
                    started = self.clock.now
                    mode = str(enabled).lower()
                    with self.assertRaisesRegex(TimeoutError, rf"setServoMode\({mode}\).*持续返回 AUBO_BUSY"):
                        robot._set_servo_mode(enabled)
                    # Enabling also requires a 0.1-second idle grace period.
                    self.assertLess(self.clock.now - started, 2.2)
                self.assertNotIn("servoJoint", self.rpc.events)

    def test_non_busy_mode_error_is_not_retried(self):
        self.rpc.servo_mode_default[True] = -1
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, r"setServoMode\(true\).*AUBO_BAD_STATE"):
                robot.move_jntspace_path([[0.2] * 6])
        self.assertEqual(self.rpc.events.count(("servo", True)), 1)
        self.assertNotIn("servoJoint", self.rpc.events)
        self.assertIn("stopMove", self.rpc.events)

    def test_stop_is_sent_even_if_servo_disable_stays_busy(self):
        self.rpc.servo = True
        self.rpc.servo_mode_default[False] = -3
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, r"已发送停止命令.*setServoMode\(false\)"):
                robot.stop()
        self.assertLess(self.rpc.events.index("stopMove"), self.rpc.events.index(("servo", False)))
        self.assertEqual(self.rpc.stop_args, (True, True))

    def test_stop_falls_back_if_stopmove_is_rejected(self):
        self.rpc.servo = True
        self.rpc.stop_result = -1
        with self.connect() as robot:
            robot.stop()
        self.assertLess(self.rpc.events.index("stopMove"), self.rpc.events.index("stopJoint"))
        self.assertLess(self.rpc.events.index("stopJoint"), self.rpc.events.index(("servo", False)))
        self.assertFalse(self.rpc.servo)

    def test_servo_joint_error_is_preserved_if_cleanup_also_fails(self):
        self.rpc.servo_joint_result = -5
        self.rpc.servo_mode_default[False] = -3
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, r"servoJoint.*-5.*停止清理失败.*setServoMode\(false\)"):
                robot.move_jntspace_path([[0.2] * 6])
        self.assertEqual(self.rpc.events.count("servoJoint"), 1)
        self.assertIn("stopMove", self.rpc.events)

    def test_active_exec_id_cannot_be_mistaken_for_movej_arrival(self):
        self.rpc.exec_id = 8
        with self.connect(motion_timeout=0.5) as robot:
            with self.assertRaisesRegex(TimeoutError, "exec_id=8"):
                robot.move_jnts([0.2] * 6)

    def test_servo_enable_waits_for_exec_id_and_interpolation_queue(self):
        for field, value in (("exec_id", 8), ("trajectory_queue_size", 2)):
            with self.subTest(field=field):
                self.rpc = FakeController()
                setattr(self.rpc, field, value)
                with self.connect() as robot:
                    with self.assertRaisesRegex(TimeoutError, "等待普通运动队列清空超时"):
                        robot.move_jntspace_path([[0.2] * 6])
                self.assertNotIn(("servo", True), self.rpc.events)
                self.assertNotIn("servoJoint", self.rpc.events)

    def test_servo_enable_waits_until_active_motion_releases_exec_id(self):
        with self.connect() as robot:
            idle_at = self.clock.now + 0.2
            with patch.object(self.rpc, "getExecId",
                              side_effect=lambda: 8 if self.clock.now < idle_at else -1):
                robot.move_jntspace_path([[0.2] * 6])
            self.assertGreaterEqual(self.clock.now, idle_at + 0.1)
        self.assertEqual(self.rpc.events.count(("servo", True)), 1)
        self.assertEqual(self.rpc.events.count("servoJoint"), 1)
        self.assertNotIn("stopMove", self.rpc.events)

    def test_path_disable_timeout_stops_robot_without_replaying_trajectory(self):
        self.rpc.servo_mode_default[False] = -3
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, r"setServoMode\(false\).*停止清理失败"):
                robot.move_jntspace_path([[0.2] * 6])
        self.assertEqual(self.rpc.events.count("servoJoint"), 1)
        self.assertEqual(self.rpc.events.count("stopMove"), 1)

    def test_queue_full_retries_same_point_without_gaps_or_duplicate_acceptance(self):
        samples = np.array([[0.2] * 6, [0.3] * 6, [0.4] * 6])
        self.rpc.servo_joint_results = [0, 2, -2, 0, 2, 0]
        interpolation_periods = []

        def interpolate(**kwargs):
            interpolation_periods.append(kwargs["control_frequency"])
            return samples

        fake_toppra = SimpleNamespace(PiecewisePolyTOPPRA=lambda: SimpleNamespace(
            interpolate_by_max_spdacc=interpolate))
        output = io.StringIO()
        with self.connect() as robot, contextlib.redirect_stdout(output), patch.dict(
                "sys.modules", {"motion.trajectory.piecewisepoly_toppra": fake_toppra}):
            robot.move_jnts(samples[0])
            robot.move_jntspace_path(samples, diagnostic=True)
        attempts = self.rpc.servo_attempts
        np.testing.assert_allclose([attempt[0] for attempt in attempts], samples[[0, 1, 1, 1, 2, 2]])
        np.testing.assert_allclose([q for q, result, _, _ in attempts if result == 0], samples)
        self.assertEqual(interpolation_periods, [0.005])
        self.assertTrue(all(period == 0.005 for _, _, period, _ in attempts))
        self.assertTrue(all(right[3] - left[3] >= 0.005 - 1e-10
                            for left, right in zip(attempts, attempts[1:])))
        self.assertEqual(self.rpc.events.count("moveJoint"), 1)
        self.assertNotIn("stopMove", self.rpc.events)
        self.assertFalse(self.rpc.servo)
        self.assertIn("当前插值点 2/3", output.getvalue())
        self.assertIn("队列满等待重试 3 次", output.getvalue())

    def test_persistent_queue_full_stops_without_advancing_or_restarting_path(self):
        samples = np.array([[0.2] * 6, [0.3] * 6, [0.4] * 6])
        self.rpc.servo_joint_results = [0]
        self.rpc.servo_joint_result = 2
        fake_toppra = SimpleNamespace(PiecewisePolyTOPPRA=lambda: SimpleNamespace(
            interpolate_by_max_spdacc=lambda **kwargs: samples))
        with self.connect() as robot, patch.dict(
                "sys.modules", {"motion.trajectory.piecewisepoly_toppra": fake_toppra}):
            started = self.clock.now
            with self.assertRaisesRegex(TimeoutError, "持续返回 AUBO_QUEUE_FULL.*插值点 2/3.*servo_mode=True"):
                robot.move_jntspace_path(samples)
            self.assertLess(self.clock.now - started, 2.3)
        attempts = self.rpc.servo_attempts
        np.testing.assert_allclose([q for q, result, _, _ in attempts if result == 0], samples[:1])
        np.testing.assert_allclose([q for q, _, _, _ in attempts[1:]],
                                   np.repeat(samples[1][None, :], len(attempts) - 1, axis=0))
        self.assertEqual(self.rpc.events.count("stopMove"), 1)
        self.assertFalse(self.rpc.servo)

    def test_queue_full_waits_even_if_normal_command_sleep_is_disabled(self):
        self.rpc.servo_joint_results = [2, 0]
        with self.connect() as robot:
            robot.move_jntspace_path([[0.2] * 6], sleep_after_command=False)
        first, second = self.rpc.servo_attempts
        self.assertGreaterEqual(second[3] - first[3], 0.005 - 1e-10)
        np.testing.assert_allclose(first[0], second[0])
        self.assertNotIn("stopMove", self.rpc.events)

    def test_safety_stop_during_queue_wait_is_not_retried(self):
        self.rpc.servo_joint_results = [2]
        with self.connect() as robot, patch.object(
                self.rpc, "getSafetyModeType",
                side_effect=lambda: "ProtectiveStop" if self.rpc.servo_attempts else "Normal"):
            with self.assertRaisesRegex(RuntimeError, "ProtectiveStop"):
                robot.move_jntspace_path([[0.2] * 6])
        self.assertEqual(len(self.rpc.servo_attempts), 1)
        self.assertIn("stopMove", self.rpc.events)

    def test_rejected_movej_reports_state_and_code(self):
        self.rpc.move_result = -1
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, "-1.*AUBO_BAD_STATE.*robot_mode=Running"):
                robot.move_jnts([0.2] * 6)
        self.assertNotIn("servoJoint", self.rpc.events)

    def test_stationary_empty_queue_is_not_false_arrival(self):
        self.rpc.motion_stalled = True
        output = io.StringIO()
        with self.connect() as robot, contextlib.redirect_stdout(output):
            with self.assertRaisesRegex(TimeoutError, "没有变化.*最大误差=0.200000"):
                robot.move_jnts([0.2] * 6, diagnostic=True)
        self.assertIn("moveJoint 返回 0", output.getvalue())
        self.assertIn("max_joint_error=0.200000", output.getvalue())
        self.assertNotIn("已到位", output.getvalue())
        self.assertLess(self.clock.now, 3.0)

    def test_noop_target_finishes_without_exec_id(self):
        with self.connect() as robot:
            robot.move_jnts([0.0] * 6)
        self.assertLess(self.clock.now, 0.5)

    def test_numeric_enums_are_supported(self):
        self.rpc.runtime.status = 0
        self.rpc.mode = 8
        self.rpc.safety = 1
        with self.connect() as robot:
            robot.move_jnts([0.2] * 6)
        self.assertNotIn("runtime.start", self.rpc.events)


class AuboBufferTests(AuboOfflineTestCase):
    def run_buffer(self, robot, samples, **kwargs):
        fake_toppra = SimpleNamespace(PiecewisePolyTOPPRA=lambda: SimpleNamespace(
            interpolate_by_max_spdacc=lambda **args: samples))
        with patch.dict("sys.modules", {"motion.trajectory.piecewisepoly_toppra": fake_toppra}):
            robot.move_jntspace_path(samples, execution_mode="buffer", **kwargs)

    def execute_events(self):
        return [event for event in self.rpc.events if event[0] == "buffer.execute"]

    def test_interpolated_collision_rejected_before_upload_or_servo(self):
        planned = np.array([[0.0] * 6, [0.2] * 6])
        samples = np.array([[0.0] * 6, [0.4] * 6, [0.2] * 6])
        seen = []

        def validate(points):
            seen.append(points.copy())
            if np.any(points > 0.3):
                raise ValueError("interpolated collision")

        fake_toppra = SimpleNamespace(PiecewisePolyTOPPRA=lambda: SimpleNamespace(
            interpolate_by_max_spdacc=lambda **kwargs: samples))
        with self.connect() as robot, patch.dict(
                "sys.modules", {"motion.trajectory.piecewisepoly_toppra": fake_toppra}):
            for mode in ("buffer", "servo"):
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "interpolated collision"):
                    robot.move_jntspace_path(planned, execution_mode=mode, sample_validator=validate)
        np.testing.assert_array_equal(seen[0], samples)
        self.assertEqual(self.rpc.buffer_history, {})
        self.assertNotIn("moveJoint", self.rpc.events)
        self.assertNotIn("servoJoint", self.rpc.events)
        self.assertNotIn(("servo", True), self.rpc.events)

    def test_validator_cannot_change_uploaded_samples(self):
        samples = np.array([[0.0] * 6, [0.2] * 6])

        def validate(points):
            self.assertFalse(points.flags.writeable)
            # Even a callback deliberately making its copy writable cannot
            # alter the data sent to the controller.
            points.setflags(write=True)
            points[:] = 2

        with self.connect() as robot:
            self.run_buffer(robot, samples, sample_validator=validate)
        record = next(iter(self.rpc.buffer_history.values()))
        np.testing.assert_array_equal(record["samples"], samples)

    def test_false_validator_result_prevents_upload(self):
        with self.connect() as robot:
            for result in (False, np.bool_(False)):
                with self.subTest(result=type(result)), self.assertRaisesRegex(ValueError, "rejected"):
                    self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]),
                                    sample_validator=lambda points: result)
        self.assertEqual(self.rpc.buffer_history, {})

    def test_buffer_upload_preserves_samples_and_waits_for_arrival_without_servo(self):
        samples = np.linspace(np.zeros(6), np.full(6, 0.3), 23)
        output = io.StringIO()
        with self.connect() as robot, contextlib.redirect_stdout(output):
            self.run_buffer(robot, samples, diagnostic=True)
        self.assertEqual(len(self.execute_events()), 1)
        name = self.execute_events()[0][1]
        self.assertIn(("buffer.alloc", name, 2, 23), self.rpc.events)
        self.assertIn(("buffer.eval", name, [0.8] * 6, [0.5] * 6, 0.005), self.rpc.events)
        record = self.rpc.buffer_history[name]
        np.testing.assert_allclose(record["samples"], samples)
        self.assertEqual(record["batches"], [10, 10, 3])
        np.testing.assert_allclose(self.rpc.positions, samples[-1])
        self.assertLess(self.rpc.events.index("buffer.complete"),
                        self.rpc.events.index(("buffer.free", name)))
        self.assertEqual(self.rpc.buffers, {})
        self.assertNotIn(("servo", True), self.rpc.events)
        self.assertNotIn("servoJoint", self.rpc.events)
        self.assertNotIn("stopMove", self.rpc.events)
        self.assertIn("MovePathBuffer 已执行到位", output.getvalue())

    def test_custom_joint_limits_and_period_match_interpolation_and_buffer_evaluation(self):
        samples = np.linspace(np.zeros(6), np.full(6, 0.1), 12)
        velocities = np.linspace(0.1, 0.6, 6).tolist()
        accelerations = np.linspace(0.2, 0.7, 6).tolist()
        received = {}

        def interpolate(**kwargs):
            received.update(kwargs)
            return samples

        fake_toppra = SimpleNamespace(PiecewisePolyTOPPRA=lambda: SimpleNamespace(
            interpolate_by_max_spdacc=interpolate))
        with self.connect() as robot, patch.dict(
                "sys.modules", {"motion.trajectory.piecewisepoly_toppra": fake_toppra}):
            robot.move_jntspace_path(samples, execution_mode="buffer", control_frequency=0.01,
                                     toppra_vels=velocities, toppra_accs=accelerations)
        name = self.execute_events()[0][1]
        self.assertEqual(received["control_frequency"], 0.01)
        self.assertEqual(received["max_vels"], velocities)
        self.assertEqual(received["max_accs"], accelerations)
        self.assertIn(("buffer.eval", name, accelerations, velocities, 0.01), self.rpc.events)

    def test_invalid_joint_limits_rejected_before_upload(self):
        invalid_options = ({"vel": 0}, {"acc": -0.1}, {"toppra_vels": [0.1] * 5},
                           {"toppra_accs": [float("nan")] * 6},
                           {"toppra_accs": [float("inf")] * 6})
        with self.connect() as robot:
            for options in invalid_options:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]), **options)
        self.assertEqual(self.rpc.buffer_history, {})
        self.assertEqual(self.execute_events(), [])

    def test_eval_rejection_includes_parameters_and_new_alarms_without_executing(self):
        self.rpc.trace_messages = [SimpleNamespace(
            timestamp=1, level="WARNING", code=100, source="test_robot", args=["stale alarm"])]
        # Same timestamp: use the whole message to distinguish fresh alarms.
        self.rpc.eval_messages = [SimpleNamespace(
            timestamp=1, level="ERROR", code=200, source="test_robot", args=["invalid spline parameter"])]
        self.rpc.buffer_results["eval"] = -5
        with self.connect() as robot:
            with self.assertRaises(RuntimeError) as caught:
                self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]), control_frequency=0.01)
        message = str(caught.exception)
        for detail in ("pathBufferEval", "-5", "type=2, points=2, period=0.01 s",
                       "a=[0.8", "v=[0.5", "controller_cycle=0.005", "code=200",
                       "invalid spline parameter", "servo_mode=False"):
            self.assertIn(detail, message)
        self.assertNotIn("stale alarm", message)
        self.assertEqual(self.execute_events(), [])
        self.assertEqual(self.rpc.buffers, {})
        self.assertNotIn("servoJoint", self.rpc.events)

    def test_trace_failure_does_not_mask_eval_rejection_or_prevent_cleanup(self):
        self.rpc.trace_error = RuntimeError("trace unavailable")
        self.rpc.buffer_results["eval"] = -5
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, "pathBufferEval.*-5.*trace unavailable"):
                self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
        self.assertEqual(self.execute_events(), [])
        self.assertEqual(self.rpc.buffers, {})

    def test_closed_path_waits_for_delayed_start_and_full_execution(self):
        samples = np.array([[0.0] * 6, [0.2] * 6, [0.0] * 6])
        self.rpc.buffer_start_delay = 0.4
        with self.connect() as robot:
            started = self.clock.now
            self.run_buffer(robot, samples)
            self.assertGreater(self.clock.now - started, 0.6)
        self.assertIn("buffer.complete", self.rpc.events)
        self.assertEqual(len(self.execute_events()), 1)

    def test_accepted_closed_path_that_never_starts_is_not_success(self):
        self.rpc.buffer_never_starts = True
        samples = np.array([[0.0] * 6, [0.2] * 6, [0.0] * 6])
        with self.connect() as robot:
            with self.assertRaisesRegex(TimeoutError, "MovePathBuffer 未检测到轨迹启动"):
                self.run_buffer(robot, samples)
        self.assertEqual(len(self.execute_events()), 1)
        self.assertIn("stopMove", self.rpc.events)
        self.assertEqual(self.rpc.buffers, {})
        self.assertNotIn("servoJoint", self.rpc.events)

    def test_stalled_buffer_stops_before_free_without_replaying(self):
        self.rpc.buffer_stalled = True
        samples = np.array([[0.0] * 6, [0.2] * 6])
        with self.connect() as robot:
            with self.assertRaisesRegex(TimeoutError, "MovePathBuffer.*没有变化"):
                self.run_buffer(robot, samples)
        name = self.execute_events()[0][1]
        self.assertEqual(len(self.execute_events()), 1)
        self.assertLess(self.rpc.events.index("stopMove"), self.rpc.events.index(("buffer.free", name)))
        self.assertEqual(self.rpc.buffers, {})

    def test_empty_queue_at_wrong_endpoint_is_not_success(self):
        self.rpc.buffer_wrong_endpoint = True
        samples = np.array([[0.0] * 6, [0.2] * 6])
        with self.connect() as robot:
            with self.assertRaisesRegex(TimeoutError, "MovePathBuffer.*最大误差=0.100000"):
                self.run_buffer(robot, samples)
        self.assertIn("buffer.complete", self.rpc.events)
        self.assertIn("stopMove", self.rpc.events)

    def test_evaluation_timeout_never_executes_and_frees_own_buffer(self):
        self.rpc.buffer_never_valid = True
        samples = np.array([[0.0] * 6, [0.2] * 6])
        with self.connect(motion_timeout=0.4) as robot:
            with self.assertRaisesRegex(TimeoutError, "pathBufferValid"):
                self.run_buffer(robot, samples)
        self.assertEqual(self.execute_events(), [])
        self.assertEqual(self.rpc.buffers, {})
        self.assertNotIn("servoJoint", self.rpc.events)

    def test_upload_and_evaluation_errors_do_not_execute_partial_path(self):
        for operation in ("alloc", "append", "eval"):
            with self.subTest(operation=operation):
                self.rpc = FakeController()
                self.rpc.buffer_results[operation] = -5
                with self.connect() as robot:
                    with self.assertRaisesRegex(RuntimeError, "-5.*参数无效"):
                        self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
                self.assertEqual(self.execute_events(), [])
                self.assertEqual(self.rpc.buffers, {})
                self.assertNotIn("servoJoint", self.rpc.events)

    def test_rejected_buffer_execution_stops_and_never_retries(self):
        self.rpc.buffer_results["execute"] = -1
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, "movePathBuffer.*-1"):
                self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
        self.assertEqual(len(self.execute_events()), 1)
        self.assertIn("stopMove", self.rpc.events)
        self.assertEqual(self.rpc.buffers, {})

    def test_start_drift_during_upload_prevents_execution(self):
        valid = self.rpc.pathBufferValid

        def drift(name):
            result = valid(name)
            if result:
                self.rpc.positions += 0.1
            return result

        with self.connect() as robot, patch.object(self.rpc, "pathBufferValid", side_effect=drift):
            with self.assertRaisesRegex(RuntimeError, "未到达 MovePathBuffer 起点"):
                self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
        self.assertEqual(self.execute_events(), [])
        self.assertEqual(self.rpc.buffers, {})

    def test_safety_stop_during_upload_prevents_execution(self):
        valid = self.rpc.pathBufferValid

        def protective_stop(name):
            result = valid(name)
            if result:
                self.rpc.safety = "ProtectiveStop"
            return result

        with self.connect() as robot, patch.object(self.rpc, "pathBufferValid", side_effect=protective_stop):
            with self.assertRaisesRegex(RuntimeError, "ProtectiveStop"):
                self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
        self.assertEqual(self.execute_events(), [])
        self.assertEqual(self.rpc.buffers, {})

    def test_missing_buffer_api_does_not_fall_back_to_streaming(self):
        self.rpc.pathBufferAlloc = None
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, "缺少轨迹缓冲接口: pathBufferAlloc"):
                self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
        self.assertEqual(self.execute_events(), [])
        self.assertNotIn(("servo", True), self.rpc.events)
        self.assertNotIn("servoJoint", self.rpc.events)

    def test_repeated_buffers_use_unique_names_and_leave_other_clients_buffers_alone(self):
        self.rpc.buffers["another_client"] = {"samples": [[1.0] * 6]}
        with self.connect() as robot:
            self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
            self.run_buffer(robot, np.array([[0.2] * 6, [0.0] * 6]))
        names = [event[1] for event in self.execute_events()]
        self.assertEqual(len(set(names)), 2)
        self.assertEqual(set(self.rpc.buffers), {"another_client"})
        self.assertEqual(self.rpc.events.count("buffer.complete"), 2)

    def test_failed_stop_preserves_original_error_and_does_not_free_possible_active_buffer(self):
        self.rpc.buffer_results["execute"] = -5
        self.rpc.stop_result = -1
        with self.connect() as robot, patch.object(self.rpc, "stopJoint", return_value=-1):
            with self.assertRaisesRegex(RuntimeError, "movePathBuffer.*-5.*停止清理失败.*保留轨迹缓冲"):
                self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
        self.assertEqual(len(self.execute_events()), 1)
        name = self.execute_events()[0][1]
        self.assertNotIn(("buffer.free", name), self.rpc.events)
        self.assertIn(name, self.rpc.buffers)

    def test_free_failure_reports_that_motion_has_already_finished(self):
        self.rpc.buffer_results["free"] = -1
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, "已执行到位，但释放缓冲失败"):
                self.run_buffer(robot, np.array([[0.0] * 6, [0.2] * 6]))
        self.assertIn("buffer.complete", self.rpc.events)
        self.assertEqual(len(self.execute_events()), 1)

    def test_noop_buffer_only_checks_start_pose(self):
        with self.connect() as robot:
            self.run_buffer(robot, np.zeros((1, 6)))
        self.assertEqual(self.rpc.buffer_history, {})
        self.assertEqual(self.execute_events(), [])
        self.assertNotIn("servoJoint", self.rpc.events)

    def test_wrong_initial_pose_is_not_moved_implicitly(self):
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, "未到达 MovePathBuffer 起点"):
                self.run_buffer(robot, np.array([[0.1] * 6, [0.2] * 6]))
        self.assertEqual(self.rpc.buffer_history, {})
        self.assertNotIn("moveJoint", self.rpc.events)

    def test_ignored_servo_request_has_sdk_error_meaning(self):
        self.rpc.servo_joint_result = -13
        with self.connect() as robot:
            with self.assertRaisesRegex(RuntimeError, "-13.*AUBO_REQUEST_IGNORE.*servo_mode=True"):
                robot.move_jntspace_path([[0.2] * 6])
        self.assertEqual(len(self.rpc.servo_attempts), 1)
        self.assertIn("stopMove", self.rpc.events)


class PickPlaceRealWorkerTests(AuboOfflineTestCase):
    def worker_namespace(self):
        # Exercise the real worker/UI completion methods without starting Panda,
        # Tk, an SDK connection, or any hardware. The RPC below is injected.
        source_path = Path(__file__).resolve().parents[2] / "chenchen/427/pick_place_u4_tracik_pengzhuang_real.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8-sig"))
        gui = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PickPlaceGui")
        methods = [node for node in gui.body if isinstance(node, ast.FunctionDef)
                   and node.name in ("_run_real_motion", "update_real_motion")]
        constants = [node for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id in (
                         "REAL_CONTROL_PERIOD", "REAL_PREGRASP_TOLERANCE") for target in node.targets)]
        namespace = {"np": np, "queue": queue, "os": SimpleNamespace(environ={}),
                     "tk": SimpleNamespace(NORMAL="normal"),
                     "AuboRobot": lambda **kwargs: self.connect(**kwargs)}
        exec(compile(ast.Module(body=constants + methods, type_ignores=[]), str(source_path), "exec"), namespace)
        return namespace

    def run_worker(self, namespace, samples):
        button_states, messages = [], []
        worker = SimpleNamespace(real_motion_events=queue.Queue(), real_motion_running=True,
                                 real_move_button=SimpleNamespace(config=lambda **kwargs: button_states.append(kwargs)),
                                 real_status_var=SimpleNamespace(set=messages.append))
        fake_toppra = SimpleNamespace(PiecewisePolyTOPPRA=lambda: SimpleNamespace(
            interpolate_by_max_spdacc=lambda **kwargs: samples))
        with contextlib.redirect_stdout(io.StringIO()), patch.dict(
                "sys.modules", {"motion.trajectory.piecewisepoly_toppra": fake_toppra}):
            namespace["_run_real_motion"](
                worker, samples, "fake-controller", 30004, 0.1, 0.2)
        namespace["update_real_motion"](worker)
        self.assertFalse(worker.real_motion_running)
        self.assertEqual(button_states, [{"state": "normal"}])
        self.assertFalse(self.rpc.connected)
        return messages

    def test_gui_worker_uses_buffer_and_restores_button_on_success_and_failure(self):
        namespace = self.worker_namespace()
        samples = np.array([[0.1] * 6, [0.2] * 6, [0.3] * 6])

        for fail in (False, True):
            with self.subTest(fail=fail):
                self.rpc = FakeController()
                self.rpc.buffer_results["execute"] = -5 if fail else 0
                messages = self.run_worker(namespace, samples)
                self.assertIn("真机移动失败" if fail else "真机运动完成", messages[-1])
                self.assertEqual(self.rpc.buffers, {})
                self.assertEqual(self.rpc.events.count("moveJoint"), 1)
                self.assertEqual(sum(event[0] == "buffer.execute" for event in self.rpc.events), 1)
                evaluation = next(event for event in self.rpc.events if event[0] == "buffer.eval")
                self.assertEqual(evaluation[2:], ([0.2] * 6, [0.1] * 6, 0.01))
                movej_index = self.rpc.events.index("moveJoint")
                execute_index = next(i for i, event in enumerate(self.rpc.events)
                                     if isinstance(event, tuple) and event[0] == "buffer.execute")
                self.assertLess(self.rpc.events.index(evaluation), movej_index)
                self.assertLess(movej_index, execute_index)
                self.assertNotIn("servoJoint", self.rpc.events)

    def test_preuploaded_buffer_is_released_when_movej_fails(self):
        namespace = self.worker_namespace()
        self.rpc = FakeController()
        self.rpc.move_result = -5
        samples = np.array([[0.1] * 6, [0.2] * 6, [0.3] * 6])

        messages = self.run_worker(namespace, samples)

        self.assertIn("真机移动失败", messages[-1])
        self.assertEqual(self.rpc.buffers, {})
        self.assertEqual(self.rpc.events.count("moveJoint"), 1)
        self.assertEqual(sum(event[0] == "buffer.execute" for event in self.rpc.events), 0)

if __name__ == "__main__":
    unittest.main()
