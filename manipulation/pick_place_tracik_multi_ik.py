"""Multi-IK pick-and-place search, independent of any GUI or robot model.

Endpoint IKs are deduplicated and collision checked, then compatible pick/place
pairs are tried in ascending cyclic L1 joint distance.  Search stops at the
first collision-free, continuous Cartesian TracIK trajectory.  This is an
endpoint-distance heuristic, not a global minimum of the full path length.
Either endpoint can optionally use only the IK obtained from its supplied
seed, with no fallback to the multi-seed pool.
"""

import inspect
from collections import Counter

import numpy as np

import basis.robot_math as rm
from manipulation.pick_place_tracik import TracIKPickPlacePlanner


def wrapped_joint_distance(first, second):
    """Euclidean distance between equivalent revolute joint angles."""
    delta = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.linalg.norm(delta))


class FixedEndpointTracIKPlanner(TracIKPickPlacePlanner):
    """Pin the two contact poses to the endpoint IK pair being evaluated."""

    def __init__(self, robot_s, component_name, start_tcp, goal_tcp,
                 start_conf, goal_conf, granularity):
        super().__init__(robot_s, component_name=component_name,
                         granularity=granularity)
        self._start_tcp = (np.asarray(start_tcp[0], dtype=float).copy(),
                           np.asarray(start_tcp[1], dtype=float).copy())
        self._goal_tcp = (np.asarray(goal_tcp[0], dtype=float).copy(),
                          np.asarray(goal_tcp[1], dtype=float).copy())
        self._start_conf = np.asarray(start_conf, dtype=float).copy()
        self._goal_conf = np.asarray(goal_conf, dtype=float).copy()

    @staticmethod
    def _same_pose(pos, rotmat, reference):
        return (np.allclose(np.asarray(pos, dtype=float), reference[0],
                            rtol=0.0, atol=1e-8)
                and np.allclose(np.asarray(rotmat, dtype=float), reference[1],
                                rtol=0.0, atol=1e-8))

    def _solve_pose(self, tcp_pos, tcp_rotmat, seed, obstacle_list,
                    component_name):
        if self._same_pose(tcp_pos, tcp_rotmat, self._start_tcp):
            candidate = self._nearest_conf(self._start_conf, seed, component_name)
            return (candidate if candidate is not None and self._collision_free(
                candidate, obstacle_list, component_name) else None)
        if self._same_pose(tcp_pos, tcp_rotmat, self._goal_tcp):
            candidate = self._nearest_conf(self._goal_conf, seed, component_name)
            return (candidate if candidate is not None and self._collision_free(
                candidate, obstacle_list, component_name) else None)
        return super()._solve_pose(
            tcp_pos, tcp_rotmat, seed, obstacle_list, component_name
        )


class TracIKMultiIKPickPlacePlanner(TracIKPickPlacePlanner):
    """Enumerate endpoint branches and plan the first feasible ranked pair.

    ``component_name`` selects the moving arm.  Search settings control the
    repeatable random seed pool, IK deduplication distance, and maximum actual
    joint-step norm between successive trajectory waypoints (in radians).
    The robot must provide an enabled collision checker during planning.
    """

    def __init__(self, robot_s, component_name, granularity=0.01,
                 random_trials=128, random_seed=20261022,
                 dedup_tolerance=1e-3, max_joint_step=0.5):
        super().__init__(robot_s, component_name, granularity)
        self.random_trials = int(random_trials)
        self.random_seed = int(random_seed)
        self.dedup_tolerance = float(dedup_tolerance)
        self.max_joint_step = float(max_joint_step)
        self.last_failure_reason = None
        if self.random_trials < 0:
            raise ValueError("random_trials must be non-negative")
        if not np.isfinite(self.dedup_tolerance) or self.dedup_tolerance <= 0:
            raise ValueError("dedup_tolerance must be positive and finite")
        if not np.isfinite(self.max_joint_step) or self.max_joint_step <= 0:
            raise ValueError("max_joint_step must be positive and finite")

    def normalize_jnt_values(self, joint_values):
        """Use the [-pi, pi] equivalent before checking mechanical limits."""
        return rm.wrap_to_pi(joint_values)

    def solve_ik(self, tcp_pos, tcp_rotmat, seed):
        """Solve a single endpoint for preview or multi-seed enumeration."""
        kwargs = dict(tgt_pos=tcp_pos, tgt_rotmat=tcp_rotmat,
                      seed_jnt_values=np.asarray(seed, dtype=float).copy(),
                      solver_type="Distance")
        if "component_name" in inspect.signature(self.robot_s.tracik).parameters:
            kwargs["component_name"] = self.component_name
        solution = self.robot_s.tracik(**kwargs)
        if solution is None:
            return None
        solution = self.normalize_jnt_values(solution)
        if (not np.all(np.isfinite(solution))
                or not self.robot_s.is_jnt_values_in_ranges(
                    self.component_name, solution)):
            return None
        return solution

    def build_seed_pool(self, seed_values=()):
        """Combine supplied seeds, range landmarks, and repeatable samples."""
        ranges = np.asarray(
            self.robot_s.get_jnt_ranges(self.component_name), dtype=float)
        lower, upper = ranges[:, 0], ranges[:, 1]
        seeds = []

        def add_seed(seed):
            seed = np.asarray(seed, dtype=float).reshape(-1)
            if seed.size != len(ranges) or not np.all(np.isfinite(seed)):
                return
            seed = self.normalize_jnt_values(seed)
            if np.any(seed < lower) or np.any(seed > upper):
                return
            if not any(wrapped_joint_distance(seed, old) <= self.dedup_tolerance
                       for old in seeds):
                seeds.append(seed.copy())

        for seed in seed_values:
            add_seed(seed)
        add_seed(np.zeros(len(ranges), dtype=float))
        add_seed((lower + upper) * 0.5)
        add_seed(np.where(np.abs(lower) > np.abs(upper), lower, upper))
        add_seed(np.where(np.abs(lower) > np.abs(upper), upper, lower))
        rng = np.random.default_rng(self.random_seed)
        for _ in range(self.random_trials):
            add_seed(rng.uniform(lower, upper))
        return seeds

    def iter_ik_candidates(self, targets, seeds):
        """Yield a candidate or None after each IK attempt for GUI stepping.

        ``targets`` contains TCP position/rotation pairs, in grasp-list order.
        Deduplication is per grasp, even when different grasps share a TCP.
        This iterator only solves IK; collision filtering belongs to planning.
        """
        for grasp_id, (tcp_pos, tcp_rotmat) in enumerate(targets):
            solutions = []
            for seed in seeds:
                solution = self.solve_ik(tcp_pos, tcp_rotmat, seed)
                if solution is None or any(
                        wrapped_joint_distance(solution, old)
                        <= self.dedup_tolerance for old in solutions):
                    yield None
                    continue
                solutions.append(solution.copy())
                yield {"grasp_id": grasp_id, "conf": solution.copy(),
                       "tcp_pos": np.asarray(tcp_pos, dtype=float).copy(),
                       "tcp_rotmat": np.asarray(tcp_rotmat, dtype=float).copy()}

    def _endpoint_seeds(self, seed, saved_conf, seed_only):
        if not seed_only:
            return self.build_seed_pool([seed, saved_conf])
        seed = self.normalize_jnt_values(seed)
        if (seed.shape != saved_conf.shape or not np.all(np.isfinite(seed))
                or not self.robot_s.is_jnt_values_in_ranges(
                    self.component_name, seed)):
            raise ValueError("Single-IK seed must be finite and within joint ranges")
        # One solve per grasp record: no random seeds, range landmarks, or
        # current-configuration fallback when the selected seed fails.
        return [seed.copy()]

    def _reset_collision_checker(self):
        # Each Cartesian trial registers a temporary held object.  Reset the
        # checker so deleted nodes and reusable masks cannot leak across trials.
        self.robot_s.disable_cc()
        self.robot_s.enable_cc()
        checker = getattr(self.robot_s, "cc", None)
        if checker is None or not getattr(checker, "all_cdelements", ()):
            raise RuntimeError("Robot collision checking could not be enabled")

    def collect_collision_free_ik(self, obj_pos, obj_rotmat, grasps, seeds,
                                  obstacle_list=None, label="IK", hndname=None,
                                  objcm=None):
        """Enumerate independent endpoint IKs and discard robot collisions."""
        self.last_failure_reason = None
        obstacle_list = [] if obstacle_list is None else list(obstacle_list)
        if getattr(self.robot_s, "cc", None) is None:
            raise RuntimeError("Endpoint filtering requires collision checking")
        targets = [self._tcp_pose(obj_pos, obj_rotmat, grasp) for grasp in grasps]
        saved_conf = np.asarray(self.robot_s.get_jnt_values(
            self.component_name), dtype=float).copy()
        saved_width = (None if hndname is None else
                       float(self.robot_s.get_jawwidth(hndname)))
        target = None if objcm is None else objcm.copy()
        if target is not None:
            target.set_pos(obj_pos)
            target.set_rotmat(obj_rotmat)
        solutions, total_solved = [], 0
        rejected_pairs = Counter()
        try:
            for candidate in self.iter_ik_candidates(targets, seeds):
                if candidate is None:
                    continue
                total_solved += 1
                self.robot_s.fk(self.component_name, candidate["conf"])
                if hndname is not None:
                    self.robot_s.jaw_to(hndname, float(grasps[candidate["grasp_id"]][0]))
                if self.robot_s.is_collided(obstacle_list=obstacle_list):
                    rejected_pairs.update(getattr(self.robot_s, "last_collision_pairs", []))
                    continue
                if (target is not None and hasattr(self.robot_s, "is_object_collided")
                        and self.robot_s.is_object_collided(target, contact_hand=hndname)):
                    rejected_pairs.update(getattr(self.robot_s, "last_collision_pairs", []))
                    continue
                solutions.append(candidate)
        finally:
            self.robot_s.fk(self.component_name, saved_conf)
            if saved_width is not None:
                self.robot_s.jaw_to(hndname, saved_width)
        print(f"{label} IK：TracIK 找到 {total_solved} 个独立解，"
              f"碰撞筛选后剩余 {len(solutions)} 个")
        if not solutions:
            if total_solved:
                details = "；".join(f"{a} ↔ {b}"
                                   for (a, b), _ in rejected_pairs.most_common(3))
                self.last_failure_reason = f"{label}端点 IK 全部因碰撞被剔除"
                if details:
                    self.last_failure_reason += f"：{details}"
            else:
                self.last_failure_reason = f"{label}未获得有效 IK（无解或超出关节限位）"
        return solutions

    @staticmethod
    def rank_candidate_pairs(start_solutions, goal_solutions):
        """Rank compatible pairs by sum(abs(cyclic joint differences))."""
        goal_by_grasp = {}
        for candidate in goal_solutions:
            goal_by_grasp.setdefault(candidate["grasp_id"], []).append(candidate)
        pairs = []
        for start in start_solutions:
            for goal in goal_by_grasp.get(start["grasp_id"], []):
                delta = np.asarray(start["conf"]) - np.asarray(goal["conf"])
                delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
                pairs.append((float(np.sum(np.abs(delta))), start, goal))
        return sorted(pairs, key=lambda item: item[0])

    @staticmethod
    def trajectory_max_joint_step(confs):
        """Largest Euclidean step in the actual angles sent to a controller.

        IK deduplication may compare revolute poses modulo 2*pi, but a path
        must preserve its numerical joint representation.  A +pi -> -pi
        transition commands almost a full turn and must not pass this check.
        """
        confs = np.asarray(confs, dtype=float)
        if confs.ndim != 2 or not confs.size or not np.all(np.isfinite(confs)):
            return float("inf")
        if len(confs) <= 1:
            return 0.0
        deltas = np.diff(confs, axis=0)
        return float(np.max(np.linalg.norm(deltas, axis=1)))

    def gen_pick_and_place_motion(
        self, hndname, objcm, original_grasp_info_list,
        start_obj_pos, start_obj_rotmat, goal_obj_pos, goal_obj_rotmat,
        obstacle_list=None, start_grasp_seed=None, place_grasp_seed=None,
        pick_approach_direction=(0.0, 0.0, 1.0), pick_approach_distance=0.0,
        pick_depart_direction=(0.0, 0.0, 1.0), pick_depart_distance=0.0,
        place_approach_direction=(0.0, 0.0, 1.0), place_approach_distance=0.0,
        place_depart_direction=(0.0, 0.0, 1.0), place_depart_distance=0.0,
        progress_callback=None,
        start_seed_only=False, place_seed_only=False,
    ):
        """Return (path_data, start_candidate, goal_candidate, joint_gap).

        ``path_data`` is (conf_list, jawwidth_list, objpose_list, grasp_id),
        where grasp_id indexes the original grasp list.  Each candidate has
        grasp_id, conf, tcp_pos, and tcp_rotmat.  None means no feasible pair.
        ``progress_callback(message)`` can update a GUI; no GUI is required.
        World-frame directions and distances follow TracIKPickPlacePlanner.
        Playback starts at pre-grasp. Robot joints and jaw width are restored
        before returning, including when a trial fails or raises an exception.

        ``start_seed_only`` and ``place_seed_only`` independently restrict
        the corresponding endpoint to one TracIK solve per grasp, using only
        the supplied seed. Unreachable or colliding solutions are discarded
        without trying other seeds. Defaults preserve the multi-IK search.
        """
        self.last_failure_reason = None
        self.last_endpoint_confs = None
        if start_grasp_seed is None or place_grasp_seed is None:
            raise ValueError("start_grasp_seed and place_grasp_seed are required")
        if not original_grasp_info_list:
            return None
        start_obj_pos, start_obj_rotmat = self._as_pose(
            start_obj_pos, start_obj_rotmat, "start_obj")
        goal_obj_pos, goal_obj_rotmat = self._as_pose(
            goal_obj_pos, goal_obj_rotmat, "goal_obj")
        obstacle_list = [] if obstacle_list is None else list(obstacle_list)
        motion_kwargs = dict(
            hndname=hndname, objcm=objcm,
            start_obj_pos=start_obj_pos, start_obj_rotmat=start_obj_rotmat,
            goal_obj_pos=goal_obj_pos, goal_obj_rotmat=goal_obj_rotmat,
            obstacle_list=obstacle_list,
            pick_approach_direction=pick_approach_direction,
            pick_approach_distance=pick_approach_distance,
            pick_depart_direction=pick_depart_direction,
            pick_depart_distance=pick_depart_distance,
            place_approach_direction=place_approach_direction,
            place_approach_distance=place_approach_distance,
            place_depart_direction=place_depart_direction,
            place_depart_distance=place_depart_distance,
        )
        saved_conf = np.asarray(self.robot_s.get_jnt_values(
            self.component_name), dtype=float).copy()
        saved_width = float(self.robot_s.get_jawwidth(hndname))
        try:
            self._reset_collision_checker()
            starts = self.collect_collision_free_ik(
                start_obj_pos, start_obj_rotmat, original_grasp_info_list,
                self._endpoint_seeds(start_grasp_seed, saved_conf, start_seed_only),
                obstacle_list, label="抓取（单 Seed）" if start_seed_only else "抓取",
                hndname=hndname, objcm=objcm)
            start_failure = self.last_failure_reason if not starts else None
            goals = self.collect_collision_free_ik(
                goal_obj_pos, goal_obj_rotmat, original_grasp_info_list,
                self._endpoint_seeds(place_grasp_seed, saved_conf, place_seed_only),
                obstacle_list, label="放置（单 Seed）" if place_seed_only else "放置",
                hndname=hndname, objcm=objcm)
            if not starts or not goals:
                failures = []
                if not starts:
                    failures.append(start_failure or "抓取端点没有可用的 IK")
                if not goals:
                    failures.append(self.last_failure_reason or "放置端点没有可用的 IK")
                self.last_failure_reason = "；".join(failures)
                print(self.last_failure_reason, flush=True)
                return None
            pairs = self.rank_candidate_pairs(starts, goals)
            valid_count = 0
            collision_rejections = Counter()
            continuity_failure = None
            for rank, (joint_gap, start, goal) in enumerate(pairs, start=1):
                if progress_callback is not None:
                    progress_callback(
                        f"按端点关节差值排序规划：第 {rank}/{len(pairs)} 对，"
                        f"累计差值 {joint_gap:.3f} rad")
                self._reset_collision_checker()
                self.robot_s.fk(self.component_name, saved_conf.copy())
                self.robot_s.jaw_to(hndname, saved_width)
                planner = FixedEndpointTracIKPlanner(
                    self.robot_s, self.component_name,
                    (start["tcp_pos"], start["tcp_rotmat"]),
                    (goal["tcp_pos"], goal["tcp_rotmat"]),
                    start["conf"], goal["conf"], self.granularity)
                path_data = planner.gen_pick_and_place_motion(
                    original_grasp_info_list=[
                        original_grasp_info_list[start["grasp_id"]]],
                    start_grasp_seed=start["conf"],
                    place_grasp_seed=goal["conf"], **motion_kwargs)
                if path_data is None:
                    collision_rejections.update(getattr(planner, "last_collision_pairs", []))
                    continue
                max_step = self.trajectory_max_joint_step(path_data[0])
                if not np.isfinite(max_step) or max_step > self.max_joint_step:
                    if continuity_failure is None:
                        points = np.asarray(path_data[0], dtype=float)
                        if (points.ndim == 2 and len(points) > 1
                                and np.all(np.isfinite(points))):
                            deltas = np.abs(np.diff(points, axis=0))
                            index, joint = np.unravel_index(np.argmax(deltas), deltas.shape)
                            first, second = points[index, joint], points[index + 1, joint]
                            continuity_failure = (
                                f"候选轨迹存在关节突变：第 {index + 1}→{index + 2} 点，"
                                f"J{joint + 1} 从 {first:.4f} 到 {second:.4f} rad，"
                                f"关节差范数 {max_step:.4f} rad（上限 {self.max_joint_step:.4f}）")
                            cyclic_delta = abs((second - first + np.pi) % (2 * np.pi) - np.pi)
                            if deltas[index, joint] > np.pi and cyclic_delta < self.max_joint_step:
                                continuity_failure += "；跨越了 ±π 归一化边界"
                        else:
                            continuity_failure = "候选轨迹包含无效关节数据"
                    continue
                valid_count += 1
                # The fixed-endpoint trial sees a one-item grasp list. Restore
                # the original grasp index for consumers of the public result.
                path_data = (*path_data[:3], start["grasp_id"])
                endpoints = planner.last_endpoint_confs
                if isinstance(endpoints, tuple) and len(endpoints) == 2:
                    # GUI previews and printed joints must use the actual
                    # continuous contact values, including any full-turn lift.
                    start = dict(start, conf=endpoints[0].copy())
                    goal = dict(goal, conf=endpoints[1].copy())
                    self.last_endpoint_confs = tuple(conf.copy() for conf in endpoints)
                print(f"IK 路径排序完成：尝试 {rank}/{len(pairs)} 对，"
                      f"{valid_count} 条有效；选中端点累计差值={joint_gap:.6f}，"
                      f"最大步长={max_step:.6f}")
                return path_data, start, goal, joint_gap
            if continuity_failure is not None:
                self.last_failure_reason = continuity_failure
            elif collision_rejections:
                details = "；".join(f"{a} ↔ {b}"
                                   for (a, b), _ in collision_rejections.most_common(3))
                self.last_failure_reason = f"候选路径存在碰撞：{details}"
            else:
                self.last_failure_reason = "候选端点之间的预备或中间位姿未找到可行的连续 IK"
            print(f"IK 路径排序完成：尝试 {len(pairs)} 对，{valid_count} 条有效，"
                  f"未找到同时满足可达、无碰撞、关节步长不超过 "
                  f"{self.max_joint_step:.2f} rad 的路径")
            for (first, second), count in collision_rejections.most_common(5):
                print(f"  路径碰撞：{first} <-> {second}（{count} 次）")
            print(self.last_failure_reason, flush=True)
            return None
        finally:
            try:
                self._reset_collision_checker()
            finally:
                self.robot_s.fk(self.component_name, saved_conf)
                self.robot_s.jaw_to(hndname, saved_width)


__all__ = ["TracIKMultiIKPickPlacePlanner"]
