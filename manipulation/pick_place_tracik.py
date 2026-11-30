"""Pick-and-place planning with TracIK for every Cartesian waypoint.

The planner is intentionally independent from ``pick_place_planner.py``:
approach, lift, transfer, place, and retreat are all interpolated in TCP
space and every interpolated pose is solved with ``robot_s.tracik``.  No
numerical IK fallback and no joint-space RRT are used.

The grasp records use the normal WRS five-item format::

    (jaw_width, jaw_center_pos, jaw_center_rotmat, hnd_pos, hnd_rotmat)

``jaw_center_pos`` and ``jaw_center_rotmat`` are expressed in the object
frame, as in the existing pick-and-place planner.
"""

import inspect

import numpy as np

import basis.robot_math as rm
# from manipulation.joint_path_collision import joint_segment_samples


class TracIKPickPlacePlanner:
    """Cartesian pick-and-place planner whose only IK backend is TracIK."""

    def __init__(self, robot_s, component_name=None, granularity=0.01,
                 collision_joint_step=0.02):
        self.robot_s = robot_s
        self.component_name = component_name
        self.granularity = float(granularity)
        self.collision_joint_step = float(collision_joint_step)
        self._fixed_target = None
        self._contact_hand = None
        self.last_collision_pairs = []
        self.last_endpoint_confs = None
        if not np.isfinite(self.collision_joint_step) or self.collision_joint_step <= 0:
            raise ValueError("collision_joint_step must be finite and positive")
        if self.granularity <= 0.0:
            raise ValueError("granularity must be positive")
        if not callable(getattr(robot_s, "tracik", None)):
            raise TypeError(
                "robot_s must provide tracik(tgt_pos, tgt_rotmat, "
                "seed_jnt_values=..., solver_type=...)"
            )

    def _component_for(self, hndname):
        """Resolve an arm component from the hand name when possible."""
        if self.component_name is not None:
            return self.component_name
        manipulator_dict = getattr(self.robot_s, "manipulator_dict", {})
        if hndname.endswith("_hnd") and hndname[:-4] + "_arm" in manipulator_dict:
            return hndname[:-4] + "_arm"
        if hndname in manipulator_dict:
            return hndname
        if "arm" in manipulator_dict:
            return "arm"
        raise ValueError(
            f"Cannot infer a manipulator component from hand {hndname!r}; "
            "pass component_name explicitly"
        )

    @staticmethod
    def _as_pose(pos, rotmat, name):
        """Validate and copy a position/rotation pair."""
        pos = np.asarray(pos, dtype=float)
        rotmat = np.asarray(rotmat, dtype=float)
        if pos.shape != (3,):
            raise ValueError(f"{name}_pos must have shape (3,)")
        if rotmat.shape != (3, 3):
            raise ValueError(f"{name}_rotmat must have shape (3, 3)")
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(rotmat)):
            raise ValueError(f"{name} contains non-finite values")
        return pos.copy(), rotmat.copy()

    @staticmethod
    def _direction(direction, distance, name):
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (3,):
            raise ValueError(f"{name}_direction must have shape (3,)")
        if not np.all(np.isfinite(direction)):
            raise ValueError(f"{name}_direction contains non-finite values")
        distance = float(distance)
        if not np.isfinite(distance) or distance < 0.0:
            raise ValueError(f"{name}_distance must be a non-negative finite number")
        length = np.linalg.norm(direction)
        if distance > 0.0 and length <= 1e-12:
            raise ValueError(f"{name}_direction must be non-zero when distance > 0")
        if length > 1e-12:
            direction = direction / length
        return direction, distance

    @staticmethod
    def _unpack_grasp(grasp_info):
        if len(grasp_info) != 5:
            raise ValueError(
                "Each grasp record must contain five values: "
                "jaw_width, jaw_center_pos, jaw_center_rotmat, hnd_pos, hnd_rotmat"
            )
        jaw_width, jaw_center_pos, jaw_center_rotmat, _, _ = grasp_info
        jaw_center_pos = np.asarray(jaw_center_pos, dtype=float)
        jaw_center_rotmat = np.asarray(jaw_center_rotmat, dtype=float)
        if jaw_center_pos.shape != (3,) or jaw_center_rotmat.shape != (3, 3):
            raise ValueError("Invalid jaw-center pose in grasp record")
        return float(jaw_width), jaw_center_pos, jaw_center_rotmat

    def _tcp_pose(self, obj_pos, obj_rotmat, grasp_info):
        _, jaw_center_pos, jaw_center_rotmat = self._unpack_grasp(grasp_info)
        return (
            obj_pos + obj_rotmat.dot(jaw_center_pos),
            obj_rotmat.dot(jaw_center_rotmat),
        )

    def _open_jawwidth(self, hndname):
        hand = self.robot_s.hnd_dict[hndname]
        jaw_range = getattr(hand, "jawwidth_rng", None)
        if jaw_range is None:
            raise AttributeError(f"Hand {hndname!r} has no jawwidth_rng")
        return float(jaw_range[1])

    def _set_jawwidth(self, hndname, jawwidth):
        self.robot_s.jaw_to(hndname, float(jawwidth))

    def _tracik(self, tcp_pos, tcp_rotmat, seed, component_name):
        """Solve one TCP pose using TracIK, never the robot's normal IK."""
        if seed is None:
            raise ValueError("A TracIK seed is required for every path")
        tracik_kwargs = {
            "tgt_pos": np.asarray(tcp_pos, dtype=float),
            "tgt_rotmat": np.asarray(tcp_rotmat, dtype=float),
            "seed_jnt_values": np.asarray(seed, dtype=float),
            "solver_type": "Distance",
        }
        # Dual-arm implementations (for example I5) expose the arm selector
        # on tracik(), while single-arm implementations do not.
        if "component_name" in inspect.signature(self.robot_s.tracik).parameters:
            tracik_kwargs["component_name"] = component_name
        conf = self.robot_s.tracik(**tracik_kwargs)
        if conf is None:
            return None
        return self._nearest_conf(conf, seed, component_name)

    def _nearest_conf(self, conf, seed, component_name):
        """Lift an IK result near the preceding point before collision checks."""
        conf = np.asarray(conf, dtype=float)
        if not np.all(np.isfinite(conf)):
            return None
        get_ranges = getattr(self.robot_s, "get_jnt_ranges", None)
        if callable(get_ranges):
            conf = rm.nearest_equivalent_joints(conf, seed, get_ranges(component_name))
            if conf is None:
                return None
        else:
            conf = rm.wrap_to_pi(conf)
        if hasattr(self.robot_s, "is_jnt_values_in_ranges"):
            if not self.robot_s.is_jnt_values_in_ranges(component_name, conf):
                return None
        elif hasattr(self.robot_s, "are_jnts_in_ranges"):
            if not self.robot_s.are_jnts_in_ranges(conf):
                return None
        return conf

    def _collision_free(self, conf, obstacle_list, component_name):
        self.robot_s.fk(component_name, conf)
        if (not callable(getattr(self.robot_s, "is_collided", None))
                or getattr(self.robot_s, "cc", None) is None):
            raise RuntimeError("Pick-and-place planning requires robot collision checking")
        if self.robot_s.is_collided(obstacle_list=obstacle_list):
            self.last_collision_pairs = list(getattr(self.robot_s, "last_collision_pairs", []))
            return False
        if self._fixed_target is not None and callable(
                getattr(self.robot_s, "is_object_collided", None)):
            if self.robot_s.is_object_collided(self._fixed_target, contact_hand=self._contact_hand):
                self.last_collision_pairs = list(getattr(self.robot_s, "last_collision_pairs", []))
                return False
        return True

    def _jaw_motion_collision_free(self, hndname, start, goal, conf,
                                   obstacle_list, component_name):
        # A stationary arm can still collide while the fingers open/close.
        count = max(1, int(np.ceil(abs(goal - start) / 0.002)))
        for width in np.linspace(start, goal, count + 1):
            self._set_jawwidth(hndname, float(width))
            if not self._collision_free(conf, obstacle_list, component_name):
                return False
        return True

    @staticmethod
    def _wrapped_joint_distance(first, second):
        """Return the Euclidean distance between equivalent revolute angles."""
        delta = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
        delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
        return float(np.linalg.norm(delta))

    def _tracik_seed_variants(self, seed, component_name):
        """Try equivalent seed representations near a revolute limit.

        TracIK's Distance metric compares joint values linearly.  For example,
        seeds -3.13 and +3.15 describe nearly the same revolute pose, but the
        solver treats them as roughly 6.28 radians apart.  Near a +/-pi range
        boundary this can make it switch to a distant IK branch.  Lift one
        near-limit joint by one turn so TracIK can continue the same branch;
        returned solutions are still checked against the robot's actual joint
        ranges in ``_tracik``.
        """
        seed = np.asarray(seed, dtype=float)
        variants = [seed.copy()]
        get_ranges = getattr(self.robot_s, "get_jnt_ranges", None)
        if not callable(get_ranges):
            return variants
        ranges = np.asarray(get_ranges(component_name), dtype=float)
        if ranges.shape != (seed.size, 2):
            return variants
        boundary_margin = 0.25
        for index, (lower, upper) in enumerate(ranges):
            offset = None
            if seed[index] - lower < boundary_margin:
                offset = 2.0 * np.pi
            elif upper - seed[index] < boundary_margin:
                offset = -2.0 * np.pi
            if offset is not None:
                lifted_seed = seed.copy()
                lifted_seed[index] += offset
                variants.append(lifted_seed)
        return variants

    def _solve_pose(self, tcp_pos, tcp_rotmat, seed, obstacle_list, component_name):
        candidates = []
        for seed_variant in self._tracik_seed_variants(seed, component_name):
            conf = self._tracik(tcp_pos, tcp_rotmat, seed_variant, component_name)
            if conf is None:
                continue
            # A seed variant may itself differ by a turn. Always select the
            # actual path representation relative to the incoming waypoint.
            conf = self._nearest_conf(conf, seed, component_name)
            if conf is None:
                continue
            if any(self._wrapped_joint_distance(conf, saved) <= 1e-8
                   for saved in candidates):
                continue
            candidates.append(conf)
        candidates.sort(key=lambda conf: np.linalg.norm(conf - seed))
        for conf in candidates:
            if self._collision_free(conf, obstacle_list, component_name):
                return conf
        return None

    def _solve_segment(
        self,
        start_pos,
        start_rotmat,
        goal_pos,
        goal_rotmat,
        seed,
        obstacle_list,
        component_name,
        goal_conf=None,
    ):
        """Solve a straight TCP segment, returning configurations in order."""
        pos_list, rotmat_list = rm.interplate_pos_rotmat(
            np.asarray(start_pos),
            np.asarray(start_rotmat),
            np.asarray(goal_pos),
            np.asarray(goal_rotmat),
            granularity=self.granularity,
        )
        conf_list = []
        # ``seed`` is also the already validated solution for the first
        # waypoint.  Do not solve that pose again: TracIK is allowed to return
        # a different IK branch even when the TCP pose is identical.  Such a
        # re-solve creates a discontinuity at every segment boundary (for
        # example grasp -> depart or transfer -> place approach).  Reuse the
        # incoming configuration exactly and only invoke TracIK for subsequent
        # waypoints, using the previous solution as the next seed.
        current_seed = np.asarray(seed, dtype=float).copy()
        for index, (pos, rotmat) in enumerate(zip(pos_list, rotmat_list)):
            if index == 0:
                conf = current_seed.copy()
                if not self._collision_free(conf, obstacle_list, component_name):
                    return None
            elif index == len(pos_list) - 1 and goal_conf is not None:
                conf = self._nearest_conf(goal_conf, current_seed, component_name)
                if conf is None or not self._collision_free(conf, obstacle_list, component_name):
                    return None
            else:
                conf = self._solve_pose(
                    pos, rotmat, current_seed, obstacle_list, component_name
                )
                if conf is None:
                    return None
            if index:
                for fraction, sample in joint_segment_samples(
                        current_seed, conf, self.collision_joint_step):
                    if 0 < fraction < 1 and not self._collision_free(
                            sample, obstacle_list, component_name):
                        return None
                self.robot_s.fk(component_name, conf)
            conf_list.append(conf.copy())
            current_seed = conf
        return conf_list

    def _held_object_pose(self, conf, rel_obj_pos, rel_obj_rotmat, component_name):
        self.robot_s.fk(component_name, conf)
        obj_pos, obj_rotmat = self.robot_s.cvt_loc_tcp_to_gl(
            component_name, rel_obj_pos, rel_obj_rotmat
        )
        return rm.homomat_from_posrot(obj_pos, obj_rotmat)

    @staticmethod
    def _fixed_object_pose(obj_pos, obj_rotmat):
        return rm.homomat_from_posrot(obj_pos, obj_rotmat)

    def _append_segment(
        self,
        path_conf,
        path_jaw,
        path_objpose,
        segment_conf,
        jawwidth,
        object_mode,
        fixed_pose=None,
        rel_obj_pose=None,
        component_name=None,
    ):
        """Append a segment while removing only its repeated first waypoint."""
        start_index = 1 if path_conf else 0
        for conf in segment_conf[start_index:]:
            path_conf.append(np.asarray(conf, dtype=float).copy())
            path_jaw.append(float(jawwidth))
            if object_mode == "held":
                rel_pos, rel_rotmat = rel_obj_pose
                path_objpose.append(
                    self._held_object_pose(
                        conf, rel_pos, rel_rotmat, component_name
                    )
                )
            else:
                path_objpose.append(np.asarray(fixed_pose, dtype=float).copy())

    def gen_pick_and_place_motion(
        self,
        hndname,
        objcm,
        original_grasp_info_list,
        start_obj_pos,
        start_obj_rotmat,
        goal_obj_pos,
        goal_obj_rotmat,
        obstacle_list=None,
        start_grasp_seed=None,
        place_grasp_seed=None,
        pick_approach_direction=(0.0, 0.0, 1.0),
        pick_approach_distance=0.0,
        pick_depart_direction=(0.0, 0.0, 1.0),
        pick_depart_distance=0.0,
        place_approach_direction=(0.0, 0.0, 1.0),
        place_approach_distance=0.0,
        place_depart_direction=(0.0, 0.0, 1.0),
        place_depart_distance=0.0,
    ):
        """Generate a complete TracIK pick-and-place trajectory.

        Directions are expressed in the world frame.  An approach starts at
        ``grasp_tcp - unit(direction) * distance`` and ends at the grasp TCP;
        a departure starts at the grasp TCP and moves by
        ``unit(direction) * distance``.  The return value is
        ``(conf_list, jawwidth_list, objpose_list, grasp_id)``.  ``None`` is
        returned if no grasp can produce a collision-free TracIK path.
        """
        self.last_endpoint_confs = None
        if obstacle_list is None:
            obstacle_list = []
        if not original_grasp_info_list:
            return None
        start_obj_pos, start_obj_rotmat = self._as_pose(
            start_obj_pos, start_obj_rotmat, "start_obj"
        )
        goal_obj_pos, goal_obj_rotmat = self._as_pose(
            goal_obj_pos, goal_obj_rotmat, "goal_obj"
        )
        pick_app_dir, pick_app_dist = self._direction(
            pick_approach_direction, pick_approach_distance, "pick_approach"
        )
        pick_dep_dir, pick_dep_dist = self._direction(
            pick_depart_direction, pick_depart_distance, "pick_depart"
        )
        place_app_dir, place_app_dist = self._direction(
            place_approach_direction, place_approach_distance, "place_approach"
        )
        place_dep_dir, place_dep_dist = self._direction(
            place_depart_direction, place_depart_distance, "place_depart"
        )
        if start_grasp_seed is None or place_grasp_seed is None:
            raise ValueError("start_grasp_seed and place_grasp_seed are required")

        component_name = self._component_for(hndname)
        old_conf = self.robot_s.get_jnt_values(component_name)
        old_jawwidth = self.robot_s.get_jawwidth(hndname)
        open_jawwidth = self._open_jawwidth(hndname)
        start_fixed_pose = self._fixed_object_pose(start_obj_pos, start_obj_rotmat)
        goal_fixed_pose = self._fixed_object_pose(goal_obj_pos, goal_obj_rotmat)

        for grasp_id, grasp_info in enumerate(original_grasp_info_list):
            held_obj = None
            previous_target, previous_hand = self._fixed_target, self._contact_hand
            try:
                target_obj = objcm.copy()
                target_obj.set_pos(start_obj_pos)
                target_obj.set_rotmat(start_obj_rotmat)
                self._fixed_target, self._contact_hand = target_obj, hndname
                jawwidth, _, _ = self._unpack_grasp(grasp_info)
                self._set_jawwidth(hndname, open_jawwidth)
                start_grasp_pos, start_grasp_rotmat = self._tcp_pose(
                    start_obj_pos, start_obj_rotmat, grasp_info
                )
                goal_grasp_pos, goal_grasp_rotmat = self._tcp_pose(
                    goal_obj_pos, goal_obj_rotmat, grasp_info
                )
                pick_pre_pos = start_grasp_pos - pick_app_dir * pick_app_dist
                pick_depart_pos = start_grasp_pos + pick_dep_dir * pick_dep_dist
                place_pre_pos = goal_grasp_pos - place_app_dir * place_app_dist
                place_depart_pos = goal_grasp_pos + place_dep_dir * place_dep_dist

                pick_pre_conf = self._solve_pose(
                    pick_pre_pos,
                    start_grasp_rotmat,
                    start_grasp_seed,
                    obstacle_list,
                    component_name,
                )
                if pick_pre_conf is None:
                    continue
                pick_approach_conf = self._solve_segment(
                    pick_pre_pos,
                    start_grasp_rotmat,
                    start_grasp_pos,
                    start_grasp_rotmat,
                    pick_pre_conf,
                    obstacle_list,
                    component_name,
                )
                if pick_approach_conf is None:
                    continue
                # Keep the actual last TracIK solution from the continuous
                # approach segment.  Do not replace it with an independently
                # solved grasp configuration from another IK branch.
                start_grasp_conf = pick_approach_conf[-1]

                if not self._jaw_motion_collision_free(
                        hndname, open_jawwidth, jawwidth, start_grasp_conf,
                        obstacle_list, component_name):
                    continue

                path_conf, path_jaw, path_objpose = [], [], []
                self._append_segment(
                    path_conf, path_jaw, path_objpose, pick_approach_conf,
                    open_jawwidth, "fixed", fixed_pose=start_fixed_pose
                )
                # Closing the hand is represented by a duplicate TCP waypoint.
                path_conf.append(start_grasp_conf.copy())
                path_jaw.append(jawwidth)
                path_objpose.append(start_fixed_pose.copy())

                # Attach a private object copy only after the grasp has been
                # reached, so the target object is not treated as an obstacle
                # during the intentional contact motion.
                held_obj = target_obj
                rel_obj_pos, rel_obj_rotmat = self.robot_s.hold(
                    hndname, held_obj, jawwidth
                )
                self._fixed_target = None
                rel_obj_pose = (rel_obj_pos, rel_obj_rotmat)

                pick_depart_conf = self._solve_segment(
                    start_grasp_pos,
                    start_grasp_rotmat,
                    pick_depart_pos,
                    start_grasp_rotmat,
                    start_grasp_conf,
                    obstacle_list,
                    component_name,
                )
                if pick_depart_conf is None:
                    continue
                self._append_segment(
                    path_conf, path_jaw, path_objpose, pick_depart_conf,
                    jawwidth, "held", rel_obj_pose=rel_obj_pose,
                    component_name=component_name
                )

                transfer_conf = self._solve_segment(
                    pick_depart_pos,
                    start_grasp_rotmat,
                    place_pre_pos,
                    goal_grasp_rotmat,
                    pick_depart_conf[-1],
                    obstacle_list,
                    component_name,
                )
                if transfer_conf is None:
                    continue
                self._append_segment(
                    path_conf, path_jaw, path_objpose, transfer_conf,
                    jawwidth, "held", rel_obj_pose=rel_obj_pose,
                    component_name=component_name
                )

                # Continue from the actual transfer endpoint.  This keeps the
                # approach to the place pose on the same IK branch.
                place_pre_conf = transfer_conf[-1]
                place_approach_conf = self._solve_segment(
                    place_pre_pos,
                    goal_grasp_rotmat,
                    goal_grasp_pos,
                    goal_grasp_rotmat,
                    place_pre_conf,
                    obstacle_list,
                    component_name,
                )
                if place_approach_conf is None:
                    continue
                goal_grasp_conf = place_approach_conf[-1]
                self._append_segment(
                    path_conf, path_jaw, path_objpose, place_approach_conf,
                    jawwidth, "held", rel_obj_pose=rel_obj_pose,
                    component_name=component_name
                )

                # Open the hand at the final grasp pose, then retreat with the
                # object fixed at its goal pose.
                self.robot_s.release(hndname, held_obj)
                held_obj = None
                target_obj.set_pos(goal_obj_pos)
                target_obj.set_rotmat(goal_obj_rotmat)
                self._fixed_target = target_obj
                if not self._jaw_motion_collision_free(
                        hndname, jawwidth, open_jawwidth, goal_grasp_conf,
                        obstacle_list, component_name):
                    continue
                path_conf.append(goal_grasp_conf.copy())
                path_jaw.append(open_jawwidth)
                path_objpose.append(goal_fixed_pose.copy())
                self._set_jawwidth(hndname, open_jawwidth)
                place_depart_conf = self._solve_segment(
                    goal_grasp_pos,
                    goal_grasp_rotmat,
                    place_depart_pos,
                    goal_grasp_rotmat,
                    goal_grasp_conf,
                    obstacle_list,
                    component_name,
                )
                if place_depart_conf is None:
                    continue
                self._append_segment(
                    path_conf, path_jaw, path_objpose, place_depart_conf,
                    open_jawwidth, "fixed", fixed_pose=goal_fixed_pose
                )
                self.last_endpoint_confs = (start_grasp_conf.copy(), goal_grasp_conf.copy())
                return path_conf, path_jaw, path_objpose, grasp_id
            finally:
                self._fixed_target, self._contact_hand = previous_target, previous_hand
                if held_obj is not None:
                    try:
                        self.robot_s.release(hndname, held_obj, old_jawwidth)
                    except (AttributeError, TypeError, ValueError):
                        pass
                self.robot_s.fk(component_name, old_conf)
                self._set_jawwidth(hndname, old_jawwidth)
        return None


PickPlacePlannerTracIK = TracIKPickPlacePlanner

__all__ = ["TracIKPickPlacePlanner", "PickPlacePlannerTracIK"]
