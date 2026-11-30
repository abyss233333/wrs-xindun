"""Generate fixed-orientation Cartesian segments from the recorded workcell.

This is an offline simulation tool; it never connects to a physical robot.
"""
import argparse
import json
import os

import numpy as np

from cartoonall_new_cc import (_load_scene_with_json_actions,
                               _reset_scene_with_pipette, SCENE_DIR)
from motion.optimization_based.incremental_nik import IncrementalNIK
from update_fk_actions import _write_json_atomic

SOURCE = os.path.join(SCENE_DIR, os.environ.get(
    'WRS_ACTIONS_FILE', 'main_new(1)cc_fk_actions.json'))
OUTPUT = os.path.join(SCENE_DIR, 'linear_actions.json')
# Destination step numbers; the source is the last action of the same arm.
LINEAR_STEPS = {3, 4, 6, 7, 10, 11, 13, 14, 15, 16, 17,
                19, 20, 22, 23, 24, 25, 26, 28, 29}


def rotation_error(a, b):
    return float(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))


def generate(output, spacing, inspect_collision=False, skip_step6=False):
    if os.path.abspath(output) == os.path.abspath(SOURCE):
        raise ValueError('Output must not overwrite the original actions')
    with open(SOURCE, encoding='utf-8') as f:
        payload = json.load(f)
    if abs(float(payload.get('grasp_z_offset_m', 0)) -
           float(os.environ.get('WRS_GRASP_Z_OFFSET_M', '0'))) > 1e-9:
        raise RuntimeError('Action file and WRS_GRASP_Z_OFFSET_M do not match')
    if payload.get('failed_fk_calls') or len(payload.get('actions', [])) != 29:
        raise RuntimeError('Source must contain all 29 successful actions')
    ns = _load_scene_with_json_actions(SOURCE)
    _reset_scene_with_pipette(ns)
    robot = ns['i5']
    planner = IncrementalNIK(robot)
    # User-requested simulation setting: table and openers are not checked.
    obstacles = []
    print('WARNING: table and opener collision checking are disabled for this simulation.', flush=True)
    for name, obstacle in zip(('opener0', 'opener1', 'opener2'), obstacles):
        obstacle.use_mesh_collision = True
        obstacle.collision_label = name
    events = ns['_new_events']
    flask = ns['culture_flask']
    pipette = ns['pipette_gun']
    for action in payload['actions']:
        step, arm = action['step'], action['arm']
        arm_obj = robot.lft_arm if arm == 'lft_arm' else robot.rgt_arm
        start_q = robot.get_jnt_values(arm).copy()
        start_pos, start_rot = (x.copy() for x in arm_obj.get_gl_tcp())
        if skip_step6 and step == 6:
            action['motion_type'] = 'skipped'
            action['jnt_values_rad'] = start_q.tolist()
            print('Step 6: skipped; opener operation will not happen', flush=True)
            continue
        target_q = np.asarray(action['jnt_values_rad'], dtype=float)
        if robot.fk(arm, target_q) != 'succ':
            raise RuntimeError(f'Step {step}: target FK failed')
        goal_pos, goal_rot = (x.copy() for x in arm_obj.get_gl_tcp())
        robot.fk(arm, start_q)
        if skip_step6 and step == 7 and np.linalg.norm(goal_pos - start_pos) < 0.001 and rotation_error(start_rot, goal_rot) < 0.002:
            action['motion_type'] = 'noop'
            action['jnt_values_rad'] = start_q.tolist()
            print('Step 7: already at return pose; no motion', flush=True)
            continue
        if step in LINEAR_STEPS:
            angle = rotation_error(start_rot, goal_rot)
            if angle > 0.002:
                raise RuntimeError(f'Step {step}: orientation differs by {angle:.6f} rad')
            collision_at = []
            collision_details = []
            original_check = robot.is_collided
            def record_collision(*args, **kwargs):
                result = original_check(*args, **kwargs)
                hit = result[0] if isinstance(result, tuple) else result
                if hit:
                    collision_at.append(arm_obj.get_gl_tcp()[0].copy().tolist())
                    collision_details.append((robot.get_jnt_values(arm).copy(),
                                              list(robot.last_collision_pairs),
                                              list(result[1]) if isinstance(result, tuple) else []))
                    saved_pairs = list(robot.last_collision_pairs)
                    for obstacle in obstacles:
                        if original_check([obstacle]):
                            print(f"Collision diagnostic with {obstacle.collision_label}: "
                                  f"{robot.last_collision_pairs}", flush=True)
                    robot.last_collision_pairs = saved_pairs
                return result
            robot.is_collided = record_collision
            try:
                path = planner.gen_linear_motion(
                    component_name=arm, hnd_name=arm.replace('_arm', '_hnd'),
                    start_tcp_pos=start_pos, start_tcp_rotmat=start_rot,
                    goal_tcp_pos=goal_pos, goal_tcp_rotmat=start_rot,
                    obstacle_list=obstacles, granularity=spacing,
                    seed_jnt_values=start_q)
            finally:
                robot.is_collided = original_check
            if path is None or len(path) < 2:
                if inspect_collision and collision_details:
                    import modeling.geometric_model as gm
                    joints, pairs, contacts = collision_details[0]
                    robot.fk(arm, joints)
                    robot.gen_meshmodel().attach_to(ns['base'])
                    labels = {label for pair in pairs for label in pair}
                    for element in robot.cc.all_cdelements:
                        if robot._collision_label(element) in labels:
                            highlight = robot._collision_mesh(element).copy()
                            highlight.set_rgba([1, 0, 0, 0.8])
                            highlight.attach_to(ns['base'])
                    for point in contacts:
                        gm.gen_sphere(pos=np.asarray(point), radius=0.006,
                                      rgba=[1, 1, 0, 1]).attach_to(ns['base'])
                    print(f'Collision inspection: step {step}, red = colliding parts, '
                          f'yellow = reported contact points; {pairs}', flush=True)
                    ns['base'].run()
                raise RuntimeError(f'Step {step}: linear planner failed; '
                                   f'collision pairs: {robot.last_collision_pairs}; '
                                   f'collision TCP (world m): {collision_at}')
            path = [np.asarray(q, dtype=float) for q in path]
            if np.max(np.abs(path[0] - start_q)) > 0.01:
                raise RuntimeError(f'Step {step}: path start differs from actual configuration')
            last = start_q
            for index, q in enumerate(path):
                if np.max(np.abs(q - last)) > 0.10:
                    raise RuntimeError(f'Step {step}, point {index}: joint jump')
                if robot.fk(arm, q) != 'succ':
                    raise RuntimeError(f'Step {step}, point {index}: invalid joints')
                pos, rot = arm_obj.get_gl_tcp()
                expected = start_pos + (goal_pos - start_pos) * index / (len(path) - 1)
                if np.linalg.norm(pos - expected) > 0.001 or rotation_error(rot, start_rot) > 0.002:
                    raise RuntimeError(f'Step {step}, point {index}: TCP deviation too large')
                # Flask may be intentionally touched by the left fingers.
                held = any(info.get('collision_model') is flask for info in robot.lft_oih_infos)
                if not held and robot.is_object_collided(flask, contact_hand='lft_arm'):
                    raise RuntimeError(f'Step {step}, point {index}: target object collision')
                last = q
            pos, rot = arm_obj.get_gl_tcp()
            if np.linalg.norm(pos - goal_pos) > 0.001 or rotation_error(rot, start_rot) > 0.002:
                raise RuntimeError(f'Step {step}: endpoint error too large')
            action['motion_type'] = 'linear'
            action['path_jnt_values_rad'] = [q.tolist() for q in path]
            action['jnt_values_rad'] = path[-1].tolist()
            action['tcp_start_world_m'] = start_pos.tolist()
            action['tcp_goal_world_m'] = goal_pos.tolist()
            print(f'Step {step}: linear, {len(path)} points', flush=True)
        else:
            action['motion_type'] = 'joint'
            if robot.fk(arm, target_q) != 'succ':
                raise RuntimeError(f'Step {step}: FK failed')
            print(f'Step {step}: joint', flush=True)
        for event_step, kind, hand, obj, jawwidth in events:
            if event_step == step and not (kind == 'hold' and obj is pipette):
                getattr(robot, kind)(hand, obj, jawwidth)
    payload['linear_path_spacing_m'] = spacing
    payload['table_collision_checked'] = False
    payload['opener_collision_checked'] = False
    payload['object_events'] = [
        {'after_step': 3, 'action': 'hold', 'arm': 'lft_arm', 'object': 'culture_flask', 'jawwidth_m': 0.075},
        {'after_step': 23, 'action': 'release', 'arm': 'lft_arm', 'object': 'culture_flask', 'jawwidth_m': None},
        {'after_step': 25, 'action': 'hold', 'arm': 'lft_arm', 'object': 'culture_flask', 'jawwidth_m': 0.075},
    ]
    payload['skipped_steps'] = [6] if skip_step6 else []
    payload['format_version'] = 2
    _write_json_atomic(output, payload)
    print(f'Wrote {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=OUTPUT)
    parser.add_argument('--spacing', type=float, default=0.001)
    parser.add_argument('--inspect-collision', action='store_true',
                        help='show the first collision in the Panda3D window')
    parser.add_argument('--skip-step-6', dest='skip_step_6', action='store_true',
                        default=False, help='skip step 6 (simulation only)')
    parser.add_argument('--include-step-6', dest='skip_step_6', action='store_false',
                        help='plan step 6 instead of skipping it')
    args = parser.parse_args()
    if not 0 < args.spacing <= 0.01:
        parser.error('--spacing must be in (0, 0.01] metres')
    generate(args.output, args.spacing, args.inspect_collision, args.skip_step_6)
