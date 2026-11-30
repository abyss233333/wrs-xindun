"""Metadata shared by planning, animation and the real-robot data file."""

SCENE_EVENTS = [
    {'after_step': 1, 'action': 'hold', 'arm': 'rgt_arm', 'object': 'pipette_gun', 'jawwidth_m': 0.03},
    {'after_step': 3, 'action': 'hold', 'arm': 'lft_arm', 'object': 'culture_flask', 'jawwidth_m': 0.075},
    {'after_step': 23, 'action': 'release', 'arm': 'lft_arm', 'object': 'culture_flask', 'jawwidth_m': None},
    {'after_step': 25, 'action': 'hold', 'arm': 'lft_arm', 'object': 'culture_flask', 'jawwidth_m': 0.075},
]
GRIPPER_COMMANDS = [
    {'after_step': 0, 'arm': 'lft_arm', 'command': 'open'},
    {'after_step': 3, 'arm': 'lft_arm', 'command': 'close'},
    {'after_step': 23, 'arm': 'lft_arm', 'command': 'open'},
    {'after_step': 25, 'arm': 'lft_arm', 'command': 'close'},
]
