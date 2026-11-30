"""Display the I5Dual, reference bottle, and proposed table placement."""
import argparse

import numpy as np

import real_grasp as grasp
import workcell_followup as followup
import modeling.geometric_model as gm
import visualization.panda.world as wd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset-x-cm", type=float, default=50.0)
    parser.add_argument("--offset-y-cm", type=float, default=-40.0)
    args = parser.parse_args()

    reference_pose = grasp.load_table_reference_pose()
    target = grasp.load_target_mesh(reference_pose[:3, 3], reference_pose[:3, :3])
    table = followup.make_table_obstacle(reference_pose, target)
    requested_offset = np.array([args.offset_x_cm, args.offset_y_cm]) / 100.0
    offset_delta = requested_offset - followup.TABLE_OFFSET_WORLD_XY
    table.set_pos(table.get_pos() + [offset_delta[0], offset_delta[1], 0.0])

    robot = grasp.I5Dual()
    robot.fk("lft_arm", grasp.CONFIGURED_START)
    robot.fk("rgt_arm", followup.RIGHT_START)

    table.set_rgba([.50, .58, .66, .48])
    target.set_rgba([.94, .56, .18, 1.])

    base = wd.World(cam_pos=[3.0, -3.6, 2.6],
                    lookat_pos=[.65, -.1, -.05])
    gm.gen_frame(length=.35).attach_to(base)
    table.attach_to(base)
    target.attach_to(base)
    robot.gen_meshmodel().attach_to(base)

    table_center = (table.get_pos()[:2]
                    + table.get_rotmat()[:2, :2]
                    @ np.mean(table.objtrm.bounds[:, :2], axis=0))
    table_top_z = table.get_pos()[2] + table.objtrm.bounds[1, 2]
    from direct.gui.OnscreenText import OnscreenText
    OnscreenText(
        text=(f"Table center XY: ({table_center[0]:.3f}, {table_center[1]:.3f}) m\n"
              f"Table top Z: {table_top_z:.3f} m\n"
              f"Offset: X {args.offset_x_cm:+g} cm, Y {args.offset_y_cm:+g} cm\n"
              "Long edge: world Y"),
        pos=(-1.28, .91), align=0, scale=.045, fg=(.08, .08, .08, 1.))
    base.run()


if __name__ == "__main__":
    main()
