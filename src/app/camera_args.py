import argparse


DUAL_UVC_NAME = "GENERAL - UVC"
DUAL_UVC_SIZE = (640, 480)


def normalize_dual_uvc(args):
    if getattr(args, "dual_uvc", False):
        args.cam0_name = getattr(args, "cam0_name", None) or DUAL_UVC_NAME
        args.cam1_name = getattr(args, "cam1_name", None) or DUAL_UVC_NAME
        args.cam_width, args.cam_height = DUAL_UVC_SIZE
        args.cam1_width, args.cam1_height = DUAL_UVC_SIZE


class DualUvcAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True)
        normalize_dual_uvc(namespace)


class CameraDimensionAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if not getattr(namespace, "dual_uvc", False):
            setattr(namespace, self.dest, values)


def add_camera_arguments(parser):
    parser.add_argument("--cam0-name", default=None)
    parser.add_argument("--cam1-name", default=None)
    parser.add_argument("--cam0-id", default=None)
    parser.add_argument("--cam1-id", default=None)
    parser.add_argument("--dual-uvc", action=DualUvcAction, nargs=0, default=False,
                        help="use the two identical GENERAL - UVC 640x480 external cameras")
    parser.add_argument("--cam0-index", type=int, default=None)
    parser.add_argument("--cam1-index", type=int, default=None)
    parser.add_argument("--backend", default="DSHOW")
    parser.add_argument("--cam-width", type=int, default=1280, action=CameraDimensionAction, help="cam0 width")
    parser.add_argument("--cam-height", type=int, default=720, action=CameraDimensionAction, help="cam0 height")
    parser.add_argument("--cam1-width", type=int, default=1920, action=CameraDimensionAction, help="cam1 width")
    parser.add_argument("--cam1-height", type=int, default=1080, action=CameraDimensionAction, help="cam1 height")


def matches_dual_uvc_calibration(dual):
    return all(
        str(getattr(dual, f"{slot}_name", "")).strip().casefold() == DUAL_UVC_NAME.casefold()
        and tuple(getattr(dual, f"{slot}_size", None) or ()) == DUAL_UVC_SIZE
        for slot in ("cam0", "cam1")
    )
