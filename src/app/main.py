import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths

paths.ensure_import_paths()

import argparse
import importlib

COMMANDS = {
    "run": ("grasp controller (2 cameras + IR -> JEV/LLM -> guarded grasp)", "app.grasp"),
    "calibrate": ("automatic site calibration (camera sweep + IR + work-surface probe)", "app.calibrate"),
    "probe-cameras": ("camera enumeration / probe", "app.probe_cameras"),
    "probe-joint": ("1-degree joint probe diagnostic", "app.probe_1deg"),
    "manual": ("manual controller GUI (root so101_gui)", "app.manual_gui"),
    "follow": ("YOLO object follower + agent bridge", "app.follow_app"),
}


def _top_parser():
    parser = argparse.ArgumentParser(
        prog="so101",
        description="SO-101 unified control program. Subcommands: " + ", ".join(COMMANDS),
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (help_text, _module) in COMMANDS.items():
        sub.add_parser(name, help=help_text, description=help_text)
    return parser


def _command_parser(command):
    help_text, module_name = COMMANDS[command]
    module = importlib.import_module(module_name)
    parser = argparse.ArgumentParser(prog=f"so101 {command}", description=help_text)
    module.add_arguments(parser)
    return parser, module


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        _top_parser().print_help()
        return 0
    if argv[0].startswith("-"):
        command, rest = "run", argv
    else:
        command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        print(f"so101: unknown command {command!r}. Choose from: {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    parser, module = _command_parser(command)
    args = parser.parse_args(rest)
    return module.run(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
