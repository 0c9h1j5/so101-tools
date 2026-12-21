import tempfile
from pathlib import Path

_ROBOT_CAL_ROOT = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots"
DEFAULT_ROBOT_CAL = str(_ROBOT_CAL_ROOT / "so101_follower" / "hyjun_follower.json")
DEFAULT_SITE_CAL = str(Path.home() / ".cache" / "so101_site_cal.json")
DEFAULT_MUJOCO_SITE_CAL = str(Path.home() / ".cache" / "so101_site_cal_mujoco.json")
DEFAULT_OUT_DIR = str(Path(tempfile.gettempdir()) / "side_arm_grasp")
DEFAULT_SESSION_FILE = str(Path(DEFAULT_OUT_DIR) / "session.json")


def default_robot_cal():
    if Path(DEFAULT_ROBOT_CAL).is_file():
        return DEFAULT_ROBOT_CAL
    old_location = _ROBOT_CAL_ROOT / "so_follower" / "hyjun_follower.json"
    return str(old_location) if old_location.is_file() else DEFAULT_ROBOT_CAL


def default_site_cal():
    return DEFAULT_SITE_CAL
