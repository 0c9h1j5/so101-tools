"""Pinned checksums from the locally tested MediaPipe task bundles."""
from hashlib import sha256
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent / "models"
HASHES = {
    "hand_landmarker": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "pose_landmarker_lite": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
}


def verify(name, data):
    if sha256(data).hexdigest() != HASHES[name]:
        raise SystemExit(f"{name} SHA256 불일치")


def checked(name):
    path = DIRECTORY / (name + ".task")
    if not path.is_file():
        raise SystemExit("모델 없음. python download_models.py 를 먼저 실행하세요.")
    verify(name, path.read_bytes())
    return str(path)
