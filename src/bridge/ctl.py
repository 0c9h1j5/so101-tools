
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths

paths.ensure_import_paths()

import argparse
import json
import os
import shutil
import urllib.error
import urllib.request

from domain.config import DEFAULT_SESSION_FILE

def default_session_file():
    return DEFAULT_SESSION_FILE

def _parser():
    ap = argparse.ArgumentParser(description="SO-101 에이전트 브리지 CLI")
    ap.add_argument("--session-file", default=None, help="브리지 세션 JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("snapshot")
    p.add_argument("--out", default=None, help="스냅샷 PNG 를 이 경로로 복사")
    p = sub.add_parser("step")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--joint")
    grp.add_argument("--deltas", help='JSON 또는 k=v 목록, 예: shoulder_lift=3,elbow_flex=-2')
    p.add_argument("--delta", type=float)
    wait_group = p.add_mutually_exclusive_group()
    wait_group.add_argument("--wait", action="store_true", help="정착(settled)할 때까지 기다린다(기본)")
    wait_group.add_argument("--no-wait", action="store_true")
    p.add_argument("--wait-timeout", "--timeout", dest="timeout", type=float, default=6.0)
    p.add_argument("--snapshot", action="store_true", help="이동 뒤 스냅샷도 받기")
    p = sub.add_parser("follow")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--target")
    grp.add_argument("--stop", action="store_true")
    p.add_argument("--invert-x", action="store_true")
    p.add_argument("--invert-y", action="store_true")
    p = sub.add_parser("observe", help="그리드 입힌 3뷰 저장 + JEV/LLM용 상태 JSON")
    p.add_argument("--save-dir", default=None, help="뷰 PNG 저장 폴더 (기본: 세션 out_dir/views)")
    p = sub.add_parser("views", help="현재 3뷰(그리드)만 저장")
    p.add_argument("--save-dir", default=None)
    p = sub.add_parser("act", help="정책 명령 실행 (move_to/move_delta/move_toward_target/raise/lower/gripper/set_target/hold/done)")
    p.add_argument("--action", required=True)
    p.add_argument("--xyz", default=None, help="x,y,z (m)")
    p.add_argument("--delta", default=None, help="dx,dy,dz (m)")
    p.add_argument("--gripper", choices=("open", "close"), default=None)
    p.add_argument("--yaw", type=float, default=None)
    p.add_argument("--pitch", type=float, default=None)
    p.add_argument("--confidence", type=float, default=1.0)
    p.add_argument("--reason", default="agent")
    p.add_argument("--observation-id", default=None, help="observe가 반환한 ID (기본: 직전 observe 값)")
    p.add_argument("--refresh-observation", action="store_true",
                   help="Revalidate an aging observation against a fresh frame before moving")
    p = sub.add_parser("jog", help="단일 관절 소범위 조그 (<=1도, 바닥 근처 자동 축소)")
    p.add_argument("--joint", required=True)
    p.add_argument("--delta", type=float, required=True)
    p.add_argument("--observed-t", type=float, default=None, help="observe의 observed_t_mono (기본: 직전 observe 값)")
    p = sub.add_parser("release-estop")
    for name in ("hold", "release-hold", "estop", "rest", "shutdown"):
        sub.add_parser(name)
    return ap

def _request(info, method, path, body=None, timeout=30.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(info["url"] + path, data=data, method=method)
    req.add_header("Authorization", f"Bearer {info['token']}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())

def parse_deltas(text):
    text = text.strip()
    if text.startswith("{"):
        return json.loads(text)
    deltas = {}
    for part in text.split(","):
        key, sep, value = part.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"expected joint=value, got {part!r}")
        deltas[key.strip()] = float(value)
    return deltas

def _emit(obj):
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")), flush=True)

def main(argv=None):
    args = _parser().parse_args(argv)
    path = args.session_file or default_session_file()
    try:
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        info["url"], info["token"]
    except (OSError, ValueError, KeyError) as e:
        _emit({"ok": False, "error": "no_session", "detail": f"{path}: {e}"})
        return 2

    timeout = 30.0
    if args.cmd == "status":
        call = ("GET", "/status", None)
    elif args.cmd == "snapshot":
        call = ("POST", "/snapshot", {})
    elif args.cmd == "step":
        if args.deltas is not None:
            try:
                deltas = parse_deltas(args.deltas)
            except ValueError as e:
                _emit({"ok": False, "error": "bad_deltas_json", "detail": str(e)})
                return 2
        else:
            if args.delta is None:
                _emit({"ok": False, "error": "missing_delta", "detail": "--joint needs --delta"})
                return 2
            deltas = {args.joint: args.delta}
        body = {"deltas": deltas, "wait": not args.no_wait, "timeout_s": args.timeout, "snapshot": args.snapshot}
        call = ("POST", "/step", body)
        timeout = args.timeout + 15.0
    elif args.cmd == "follow":
        body = {"enabled": not args.stop}
        if not args.stop:
            body.update(target_class=args.target, invert_x=args.invert_x, invert_y=args.invert_y)
        call = ("POST", "/follow", body)
    elif args.cmd == "act":
        body = {"action": args.action, "confidence": args.confidence, "reason": args.reason}
        observation_id = args.observation_id
        if observation_id is None:
            try:
                with open(path + ".last_observe", encoding="utf-8") as f:
                    observation_id = json.load(f).get("observation_id")
            except (OSError, ValueError):
                pass
        if observation_id is not None:
            body["observation_id"] = observation_id
        if args.refresh_observation:
            body["refresh_observation"] = True
        if args.xyz:
            body["xyz_m"] = [float(v) for v in args.xyz.split(",")]
        if args.delta:
            body["delta_m"] = [float(v) for v in args.delta.split(",")]
        if args.gripper:
            body["gripper"] = args.gripper
        if args.yaw is not None:
            body["yaw_deg"] = args.yaw
        if args.pitch is not None:
            body["pitch_deg"] = args.pitch
        call = ("POST", "/act", body)
        timeout = 60.0
    elif args.cmd == "jog":
        body = {"joint": args.joint, "delta_deg": args.delta}
        if args.observed_t is None:
            try:
                with open(path + ".last_observe", encoding="utf-8") as f:
                    item = json.load(f)
                    args.observed_t = item.get("observed_t_mono", item.get("captured_monotonic"))
            except (OSError, ValueError):
                args.observed_t = None
        body["observed_t_mono"] = args.observed_t
        call = ("POST", "/jog", body)
        timeout = 60.0
    elif args.cmd in ("observe", "views"):
        call = ("POST", "/" + args.cmd, {})
        timeout = 60.0
    else:
        call = ("POST", "/" + args.cmd, {})

    try:
        out = _request(info, *call, timeout=timeout)
    except (OSError, ValueError) as e:
        _emit({"ok": False, "error": "connection_failed", "detail": str(e)})
        return 2
    if args.cmd == "snapshot" and args.out and out.get("ok") and out.get("snapshot_path"):
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        shutil.copyfile(out["snapshot_path"], args.out)
        out["saved_to"] = args.out
    if args.cmd == "observe" and out.get("ok") and out.get("captured_monotonic") is not None:
        try:
            with open(path + ".last_observe", "w", encoding="utf-8") as f:
                json.dump({"captured_monotonic": out["captured_monotonic"],
                           "observed_t_mono": out.get("observed_t_mono"),
                           "observation_id": out.get("observation_id")}, f)
        except OSError:
            pass
    if args.cmd in ("observe", "views") and getattr(args, "save_dir", None) and out.get("ok"):
        import shutil as _shutil
        os.makedirs(args.save_dir, exist_ok=True)
        saved = {}
        for cid, src in (out.get("views") or {}).items():
            dst = os.path.join(args.save_dir, f"{cid}.png")
            _shutil.copyfile(src, dst)
            saved[cid] = dst
        out["saved_views"] = saved
    _emit(out)
    return 0 if out.get("ok") else 1

if __name__ == "__main__":
    sys.exit(main())
