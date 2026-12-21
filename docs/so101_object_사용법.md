# SO-101 물체 추종 (`src/app/main.py follow`) 사용법 — Windows

노트북 내장 웹캠 + 오프라인 YOLO11n 으로 물체를 찾고, 로봇팔(밑동 회전 `shoulder_pan`)이 **아주 천천히** 따라가게 합니다.
기본은 **`--dry-run`**: 가짜 버스로만 돌아서 COM 포트·서보를 전혀 건드리지 않습니다
(`serial`/`lerobot`/`rustypot`/`scservo_sdk`/`hardware.win_bus` 를 import 조차 하지 않음).

## 1. `--dry-run` 실행 (기본)

```powershell
cd C:\project\side_arm
.venv\Scripts\python.exe src\app\main.py follow                      # 인자 없이 = --dry-run, 모니터 창
.venv\Scripts\python.exe src\app\main.py follow --target cup         # 컵만 추종
.venv\Scripts\python.exe src\app\main.py follow --allow-dry-run-no-deadman   # Shift 없이도 가상 팔이 움직임(dry-run 전용)
```

창에는 실시간 YOLO 박스 + 10×10 그리드 + 관절 상태가 겹쳐 보입니다. 위쪽 "대상"에서 클래스를 고르고 `추종 시작`을 누르세요.
Shift 를 **누르고 있는 동안만** 팔이 움직입니다(떼면 150 ms 뒤 정지).

창 없이 3초 점검(카메라·YOLO·CSV 검증, 끝에 JSON 요약 출력):

```powershell
.venv\Scripts\python.exe src\app\main.py follow --dry-run --headless-smoke-seconds 3 --snapshot-out $env:TEMP\side_arm_logs\smoke_snapshot.png --allow-dry-run-no-deadman
```

주요 옵션: `--v-max 5.0`(°/s) `--a-max 20.0`(°/s²) `--test-limit 3.0`(시작 자세 ±°) `--joints shoulder_pan`
`--conf 0.5` `--model models/yolo11n.pt` `--camera-index 0` `--no-grid`. 텔레메트리 CSV 는 `%TEMP%\side_arm_logs\` 에 저장됩니다.

## 2. 단축키 / 버튼

| 키 | 동작 |
|---|---|
| **Shift** (누르는 동안) | 데드맨 — 이동 허용. 떼면 정지 |
| **Space** | **E-STOP**: 즉시 토크 해제(빨간 큰 버튼과 같음). 이후엔 `q` 로 종료만 가능 |
| **Esc** | 일시정지(HOLD). `재개` 버튼으로 풀기. AI 브리지도 자동 차단 |
| **q** / 창 닫기 | 안전 종료: 천천히 시작 자세로 간 뒤 힘 해제하고 종료 (한 번 더 누르면 즉시 해제) |
| 창 포커스 잃음 | 즉시 정지 + AI 브리지 차단 |

## 3. AI 에이전트 연동 (Look-Move-Look)

```powershell
.venv\Scripts\python.exe src\app\main.py follow --serve              # 127.0.0.1 전용 브리지 시작
```

창의 **"AI 브리지 허용"** 을 사람이 체크하기 전에는 모든 이동 요청이 거절(`agent_disabled`)됩니다.
Esc·Space·포커스 이탈은 이 스위치를 자동으로 끕니다. 다른 터미널에서 (세션 정보: `%TEMP%\side_arm_logs\bridge_session.json`, Bearer 토큰 자동 사용):

```powershell
.venv\Scripts\python.exe .\src\bridge\ctl.py status
.venv\Scripts\python.exe .\src\bridge\ctl.py snapshot --out look.png        # Look: 그리드+YOLO+관절 HUD PNG
.venv\Scripts\python.exe .\src\bridge\ctl.py step --joint shoulder_pan --delta 0.5   # Move: 안전 정착까지 대기
.venv\Scripts\python.exe .\src\bridge\ctl.py step --deltas '{"shoulder_pan": -0.3}' --no-wait
.venv\Scripts\python.exe .\src\bridge\ctl.py follow --target cup --invert-x
.venv\Scripts\python.exe .\src\bridge\ctl.py follow --stop
.venv\Scripts\python.exe .\src\bridge\ctl.py hold      # 또는 estop / rest
```

모든 출력은 한 줄 JSON 입니다(`ok`, `error`, `telemetry` …). 종료 코드: 0 성공, 1 거절, 2 연결 실패.
한 번에 3° 초과·NaN·허용 안 된 관절은 거절되고, 목표 범위(±`--test-limit`)를 넘으면 `clamped` 로 알려 줍니다.
에이전트가 보낸 `hold` 는 사람이 `재개` 를 눌러야 풀립니다.

## 4. 방향 반전

카메라 좌우/상하와 팔 회전 방향이 반대면 `--invert-x` / `--invert-y` 를 주거나 창의 `Invert X` / `Invert Y` 를 체크합니다.
dry-run 에서 먼저 물체를 좌우로 움직여 `shoulder_pan` 부호를 확인하세요.

## 5. 실기 연결 전 필수 체크리스트

- [ ] 먼저 `--dry-run` 으로 방향·한계·단축키를 충분히 연습했다
- [ ] 로봇팔이 **COM3** 로 잡히고 다른 프로그램이 포트를 쓰지 않는다
- [ ] 캘리브레이션 파일 `hyjun_follower.json` 경로를 알고 있다 (서보 값과 다르면 켜지지 않음)
- [ ] **12 V 전원 어댑터를 즉시 뽑거나 차단 스위치로 끌 수 있다** (소프트웨어 E-STOP 은 보조 수단)
- [ ] 팔 주변이 비어 있고, 힘이 꺼질 때 떨어져도 안전하다
- [ ] 한 손은 Shift, 다른 손은 Space 위에 둔다

```powershell
.venv\Scripts\python.exe src\app\main.py follow --real --confirm-live --cal C:\path\to\hyjun_follower.json --test-limit 3 --v-max 5
```

`--real` 은 `--confirm-live` 와 존재하는 `--cal` 이 없으면 포트를 열지 않고 종료합니다.
실물에서는 `--allow-dry-run-no-deadman`·`--headless-smoke-seconds` 를 쓸 수 없고, 항상 Shift 데드맨이 필요합니다.

## 6. MuJoCo 시뮬레이션 (`--mujoco --headless`)

SO-101 팔 + 책상 위 펜(`models/so101_pen_scene.xml`)을 MuJoCo 로 돌리고, **측면 카메라 영상만** 보고 Look-Move-Look 으로 펜에 닿는 연습을 합니다.
`serial`/`lerobot` 을 import 하지 않으며 웹캠·COM 포트도 열지 않습니다. 설치: `pip install mujoco` (`requirements-win.txt` 에 버전 고정).

```powershell
.venv\Scripts\python.exe src\app\main.py follow --mujoco --headless --serve --agent-enabled --allow-dry-run-no-deadman `
  --token-file $env:TEMP\side_arm_logs\mj_session.json --telemetry-csv $env:TEMP\side_arm_logs\mj.csv `
  --mujoco-metrics-out $env:TEMP\side_arm_logs\mj_metrics.json --mujoco-frames-dir $env:TEMP\side_arm_logs\mj_frames `
  --test-limit 60 --v-max 8 --a-max 20
```

- `--headless`: Tk 창 없이 50 Hz 제어 루프만 실행. Ctrl+Break/SIGTERM 은 안전 종료, E-STOP(`ctl.py estop`)이나 서보 이상이면 1.5 초 뒤 종료합니다.
- `--agent-enabled`: 창이 없어 사람이 체크박스를 누를 수 없으므로 AI 브리지를 처음부터 허용합니다(`--headless` 전용).
- `--mujoco` 의 `--test-limit` 은 기본 60, 최대 90 입니다. `--joints` 기본값은 gripper 를 뺀 5관절입니다.
- 다관절 한 번에: `ctl.py --session-file <token-file> step --deltas shoulder_lift=3,elbow_flex=-2 --wait --wait-timeout 6` (관절마다 3° 이하).
  `--wait` 는 정착한 뒤(`settled`) 응답하고 `--snapshot` 과 같이 쓰면 흔들림 없는 스냅샷을 줍니다.
- `--mujoco-metrics-out` JSON 에는 정답 지표(펜 좌표, 그리퍼-펜 거리, 접촉 여부 등)가 기록됩니다. 채점용이며 `/status`·`/snapshot`·`ctl.py` 출력에는 절대 나오지 않습니다.
- `--mujoco-frames-dir` 에는 주기적/접촉 순간 키프레임 PNG 가 저장됩니다.
- 측면 카메라: 화면 오른쪽이 팔의 앞(+X)이고 펜은 팔 앞 바닥에 놓여 있습니다.

## 개발 환경 / 테스트

소스는 모두 `.\src` 단일 루트(`paths`, `safety`, `hardware`, `vision`, `bridge`, `app`)에 있다. 엔트리포인트는 스스로 `sys.path` 를 잡으므로 위 명령은 그대로 동작한다. 대화형 import/테스트용:

```powershell
$env:PYTHONPATH = ".\src"
.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests
```r

