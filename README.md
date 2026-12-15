# so101-tools

SO-101 팔로워를 키보드와 슬라이더로 조작하거나 카메라로 손 동작과 팔 자세를 추적할 수 있습니다. 처음에는 시뮬레이션 모드에서 합성 입력으로 조작을 연습하세요.

[릴리스](https://github.com/0c9h1j5/so101-tools/releases/latest)에서 운영체제에 맞는 ZIP을 받아 압축을 풉니다. 터미널에서 `so101-tools` 폴더의 상위 디렉터리로 이동한 뒤 아래 명령을 순서대로 실행하세요.

| 환경 | ZIP 파일 | 테스트 환경 |
| --- | --- | --- |
| macOS | `mac.zip`으로 끝나는 파일 | Apple Silicon |
| Windows x64, WSL 2 | `windows.zip`으로 끝나는 파일 | **실기 테스트 전** |

## macOS

[uv](https://docs.astral.sh/uv/getting-started/installation/)를 준비하세요. Homebrew 사용자는 `brew install uv`로 설치할 수 있습니다.

```sh
cd so101-tools/mac
uv sync
uv run python download_models.py
uv run python so101_gui.py --sim
uv run python so101_hand.py --sim --demo
uv run python so101_pose.py --sim --demo
```

각 프로그램의 창을 닫고 다음 명령을 실행하세요. 실제 카메라 사용 시 시스템 설정의 개인정보 보호 및 보안에서 실행 앱에 카메라 권한을 허용하세요.

## Windows PowerShell

`winget install --id astral-sh.uv -e`로 uv를 설치한 후 PowerShell을 다시 열어 실행하세요.

```powershell
cd so101-tools/windows
uv sync
uv run python download_models.py
uv run python so101_gui.py --sim
uv run python so101_hand.py --sim --demo
uv run python so101_pose.py --sim --demo
```

Windows의 카메라 개인정보 설정에서 데스크톱 앱 접근을 확인하세요. macOS 전용 AVFoundation, lsof, SIGHUP에 의존하지 않습니다. 같은 COM 포트를 쓰는 앱은 종료하세요.

두 환경 모두 Python 3.12와 Tk가 필요합니다. `uv run python -m tkinter`로 확인할 수 있습니다. OpenCV 패키지끼리 cv2를 덮어쓰지 않도록 uv에서 MediaPipe의 opencv-contrib-python 의존성을 제외하고 LeRobot의 opencv-python-headless를 사용합니다. 화면은 Tk로 그립니다.

## 장치 선택과 보정

- `--sim`은 실제 팔 대신 시뮬레이터를 사용합니다. 손·팔 프로그램은 **--sim만 지정하면 실제 카메라를 엽니다.** 카메라도 쓰지 않으려면 `--sim --demo`를 함께 지정하세요. 합성 시연에는 모델이 필요 없습니다.
- `uv run lerobot-find-port`를 실행하고 안내에 따라 USB를 분리·재연결하세요. `--port`를 생략하면 USB VID가 있는 직렬 포트가 하나일 때만 자동 선택합니다. 다른 USB 장치가 선택될 수 있으므로 실제 팔을 연결할 때는 포트를 확인하세요.
- `--calibration`을 생략한 실물 실행은 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/` 아래 JSON이 정확히 하나일 때만 사용합니다. 저장소의 `../calibration/hyjun_follower.json`은 **해당 팔 전용**입니다. 같은 팔에 기존 보정이 유효하면 재보정하지 마세요.
- 다른 팔은 그 팔의 보정 파일을 사용하세요. 처음 보정할 때만 예를 들어 `uv run lerobot-calibrate --robot.type=so101_follower --robot.port=COM3 --robot.id=my_arm`을 사용하고 출력된 JSON 경로를 지정하세요. 보정은 실제 장치 설정을 바꾸므로 해당 팔의 지침을 먼저 확인하세요. 프로그램은 서보의 범위와 오프셋이 파일과 일치하지 않으면 토크를 켜지 않습니다.
- `--camera`는 손·팔 프로그램에서만 사용합니다. macOS 손 모드는 내장 장치만 허용하며 번호가 달라도 외장으로 대체하지 않습니다. 팔 모드는 MacBook 또는 FaceTime 카메라를 우선하고 명시한 번호도 받습니다. Windows DirectShow와 Linux V4L2는 한 대일 때만 자동 선택합니다. 여러 대면 번호를 지정하세요. macOS에서 0번이 내장 카메라가 아니면 손 모드의 `--camera 0`을 빼세요.

## 실물 실행 예시

**시작하면 토크가 켜집니다.** 해당 팔을 고정하고 작업 공간을 비운 뒤 한 번에 하나만 실행하세요. 예시 포트를 실제 값으로 교체하세요. 처음에는 시작 자세 기준 ±5도 제한을 유지하세요.

```sh
# macOS
uv run python so101_gui.py --port /dev/tty.wchusbserialXXXX --calibration ../calibration/hyjun_follower.json --test-limit 5
uv run python so101_hand.py --port /dev/tty.wchusbserialXXXX --calibration ../calibration/hyjun_follower.json --camera 0 --test-limit 5
uv run python so101_pose.py --port /dev/tty.wchusbserialXXXX --calibration ../calibration/hyjun_follower.json --camera 0 --test-limit 5
```

```powershell
# Windows
uv run python so101_gui.py --port COM3 --calibration ../calibration/hyjun_follower.json --test-limit 5
uv run python so101_hand.py --port COM3 --calibration ../calibration/hyjun_follower.json --camera 0 --test-limit 5
uv run python so101_pose.py --port COM3 --calibration ../calibration/hyjun_follower.json --camera 0 --test-limit 5
```

F는 따라 하기 전환, Esc는 추적 정지입니다. 스페이스는 토크를 끄므로 팔이 떨어지지 않도록 먼저 받치세요. 정상 종료 시 예시 팔은 측정된 휴식 자세로, 다른 보정의 실물 팔과 시험 제한 모드는 시작 자세로 돌아간 뒤 힘을 끕니다. 시작 자세가 힘 없이 지지되는지 확인하세요. 이상 동작 시 전원을 차단하세요. 자세한 옵션은 각 프로그램의 `--help`를 참고하세요.

## WSL 2

Linux 환경에서는 별도 복사본의 windows 폴더에서 uv sync를 실행하세요. Windows용 .venv와 공유하지 마세요. GUI에는 WSLg와 Tk가 필요합니다. USB는 Windows에서 [usbipd-win 안내](https://learn.microsoft.com/windows/wsl/connect-usb)에 따라 연결합니다.

```powershell
# 관리자 PowerShell에서 실제 BUSID로 교체
winget install --exact --id dorssel.usbipd-win
usbipd list
usbipd bind --busid 2-3
# WSL 실행 중
usbipd attach --wsl --busid 2-3
```

WSL에서 `uv run lerobot-find-port`로 /dev/ttyUSB0 또는 /dev/ttyACM0 등을 확인하세요. Ubuntu에서 권한이 부족하면 장치 소유 그룹을 확인하고 dialout인 경우 `sudo usermod -aG dialout "$USER"` 후 다시 로그인하세요. 사용 후 Windows에서 `usbipd detach --busid 2-3`으로 연결을 해제하세요. 카메라 전달은 지원 환경에 따라 달라 Windows에서 직접 실행하는 편을 권장합니다.

## 개인정보와 네트워크

영상은 메모리에서 처리하며 앱에 녹화·파일 저장·업로드 코드가 없습니다. 손 모드의 `--no-preview`는 표시만 끕니다. 설치와 download_models.py는 네트워크를 사용합니다. 모델은 models/에 보관하며 다운로드 전용 스크립트와 추론 시작 시 models.py의 SHA256과 대조합니다. 불일치 파일을 자동 덮어쓰지 않습니다.

세 제어 프로그램은 직접 네트워크를 호출하지 않습니다. 설치 후 uv 자체의 통신도 피하려면 `uv run --offline --frozen python so101_gui.py --sim`처럼 실행하세요. macOS CLI는 sandbox-exec로 IP 입출력을 제한하며 실행기가 없으면 중단됩니다. 모듈을 직접 가져와 main을 호출하거나 외부 LeRobot CLI를 실행하면 이 제한이 적용되지 않습니다. Windows와 WSL에서는 OS 수준의 네트워크 제한이 없습니다. `HF_HUB_OFFLINE`만으로는 모든 외부 라이브러리의 통신을 차단할 수 없습니다. 완전한 격리가 필요하면 별도 방화벽이나 오프라인 환경을 사용하세요.

## 테스트와 출처

각 플랫폼 폴더에서 모델을 받은 뒤 `uv run python -m unittest discover -s ..`로 실행합니다. 실제 손 사진 시험은 HAND_IMAGE가 없으면 생략하며 macOS 전용 샌드박스 시험은 다른 OS에서 생략합니다.

- 조작·추적 코드와 테스트는 SO-ARM101 프로젝트의 세 프로그램을 기반으로 합니다. 기구 설계와 이미지, 가상 환경, 모델 파일은 배포 대상에서 제외합니다.
- [Hugging Face LeRobot](https://github.com/huggingface/lerobot)과 [MediaPipe](https://github.com/google-ai-edge/mediapipe)를 사용합니다. [Hand Landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)와 [Pose Landmarker Lite](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)는 Google에서 별도 다운로드합니다.
- 자체 코드는 [MIT 라이선스](LICENSE)로 배포합니다. 외부 패키지와 모델은 각 제공자의 별도 조건을 따릅니다.
