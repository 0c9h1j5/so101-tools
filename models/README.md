# models/

`yolo11n.pt` is git-ignored (`models/*.pt`). Re-download it with the command below.

| Item | Value |
|---|---|
| File | `models/yolo11n.pt` |
| Source | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt (Ultralytics YOLO11n, COCO, 80 classes) |
| Size | 5613764 bytes |
| SHA-256 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |

## Download

```powershell
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -OutFile models\yolo11n.pt
```

## Telemetry and offline use

Telemetry sync is disabled once per user (stored in `%APPDATA%\Ultralytics\settings.json`):

```powershell
.venv\Scripts\python.exe -c "from ultralytics import settings; settings.update({'sync': False})"
```

For offline runs, load the local path (never a bare name such as `yolo11n.pt`, which triggers a download) and set:

```powershell
$env:YOLO_OFFLINE = "1"; $env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe -c "from ultralytics import YOLO; import numpy as np; YOLO('models/yolo11n.pt').predict(np.zeros((480,640,3),np.uint8), device='cuda', verbose=False)"
```

Verified offline on 2026-12-15: a synthetic 640x480 array runs without error.
