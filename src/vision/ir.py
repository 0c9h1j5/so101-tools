import base64
import json
import numpy as np
import shutil
import subprocess
import sys
import threading
import time


_POWERSHELL_SCRIPT = r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
[ComImport, Guid("5B0D3235-4DBA-4D44-865E-8F1D0E4FD04D"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IMemoryBufferByteAccess { void GetBuffer(out IntPtr buffer, out uint capacity); }
public static class IrObservationMeasure {
 public static byte[] Read(object reference) { var a=(IMemoryBufferByteAccess)reference; IntPtr p; uint n; a.GetBuffer(out p,out n); byte[] b=new byte[n]; Marshal.Copy(p,b,0,(int)n); return b; }
 public static byte[] Tight(byte[] src,int start,int stride,int w,int h) { byte[] b=new byte[w*h]; for(int y=0;y<h;y++) Buffer.BlockCopy(src,start+y*stride,b,y*w,w); return b; }
 public static double[] Measure(byte[] src,int start,int stride,int w,int h,byte[] prev,out byte[] grid) {
  int gw=64,gh=36; grid=new byte[gw*gh]; long sum=0,sq=0; int min=255,max=0,n=0; int[] hist=new int[256]; double edge=0,change=0; int edges=0; int bx0=gw,by0=gh,bx1=-1,by1=-1,bright=0;
  for(int y=0;y<gh;y++) for(int x=0;x<gw;x++) { int sx=Math.Min(w-1,(int)((x+0.5)*w/gw)), sy=Math.Min(h-1,(int)((y+0.5)*h/gh)); int v=src[start+sy*stride+sx]; grid[y*gw+x]=(byte)v; sum+=v; sq+=(long)v*v; hist[v]++; n++; if(v<min)min=v;if(v>max)max=v; if(prev!=null&&prev.Length==grid.Length) change+=Math.Abs(v-prev[y*gw+x]); if(x>0){edge+=Math.Abs(v-grid[y*gw+x-1]);edges++;} if(y>0){edge+=Math.Abs(v-grid[(y-1)*gw+x]);edges++;} }
  int target=(int)(n*.90),acc=0,p90=255; for(int i=0;i<256;i++){acc+=hist[i];if(acc>target){p90=i;break;}}
  for(int y=0;y<gh;y++)for(int x=0;x<gw;x++){int v=grid[y*gw+x];if(v>=p90){if(x<bx0)bx0=x;if(y<by0)by0=y;if(x>bx1)bx1=x;if(y>by1)by1=y;bright++;}}
  double mean=(double)sum/n,sd=Math.Sqrt(Math.Max(0,(double)sq/n-mean*mean));
  return new double[]{mean,sd,min,max,hist[255]/(double)n,edge/Math.Max(1,edges),prev!=null&&prev.Length==grid.Length?change/n:-1,p90,(double)bx0/gw,(double)by0/gh,(double)(bx1-bx0+1)/gw,(double)(by1-by0+1)/gh,bright/(double)n};
 }
}
"@
function Emit($value) { [Console]::Out.WriteLine(($value | ConvertTo-Json -Compress -Depth 8)) }
function Await($operation,$type) {
 $method=([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
 $task=$method.MakeGenericMethod($type).Invoke($null,@($operation)); $task.Wait(-1) | Out-Null; return $task.Result
}
function AwaitAction($operation) {
 $method=([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' })[0]
 $task=$method.Invoke($null,@($operation)); $task.Wait(-1) | Out-Null
}
[Windows.Media.Capture.Frames.MediaFrameSourceGroup, Windows.Media.Capture.Frames, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.MediaCapture, Windows.Media.Capture, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.MediaCaptureInitializationSettings, Windows.Media.Capture, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.Frames.MediaFrameReader, Windows.Media.Capture.Frames, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.MediaCaptureSharingMode, Windows.Media.Capture, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.MediaCaptureMemoryPreference, Windows.Media.Capture, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.StreamingCaptureMode, Windows.Media.Capture, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Capture.Frames.MediaFrameReaderStartStatus, Windows.Media.Capture.Frames, ContentType=WindowsRuntime] | Out-Null
while ($true) {
 $capture=$null; $reader=$null
 try {
  $groups=Await ([Windows.Media.Capture.Frames.MediaFrameSourceGroup]::FindAllAsync()) ([System.Collections.Generic.IReadOnlyList[Windows.Media.Capture.Frames.MediaFrameSourceGroup]])
  $target=$null
  foreach($g in $groups){foreach($i in $g.SourceInfos){if([string]$i.SourceKind -eq 'Infrared' -and $g.DisplayName -eq 'HanChen IR Camera'){$target=@($g,$i);break}};if($target){break}}
  if(-not $target){foreach($g in $groups){foreach($i in $g.SourceInfos){if([string]$i.SourceKind -eq 'Infrared'){$target=@($g,$i);break}};if($target){break}}}
  if(-not $target){Emit @{connected=$false;fresh=$false;frame_number=$null;device_id=$null;device_name=$null;timestamp_ms=$null;illumination=$null;observations=@{};missing_reason='ir_source_not_found'};Start-Sleep -Seconds 2;continue}
  $group=$target[0];$info=$target[1];$capture=[Windows.Media.Capture.MediaCapture]::new();$settings=[Windows.Media.Capture.MediaCaptureInitializationSettings]::new();$settings.SourceGroup=$group;$settings.StreamingCaptureMode=[Windows.Media.Capture.StreamingCaptureMode]::Video;$settings.MemoryPreference=[Windows.Media.Capture.MediaCaptureMemoryPreference]::Cpu;$settings.SharingMode=[Windows.Media.Capture.MediaCaptureSharingMode]::SharedReadOnly
  AwaitAction ($capture.InitializeAsync($settings))
  $source=$null;foreach($kv in $capture.FrameSources){if([string]$kv.Value.Info.SourceKind -eq 'Infrared'){$source=$kv.Value;break}}
  if(-not $source){throw 'infrared_frame_source_not_available'}
  $chosen=$null;foreach($fmt in $source.SupportedFormats){$vf=$fmt.VideoFormat;if([string]$fmt.Subtype -eq 'L8' -and $vf.Width -eq 624 -and $vf.Height -eq 352){$chosen=$fmt;break}}
  if(-not $chosen){foreach($fmt in $source.SupportedFormats){if([string]$fmt.Subtype -eq 'L8'){$chosen=$fmt;break}}}
  if(-not $chosen){throw 'gray8_format_not_supported'}
  $reader=Await ($capture.CreateFrameReaderAsync($source,$chosen.Subtype)) ([Windows.Media.Capture.Frames.MediaFrameReader]);$start=Await ($reader.StartAsync()) ([Windows.Media.Capture.Frames.MediaFrameReaderStartStatus])
  if([string]$start -ne 'Success'){throw ("frame_reader_start_"+[string]$start)}
  $number=0;$previous=$null;$deviceId=[string]$source.Info.Id;$deviceName=[string]$info.DeviceInformation.Name
  while($true){$frame=$reader.TryAcquireLatestFrame();if($null -eq $frame){Start-Sleep -Milliseconds 4;continue};try{$number++;$video=$frame.VideoMediaFrame;$bitmap=$video.SoftwareBitmap;$buffer=$bitmap.LockBuffer([Windows.Graphics.Imaging.BitmapBufferAccessMode]::Read);$reference=$buffer.CreateReference();try{$bytes=[IrObservationMeasure]::Read($reference);$plane=$buffer.GetPlaneDescription(0);$grid=$null;$m=[IrObservationMeasure]::Measure($bytes,$plane.StartIndex,$plane.Stride,$bitmap.PixelWidth,$bitmap.PixelHeight,$previous,[ref]$grid);$previous=$grid;$illum=$null;try{$illum=[bool]$video.InfraredMediaFrame.IsIlluminated}catch{};$t=$frame.SystemRelativeTime.TotalMilliseconds;$obs=@{mean_luma=[math]::Round($m[0],3);std_luma=[math]::Round($m[1],3);min_luma=[int]$m[2];max_luma=[int]$m[3];saturated_sample_fraction=[math]::Round($m[4],5);edge_gradient_mean=[math]::Round($m[5],3);scene_change_mean_abs=if($m[6] -lt 0){$null}else{[math]::Round($m[6],3)};high_intensity_region_p90=[int]$m[7];high_intensity_region_bbox=@{x=[math]::Round($m[8],4);y=[math]::Round($m[9],4);width=[math]::Round($m[10],4);height=[math]::Round($m[11],4);sample_fraction=[math]::Round($m[12],5)}};Emit @{connected=$true;fresh=$true;frame_number=$number;frame_id=($deviceId+':'+$number);device_id=$deviceId;device_name=$deviceName;source_kind='Infrared';width=[int]$bitmap.PixelWidth;height=[int]$bitmap.PixelHeight;pixel_format=[string]$bitmap.BitmapPixelFormat;timestamp_ms=[math]::Round($t,3);illumination=$illum;observations=$obs;missing_reason=$null;frame_width=[int]$bitmap.PixelWidth;frame_height=[int]$bitmap.PixelHeight;frame_gray_b64=if($illum -eq $true){[Convert]::ToBase64String([IrObservationMeasure]::Tight($bytes,$plane.StartIndex,$plane.Stride,$bitmap.PixelWidth,$bitmap.PixelHeight))}else{$null}}}finally{try{$reference.Close()}catch{};try{$buffer.Close()}catch{};try{$bitmap.Close()}catch{}}}finally{try{$frame.Close()}catch{}}}
 } catch { Emit @{connected=$false;fresh=$false;frame_number=$null;device_id=$null;device_name=$null;timestamp_ms=$null;illumination=$null;observations=@{};missing_reason=('capture_unavailable:'+($_.Exception.Message -replace '[\r\n]',' '))} }
 finally {if($reader){try{AwaitAction ($reader.StopAsync())}catch{};try{$reader.Dispose()}catch{}};if($capture){try{$capture.Dispose()}catch{}}}
 Start-Sleep -Seconds 2
}
'''


def _encoded_script(script):
    return base64.b64encode(script.encode("utf-16le")).decode("ascii")


class IRObservationSource:
    def __init__(self, powershell_executable=None, process_factory=None, stale_after_s=0.5, clock=time.monotonic):
        self.powershell_executable = powershell_executable
        self.process_factory = process_factory or subprocess.Popen
        self.stale_after_s = float(stale_after_s)
        self.clock = clock
        self._process = None
        self._thread = None
        self._lock = threading.Lock()
        self._record = None
        self._received_at = None
        self._latest_frame = None
        self._started = False

    def start(self):
        if self._started:
            return self
        self._started = True
        if sys.platform != "win32":
            self._record = {"connected": False, "fresh": False, "frame_number": None, "device_id": None,
                            "device_name": None, "timestamp_ms": None, "illumination": None,
                            "observations": {}, "missing_reason": "windows_required"}
            self._received_at = self.clock()
            return self
        executable = self.powershell_executable or shutil.which("powershell.exe") or "powershell.exe"
        command = [executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand",
                   _encoded_script(_POWERSHELL_SCRIPT)]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._process = self.process_factory(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                 stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                                 errors="replace", bufsize=1, creationflags=flags)
        except Exception as exc:
            self._record = {"connected": False, "fresh": False, "frame_number": None, "device_id": None,
                            "device_name": None, "timestamp_ms": None, "illumination": None,
                            "observations": {}, "missing_reason": "worker_start_failed:"+type(exc).__name__}
            self._received_at = self.clock()
            return self
        self._thread = threading.Thread(target=self._read_worker, name="IRObservationSource", daemon=True)
        self._thread.start()
        return self

    def _read_worker(self):
        stream = getattr(self._process, "stdout", None)
        if stream is not None:
            for line in iter(stream.readline, ""):
                try:
                    record = json.loads(line)
                except (TypeError, json.JSONDecodeError):
                    continue
                if not isinstance(record, dict):
                    continue
                frame_b64 = record.pop("frame_gray_b64", None)
                fw = record.pop("frame_width", None)
                fh = record.pop("frame_height", None)
                frame = None
                if isinstance(frame_b64, str) and frame_b64 and fw and fh:
                    try:
                        raw = base64.b64decode(frame_b64)
                        if len(raw) == int(fw) * int(fh):
                            frame = np.frombuffer(raw, dtype=np.uint8).reshape(int(fh), int(fw)).copy()
                    except Exception:
                        frame = None
                with self._lock:
                    self._record = record
                    self._received_at = self.clock()
                    if frame is not None and record.get("connected") and record.get("illumination") is True:
                        self._latest_frame = {"gray": frame, "width": int(fw), "height": int(fh),
                                              "frame_id": record.get("frame_id"), "frame_number": record.get("frame_number"),
                                              "t_mono": float(record["timestamp_ms"]) / 1000.0,
                                              "illumination": True, "metadata": dict(record)}
        if self._process is not None and self._process.poll() is not None:
            with self._lock:
                if self._record is None or self._record.get("connected"):
                    self._record = {"connected": False, "fresh": False, "frame_number": None,
                                    "device_id": None, "device_name": None, "timestamp_ms": None,
                                    "illumination": None, "observations": {},
                                    "missing_reason": "capture_worker_exited"}
                    self._received_at = self.clock()

    def latest(self):
        with self._lock:
            record = dict(self._record) if self._record is not None else {
                "connected": False, "frame_number": None, "device_id": None, "device_name": None,
                "timestamp_ms": None, "illumination": None, "observations": {},
                "missing_reason": "not_started" if not self._started else "waiting_for_ir_frame"
            }
            received_at = self._received_at
        age = None if received_at is None else max(0.0, self.clock() - received_at)
        fresh = bool(record.get("connected")) and age is not None and age <= self.stale_after_s
        record["fresh"] = fresh
        record["age_s"] = None if age is None else round(age, 4)
        if record.get("connected") and not fresh:
            record["missing_reason"] = "stale_frame"
        return record

    def latest_frame(self):
        with self._lock:
            frame = self._latest_frame
            if frame is None:
                return None
            out = dict(frame)
            out["gray"] = frame["gray"].copy()
        out["age_s"] = round(self.clock() - float(out["t_mono"]), 4)
        return out

    def latest_sample(self):
        frame = self.latest_frame()
        if frame is None:
            return self.latest(), None
        record = frame["metadata"]
        age = frame["age_s"]
        fresh = bool(record.get("connected")) and 0.0 <= age <= self.stale_after_s
        return dict(record, fresh=fresh, age_s=age, t=frame["t_mono"],
                    missing_reason=None if fresh else "stale_frame"), frame

    def close(self):
        process = self._process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=2)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2)
        with self._lock:
            self._record = {"connected": False, "fresh": False, "frame_number": None,
                            "device_id": None, "device_name": None, "timestamp_ms": None,
                            "illumination": None, "observations": {}, "missing_reason": "closed"}
            self._received_at = self.clock()
            self._latest_frame = None
        self._started = False
        self._process = None
        self._thread = None


def ir_payload(source, error="ir source not configured"):
    return ir_sample(source, error)[0]


def ir_sample(source, error="ir source not configured"):
    frame = None
    try:
        if source is not None and hasattr(source, "latest_sample"):
            metadata, frame = source.latest_sample()
        else:
            metadata = source.latest() if source is not None else None
    except Exception as exc:
        metadata = exc
    payload = _ir_payload(source, metadata, frame, error)
    return payload, frame


def _ir_payload(source, metadata, frame, error):
    if source is None:
        return {"available": False, "valid": False, "status": "missing", "reason": error, "age_s": None,
                "observation_valid": False, "brightness_status": "unknown", "frame_available": False,
                "frame_age_s": None, "frame_stale": False, "frame_width": None, "frame_height": None,
                "frame_id": None, "device_id": None, "device_name": None, "timestamp_ms": None,
                "t_mono": None, "t_wall": None, "observation": None}
    if isinstance(metadata, Exception):
        return {"available": True, "valid": False, "status": "error", "reason": f"{type(metadata).__name__}: {metadata}"[:200],
                "age_s": None, "frame_id": None, "device_id": None, "device_name": None, "timestamp_ms": None,
                "t_mono": None, "t_wall": None, "observation": None}
    obs = metadata
    if not isinstance(obs, dict):
        return {"available": True, "valid": False, "status": "missing", "reason": "no observation", "age_s": None,
                "frame_id": None, "device_id": None, "device_name": None, "timestamp_ms": None,
                "t_mono": None, "t_wall": None, "observation": None}
    connected = bool(obs.get("connected"))
    fresh = bool(obs.get("fresh"))
    valid = connected and fresh and not obs.get("missing_reason")
    status = "ok" if valid else ("stale" if connected and not fresh else "missing")
    numeric = obs.get("observations") or {}
    sat = numeric.get("saturated_sample_fraction")
    std = numeric.get("std_luma")
    if isinstance(sat, (int, float)) and float(sat) >= 0.10:
        brightness_status = "saturated"
    elif isinstance(std, (int, float)) and float(std) < 1.0:
        brightness_status = "flat"
    else:
        brightness_status = "ok"
    observation_valid = bool(valid and brightness_status == "ok")
    frame_available = isinstance(frame, dict) and frame.get("gray") is not None
    frame_age_s = frame.get("age_s") if frame_available else None
    frame_width = frame.get("width") if frame_available else None
    frame_height = frame.get("height") if frame_available else None
    frame_stale = frame_available and (
        not isinstance(frame_age_s, (int, float)) or not 0.0 <= frame_age_s <= 1.0
        or frame.get("frame_id") != obs.get("frame_id")
    )
    return {"available": True, "valid": valid, "status": status,
            "observation_valid": observation_valid, "brightness_status": brightness_status,
            "frame_available": frame_available, "frame_age_s": frame_age_s, "frame_stale": frame_stale,
            "frame_width": frame_width, "frame_height": frame_height,
            "reason": obs.get("missing_reason"),
            "age_s": obs.get("age_s"),
            "frame_id": obs.get("frame_id"),
            "device_id": obs.get("device_id"),
            "device_name": obs.get("device_name"),
            "timestamp_ms": obs.get("timestamp_ms"),
            "t_mono": obs.get("t"),
            "t_wall": obs.get("wall"),
            "observation": obs}
