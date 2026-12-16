"""WinRT 中文语音合成。只接收后端生成的回复，不保存文字或音频。"""

import io
import os
from pathlib import Path
import subprocess
from threading import BoundedSemaphore, Lock
import time
import wave


class Unavailable(Exception):
    """设备未安装中文语音，或本次本机合成失败。"""


# 脚本固定，正文只通过 UTF-8 标准输入传递。使用二进制流，避开 PowerShell
# 的文本编码与格式化。SynthesizeTextToStreamAsync 按纯文本处理回复。
_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices |
    Where-Object { $_.Language -eq 'zh-CN' } | Select-Object -First 1
if ($null -eq $voice) { exit 2 }
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
                   $_.GetParameters().Count -eq 1 -and $_.GetGenericArguments().Count -eq 1 } |
    Select-Object -First 1
$method = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
$reader = [IO.StreamReader]::new([Console]::OpenStandardInput(), [Text.Encoding]::UTF8)
$synth = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::new()
try {
    $synth.Voice = $voice
    $op = $synth.SynthesizeTextToStreamAsync($reader.ReadToEnd())
    $task = $method.Invoke($null, @($op))
    if (-not $task.Wait(10000)) { throw 'timeout' }
    $stream = [IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
    try {
        if ($stream.Length -gt 16MB) { throw 'audio too long' }
        $outStream = [Console]::OpenStandardOutput()
        $stream.CopyTo($outStream)
        $outStream.Flush()
    } finally {
        $stream.Dispose()
        $task.Result.Dispose()
    }
} finally {
    $reader.Dispose()
    $synth.Dispose()
}
"""

_slots = BoundedSemaphore(2)
_probe_lock = Lock()
_next_probe = 0.0
_ready = False


def _powershell():
    if os.name != "nt":
        raise Unavailable()
    return str(Path(os.environ.get("SystemRoot", r"C:\Windows")) /
               "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")


def synthesize(text: str) -> bytes:
    """在工作线程调用。成功返回完整 PCM WAV，失败时不回传正文或系统错误。"""
    if not isinstance(text, str) or not text.strip() or len(text) > 400:
        raise Unavailable()
    if not _slots.acquire(timeout=.5):
        raise Unavailable()
    try:
        result = subprocess.run(
            [_powershell(), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _SCRIPT],
            input=text.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        audio = result.stdout
        if result.returncode or not audio.startswith(b"RIFF"):
            raise Unavailable()
        with wave.open(io.BytesIO(audio), "rb") as wav:
            n = wav.getnframes()
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or not n:
                raise Unavailable()
            pcm = wav.readframes(n)
            if len(pcm) != 2 * n or not any(pcm):
                raise Unavailable()
        return audio
    except (OSError, subprocess.SubprocessError, ValueError, EOFError, wave.Error):
        raise Unavailable() from None
    finally:
        _slots.release()


def available() -> bool:
    """以短句实际检查中文发音，成功缓存 5 分钟，失败 30 秒后再试。"""
    global _next_probe, _ready
    with _probe_lock:
        if time.monotonic() >= _next_probe:
            try:
                synthesize("您好。")
                _ready = True
            except Unavailable:
                _ready = False
            _next_probe = time.monotonic() + (300 if _ready else 30)
        return _ready
