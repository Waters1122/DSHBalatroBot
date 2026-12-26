"""低延迟实时中文语音：本地 CosyVoice3 流式优先，云端与 SAPI 依次兜底。

采用双守护线程流水线：合成线程负责分句/整句合成，播放线程负责 WinMM waveOut
（本地 PCM 流式）或 WinMM MCI（云端 MP3）。默认 ``auto`` 路由：
``cosyvoice → feiyu_http → fish → sapi``。旧 ONNX 仅在显式
``BALATRO_TTS_ENGINE=onnx`` 时兼容保留。默认同步A：当前整句播完后再挑最新
待播句（``BALATRO_TTS_INTERRUPT=0``）；单槽流式后端在当前句完整播完前不会
预合成/发起下一句 ``POST /stream``。设为 ``1`` 时新思路立即打断旧句。
所有网络/播放异常只写 stderr，不会向悬浮窗主线程抛出。
"""

from __future__ import annotations

import asyncio
import ctypes
import inspect
import os
import re
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

try:
    import edge_tts
except Exception:  # pragma: no cover - 缺少依赖时在语音线程中静默失败
    edge_tts = None  # type: ignore[assignment]

try:
    import httpx
except Exception:  # pragma: no cover - httpx 为主依赖，正常不会缺失
    httpx = None  # type: ignore[assignment]

try:
    import tts_local
except Exception:  # pragma: no cover - 本地 TTS 为可选依赖
    tts_local = None  # type: ignore[assignment]

try:
    from ctypes import wintypes

    winmm: Any = ctypes.windll.winmm
    winmm.mciSendStringW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        wintypes.UINT,
        wintypes.HWND,
    ]
    winmm.mciSendStringW.restype = wintypes.UINT
except Exception:  # pragma: no cover - 非 Windows 或无 WinMM 时播放失败只记 stderr
    winmm = None


FISH_TTS_URL = "https://api.fish.audio/v1/tts"
DEFAULT_FISH_MODEL = "s3-pro-free"
DEFAULT_FISH_VOICE_ID = "fe50cdf3040449298470d58ff0991e1d"  # 蓝色大肥鱼
ALTERNATE_FISH_VOICE_ID = "4414d91f86844e57ba5e511ccb78fa6d"
DEFAULT_FISH_SPEED = 1.15
DEFAULT_FISH_TIMEOUT = 6.0
DEFAULT_EDGE_VOICE = "zh-CN-XiaoyiNeural"
DEFAULT_EDGE_RATE = "+15%"
DEFAULT_EDGE_PITCH = "+10Hz"
DEFAULT_EDGE_BYPASS_PROXY = True
DEFAULT_EDGE_TIMEOUT = 8.0
EDGE_TTS_HOST = "speech.platform.bing.com"
DEFAULT_TTS_VOLUME = 20
DEFAULT_TTS_INTERRUPT = False
DEFAULT_TTS_ENGINE = "auto"
DEFAULT_LOCAL_SPEED = 1.15
DEFAULT_FEIYU_VOICE = "feiyu"
DEFAULT_FEIYU_STYLE = "cute"
VALID_TTS_ENGINES = (
    "auto",
    "cosyvoice",
    "onnx",
    "dafeiyu",
    "local",
    "feiyu_http",
    "fish",
    "edge",
    "sapi",
)
MIN_TTS_VOLUME = 0
MAX_TTS_VOLUME = 100
MCI_ALIAS = "balatro_tts"
PLAYBACK_POLL_SECONDS = 0.02
SHUTDOWN_JOIN_SECONDS = 1.5
PENDING_COALESCE_SECONDS = 0.01
WARMUP_JOIN_SECONDS = 1.5
COSY_SAMPLE_RATE = 24000

_FALSE_VALUES = {"0", "false", "off"}
_TRUE_VALUES = {"1", "true", "yes", "on"}
_META_PREFIX_RE = re.compile(
    r"^\s*A\d+\s*[·•]\s*R\d+\s*(?:[·•]\s*)?"
    r"(?:\d{1,2}:\d{2}:\d{2})?\s*"
)
_TIME_PREFIX_RE = re.compile(r"^\s*\d{1,2}:\d{2}:\d{2}\s*")
_BRACKET_PREFIX_RE = re.compile(r"^\s*\[[^\]]*\]\s*")


class TTSBackendError(RuntimeError):
    """单次语音合成失败（用于触发引擎回退）。"""


class TTSPlaybackError(RuntimeError):
    """WinMM 播放失败；由后台线程捕获并只记 stderr。"""


class _JobCancelled(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class TTSSettings:
    enabled: bool = True
    volume: int = DEFAULT_TTS_VOLUME
    interrupt: bool = DEFAULT_TTS_INTERRUPT
    fish_api_key: str = ""
    fish_model: str = DEFAULT_FISH_MODEL
    fish_voice_id: str = DEFAULT_FISH_VOICE_ID
    fish_speed: float = DEFAULT_FISH_SPEED
    fish_timeout: float = DEFAULT_FISH_TIMEOUT
    edge_voice: str = DEFAULT_EDGE_VOICE
    edge_rate: str = DEFAULT_EDGE_RATE
    edge_pitch: str = DEFAULT_EDGE_PITCH
    edge_bypass_proxy: bool = DEFAULT_EDGE_BYPASS_PROXY
    edge_timeout: float = DEFAULT_EDGE_TIMEOUT
    engine: str = DEFAULT_TTS_ENGINE
    model_dir: str = ""
    local_threads: int | None = None
    local_speed: float = DEFAULT_LOCAL_SPEED
    feiyu_api_url: str = ""
    feiyu_api_key: str = ""
    feiyu_voice: str = DEFAULT_FEIYU_VOICE
    feiyu_style: str = DEFAULT_FEIYU_STYLE

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> "TTSSettings":
        return load_settings(environ)


@dataclass(eq=False)
class _TTSJob:
    seq: int
    stop_seq: int
    token: Any
    display_text: str
    speak_time: float
    tts_text: str = ""
    engine: str = ""
    clauses: list[str] = field(default_factory=list)
    clauses_count: int = 0
    chars: int = 0
    estimated_total_ms: int | None = None
    synth_start_time: float | None = None
    synth_done: bool = False
    synth_failed: bool = False
    synth_total_ms: float | None = None
    ttfa_ms: float | None = None
    started: bool = False
    finished: bool = False
    cancel_reason: str | None = None
    ended_reason: str | None = None
    paths: list[Path] = field(default_factory=list)
    stream_stop_event: Any | None = None


@dataclass(eq=False)
class _PcmSegment:
    job: _TTSJob
    index: int
    pcm: bytes
    sample_rate: int
    duration_ms: float


@dataclass(eq=False)
class _FileAudio:
    job: _TTSJob
    path: Path


@dataclass(eq=False)
class _SpeakOnlyAudio:
    job: _TTSJob


@dataclass(eq=False)
class _StreamAudio:
    job: _TTSJob
    backend: Any
    first_chunk: bytes
    generator: Any


@dataclass(eq=False)
class _JobSynthDone:
    job: _TTSJob


def _log(message: str) -> None:
    line = f"[thought_tts] {message}"
    stream = sys.stderr
    if stream is not None:
        try:
            print(line, file=stream, flush=True)
            return
        except Exception:
            pass
    try:
        from balatro_runtime import resolve_runtime_dir

        with (resolve_runtime_dir() / "thought_overlay.log").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(line + "\n")
    except Exception:
        pass


def _env_text(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get(name)
    if value is None:
        return default
    stripped = value.strip()
    return stripped if stripped else default


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    value = env.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value.strip())
    except ValueError:
        _log(f"{name} 不是有效数字，使用默认值 {default}")
        return default
    if not (parsed > 0):
        _log(f"{name} 必须为正数，使用默认值 {default}")
        return default
    return parsed


def _env_optional_positive_int(
    env: Mapping[str, str], name: str
) -> int | None:
    value = env.get(name)
    if value is None or not value.strip():
        return None
    try:
        parsed = int(value.strip())
    except ValueError:
        _log(f"{name} 不是有效整数，使用默认值自动")
        return None
    if parsed < 1:
        _log(f"{name} 必须大于 0，使用默认值自动")
        return None
    return parsed


def _env_enabled(env: Mapping[str, str], name: str, default: bool = True) -> bool:
    value = env.get(name)
    if value is None:
        return default
    return value.strip().lower() not in _FALSE_VALUES


def _env_interrupt(
    env: Mapping[str, str], name: str, default: bool = DEFAULT_TTS_INTERRUPT
) -> bool:
    value = env.get(name)
    if value is None:
        return default
    return value.strip().lower() in _TRUE_VALUES


def _normalize_engine_name(value: Any) -> str:
    raw = str(value or "").strip().lower()
    if raw not in VALID_TTS_ENGINES:
        if raw:
            _log(f"未知 TTS 引擎 {raw!r}，回退 auto")
        return DEFAULT_TTS_ENGINE
    return raw


def _clamp_volume(value: Any) -> int:
    try:
        numeric = int(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_TTS_VOLUME
    return max(MIN_TTS_VOLUME, min(MAX_TTS_VOLUME, numeric))


def _env_volume(env: Mapping[str, str], name: str, default: int) -> int:
    value = env.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value.strip())
    except ValueError:
        _log(f"{name} 不是有效整数，使用默认值 {default}")
        return default
    return max(MIN_TTS_VOLUME, min(MAX_TTS_VOLUME, parsed))


def load_settings(environ: Mapping[str, str] | None = None) -> TTSSettings:
    """从环境变量读取语音配置。"""

    env = os.environ if environ is None else environ
    return TTSSettings(
        enabled=_env_enabled(env, "BALATRO_TTS_ENABLED", True),
        volume=_env_volume(env, "BALATRO_TTS_VOLUME", DEFAULT_TTS_VOLUME),
        interrupt=_env_interrupt(
            env, "BALATRO_TTS_INTERRUPT", DEFAULT_TTS_INTERRUPT
        ),
        fish_api_key=_env_text(env, "FISH_API_KEY", ""),
        fish_model=_env_text(env, "FISH_AUDIO_MODEL", DEFAULT_FISH_MODEL),
        fish_voice_id=_env_text(
            env, "FISH_AUDIO_VOICE_ID", DEFAULT_FISH_VOICE_ID
        ),
        fish_speed=_env_float(env, "FISH_AUDIO_SPEED", DEFAULT_FISH_SPEED),
        fish_timeout=_env_float(env, "FISH_AUDIO_TIMEOUT", DEFAULT_FISH_TIMEOUT),
        edge_voice=_env_text(env, "BALATRO_EDGE_VOICE", DEFAULT_EDGE_VOICE),
        edge_rate=_env_text(env, "BALATRO_EDGE_RATE", DEFAULT_EDGE_RATE),
        edge_pitch=_env_text(env, "BALATRO_EDGE_PITCH", DEFAULT_EDGE_PITCH),
        edge_bypass_proxy=_env_enabled(
            env, "BALATRO_EDGE_BYPASS_PROXY", DEFAULT_EDGE_BYPASS_PROXY
        ),
        edge_timeout=_env_float(
            env, "BALATRO_EDGE_TIMEOUT", DEFAULT_EDGE_TIMEOUT
        ),
        engine=_normalize_engine_name(
            _env_text(env, "BALATRO_TTS_ENGINE", DEFAULT_TTS_ENGINE)
        ),
        model_dir=_env_text(env, "BALATRO_TTS_MODEL_DIR", ""),
        local_threads=_env_optional_positive_int(
            env, "BALATRO_LOCAL_TTS_THREADS"
        ),
        local_speed=_env_float(
            env, "BALATRO_LOCAL_TTS_SPEED", DEFAULT_LOCAL_SPEED
        ),
        feiyu_api_url=_env_text(env, "BALATRO_FEIYU_API_URL", ""),
        feiyu_api_key=_env_text(env, "BALATRO_FEIYU_API_KEY", ""),
        feiyu_voice=_env_text(
            env, "BALATRO_FEIYU_VOICE", DEFAULT_FEIYU_VOICE
        ),
        feiyu_style=_env_text(
            env, "BALATRO_FEIYU_STYLE", DEFAULT_FEIYU_STYLE
        ),
    )


def tts_enabled(environ: Mapping[str, str] | None = None) -> bool:
    return _env_enabled(os.environ if environ is None else environ, "BALATRO_TTS_ENABLED")


def clean_thought(text: Any) -> str:
    """只保留 thought 正文：去除时间戳/Ante/Round 前缀、换行和多余空白。"""

    if not isinstance(text, str):
        return ""
    cleaned = text.replace("\r", " ").replace("\n", " ")
    cleaned = _BRACKET_PREFIX_RE.sub("", cleaned)
    cleaned = _TIME_PREFIX_RE.sub("", cleaned)
    cleaned = _META_PREFIX_RE.sub("", cleaned)
    cleaned = _TIME_PREFIX_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def synthesize_fish(
    text: str,
    settings: TTSSettings | None = None,
    *,
    client: Any | None = None,
) -> bytes:
    """调用 Fish Audio 免费 TTS，返回 MP3 字节；失败抛出异常交给调用方回退。"""

    active = settings or load_settings()
    if not active.fish_api_key:
        raise TTSBackendError("未配置 FISH_API_KEY")
    if httpx is None:
        raise TTSBackendError("httpx 不可用")
    headers = {
        "Authorization": f"Bearer {active.fish_api_key}",
        "Content-Type": "application/json",
        "model": active.fish_model,
    }
    payload = {
        "text": text,
        "reference_id": active.fish_voice_id,
        "format": "mp3",
        "latency": "low",
        "prosody": {"speed": active.fish_speed},
    }
    if client is not None:
        response = client.post(FISH_TTS_URL, headers=headers, json=payload)
    else:
        with httpx.Client(timeout=active.fish_timeout) as new_client:
            response = new_client.post(FISH_TTS_URL, headers=headers, json=payload)
    status = int(getattr(response, "status_code", 0) or 0)
    if status != 200:
        raise TTSBackendError(f"Fish Audio HTTP {status}")
    content = getattr(response, "content", b"")
    if not isinstance(content, (bytes, bytearray)) or not content:
        raise TTSBackendError("Fish Audio 返回空音频")
    return bytes(content)


def _no_proxy_contains(host: str, no_proxy: str) -> bool:
    target = host.strip().lower()
    for raw_entry in no_proxy.split(","):
        entry = raw_entry.strip().lstrip(".").lower()
        if not entry:
            continue
        if entry == "*" or target == entry or target.endswith("." + entry):
            return True
    return False


@contextmanager
def _edge_direct_no_proxy(enabled: bool) -> Iterator[None]:
    """Edge 合成期间把微软语音域名加入 NO_PROXY，结束后恢复原环境。"""

    if not enabled:
        yield
        return
    names = ("NO_PROXY", "no_proxy")
    originals = {name: os.environ.get(name) for name in names}
    touched: dict[str, str] = {}
    try:
        for name in names:
            current = originals[name]
            if current is None or _no_proxy_contains(EDGE_TTS_HOST, current):
                continue
            addition = (
                EDGE_TTS_HOST
                if not current.strip()
                else f"{current.rstrip()},{EDGE_TTS_HOST}"
            )
            os.environ[name] = addition
            touched[name] = addition
        if originals["NO_PROXY"] is None and originals["no_proxy"] is None:
            os.environ["NO_PROXY"] = EDGE_TTS_HOST
            touched["NO_PROXY"] = EDGE_TTS_HOST
        yield
    finally:
        for name, addition in touched.items():
            if os.environ.get(name) == addition:
                original = originals[name]
                if original is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = original


def synthesize_edge(
    text: str,
    output_path: str | os.PathLike[str],
    settings: TTSSettings | None = None,
) -> None:
    """用 edge-tts 合成到 output_path；由专属后台线程通过 asyncio.run 调用。"""

    active = settings or load_settings()
    if edge_tts is None:
        raise TTSBackendError("edge-tts 未安装")

    async def _save() -> None:
        communicate = edge_tts.Communicate(
            text,
            active.edge_voice,
            rate=active.edge_rate,
            pitch=active.edge_pitch,
        )
        await communicate.save(str(output_path))

    async def _save_with_timeout() -> None:
        await asyncio.wait_for(_save(), timeout=active.edge_timeout)

    try:
        with _edge_direct_no_proxy(active.edge_bypass_proxy):
            asyncio.run(_save_with_timeout())
    except asyncio.TimeoutError as exc:
        raise TTSBackendError(
            f"edge-tts 合成超时（>{active.edge_timeout:g} 秒）"
        ) from exc


class ThoughtTTS:
    """双线程（合成 + 播放）低延迟语音播放器。"""

    def __init__(
        self,
        settings: TTSSettings | None = None,
        *,
        temp_dir: str | os.PathLike[str] | None = None,
        on_playback_start: Callable[..., None] | None = None,
        on_playback_done: Callable[[Any, str], None] | None = None,
        engine: str | None = None,
        cosy_backend: Any | None = None,
        cosyvoice_backend: Any | None = None,
        local_backend: Any | None = None,
        feiyu_backend: Any | None = None,
        sapi_backend: Any | None = None,
        local_player: Any | None = None,
        player_factory: Callable[..., Any] | None = None,
    ) -> None:
        base_settings = settings or load_settings()
        if engine is not None:
            base_settings = replace(
                base_settings, engine=_normalize_engine_name(engine)
            )
        self.settings = base_settings
        self._requested_engine = _normalize_engine_name(self.settings.engine)
        self._enabled = bool(self.settings.enabled)
        self._volume = _clamp_volume(self.settings.volume)
        self._temp_dir = Path(temp_dir) if temp_dir is not None else None
        self.on_playback_start = on_playback_start
        self.on_playback_done = on_playback_done

        self._condition = threading.Condition(threading.RLock())
        self._player_lock = threading.RLock()
        self._fish_client_lock = threading.Lock()
        self._local_backend_lock = threading.RLock()
        self._cosy_backend_lock = threading.RLock()
        self._feiyu_backend_lock = threading.RLock()
        self._sapi_backend_lock = threading.RLock()

        self._pending_text: str | None = None
        self._pending_token: Any = None
        self._pending_job: _TTSJob | None = None
        self._synth_job: _TTSJob | None = None
        self._playing_job: _TTSJob | None = None
        self._current_play_job: _TTSJob | None = None
        self._play_queue: deque[Any] = deque()
        self._active_token: Any = None
        self._request_seq = 0
        self._stop_seq = 0
        self._closing = False
        self._synth_thread: threading.Thread | None = None
        self._play_thread: threading.Thread | None = None
        self._thread: threading.Thread | None = None
        self._warmup_thread: threading.Thread | None = None
        self._warmup_started = False
        self._mci_open = False

        self._fish_client: Any | None = None
        self._local_backend_injected = local_backend
        self._cosy_backend_injected = (
            cosy_backend if cosy_backend is not None else cosyvoice_backend
        )
        self._feiyu_backend_injected = feiyu_backend
        self._sapi_backend_injected = sapi_backend
        self._local_player_injected = local_player
        self._player_factory = player_factory
        self._local_backend: Any | None = local_backend
        self._cosy_backend: Any | None = self._cosy_backend_injected
        self._feiyu_backend: Any | None = feiyu_backend
        self._sapi_backend: Any | None = sapi_backend
        self._player: Any | None = local_player

        self._engine_candidates = self._resolve_engine_candidates()
        self._engine = (
            self._engine_candidates[0] if self._engine_candidates else "edge"
        )
        with self._condition:
            if self._enabled:
                self._ensure_threads_locked()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def volume(self) -> int:
        with self._condition:
            return self._volume

    @property
    def resolved_engine(self) -> str:
        return self._engine

    # ------------------------------------------------------------------ 配置与引擎路由
    def _resolve_engine_candidates(self) -> list[str]:
        requested = self._requested_engine
        if requested == "local":
            requested = "dafeiyu"
        if requested == "auto":
            candidates: list[str] = []
            cosy_ready = self._cosy_backend_injected is not None
            if not cosy_ready and tts_local is not None:
                try:
                    checker = getattr(tts_local, "cosyvoice_auto_available", None)
                    if callable(checker):
                        cosy_ready = bool(checker())
                except Exception as exc:  # noqa: BLE001
                    _log(f"检查 CosyVoice 可用性失败：{exc}")
                    cosy_ready = False
            if cosy_ready:
                candidates.append("cosyvoice")
            if self._feiyu_backend_injected is not None or self.settings.feiyu_api_url:
                candidates.append("feiyu_http")
            if self.settings.fish_api_key:
                candidates.append("fish")
            candidates.append("sapi")
            return candidates
        if requested == "fish":
            # 保留 Fish 失败后回退 edge-tts 的历史行为。
            return ["fish", "edge"]
        return [requested]

    def set_interrupt_on_new(self, interrupt: bool) -> bool:
        with self._condition:
            self.settings = replace(self.settings, interrupt=bool(interrupt))
            self._condition.notify_all()
            return bool(self.settings.interrupt)

    def is_interrupt_on_new(self) -> bool:
        with self._condition:
            return bool(self.settings.interrupt)

    def _set_volume_locked(self, value: Any) -> int:
        self._volume = _clamp_volume(value)
        self._condition.notify_all()
        return self._volume

    def _sync_player_volume(self, value: int) -> None:
        with self._player_lock:
            player = self._player
            setter = getattr(player, "set_volume", None)
            if callable(setter):
                try:
                    setter(value)
                except Exception as exc:  # noqa: BLE001
                    _log(f"更新本地播放器音量失败：{exc}")

    def set_volume(self, value: int) -> int:
        with self._condition:
            result = self._set_volume_locked(value)
        self._sync_player_volume(result)
        return result

    def adjust_volume(self, delta: int) -> int:
        with self._condition:
            result = self._set_volume_locked(self._volume + delta)
        self._sync_player_volume(result)
        return result

    # ------------------------------------------------------------------ 线程与生命周期
    def _ensure_threads_locked(self) -> None:
        if self._closing:
            return
        if self._synth_thread is None or not self._synth_thread.is_alive():
            synth_thread = threading.Thread(
                target=self._synth_runner,
                name="balatro-thought-tts-synth",
                daemon=True,
            )
            self._synth_thread = synth_thread
            synth_thread.start()
        if self._play_thread is None or not self._play_thread.is_alive():
            play_thread = threading.Thread(
                target=self._playback_runner,
                name="balatro-thought-tts-play",
                daemon=True,
            )
            self._play_thread = play_thread
            play_thread.start()
        self._thread = self._play_thread

    def warmup(self) -> None:
        """非阻塞后台预热本地模型；供悬浮窗启动时调用。"""

        if not self._enabled or self._closing:
            return
        with self._condition:
            if self._warmup_started or self._closing:
                return
            self._warmup_started = True
        thread = threading.Thread(
            target=self._warmup_worker,
            name="balatro-thought-tts-warmup",
            daemon=True,
        )
        self._warmup_thread = thread
        thread.start()

    def _warmup_worker(self) -> None:
        try:
            if (
                self._cosy_backend_injected is not None
                or "cosyvoice" in self._engine_candidates
            ):
                backend = self._get_cosy_backend()
                warm = getattr(backend, "warmup", None)
                if callable(warm):
                    warm()
            if (
                self._local_backend_injected is not None
                or "dafeiyu" in self._engine_candidates
                or "onnx" in self._engine_candidates
            ):
                backend = self._get_local_backend()
                warm = getattr(backend, "warmup", None)
                if callable(warm):
                    warm()
        except Exception as exc:  # noqa: BLE001
            _log(f"本地 TTS 预热失败：{exc}")

    def _get_cosy_backend(self) -> Any:
        with self._cosy_backend_lock:
            if self._cosy_backend is None:
                if tts_local is None or not hasattr(tts_local, "CosyVoiceLocalBackend"):
                    raise TTSBackendError("tts_local 缺少 CosyVoiceLocalBackend")
                self._cosy_backend = tts_local.CosyVoiceLocalBackend()
            return self._cosy_backend

    def _get_local_backend(self) -> Any:
        with self._local_backend_lock:
            if self._local_backend is None:
                if tts_local is None:
                    raise TTSBackendError("tts_local 不可用")
                self._local_backend = tts_local.DaFeiYuOnnxBackend(
                    self.settings.model_dir or None,
                    num_threads=self.settings.local_threads,
                    speed=self.settings.local_speed,
                )
            return self._local_backend

    def _get_feiyu_backend(self) -> Any:
        with self._feiyu_backend_lock:
            if self._feiyu_backend is None:
                if tts_local is None:
                    raise TTSBackendError("tts_local 不可用")
                self._feiyu_backend = tts_local.FeiyuHttpBackend(
                    api_url=self.settings.feiyu_api_url,
                    api_key=self.settings.feiyu_api_key,
                    voice=self.settings.feiyu_voice,
                    style=self.settings.feiyu_style,
                )
            return self._feiyu_backend

    def _get_sapi_backend(self) -> Any:
        with self._sapi_backend_lock:
            if self._sapi_backend is None:
                if tts_local is None:
                    raise TTSBackendError("tts_local 不可用")
                self._sapi_backend = tts_local.SapiFallbackBackend()
            return self._sapi_backend

    def _get_local_player(self) -> Any:
        with self._player_lock:
            if self._player is None:
                if self._local_player_injected is not None:
                    self._player = self._local_player_injected
                elif self._player_factory is not None:
                    try:
                        self._player = self._player_factory(volume=self._volume)
                    except TypeError:
                        self._player = self._player_factory()
                else:
                    if tts_local is None:
                        raise TTSPlaybackError("tts_local 不可用")
                    self._player = tts_local.WinMMWaveOutPlayer(
                        volume=self._volume
                    )
            setter = getattr(self._player, "set_volume", None)
            if callable(setter):
                try:
                    setter(self._volume)
                except Exception as exc:  # noqa: BLE001
                    _log(f"初始化本地播放器音量失败：{exc}")
            return self._player

    def _abort_local_player(self) -> None:
        with self._player_lock:
            player = self._player
        if player is not None:
            abort = getattr(player, "abort", None)
            if callable(abort):
                try:
                    abort()
                except Exception as exc:  # noqa: BLE001
                    _log(f"中止本地播放失败：{exc}")

    def _get_fish_client(self) -> Any:
        with self._fish_client_lock:
            if self._fish_client is None:
                if httpx is None:
                    raise TTSBackendError("httpx 不可用")
                self._fish_client = httpx.Client(
                    timeout=self.settings.fish_timeout
                )
            return self._fish_client

    # ------------------------------------------------------------------ 请求入口
    def _append_finish(
        self,
        bucket: list[tuple[_TTSJob, str]],
        job: _TTSJob,
        reason: str,
    ) -> None:
        for existing, _ in bucket:
            if existing is job:
                return
        bucket.append((job, reason))

    def _mark_cancelled_locked(self, job: _TTSJob, reason: str) -> None:
        if job.cancel_reason is None:
            job.cancel_reason = reason
        event = job.stream_stop_event
        if event is not None:
            try:
                event.set()
            except Exception:
                pass

    def _remove_queued_for_job_locked(self, job: _TTSJob) -> None:
        self._play_queue = deque(
            item
            for item in self._play_queue
            if getattr(item, "job", None) is not job
        )

    def _live_jobs_locked(self) -> list[_TTSJob]:
        jobs: list[_TTSJob] = []
        for candidate in (
            self._pending_job,
            self._synth_job,
            self._playing_job,
            self._current_play_job,
        ):
            if candidate is not None and not any(
                candidate is existing for existing in jobs
            ):
                jobs.append(candidate)
        for item in self._play_queue:
            job = getattr(item, "job", None)
            if job is not None and not any(job is existing for existing in jobs):
                jobs.append(job)
        return jobs

    def speak(self, text: Any, token: Any = None) -> None:
        """提交最新语音；默认同步A先播完当前句再取最新待播，同步B立即打断。"""

        cleaned = clean_thought(text)
        if not cleaned:
            return
        to_finish: list[tuple[_TTSJob, str]] = []
        interrupt = False
        with self._condition:
            if self._closing or not self._enabled:
                return
            self._ensure_threads_locked()
            interrupt = bool(self.settings.interrupt)
            self._request_seq += 1
            job = _TTSJob(
                seq=self._request_seq,
                stop_seq=self._stop_seq,
                token=token,
                display_text=cleaned,
                speak_time=time.monotonic(),
                chars=len(cleaned),
            )
            if self._pending_job is not None:
                old_pending = self._pending_job
                self._mark_cancelled_locked(old_pending, "superseded")
                if not old_pending.started:
                    self._append_finish(to_finish, old_pending, "superseded")
            self._pending_job = None
            self._pending_text = None
            self._pending_token = None
            if interrupt:
                for existing in self._live_jobs_locked():
                    if existing is job:
                        continue
                    self._mark_cancelled_locked(existing, "superseded")
                    if not existing.started:
                        self._append_finish(to_finish, existing, "superseded")
                self._play_queue.clear()
            else:
                # 非打断模式：保护正在播放或正在作为当前句合成的那一句；
                # 其余尚未开播的旧待播/预合成项一律被最新请求顶掉，绝不按 FIFO 播旧句。
                protected_jobs: list[_TTSJob] = []
                if self._playing_job is not None:
                    protected_jobs.append(self._playing_job)
                elif self._synth_job is not None:
                    protected_jobs.append(self._synth_job)
                if (
                    self._current_play_job is not None
                    and not any(
                        self._current_play_job is existing
                        for existing in protected_jobs
                    )
                ):
                    protected_jobs.append(self._current_play_job)
                pre_synth = self._synth_job
                if (
                    pre_synth is not None
                    and not any(
                        pre_synth is existing for existing in protected_jobs
                    )
                    and not pre_synth.started
                ):
                    self._mark_cancelled_locked(pre_synth, "superseded")
                    self._remove_queued_for_job_locked(pre_synth)
                    self._append_finish(to_finish, pre_synth, "superseded")
                for item in list(self._play_queue):
                    queued_job = getattr(item, "job", None)
                    if (
                        queued_job is not None
                        and not any(
                            queued_job is existing
                            for existing in protected_jobs
                        )
                        and not queued_job.started
                    ):
                        self._mark_cancelled_locked(
                            queued_job, "superseded"
                        )
                        self._remove_queued_for_job_locked(queued_job)
                        self._append_finish(
                            to_finish, queued_job, "superseded"
                        )
            self._pending_job = job
            self._pending_text = cleaned
            self._pending_token = token
            self._condition.notify_all()
        if interrupt:
            self._abort_local_player()
        for old_job, reason in to_finish:
            self._finish_job(old_job, reason)

    def _set_enabled_locked(
        self, enabled: bool, displaced: list[tuple[_TTSJob, str]]
    ) -> bool:
        if self._closing:
            return False
        self._enabled = bool(enabled)
        if not self._enabled:
            live_jobs = self._live_jobs_locked()
            self._pending_job = None
            self._pending_text = None
            self._pending_token = None
            self._request_seq += 1
            self._stop_seq += 1
            for job in live_jobs:
                self._mark_cancelled_locked(job, "stopped")
                if not job.started:
                    self._append_finish(displaced, job, "stopped")
            self._play_queue.clear()
            self._condition.notify_all()
        else:
            self._ensure_threads_locked()
            self._condition.notify_all()
        return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        displaced: list[tuple[_TTSJob, str]] = []
        with self._condition:
            result = self._set_enabled_locked(enabled, displaced)
        if not result:
            self._abort_local_player()
        for job, reason in displaced:
            self._finish_job(job, reason)
        return result

    def toggle(self) -> bool:
        return self.set_enabled(not self._enabled)

    def close(self) -> None:
        """打断当前播放并关闭两个后台守护线程。"""

        displaced: list[tuple[_TTSJob, str]] = []
        with self._condition:
            self._closing = True
            self._enabled = False
            live_jobs = self._live_jobs_locked()
            self._pending_job = None
            self._pending_text = None
            self._pending_token = None
            self._request_seq += 1
            self._stop_seq += 1
            for job in live_jobs:
                self._mark_cancelled_locked(job, "stopped")
                if not job.started:
                    self._append_finish(displaced, job, "stopped")
            self._play_queue.clear()
            synth_thread = self._synth_thread
            play_thread = self._play_thread
            warmup_thread = self._warmup_thread
            self._condition.notify_all()
        self._abort_local_player()
        for job, reason in displaced:
            self._finish_job(job, reason)
        for thread in (synth_thread, play_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=SHUTDOWN_JOIN_SECONDS)
                if thread.is_alive():
                    _log("语音后台线程未在等待时间内退出")
        if warmup_thread is not None and warmup_thread is not threading.current_thread():
            warmup_thread.join(timeout=WARMUP_JOIN_SECONDS)
        with self._player_lock:
            player = self._player
            self._player = None
        if player is not None:
            closer = getattr(player, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:  # noqa: BLE001
                    _log(f"关闭本地播放器失败：{exc}")
        with self._fish_client_lock:
            client = self._fish_client
            self._fish_client = None
        if client is not None:
            closer = getattr(client, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:  # noqa: BLE001
                    _log(f"关闭 Fish Audio 客户端失败：{exc}")
        closed_backends: list[Any] = []
        for backend in (
            self._cosy_backend_injected,
            self._cosy_backend,
            self._local_backend_injected,
            self._local_backend,
            self._feiyu_backend_injected,
            self._feiyu_backend,
            self._sapi_backend_injected,
            self._sapi_backend,
        ):
            if backend is None or any(
                backend is existing for existing in closed_backends
            ):
                continue
            closed_backends.append(backend)
            closer = getattr(backend, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:  # noqa: BLE001
                    _log(f"关闭 TTS 后端失败：{exc}")

    # ------------------------------------------------------------------ 取消/诊断辅助
    def _job_abort_reason(self, job: _TTSJob) -> str | None:
        with self._condition:
            if job.cancel_reason is not None:
                return job.cancel_reason
            if job.finished:
                return job.ended_reason or "stopped"
            if self._closing or not self._enabled:
                return "stopped"
            if self._stop_seq != job.stop_seq:
                return "stopped"
            if self.settings.interrupt and job.seq != self._request_seq:
                return "superseded"
            return None

    def _log_diagnostic(self, job: _TTSJob, status: str) -> None:
        with self._condition:
            engine = job.engine or self._engine
            chars = job.chars or len(job.display_text)
            clauses = job.clauses_count or max(1, len(job.clauses))
            ttfa = job.ttfa_ms if job.ttfa_ms is not None else 0.0
            synth_total = job.synth_total_ms
            if synth_total is None and job.synth_start_time is not None:
                synth_total = (time.monotonic() - job.synth_start_time) * 1000.0
            if synth_total is None:
                synth_total = 0.0
        _log(
            f"engine={engine} chars={chars} clauses={clauses} "
            f"ttfa={ttfa:.0f}ms synth_total={synth_total:.0f}ms status={status} "
            f"ttfa_ms={ttfa:.0f} total_ms={synth_total:.0f}"
        )

    # ------------------------------------------------------------------ 合成线程
    def _uses_streaming_single_slot_backend(self) -> bool:
        """当前路由是否为单槽流式后端（CosyVoice 等）。"""

        if self._cosy_backend_injected is not None or self._cosy_backend is not None:
            return True
        if "cosyvoice" in self._engine_candidates:
            return True
        for backend in (
            self._local_backend_injected,
            self._local_backend,
            self._feiyu_backend_injected,
            self._feiyu_backend,
            self._sapi_backend_injected,
            self._sapi_backend,
        ):
            if backend is not None and callable(
                getattr(backend, "synthesize_stream", None)
            ):
                return True
        return False

    def _has_stream_playback_locked(self) -> bool:
        """调用方需持有 _condition；当前是否仍有流式句播放中或已排队待播。"""

        if self._playing_job is not None or self._current_play_job is not None:
            return True
        return any(
            isinstance(item, _StreamAudio) and not item.job.finished
            for item in self._play_queue
        )

    def _synth_runner(self) -> None:
        while True:
            job: _TTSJob | None = None
            with self._condition:
                while not self._closing and (
                    not self._enabled or self._pending_job is None
                ):
                    self._condition.wait()
                if self._closing:
                    return
                if not self._enabled or self._pending_job is None:
                    continue
                if not self.settings.interrupt:
                    if self._uses_streaming_single_slot_backend():
                        # 同步A + 单槽流式：当前句完整播完前绝不发起下一句 /stream，
                        # 避免服务端 preempt 截断当前句；等待期间 pending 可被最新请求替换。
                        while (
                            not self._closing
                            and self._enabled
                            and self._pending_job is not None
                            and self._has_stream_playback_locked()
                        ):
                            self._condition.wait(timeout=0.05)
                        if self._closing:
                            return
                        if not self._enabled or self._pending_job is None:
                            continue
                    elif self._playing_job is not None:
                        # 非流式后端保留原有预合成：极短合并窗口让快速连续 speak 只留最新。
                        deadline = time.monotonic() + PENDING_COALESCE_SECONDS
                        while (
                            not self._closing
                            and self._enabled
                            and self._pending_job is not None
                        ):
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            self._condition.wait(timeout=remaining)
                        if self._closing:
                            return
                        if not self._enabled or self._pending_job is None:
                            continue
                job = self._pending_job
                self._pending_job = None
                self._pending_text = None
                self._pending_token = None
                if job.finished:
                    continue
                self._synth_job = job
                job.synth_start_time = time.monotonic()
            try:
                self._synthesize_job(job)
            except _JobCancelled as exc:
                self._handle_synth_cancel(job, exc.reason)
            except Exception as exc:  # noqa: BLE001 - 后台线程不能崩溃
                _log(f"语音处理异常：{exc}")
                self._handle_synth_failure(job, "error")
            finally:
                with self._condition:
                    if self._synth_job is job:
                        self._synth_job = None
                    self._condition.notify_all()

    def _prepare_job_text(self, job: _TTSJob) -> None:
        if tts_local is not None:
            # 默认面向中英双语 CosyVoice/wetext 保留游戏英文直念；
            # 仅显式旧 ONNX/dafeiyu 路径继续应用中文术语词表。
            translate_terms = bool(
                self._engine_candidates
                and self._engine_candidates[0]
                in {"onnx", "dafeiyu", "local"}
            )
            normalized = tts_local.normalize_balatro_speech(
                job.display_text, translate_terms=translate_terms
            )
            clauses = tts_local.split_clauses(normalized)
        else:
            normalized = job.display_text
            clauses = [normalized]
        job.tts_text = normalized or job.display_text
        job.clauses = clauses or [job.tts_text]
        job.clauses_count = max(1, len(job.clauses))

    def _synthesize_job(self, job: _TTSJob) -> None:
        self._prepare_job_text(job)
        last_error: Exception | None = None
        for index, engine in enumerate(self._engine_candidates):
            reason = self._job_abort_reason(job)
            if reason:
                raise _JobCancelled(reason)
            job.engine = engine
            try:
                if engine == "cosyvoice":
                    self._synthesize_cosyvoice(job)
                    return
                if engine in ("dafeiyu", "onnx"):
                    self._synthesize_dafeiyu(job)
                    return
                if engine == "fish":
                    self._synthesize_file_job(job, "fish")
                    return
                if engine == "edge":
                    self._synthesize_file_job(job, "edge")
                    return
                if engine == "feiyu_http":
                    self._synthesize_pcm_backend(job, "feiyu_http")
                    return
                if engine == "sapi":
                    self._synthesize_sapi_job(job)
                    return
                raise TTSBackendError(f"未知 TTS 引擎：{engine}")
            except _JobCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if engine == "edge":
                    _log(f"edge-tts 合成失败：{exc}")
                elif engine == "fish":
                    _log(f"Fish Audio 合成失败，本次回退 edge-tts：{exc}")
                else:
                    _log(f"TTS 引擎 {engine} 合成失败：{exc}")
                has_emitted = self._job_has_emitted_audio(job)
                if has_emitted or job.started:
                    self._handle_synth_failure(job, "error")
                    return
                if index + 1 < len(self._engine_candidates):
                    reason = self._job_abort_reason(job)
                    if reason:
                        raise _JobCancelled(reason)
                    continue
                raise TTSBackendError(str(exc)) from exc
        if last_error is not None:
            raise TTSBackendError(str(last_error))

    def _job_has_emitted_audio(self, job: _TTSJob) -> bool:
        with self._condition:
            if job.started:
                return True
            return any(
                getattr(item, "job", None) is job
                and isinstance(
                    item, (_PcmSegment, _FileAudio, _SpeakOnlyAudio, _StreamAudio)
                )
                for item in self._play_queue
            )

    def _call_backend_synthesize(
        self,
        backend: Any,
        text: str,
        cancel_check: Callable[[], bool],
    ) -> tuple[bytes, int, float]:
        method = getattr(backend, "synthesize", None)
        if not callable(method):
            method = getattr(backend, "synthesize_clause", None)
        if not callable(method):
            raise TTSBackendError("后端缺少 synthesize()/synthesize_clause()")
        try:
            result = method(text, cancel_check=cancel_check)
        except TypeError:
            result = method(text)
        if not isinstance(result, tuple) or len(result) != 3:
            raise TTSBackendError("TTS 后端返回格式非法")
        pcm, sample_rate, duration_ms = result
        return bytes(pcm), int(sample_rate), float(duration_ms)

    def _synthesize_dafeiyu(self, job: _TTSJob) -> None:
        backend = self._get_local_backend()
        clauses = job.clauses or [job.tts_text]
        total_text_chars = max(1, len(job.tts_text))
        emitted = 0
        cancel_check = lambda: self._job_abort_reason(job) is not None  # noqa: E731
        for index, clause in enumerate(clauses):
            reason = self._job_abort_reason(job)
            if reason:
                raise _JobCancelled(reason)
            if index > 0 and cancel_check():
                raise _JobCancelled(self._job_abort_reason(job) or "superseded")
            pcm, sample_rate, duration_ms = backend.synthesize_clause(clause)
            reason = self._job_abort_reason(job)
            if reason:
                raise _JobCancelled(reason)
            if not pcm or sample_rate <= 0:
                raise TTSBackendError("本地 TTS 返回空音频")
            if emitted == 0:
                ratio = total_text_chars / max(1, len(clause))
                job.estimated_total_ms = max(
                    1, int(round(float(duration_ms) * ratio))
                )
            segment = _PcmSegment(
                job=job,
                index=index,
                pcm=bytes(pcm),
                sample_rate=int(sample_rate),
                duration_ms=float(duration_ms),
            )
            with self._condition:
                if job.finished or job.cancel_reason:
                    raise _JobCancelled(
                        job.cancel_reason or job.ended_reason or "stopped"
                    )
                self._play_queue.append(segment)
                self._condition.notify_all()
            emitted += 1
        with self._condition:
            if job.finished:
                return
            job.synth_done = True
            job.synth_total_ms = (
                (time.monotonic() - job.synth_start_time) * 1000.0
                if job.synth_start_time is not None
                else 0.0
            )
            self._play_queue.append(_JobSynthDone(job))
            self._condition.notify_all()

    @staticmethod
    def _split_stream_texts(text: str, limit: int = 90) -> list[str]:
        value = str(text or "").strip()
        if not value:
            return []
        if len(value) <= limit:
            return [value]
        pieces = re.findall(r"[^。！？!?；;\n]+[。！？!?；;]*|\n+", value)
        cleaned = [piece.strip() for piece in pieces if piece.strip()]
        if not cleaned:
            return [value]
        groups: list[str] = []
        current = ""
        for piece in cleaned:
            if not current:
                current = piece
            elif len(current) + len(piece) <= limit:
                current += piece
            else:
                groups.append(current)
                current = piece
        if current:
            groups.append(current)
        return groups or [value]

    def _synthesize_cosyvoice(self, job: _TTSJob) -> None:
        backend = self._get_cosy_backend()
        warm = getattr(backend, "warmup", None)
        if callable(warm):
            try:
                warm()
            except Exception as exc:  # noqa: BLE001
                raise TTSBackendError(f"CosyVoice 预热失败：{exc}") from exc
        stream_method = getattr(backend, "synthesize_stream", None)
        if not callable(stream_method):
            raise TTSBackendError("CosyVoice 后端缺少 synthesize_stream()")
        texts = self._split_stream_texts(job.tts_text or job.display_text)
        if not texts:
            raise TTSBackendError("CosyVoice 文本为空")
        job.clauses = texts
        job.clauses_count = len(texts)
        try:
            speed = float(getattr(backend, "speed", 1.1) or 1.1)
        except (TypeError, ValueError):
            speed = 1.1
        job.estimated_total_ms = max(
            200, int(len(job.tts_text or job.display_text) * 168.0 * 1.1 / max(0.25, speed))
        )
        stop_event = threading.Event()
        job.stream_stop_event = stop_event
        reason = self._job_abort_reason(job)
        if reason:
            raise _JobCancelled(reason)

        def build_stream() -> Iterator[bytes]:
            for text in texts:
                cancel_reason = self._job_abort_reason(job)
                if cancel_reason:
                    raise _JobCancelled(cancel_reason)
                stream = stream_method(text, stop_event=stop_event)
                try:
                    for chunk in stream:
                        if not chunk:
                            continue
                        cancel_reason = self._job_abort_reason(job)
                        if cancel_reason:
                            raise _JobCancelled(cancel_reason)
                        yield bytes(chunk)
                finally:
                    closer = getattr(stream, "close", None)
                    if callable(closer):
                        try:
                            closer()
                        except Exception:
                            pass

        generator = build_stream()
        first_chunk = b""
        try:
            while not first_chunk:
                first_chunk = next(generator)
        except StopIteration as exc:
            raise TTSBackendError("CosyVoice 返回空音频") from exc
        except _JobCancelled:
            try:
                generator.close()
            except Exception:
                pass
            raise
        except Exception as exc:  # noqa: BLE001
            try:
                generator.close()
            except Exception:
                pass
            cancel_reason = self._job_abort_reason(job)
            if cancel_reason or stop_event.is_set():
                raise _JobCancelled(cancel_reason or "superseded") from exc
            raise TTSBackendError(f"CosyVoice 流式合成失败：{exc}") from exc
        reason = self._job_abort_reason(job)
        if reason:
            try:
                generator.close()
            except Exception:
                pass
            raise _JobCancelled(reason)
        with self._condition:
            if job.finished or job.cancel_reason:
                try:
                    generator.close()
                except Exception:
                    pass
                raise _JobCancelled(
                    job.cancel_reason or job.ended_reason or "stopped"
                )
            self._play_queue.append(
                _StreamAudio(
                    job=job,
                    backend=backend,
                    first_chunk=first_chunk,
                    generator=generator,
                )
            )
            self._condition.notify_all()

    def _synthesize_file_job(self, job: _TTSJob, engine: str) -> None:
        path = self._make_temp_path()
        keep = False
        try:
            reason = self._job_abort_reason(job)
            if reason:
                raise _JobCancelled(reason)
            if engine == "edge":
                synthesize_edge(job.tts_text, path, self.settings)
            elif engine == "fish":
                audio = synthesize_fish(
                    job.tts_text,
                    self.settings,
                    client=self._get_fish_client(),
                )
                path.write_bytes(audio)
            else:  # pragma: no cover - 上层已限制
                raise TTSBackendError(f"未知文件引擎：{engine}")
            if not path.exists() or path.stat().st_size <= 0:
                raise TTSBackendError(f"{engine} 未生成音频")
            job.paths.append(path)
            reason = self._job_abort_reason(job)
            if reason:
                raise _JobCancelled(reason)
            with self._condition:
                if job.finished or job.cancel_reason:
                    raise _JobCancelled(
                        job.cancel_reason or job.ended_reason or "stopped"
                    )
                job.synth_done = True
                job.synth_total_ms = (
                    (time.monotonic() - job.synth_start_time) * 1000.0
                    if job.synth_start_time is not None
                    else 0.0
                )
                self._play_queue.append(_FileAudio(job=job, path=path))
                self._condition.notify_all()
            keep = True
        finally:
            if not keep:
                self._cleanup_temp(path)
                try:
                    job.paths.remove(path)
                except ValueError:
                    pass

    def _synthesize_pcm_backend(self, job: _TTSJob, engine: str) -> None:
        backend = (
            self._get_feiyu_backend() if engine == "feiyu_http" else None
        )
        if backend is None:
            raise TTSBackendError(f"缺少 {engine} 后端")
        cancel_check = lambda: self._job_abort_reason(job) is not None  # noqa: E731
        pcm, sample_rate, duration_ms = self._call_backend_synthesize(
            backend, job.tts_text, cancel_check
        )
        reason = self._job_abort_reason(job)
        if reason:
            raise _JobCancelled(reason)
        if not pcm or sample_rate <= 0:
            raise TTSBackendError(f"{engine} 返回空音频")
        job.estimated_total_ms = max(1, int(round(duration_ms)))
        with self._condition:
            if job.finished or job.cancel_reason:
                raise _JobCancelled(
                    job.cancel_reason or job.ended_reason or "stopped"
                )
            job.synth_done = True
            job.synth_total_ms = (
                (time.monotonic() - job.synth_start_time) * 1000.0
                if job.synth_start_time is not None
                else 0.0
            )
            self._play_queue.append(
                _PcmSegment(
                    job=job,
                    index=0,
                    pcm=bytes(pcm),
                    sample_rate=int(sample_rate),
                    duration_ms=float(duration_ms),
                )
            )
            self._play_queue.append(_JobSynthDone(job))
            self._condition.notify_all()

    def _synthesize_sapi_job(self, job: _TTSJob) -> None:
        backend = self._get_sapi_backend()
        cancel_check = lambda: self._job_abort_reason(job) is not None  # noqa: E731
        pcm = b""
        sample_rate = 0
        duration_ms = 0.0
        method = getattr(backend, "synthesize_clause", None) or getattr(
            backend, "synthesize", None
        )
        if callable(method):
            try:
                try:
                    result = method(job.tts_text, cancel_check=cancel_check)
                except TypeError:
                    result = method(job.tts_text)
                if isinstance(result, tuple) and len(result) == 3:
                    pcm, sample_rate, duration_ms = result
                    pcm = bytes(pcm)
                    sample_rate = int(sample_rate)
                    duration_ms = float(duration_ms)
            except Exception as exc:  # noqa: BLE001 - SAPI 兜底不抛异常
                _log(f"SAPI 兜底失败：{exc}")
        reason = self._job_abort_reason(job)
        if reason:
            raise _JobCancelled(reason)
        with self._condition:
            if job.finished or job.cancel_reason:
                raise _JobCancelled(
                    job.cancel_reason or job.ended_reason or "stopped"
                )
            job.synth_done = True
            job.synth_total_ms = (
                (time.monotonic() - job.synth_start_time) * 1000.0
                if job.synth_start_time is not None
                else 0.0
            )
            if pcm and sample_rate > 0:
                job.estimated_total_ms = max(1, int(round(duration_ms)))
                self._play_queue.append(
                    _PcmSegment(
                        job=job,
                        index=0,
                        pcm=pcm,
                        sample_rate=sample_rate,
                        duration_ms=duration_ms,
                    )
                )
            else:
                self._play_queue.append(_SpeakOnlyAudio(job=job))
            self._play_queue.append(_JobSynthDone(job))
            self._condition.notify_all()

    def _handle_synth_cancel(self, job: _TTSJob, reason: str) -> None:
        finish_now = False
        with self._condition:
            self._mark_cancelled_locked(job, reason)
            job.synth_done = True
            job.synth_total_ms = (
                (time.monotonic() - job.synth_start_time) * 1000.0
                if job.synth_start_time is not None
                else 0.0
            )
            if not job.started and not job.finished:
                self._remove_queued_for_job_locked(job)
                finish_now = True
            elif not job.finished:
                self._play_queue.append(_JobSynthDone(job))
            self._condition.notify_all()
        if finish_now:
            self._finish_job(job, reason)

    def _handle_synth_failure(self, job: _TTSJob, reason: str) -> None:
        finish_now = False
        with self._condition:
            if job.finished:
                return
            job.synth_failed = True
            job.synth_done = True
            job.synth_total_ms = (
                (time.monotonic() - job.synth_start_time) * 1000.0
                if job.synth_start_time is not None
                else 0.0
            )
            if not job.started:
                self._remove_queued_for_job_locked(job)
                finish_now = True
            else:
                self._play_queue.append(_JobSynthDone(job))
            self._condition.notify_all()
        if finish_now:
            self._finish_job(
                job, job.cancel_reason or reason or "error"
            )

    # ------------------------------------------------------------------ 播放线程
    def _job_queue_has_audio(self, job: _TTSJob) -> bool:
        with self._condition:
            return any(
                getattr(item, "job", None) is job
                and isinstance(
                    item, (_PcmSegment, _FileAudio, _SpeakOnlyAudio, _StreamAudio)
                )
                for item in self._play_queue
            )

    def _playback_runner(self) -> None:
        while True:
            item: Any = None
            with self._condition:
                while not self._play_queue and not self._closing:
                    self._condition.wait()
                if self._closing and not self._play_queue:
                    return
                if self._closing and self._playing_job is None:
                    # 关闭时直接丢弃未开播项，等待中的播放会在各自循环内收尾。
                    self._play_queue.clear()
                    return
                while self._play_queue:
                    candidate = self._play_queue.popleft()
                    job = getattr(candidate, "job", None)
                    if job is not None and job.finished:
                        continue
                    item = candidate
                    break
                if item is None:
                    continue
            try:
                if isinstance(item, _PcmSegment):
                    self._play_pcm_job(item)
                elif isinstance(item, _StreamAudio):
                    self._play_stream_job(item)
                elif isinstance(item, _FileAudio):
                    self._play_file_job(item)
                elif isinstance(item, _SpeakOnlyAudio):
                    self._play_speak_only_job(item)
                elif isinstance(item, _JobSynthDone):
                    job = item.job
                    if not job.finished:
                        if job.cancel_reason:
                            self._finish_job(job, job.cancel_reason)
                        elif job.synth_failed:
                            self._finish_job(job, "error")
                        elif job.started:
                            pass
                        else:
                            self._finish_job(job, "error")
            except Exception as exc:  # noqa: BLE001 - 播放线程不能崩溃
                _log(f"语音播放异常：{exc}")
                job = getattr(item, "job", None)
                if job is not None:
                    self._finish_job(
                        job, self._job_abort_reason(job) or "error"
                    )
            finally:
                with self._condition:
                    self._condition.notify_all()

    def _iter_stream_audio(self, item: _StreamAudio) -> Iterator[bytes]:
        job = item.job
        try:
            if item.first_chunk:
                yield item.first_chunk
            for chunk in item.generator:
                reason = self._job_abort_reason(job)
                if reason:
                    raise _JobCancelled(reason)
                if chunk:
                    yield bytes(chunk)
        finally:
            closer = getattr(item.generator, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass

    def _play_stream_job(self, item: _StreamAudio) -> None:
        job = item.job
        with self._condition:
            if job.finished:
                try:
                    item.generator.close()
                except Exception:
                    pass
                return
            reason = self._job_abort_reason(job)
            if reason:
                try:
                    item.generator.close()
                except Exception:
                    pass
                self._finish_job(job, reason)
                return
            self._playing_job = job
            self._current_play_job = job
            self._active_token = job.token
        stop_event = job.stream_stop_event
        if not isinstance(stop_event, threading.Event):
            stop_event = threading.Event()
            job.stream_stop_event = stop_event
        player: Any = None
        try:
            player = self._get_local_player()
            play_stream = getattr(player, "play_stream", None)
            if not callable(play_stream):
                raise TTSPlaybackError("本地播放器缺少 play_stream()")
            reason = self._job_abort_reason(job)
            if reason:
                raise _JobCancelled(reason)
            self._notify_playback_start(
                job.token, job.display_text, job.estimated_total_ms
            )
            iterator = self._iter_stream_audio(item)
            try:
                result = play_stream(
                    iterator, sample_rate=COSY_SAMPLE_RATE, stop_event=stop_event
                )
            except TypeError as exc:
                try:
                    result = play_stream(iterator, COSY_SAMPLE_RATE, stop_event)
                except TypeError:
                    raise exc
            reason = self._job_abort_reason(job)
            if reason:
                self._finish_job(job, reason)
                return
            if result is False:
                self._finish_job(
                    job, self._job_abort_reason(job) or "stopped"
                )
                return
            with self._condition:
                job.synth_done = True
                job.synth_total_ms = (
                    (time.monotonic() - job.synth_start_time) * 1000.0
                    if job.synth_start_time is not None
                    else 0.0
                )
            self._finish_job(job, "completed")
        except _JobCancelled as exc:
            if player is not None:
                abort = getattr(player, "abort", None)
                if callable(abort):
                    try:
                        abort()
                    except Exception:
                        pass
            self._finish_job(job, exc.reason)
        except Exception as exc:  # noqa: BLE001
            _log(f"CosyVoice 流式播放异常：{exc}")
            if player is not None:
                abort = getattr(player, "abort", None)
                if callable(abort):
                    try:
                        abort()
                    except Exception:
                        pass
            self._finish_job(job, self._job_abort_reason(job) or "error")
        finally:
            try:
                item.generator.close()
            except Exception:
                pass
            with self._condition:
                if self._playing_job is job:
                    self._playing_job = None
                if self._current_play_job is job:
                    self._current_play_job = None
                if self._active_token == job.token:
                    self._active_token = None

    def _play_pcm_job(self, first_item: _PcmSegment) -> None:
        job = first_item.job
        synth_done = False
        with self._condition:
            if job.finished:
                return
            reason = self._job_abort_reason(job)
            if reason:
                self._finish_job(job, reason)
                return
            self._playing_job = job
            self._current_play_job = job
            self._active_token = job.token
        player: Any = None
        try:
            player = self._get_local_player()
            player.open(first_item.sample_rate)
            if self._job_abort_reason(job):
                raise _JobCancelled(self._job_abort_reason(job) or "stopped")
            player.enqueue(first_item.pcm, sample_rate=first_item.sample_rate)
            duration = job.estimated_total_ms or int(
                round(first_item.duration_ms)
            )
            self._notify_playback_start(job.token, job.display_text, duration)
            while True:
                reason = self._job_abort_reason(job)
                if reason:
                    player.abort()
                    self._finish_job(job, reason)
                    return
                segments: list[_PcmSegment] = []
                with self._condition:
                    while self._play_queue:
                        nxt = self._play_queue[0]
                        if getattr(nxt, "job", None) is not job:
                            break
                        self._play_queue.popleft()
                        if isinstance(nxt, _PcmSegment):
                            segments.append(nxt)
                        elif isinstance(nxt, _JobSynthDone):
                            synth_done = True
                    if job.synth_done:
                        synth_done = True
                for segment in segments:
                    reason = self._job_abort_reason(job)
                    if reason:
                        player.abort()
                        self._finish_job(job, reason)
                        return
                    player.enqueue(segment.pcm, sample_rate=segment.sample_rate)
                reason = self._job_abort_reason(job)
                if reason:
                    player.abort()
                    self._finish_job(job, reason)
                    return
                if job.synth_failed and not job.cancel_reason:
                    player.abort()
                    self._finish_job(job, "error")
                    return
                if synth_done or job.synth_done:
                    while True:
                        reason = self._job_abort_reason(job)
                        if reason:
                            player.abort()
                            self._finish_job(job, reason)
                            return
                        if player.wait_until_done(
                            timeout=0.02,
                            cancel_check=lambda: self._job_abort_reason(job)
                            is not None,
                        ):
                            reason = self._job_abort_reason(job)
                            if reason:
                                self._finish_job(job, reason)
                            else:
                                self._finish_job(job, "completed")
                            return
                        if job.synth_failed and not job.cancel_reason:
                            player.abort()
                            self._finish_job(job, "error")
                            return
                else:
                    with self._condition:
                        if not any(
                            getattr(entry, "job", None) is job
                            for entry in self._play_queue
                        ) and not job.synth_done:
                            self._condition.wait(timeout=0.01)
        except _JobCancelled as exc:
            if player is not None:
                try:
                    player.abort()
                except Exception:  # noqa: BLE001
                    pass
            self._finish_job(job, exc.reason)
        except Exception as exc:  # noqa: BLE001
            _log(f"本地语音播放异常：{exc}")
            if player is not None:
                try:
                    player.abort()
                except Exception:  # noqa: BLE001
                    pass
            self._finish_job(job, self._job_abort_reason(job) or "error")
        finally:
            with self._condition:
                if self._playing_job is job:
                    self._playing_job = None
                if self._current_play_job is job:
                    self._current_play_job = None
                if self._active_token == job.token:
                    self._active_token = None

    def _play_file_job(self, item: _FileAudio) -> None:
        job = item.job
        with self._condition:
            if job.finished:
                return
            reason = self._job_abort_reason(job)
            if reason:
                self._finish_job(job, reason)
                return
            self._playing_job = job
            self._current_play_job = job
            self._active_token = job.token
        reason: str | None = None
        try:
            returned = self._play_file(
                item.path, job.seq, job.display_text, job.stop_seq
            )
            if returned:
                reason = str(returned)
            else:
                reason = self._abort_reason(job.seq, job.stop_seq) or "completed"
        except Exception as exc:  # noqa: BLE001
            _log(f"语音播放异常：{exc}")
            reason = self._abort_reason(job.seq, job.stop_seq) or "error"
        finally:
            with self._condition:
                if self._playing_job is job:
                    self._playing_job = None
                if self._current_play_job is job:
                    self._current_play_job = None
                if self._active_token == job.token:
                    self._active_token = None
            self._finish_job(job, reason or "error")

    def _play_speak_only_job(self, item: _SpeakOnlyAudio) -> None:
        job = item.job
        with self._condition:
            if job.finished:
                return
            reason = self._job_abort_reason(job)
            if reason:
                self._finish_job(job, reason)
                return
            self._playing_job = job
            self._current_play_job = job
            self._active_token = job.token
        try:
            backend = self._get_sapi_backend()
            speak = getattr(backend, "speak", None)
            if not callable(speak) or not bool(speak(job.display_text)):
                self._finish_job(
                    job, self._job_abort_reason(job) or "error"
                )
                return
            self._notify_playback_start(job.token, job.display_text, None)
            self._finish_job(job, "completed")
        except Exception as exc:  # noqa: BLE001
            _log(f"SAPI 朗读异常：{exc}")
            self._finish_job(job, self._job_abort_reason(job) or "error")
        finally:
            with self._condition:
                if self._playing_job is job:
                    self._playing_job = None
                if self._current_play_job is job:
                    self._current_play_job = None
                if self._active_token == job.token:
                    self._active_token = None

    # ------------------------------------------------------------------ 回调与诊断
    def _invoke_playback_start(
        self, token: Any, text: str, duration_ms: int | None
    ) -> None:
        callback = getattr(self, "on_playback_start", None)
        if not callable(callback):
            return
        try:
            try:
                signature = inspect.signature(callback)
                positional = [
                    parameter
                    for parameter in signature.parameters.values()
                    if parameter.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                accepts_varargs = any(
                    parameter.kind == inspect.Parameter.VAR_POSITIONAL
                    for parameter in signature.parameters.values()
                )
                if len(positional) == 2 and not accepts_varargs:
                    callback(token, duration_ms)
                    return
            except (ValueError, TypeError):
                pass
            callback(token, text, duration_ms)
        except Exception as exc:  # noqa: BLE001 - 用户回调异常不能影响播放
            _log(f"on_playback_start 回调异常：{exc}")

    def _notify_playback_start(
        self, token: Any, text: str, duration_ms: int | None
    ) -> None:
        job: _TTSJob | None = None
        with self._condition:
            candidate = self._playing_job or self._current_play_job
            if (
                candidate is not None
                and candidate.token == token
                and not candidate.finished
            ):
                if candidate.started:
                    return
                candidate.started = True
                candidate.ttfa_ms = max(
                    0.0, (time.monotonic() - candidate.speak_time) * 1000.0
                )
                job = candidate
        self._invoke_playback_start(token, text, duration_ms)
        if job is not None:
            self._log_diagnostic(job, "started")

    def _notify_playback_done(self, token: Any, reason: str) -> None:
        callback = getattr(self, "on_playback_done", None)
        if not callable(callback):
            return
        try:
            callback(token, reason)
        except Exception as exc:  # noqa: BLE001 - 用户回调异常不能影响播放
            _log(f"on_playback_done 回调异常：{exc}")

    def _finish_job(self, job: _TTSJob, reason: str) -> None:
        paths: list[Path]
        with self._condition:
            if job.finished:
                return
            job.finished = True
            job.ended_reason = reason
            event = job.stream_stop_event
            if event is not None:
                try:
                    event.set()
                except Exception:
                    pass
            if job.synth_total_ms is None and job.synth_start_time is not None:
                job.synth_total_ms = (
                    (time.monotonic() - job.synth_start_time) * 1000.0
                )
            paths = list(job.paths)
            job.paths.clear()
            if self._playing_job is job:
                self._playing_job = None
            if self._current_play_job is job:
                self._current_play_job = None
            if self._active_token == job.token:
                self._active_token = None
            self._condition.notify_all()
        for path in paths:
            self._cleanup_temp(path)
        self._notify_playback_done(job.token, reason)
        self._log_diagnostic(job, reason)

    # ------------------------------------------------------------------ 兼容旧测试/调用的合成入口
    def _synthesis_should_continue(self, seq: int, stop_seq: int) -> bool:
        if self.settings.interrupt:
            return self._is_current(seq)
        return self._is_active(stop_seq)

    def _playback_should_continue(self, seq: int, stop_seq: int) -> bool:
        return self._synthesis_should_continue(seq, stop_seq)

    def _is_current(self, seq: int) -> bool:
        with self._condition:
            return (
                not self._closing
                and self._enabled
                and self._request_seq == seq
            )

    def _is_active(self, stop_seq: int) -> bool:
        with self._condition:
            return (
                not self._closing
                and self._enabled
                and self._stop_seq == stop_seq
            )

    def _abort_reason(self, seq: int, stop_seq: int) -> str | None:
        if not self._is_active(stop_seq):
            return "stopped"
        if self.settings.interrupt and not self._is_current(seq):
            return "superseded"
        return None

    def _make_temp_path(self) -> Path:
        fd, raw_path = tempfile.mkstemp(
            prefix="balatro_tts_",
            suffix=".mp3",
            dir=str(self._temp_dir) if self._temp_dir is not None else None,
        )
        os.close(fd)
        return Path(raw_path)

    def _cleanup_temp(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            _log(f"清理临时音频失败：{exc}")

    def _synthesize(
        self, text: str, seq: int, stop_seq: int | None = None
    ) -> Path | None:
        """历史兼容的单句合成入口（供旧调用与单测直接调用）。"""

        if stop_seq is None:
            with self._condition:
                stop_seq = self._stop_seq
        engine = _normalize_engine_name(self.settings.engine)
        if engine == "local":
            engine = "dafeiyu"
        path = self._make_temp_path()
        keep = False
        try:
            use_fish = (
                engine == "fish"
                or (engine == "auto" and bool(self.settings.fish_api_key))
            )
            if use_fish and self.settings.fish_api_key:
                try:
                    audio = synthesize_fish(
                        text,
                        self.settings,
                        client=self._get_fish_client(),
                    )
                    path.write_bytes(audio)
                    keep = True
                    return path
                except Exception as exc:  # noqa: BLE001
                    _log(f"Fish Audio 合成失败，本次回退 edge-tts：{exc}")
                    if not self._synthesis_should_continue(seq, stop_seq):
                        return None
            try:
                synthesize_edge(text, path, self.settings)
                if not path.exists() or path.stat().st_size <= 0:
                    raise TTSBackendError("edge-tts 未生成音频")
                keep = True
                return path
            except Exception as exc:  # noqa: BLE001
                _log(f"edge-tts 合成失败：{exc}")
                return None
        finally:
            if not keep:
                self._cleanup_temp(path)

    # ------------------------------------------------------------------ WinMM MCI（云端兼容路径）
    def _mci_send(self, command: str, buffer: Any = None) -> int:
        if winmm is None:
            raise TTSPlaybackError("Windows WinMM MCI 不可用")
        if buffer is None:
            result = winmm.mciSendStringW(command, None, 0, None)
        else:
            result = winmm.mciSendStringW(command, buffer, len(buffer), None)
        return int(result or 0)

    def _mci_error_text(self, code: int) -> str:
        getter = getattr(winmm, "mciGetErrorStringW", None)
        if getter is not None:
            try:
                buffer = ctypes.create_unicode_buffer(256)
                if getter(code, buffer, len(buffer)):
                    text = str(buffer.value).strip()
                    if text:
                        return text
            except Exception:
                pass
        return f"错误码 {code}"

    def _mci_mode(self) -> str:
        buffer = ctypes.create_unicode_buffer(64)
        code = self._mci_send(f"status {MCI_ALIAS} mode", buffer)
        if code != 0:
            raise TTSPlaybackError(
                f"status 失败：{self._mci_error_text(code)}"
            )
        return str(buffer.value).strip().lower()

    def _mci_apply_volume(self, volume: int) -> None:
        mci_volume = _clamp_volume(volume) * 10
        command = f"setaudio {MCI_ALIAS} volume to {mci_volume}"
        try:
            code = self._mci_send(command)
            if code != 0:
                _log(f"MCI setaudio 失败：{self._mci_error_text(code)}")
        except Exception as exc:  # noqa: BLE001 - 音量失败不能打断播放
            _log(f"MCI setaudio 失败：{exc}")

    def _query_duration_ms(self) -> int | None:
        """在 MCI 已 open 的前提下查询音频时长；失败只记日志并返回 None。"""

        try:
            format_code = self._mci_send(
                f"set {MCI_ALIAS} time format milliseconds"
            )
            if format_code != 0:
                _log(f"MCI 时长格式设置失败：{self._mci_error_text(format_code)}")
                return None
            buffer = ctypes.create_unicode_buffer(64)
            length_code = self._mci_send(
                f"status {MCI_ALIAS} length", buffer
            )
            if length_code != 0:
                _log(f"MCI 时长查询失败：{self._mci_error_text(length_code)}")
                return None
            raw_length = str(buffer.value).strip()
            if not raw_length:
                return None
            duration_ms = int(raw_length)
            if duration_ms < 0:
                _log(f"MCI 返回了无效时长：{raw_length!r}")
                return None
            return duration_ms
        except Exception as exc:  # noqa: BLE001 - 时长未知不能阻断播放
            _log(f"MCI 时长查询失败：{exc}")
            return None

    def _stop_and_close_mci(self) -> None:
        if not self._mci_open:
            return
        self._mci_open = False
        for command in (f"stop {MCI_ALIAS}", f"close {MCI_ALIAS}"):
            try:
                code = self._mci_send(command)
                if code != 0:
                    _log(f"MCI {command.split()[0]} 失败：{self._mci_error_text(code)}")
            except Exception as exc:  # noqa: BLE001 - 清理阶段不能抛出
                _log(f"清理 MCI 失败：{exc}")

    def _play_file(
        self, path: Path, seq: int, text: str, stop_seq: int | None = None
    ) -> str:
        if stop_seq is None:
            with self._condition:
                stop_seq = self._stop_seq
        abort = self._abort_reason(seq, stop_seq)
        if abort:
            return abort
        open_command = f'open "{path}" type mpegvideo alias {MCI_ALIAS}'
        code = self._mci_send(open_command)
        if code != 0:
            raise TTSPlaybackError(
                f"open 失败：{self._mci_error_text(code)}"
            )
        self._mci_open = True
        try:
            abort = self._abort_reason(seq, stop_seq)
            if abort:
                return abort
            applied_volume = self.volume
            self._mci_apply_volume(applied_volume)
            duration_ms = self._query_duration_ms()
            code = self._mci_send(f"play {MCI_ALIAS}")
            if code != 0:
                raise TTSPlaybackError(
                    f"play 失败：{self._mci_error_text(code)}"
                )
            self._notify_playback_start(self._active_token, text, duration_ms)
            while True:
                abort = self._abort_reason(seq, stop_seq)
                if abort:
                    return abort
                current_volume = self.volume
                if current_volume != applied_volume:
                    self._mci_apply_volume(current_volume)
                    applied_volume = current_volume
                mode = self._mci_mode()
                if mode == "stopped":
                    return "completed"
                if mode not in {"playing", "paused", "seeking", "not ready"}:
                    _log(f"MCI 返回未知播放模式：{mode!r}")
                    return "completed"
                time.sleep(PLAYBACK_POLL_SECONDS)
        finally:
            self._stop_and_close_mci()


__all__ = [
    "ALTERNATE_FISH_VOICE_ID",
    "DEFAULT_EDGE_PITCH",
    "DEFAULT_EDGE_RATE",
    "DEFAULT_EDGE_TIMEOUT",
    "DEFAULT_EDGE_VOICE",
    "DEFAULT_EDGE_BYPASS_PROXY",
    "DEFAULT_FISH_MODEL",
    "DEFAULT_FISH_SPEED",
    "DEFAULT_FISH_TIMEOUT",
    "DEFAULT_FISH_VOICE_ID",
    "DEFAULT_LOCAL_SPEED",
    "DEFAULT_TTS_ENGINE",
    "DEFAULT_TTS_VOLUME",
    "DEFAULT_TTS_INTERRUPT",
    "MAX_TTS_VOLUME",
    "MIN_TTS_VOLUME",
    "EDGE_TTS_HOST",
    "FISH_TTS_URL",
    "TTSSettings",
    "ThoughtTTS",
    "clean_thought",
    "load_settings",
    "synthesize_edge",
    "synthesize_fish",
    "tts_enabled",
]
