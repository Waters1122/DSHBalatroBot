"""Persistent local FeiyuVoice-CosyVoice3 streaming GPU TTS server.

Run with::

    feiyu_cosyvoice\\.venv\\Scripts\\python.exe feiyu_cosy_server.py

The upstream CosyVoice checkout under ``feiyu_cosyvoice/CosyVoice`` is never
modified.  Runtime hooks inject CPU-only ONNX frontend sessions, TF32,
pre-lookup speaker caching, 6-step Flow, event-driven chunk streaming, a
zero-underrun chunk schedule and stateful WSOLA 1.1x time scaling.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid as uuid_module
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping
from urllib.parse import urlparse

from balatro_runtime import configure_runtime_environment, resolve_runtime_dir

try:  # optional at import time for lightweight unit tests
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None


PROJECT_ROOT = Path(__file__).resolve().parent
COSY_ROOT = PROJECT_ROOT / "feiyu_cosyvoice"
DEFAULT_MODEL_DIR = COSY_ROOT / "model"
DEFAULT_COSYVOICE_REPO = COSY_ROOT / "CosyVoice"
SAMPLE_RATE = 24000
PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18923
DEFAULT_STYLE = "cute"
DEFAULT_SPEED = 1.1
DEFAULT_FLOW_STEPS = 6
DEFAULT_IDLE_MINUTES = 30.0
DEFAULT_HOP_SCHEDULE = (18, 25, 37, 50, 100)
SERVER_LOG_PREFIX = "[feiyu_cosy_server]"


class LocalTTSServerError(RuntimeError):
    pass


class RequestAborted(Exception):
    pass


def _log(message: str) -> None:
    line = f"{SERVER_LOG_PREFIX} {time.strftime('%H:%M:%S')} {message}"
    stream = sys.stderr
    if stream is not None:
        try:
            print(line, file=stream, flush=True)
            return
        except Exception:
            pass
    try:
        path = resolve_runtime_dir() / "feiyu_cosy_server.log"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except Exception:
        pass


def configure_server_runtime_environment(
    environ: Any | None = None,
) -> dict[str, str]:
    """在 import torch/cosyvoice 之前把临时与缓存目录切到工作区运行目录。"""

    try:
        return configure_runtime_environment(environ, repo_root=PROJECT_ROOT)
    except Exception as exc:  # noqa: BLE001
        _log(f"configure runtime environment failed: {exc}")
        return {}


def _parse_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        _log(f"invalid {name}={raw!r}, fallback to {default}")
        return default
    if not math.isfinite(value) or value < 0:
        _log(f"invalid {name}={raw!r}, fallback to {default}")
        return default
    return value


def _parse_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        _log(f"invalid {name}={raw!r}, fallback to {default}")
        return default


def _parse_hop_schedule(raw: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if raw is None or not raw.strip():
        return default
    try:
        values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError:
        values = ()
    if not values or any(v < 1 or v > 1000 for v in values):
        _log(f"invalid BALATRO_COSY_HOP_SCHEDULE={raw!r}, fallback to {default}")
        return default
    return values


@dataclass
class ServerSettings:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    style: str = DEFAULT_STYLE
    speed: float = DEFAULT_SPEED
    flow_steps: int = DEFAULT_FLOW_STEPS
    idle_minutes: float = DEFAULT_IDLE_MINUTES
    hop_schedule: tuple[int, ...] = DEFAULT_HOP_SCHEDULE
    model_dir: str = ""
    cosyvoice_repo: str = ""

    @classmethod
    def from_env(cls, argv: list[str] | None = None) -> "ServerSettings":
        env_host = os.environ.get("BALATRO_COSY_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST
        env_port = _parse_env_int("BALATRO_COSY_PORT", DEFAULT_PORT)
        env_style = os.environ.get("BALATRO_COSY_STYLE", DEFAULT_STYLE).strip().lower() or DEFAULT_STYLE
        env_speed = _parse_env_float("BALATRO_COSY_SPEED", DEFAULT_SPEED)
        env_steps = _parse_env_int("BALATRO_COSY_FLOW_STEPS", DEFAULT_FLOW_STEPS)
        env_idle = _parse_env_float("BALATRO_COSY_IDLE_MINUTES", DEFAULT_IDLE_MINUTES)
        env_hops = _parse_hop_schedule(os.environ.get("BALATRO_COSY_HOP_SCHEDULE"), DEFAULT_HOP_SCHEDULE)
        parser = argparse.ArgumentParser(description="FeiyuVoice-CosyVoice3 local streaming TTS server")
        parser.add_argument("--host", default=env_host)
        parser.add_argument("--port", type=int, default=env_port)
        parser.add_argument("--style", default=env_style)
        parser.add_argument("--speed", type=float, default=env_speed)
        parser.add_argument("--flow-steps", type=int, default=env_steps)
        parser.add_argument("--idle-minutes", type=float, default=env_idle)
        parser.add_argument("--hop-schedule", default=",".join(str(x) for x in env_hops))
        parser.add_argument("--model-dir", default=os.environ.get("BALATRO_COSY_MODEL_DIR", ""))
        parser.add_argument("--cosyvoice-repo", default=os.environ.get("BALATRO_COSY_REPO_DIR", ""))
        args = parser.parse_args(argv)
        settings = cls(
            host=str(args.host).strip() or DEFAULT_HOST,
            port=int(args.port),
            style=str(args.style).strip().lower() or DEFAULT_STYLE,
            speed=float(args.speed),
            flow_steps=int(args.flow_steps),
            idle_minutes=float(args.idle_minutes),
            hop_schedule=_parse_hop_schedule(str(args.hop_schedule), DEFAULT_HOP_SCHEDULE),
            model_dir=str(args.model_dir).strip(),
            cosyvoice_repo=str(args.cosyvoice_repo).strip(),
        )
        if not (0.25 <= settings.speed <= 4.0):
            raise ValueError("speed must be in [0.25, 4.0]")
        if not (1 <= settings.flow_steps <= 100):
            raise ValueError("flow-steps must be in [1, 100]")
        if not (0 <= settings.port <= 65535):
            raise ValueError("port must be in [0, 65535]")
        return settings


# ---------------------------------------------------------------------------
# Stateful streaming WSOLA
# ---------------------------------------------------------------------------


class StreamingWSOLA:
    """Stateful WSOLA time-scale modification for 24 kHz mono speech."""

    def __init__(self, speed: float = 1.1, frame_len: int = 1024, search: int = 160):
        if _np is None:
            raise LocalTTSServerError("numpy is required for StreamingWSOLA")
        if not (speed > 0):
            raise ValueError("speed must be positive")
        self.np = _np
        self.speed = float(speed)
        self.N = int(frame_len)
        self.Hs = self.N // 2
        self.S = int(search)
        self.window = (0.5 - 0.5 * self.np.cos(2.0 * self.np.pi * self.np.arange(self.N) / self.N)).astype(self.np.float32)
        self.input = self.np.zeros(0, dtype=self.np.float32)
        self.in_total = 0
        self.prev_start: int | None = None
        self.next_frame = 0
        self.out = self.np.zeros(0, dtype=self.np.float32)
        self.out_base = 0
        self.emitted_total = 0
        self.finalized = False
        self.final_target = 0

    def _ensure_out(self, length: int) -> None:
        if length > self.out.size:
            self.out = self.np.concatenate([
                self.out, self.np.zeros(length - self.out.size, dtype=self.np.float32)
            ])

    def _choose_start(self, padded: Any, target: int, prev_start: int | None) -> int:
        if prev_start is None:
            return 0
        np = self.np
        template = padded[prev_start + self.Hs: prev_start + self.N]
        lo = max(0, target - self.S)
        hi = min(len(padded) - self.N, target + self.S)
        if hi < lo:
            lo = hi = max(0, min(target, len(padded) - self.N))
        cands = np.lib.stride_tricks.sliding_window_view(padded[lo:hi + self.Hs], self.Hs)
        t_norm = float(np.dot(template, template))
        # 近静音模板不做相关匹配，避免尾窗被量化噪声/残响随机牵引。
        if t_norm <= 1e-9 or cands.size == 0:
            return lo
        dots = cands @ template
        c_norm = np.einsum("ij,ij->i", cands, cands) + 1e-12
        scores = dots / np.sqrt(c_norm * t_norm)
        return lo + int(np.argmax(scores))

    def _process(self, final: bool) -> None:
        np = self.np
        if final:
            wanted = max(self.N, self.in_total + self.N + self.S + 4)
            if self.input.size < wanted:
                self.input = np.concatenate([
                    self.input, np.zeros(wanted - self.input.size, dtype=np.float32)
                ])
        work = self.input
        while True:
            k = self.next_frame
            target = int(round(k * self.Hs * self.speed))
            if k == 0:
                if not final and self.in_total < self.N:
                    break
                start = 0
            else:
                if final:
                    if target >= self.in_total:
                        break
                else:
                    if self.in_total < target + self.S + self.N:
                        break
                start = self._choose_start(work, target, self.prev_start)
            frame = work[start:start + self.N]
            if frame.size < self.N:
                frame = np.concatenate([frame, np.zeros(self.N - frame.size, dtype=np.float32)])
            if not np.all(np.isfinite(frame)):
                frame = np.nan_to_num(frame, nan=0.0, posinf=1.0, neginf=-1.0)
            out_start = k * self.Hs
            rel_start = out_start - self.out_base
            if rel_start < 0:
                raise RuntimeError("WSOLA output cursor moved backwards")
            self._ensure_out(rel_start + self.N)
            self.out[rel_start:rel_start + self.N] += frame * self.window
            self.prev_start = start
            self.next_frame += 1
        if final:
            self.finalized = True

    def _take_finalized(self, final: bool) -> Any:
        np = self.np
        if final:
            max_end = self.out_base + self.out.size
            self.final_target = max(
                self.out_base, min(self.final_target, max_end)
            )
            emit_to = self.final_target
        else:
            emit_to = self.next_frame * self.Hs
        n = emit_to - self.out_base
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        emitted = self.out[:n].copy()
        if final and self.final_target > 0 and self.emitted_total + emitted.size >= self.final_target:
            # 20ms 半余弦柔和淡出，保证最后一个样本为 0，避免截止爆音/高频尖刺。
            fade = min(480, emitted.size)
            if fade > 1:
                phase = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                emitted[-fade:] *= 0.5 + 0.5 * np.cos(np.pi * phase)
                emitted[-1] = 0.0
        self.out = self.out[n:].copy()
        self.out_base = emit_to
        self.emitted_total += emitted.size
        return emitted

    def feed(self, chunk: Any) -> Any:
        np = self.np
        if self.finalized:
            raise RuntimeError("WSOLA already finalized")
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size:
            self.input = np.concatenate([self.input, chunk])
            self.in_total += chunk.size
        self._process(False)
        return self._take_finalized(False)

    def finish(self) -> Any:
        if self.finalized:
            return self.np.zeros(0, dtype=self.np.float32)
        self.final_target = int(round(self.in_total / self.speed)) if self.in_total > 0 else 0
        self._process(True)
        self.final_target = max(
            self.out_base,
            min(self.final_target, self.out_base + self.out.size),
        )
        return self._take_finalized(True)


# ---------------------------------------------------------------------------
# Engine runtime
# ---------------------------------------------------------------------------


@contextmanager
def _cpu_onnx_sessions():
    import onnxruntime as ort

    original = ort.InferenceSession

    def create(*args, **kwargs):
        kwargs["providers"] = ["CPUExecutionProvider"]
        session = original(*args, **kwargs)
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("ONNX frontend is not CPU-only")
        return session

    ort.InferenceSession = create
    try:
        yield
    finally:
        ort.InferenceSession = original


def _patch_torchaudio_load(torch, soundfile) -> None:
    import torchaudio

    def load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True,
             format=None, buffer_size=4096, backend=None):
        if not normalize:
            raise ValueError("soundfile loader only returns normalized float32 audio")
        data, rate = soundfile.read(
            str(uri), start=frame_offset, frames=num_frames, dtype="float32", always_2d=True
        )
        return torch.from_numpy(data.T.copy() if channels_first else data), rate

    torchaudio.load = load


def _pcm16_bytes(audio: Any) -> bytes:
    if _np is None or audio is None or len(audio) == 0:
        return b""
    clipped = _np.clip(_np.asarray(audio, dtype=_np.float32) * 32767.0, -32768.0, 32767.0)
    return clipped.astype("<i2").tobytes()


class CosyVoiceEngine:
    """Lazy-loaded RTX 4080 CosyVoice3 engine with cached cute/gentle voice."""

    def __init__(self, settings: ServerSettings):
        self.settings = settings
        self.voice = None
        self.torch = None
        self._abort_event: threading.Event | None = None
        self._loaded_at: float | None = None
        self._style = settings.style
        self._spk_id = f"balatro_{settings.style}_cache"
        self._prompt_text = ""
        self._reference = ""
        self._sample_rate = SAMPLE_RATE
        self._hooks_installed = False

    # -- lazy runtime setup -------------------------------------------------
    def _setup_paths(self) -> tuple[Path, Path]:
        runtime_info = configure_server_runtime_environment()
        cache_root = Path(runtime_info.get("cache_dir") or ".")
        for directory in (
            runtime_info.get("HF_HOME"),
            runtime_info.get("HUGGINGFACE_HUB_CACHE"),
            runtime_info.get("MODELSCOPE_CACHE"),
            runtime_info.get("TORCH_HOME"),
            runtime_info.get("TORCHINDUCTOR_CACHE_DIR"),
        ):
            if directory:
                try:
                    Path(directory).mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="4",
            TOKENIZERS_PARALLELISM="false",
            HF_HOME=runtime_info.get("HF_HOME", str(cache_root / "huggingface")),
            HUGGINGFACE_HUB_CACHE=runtime_info.get(
                "HUGGINGFACE_HUB_CACHE", str(cache_root / "huggingface" / "hub")
            ),
            MODELSCOPE_CACHE=runtime_info.get(
                "MODELSCOPE_CACHE", str(cache_root / "modelscope")
            ),
            XDG_CACHE_HOME=runtime_info.get("XDG_CACHE_HOME", str(cache_root)),
            TORCH_HOME=runtime_info.get("TORCH_HOME", str(cache_root / "torch")),
            TORCHINDUCTOR_CACHE_DIR=runtime_info.get(
                "TORCHINDUCTOR_CACHE_DIR", str(cache_root / "torchinductor")
            ),
        )
        repo = Path(self.settings.cosyvoice_repo).expanduser() if self.settings.cosyvoice_repo else DEFAULT_COSYVOICE_REPO
        model_dir = Path(self.settings.model_dir).expanduser() if self.settings.model_dir else DEFAULT_MODEL_DIR
        for path in (str(repo), str(repo / "third_party" / "Matcha-TTS")):
            if path not in sys.path:
                sys.path.insert(0, path)
        return repo, model_dir

    def load(self) -> None:
        if _np is None:
            raise LocalTTSServerError("numpy is required in the feiyu_cosyvoice venv")
        repo, model_dir = self._setup_paths()
        import soundfile
        import torch
        from cosyvoice.cli.cosyvoice import AutoModel

        self.torch = torch
        _patch_torchaudio_load(torch, soundfile)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        if not torch.cuda.is_available():
            raise LocalTTSServerError("CUDA is not available in feiyu_cosyvoice venv")
        manifest_path = model_dir / "manifest.json"
        if not manifest_path.exists():
            raise LocalTTSServerError(f"manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        styles = manifest.get("styles") or {}
        style = self.settings.style
        if style not in styles:
            raise LocalTTSServerError(f"unsupported style {style!r}")
        selected = styles[style]
        base_model_dir = model_dir / manifest["base_model_dir"]
        prompt_text = PROMPT_PREFIX + selected["reference_text"]
        reference = model_dir / selected["reference_audio"]
        checkpoint = model_dir / selected["llm_checkpoint"]
        t0 = time.perf_counter()
        with _cpu_onnx_sessions():
            voice = AutoModel(
                model_dir=str(base_model_dir), fp16=False, load_trt=False, load_vllm=False
            )
        if checkpoint.resolve() != (base_model_dir / "llm.pt").resolve():
            state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
            voice.model.llm.load_state_dict(state, strict=True)
            del state
            voice.model.llm.eval()
        for module_name in ("llm", "flow", "hift"):
            devices = {str(p.device) for p in getattr(voice.model, module_name).parameters()}
            if not any(d.startswith("cuda") for d in devices):
                raise LocalTTSServerError(f"{module_name} is not on CUDA: {devices}")
        cache_ok = bool(voice.add_zero_shot_spk(prompt_text, str(reference), self._spk_id))
        if not cache_ok:
            raise LocalTTSServerError("add_zero_shot_spk failed")
        self.voice = voice
        self._prompt_text = prompt_text
        self._reference = str(reference)
        self._sample_rate = int(voice.sample_rate)
        self._install_hooks()
        self._loaded_at = time.perf_counter()
        _log(
            f"loaded style={style} speed={self.settings.speed} flow_steps={self.settings.flow_steps} "
            f"schedule={self.settings.hop_schedule} gpu={torch.cuda.get_device_name(0)} "
            f"frontend={voice.frontend.text_frontend} load_ms={(self._loaded_at - t0) * 1000:.1f} "
            f"prompt_speech_tokens={int(voice.frontend.spk2info[self._spk_id]['flow_prompt_speech_token'].shape[1])}"
        )
        self.warmup()

    def warmup(self) -> None:
        if self.voice is None or self.torch is None:
            return
        t0 = time.perf_counter()
        generator = self.stream_pcm(
            "我们已经准备好了，现在先打小盲，留红桃6、6、5听同花，稳一点慢慢来。",
            speed=1.0,
            request_id="startup_warmup",
        )
        try:
            for _ in generator:
                # 只需预热首个非 final Flow/HiFT 形状；无需等待整句生成完。
                break
        finally:
            try:
                generator.close()
            except Exception:
                pass
        try:
            self.torch.cuda.synchronize()
        except Exception:
            pass
        _log(f"warmup completed in {(time.perf_counter() - t0) * 1000.0:.1f}ms")

    def _install_hooks(self) -> None:
        model = self.voice.model
        torch = self.torch
        flow = model.flow
        hift = model.hift
        original_decoder_forward = flow.decoder.forward
        original_forward_estimator = flow.decoder.forward_estimator
        original_flow_inference = flow.inference
        original_hift_inference = hift.inference
        flow_steps = self.settings.flow_steps
        engine = self

        def check_abort() -> None:
            event = engine._abort_event
            if event is not None and event.is_set():
                raise RequestAborted()

        def decoder_forward(mu, mask, n_timesteps, temperature=1.0, spks=None,
                            cond=None, streaming=False):
            check_abort()
            return original_decoder_forward(
                mu, mask, flow_steps, temperature=temperature, spks=spks, cond=cond,
                streaming=streaming,
            )

        def forward_estimator(x, mask, mu, t, spks, cond, streaming=False):
            check_abort()
            return original_forward_estimator(
                x, mask, mu, t, spks, cond, streaming=streaming
            )

        def flow_inference(*args, **kwargs):
            check_abort()
            result = original_flow_inference(*args, **kwargs)
            check_abort()
            return result

        def hift_inference(*args, **kwargs):
            check_abort()
            return original_hift_inference(*args, **kwargs)

        flow.decoder.forward = decoder_forward
        flow.decoder.forward_estimator = forward_estimator
        flow.inference = flow_inference
        hift.inference = hift_inference
        self._hooks_installed = True
        _ = torch

    def vram_mib(self) -> float:
        if self.torch is None or not self.torch.cuda.is_available():
            return 0.0
        try:
            self.torch.cuda.synchronize()
            return round(self.torch.cuda.memory_allocated() / 1024**2, 1)
        except Exception:
            return 0.0

    # -- streaming inference ------------------------------------------------
    def stream_pcm(
        self,
        text: str,
        *,
        style: str | None = None,
        speed: float | None = None,
        abort_event: threading.Event | None = None,
        request_id: str | None = None,
    ) -> Iterator[bytes]:
        if self.voice is None or self.torch is None:
            raise LocalTTSServerError("CosyVoice model is not loaded")
        style = (style or self.settings.style).strip().lower()
        if style != self._style:
            raise ValueError(f"style {style!r} != configured style {self._style!r}")
        speed = float(self.settings.speed if speed is None else speed)
        if not (0.25 <= speed <= 4.0):
            raise ValueError("speed must be in [0.25, 4.0]")
        event = abort_event or threading.Event()
        self._abort_event = event
        torch = self.torch
        voice = self.voice
        model = voice.model
        try:
            from cosyvoice.utils.common import set_all_random_seed

            set_all_random_seed(42)
        except Exception:
            pass
        request_id = request_id or uuid_module.uuid4().hex
        req_start = time.perf_counter()
        frontend = voice.frontend
        wsola = StreamingWSOLA(speed, frame_len=1024, search=160) if abs(speed - 1.0) > 1e-6 else None
        first_pcm_at: float | None = None
        total_chunks = 0
        status = "completed"
        current_inputs: dict | None = None
        try:
            frontend_start = time.perf_counter()
            prompt_norm = frontend.text_normalize(self._prompt_text, split=False, text_frontend=True)
            segments = list(frontend.text_normalize(str(text), split=True, text_frontend=True))
            if not segments:
                raise LocalTTSServerError("empty text after frontend normalization")
            frontend_ms = (time.perf_counter() - frontend_start) * 1000.0
            for segment in segments:
                if event.is_set():
                    raise RequestAborted()
                current_inputs = frontend.frontend_zero_shot(
                    segment, prompt_norm, self._reference, voice.sample_rate, self._spk_id
                )
                segment_generator = self._stream_segment(current_inputs, event, torch)
                try:
                    for raw_chunk in segment_generator:
                        if event.is_set():
                            raise RequestAborted()
                        audio = raw_chunk
                        if wsola is not None:
                            emitted = wsola.feed(audio)
                        else:
                            emitted = audio
                        if emitted is not None and len(emitted) > 0:
                            pcm = _pcm16_bytes(emitted)
                            if pcm:
                                if first_pcm_at is None:
                                    first_pcm_at = time.perf_counter()
                                total_chunks += 1
                                yield pcm
                                if event.is_set():
                                    raise RequestAborted()
                finally:
                    try:
                        segment_generator.close()
                    except Exception:
                        pass
            if event.is_set():
                raise RequestAborted()
            if wsola is not None:
                tail = wsola.finish()
                if tail is not None and len(tail) > 0:
                    pcm = _pcm16_bytes(tail)
                    if pcm:
                        if first_pcm_at is None:
                            first_pcm_at = time.perf_counter()
                        total_chunks += 1
                        yield pcm
        except RequestAborted:
            status = "aborted"
            raise
        except GeneratorExit:
            event.set()
            status = "aborted"
            raise
        except BaseException:
            status = "error"
            raise
        finally:
            self._abort_event = None
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            if self._hooks_installed:
                pass
            total_end = time.perf_counter()
            ttfa_ms = ((first_pcm_at - req_start) * 1000.0) if first_pcm_at else -1.0
            total_ms = (total_end - req_start) * 1000.0
            _log(
                f"request_id={request_id} engine=cosyvoice style={style} chars={len(str(text))} "
                f"segments={len(segments) if 'segments' in locals() else 0} "
                f"frontend_ms={frontend_ms if 'frontend_ms' in locals() else -1:.2f} "
                f"ttfa_ms={ttfa_ms:.1f} total_ms={total_ms:.1f} chunks={total_chunks} "
                f"speed={speed:g} status={status}"
            )

    def _stream_segment(
        self, model_input: dict, abort_event: threading.Event, torch: Any
    ) -> Iterator[Any]:
        model = self.voice.model
        np = _np
        condition = threading.Condition()
        tokens: list[Any] = []
        llm_done = False
        llm_error: list[BaseException] = []
        uuid = str(uuid_module.uuid4())
        silent_tokens = set(model.silent_tokens)
        pre = int(model.flow.pre_lookahead_len)
        schedule = tuple(self.settings.hop_schedule) or DEFAULT_HOP_SCHEDULE
        initial_hop = schedule[0]
        prompt_len = int(model_input["flow_prompt_speech_token"].shape[1])
        prompt_pad = math.ceil(prompt_len / initial_hop) * initial_hop - prompt_len
        first_hop = initial_hop + prompt_pad
        model.tts_speech_token_dict[uuid] = tokens
        model.llm_end_dict[uuid] = False
        model.hift_cache_dict[uuid] = None

        def worker():
            nonlocal llm_done
            generator = None
            try:
                text_t = model_input["text"]
                prompt_text_t = model_input["prompt_text"]
                prompt_speech_token = model_input["llm_prompt_speech_token"]
                llm_embedding = model_input["llm_embedding"]
                with model.llm_context:
                    generator = model.llm.inference(
                        text=text_t.to(model.device),
                        text_len=torch.tensor([text_t.shape[1]], dtype=torch.int32).to(model.device),
                        prompt_text=prompt_text_t.to(model.device),
                        prompt_text_len=torch.tensor([prompt_text_t.shape[1]], dtype=torch.int32).to(model.device),
                        prompt_speech_token=prompt_speech_token.to(model.device),
                        prompt_speech_token_len=torch.tensor(
                            [prompt_speech_token.shape[1]], dtype=torch.int32
                        ).to(model.device),
                        embedding=llm_embedding.to(model.device),
                        uuid=uuid,
                    )
                    cur_silent = 0
                    for token in generator:
                        if abort_event.is_set():
                            raise RequestAborted()
                        if token in silent_tokens:
                            cur_silent += 1
                            if cur_silent > 5:
                                continue
                        else:
                            cur_silent = 0
                        with condition:
                            tokens.append(token)
                            condition.notify_all()
                        if abort_event.is_set():
                            raise RequestAborted()
            except BaseException as exc:  # propagate to main thread
                if not isinstance(exc, RequestAborted):
                    llm_error.append(exc)
                elif not abort_event.is_set():
                    llm_error.append(exc)
            finally:
                if generator is not None:
                    try:
                        generator.close()
                    except Exception:
                        pass
                with condition:
                    llm_done = True
                    model.llm_end_dict[uuid] = True
                    condition.notify_all()

        worker_thread = threading.Thread(target=worker, name="feiyu-llm-worker", daemon=True)
        worker_thread.start()
        token_offset = 0
        schedule_index = 0
        this_hop = first_hop
        segment_completed = False
        try:
            while True:
                if abort_event.is_set():
                    raise RequestAborted()
                required = this_hop + pre
                with condition:
                    while (len(tokens) - token_offset) < required and not llm_done:
                        if abort_event.is_set():
                            raise RequestAborted()
                        condition.wait(timeout=0.01)
                    ready = (len(tokens) - token_offset) >= required
                    done_now = llm_done
                    if ready:
                        need = token_offset + required
                        tokens_slice = tokens[:need]
                if abort_event.is_set():
                    raise RequestAborted()
                if ready:
                    with torch.inference_mode():
                        speech = model.token2wav(
                            token=torch.tensor(tokens_slice).unsqueeze(0),
                            prompt_token=model_input["flow_prompt_speech_token"],
                            prompt_feat=model_input["prompt_speech_feat"],
                            embedding=model_input["flow_embedding"],
                            token_offset=token_offset,
                            uuid=uuid,
                            stream=True,
                            finalize=False,
                        )
                    if abort_event.is_set():
                        raise RequestAborted()
                    yield speech.detach().cpu().numpy().reshape(-1).astype(np.float32)
                    token_offset += this_hop
                    schedule_index += 1
                    this_hop = schedule[min(schedule_index, len(schedule) - 1)]
                else:
                    if done_now:
                        if llm_error:
                            raise llm_error[0]
                        break
                with condition:
                    done_now = llm_done
                    remaining = len(tokens) - token_offset
                if done_now and remaining < this_hop + pre:
                    if llm_error:
                        raise llm_error[0]
                    break
            worker_thread.join(timeout=5.0)
            if worker_thread.is_alive():
                raise LocalTTSServerError("LLM worker did not stop")
            with condition:
                all_tokens = list(tokens)
            if not all_tokens:
                raise LocalTTSServerError("LLM produced no speech tokens")
            with torch.inference_mode():
                speech = model.token2wav(
                    token=torch.tensor(all_tokens).unsqueeze(0),
                    prompt_token=model_input["flow_prompt_speech_token"],
                    prompt_feat=model_input["prompt_speech_feat"],
                    embedding=model_input["flow_embedding"],
                    token_offset=token_offset,
                    uuid=uuid,
                    stream=True,
                    finalize=True,
                )
            if abort_event.is_set():
                raise RequestAborted()
            audio = speech.detach().cpu().numpy().reshape(-1).astype(np.float32)
            if len(audio) > 0:
                yield audio
            segment_completed = True
        finally:
            if not segment_completed:
                abort_event.set()
            worker_thread.join(timeout=0.5)
            with model.lock:
                model.tts_speech_token_dict.pop(uuid, None)
                model.llm_end_dict.pop(uuid, None)
                model.hift_cache_dict.pop(uuid, None)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def close(self) -> None:
        self._abort_event = None
        self.voice = None
        if self.torch is not None:
            try:
                gc.collect()
                self.torch.cuda.empty_cache()
            except Exception:
                pass
        self._loaded_at = None


# ---------------------------------------------------------------------------
# Server state and HTTP layer
# ---------------------------------------------------------------------------


@dataclass
class _StreamControl:
    request_id: str
    abort_event: threading.Event = field(default_factory=threading.Event)
    preempted_by: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    finished_at: float | None = None
    finished: bool = False


class ServerState:
    def __init__(
        self,
        settings: ServerSettings,
        *,
        engine_factory: Callable[[], Any] | None = None,
    ):
        self.settings = settings
        self._engine_factory = engine_factory
        self.engine: Any | None = None
        self._lock = threading.RLock()
        self._ready = False
        self._loading = False
        self._error: str | None = None
        self._vram_mib = 0.0
        self.gpu_lock = threading.Lock()
        self._active: _StreamControl | None = None
        self._last_activity = time.monotonic()
        self._shutdown_event = threading.Event()
        self._shutdown_reason: str | None = None
        self._server: Any | None = None
        self._loader_thread: threading.Thread | None = None
        self._idle_thread: threading.Thread | None = None
        self._state_condition = threading.Condition(self._lock)
        self._last_preemption: dict | None = None
        self._preempt_count = 0

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._ready

    @property
    def loading(self) -> bool:
        with self._lock:
            return self._loading

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def touch(self) -> None:
        with self._lock:
            self._last_activity = time.monotonic()

    def attach_server(self, server: Any) -> None:
        with self._lock:
            self._server = server

    def start_loading(self) -> None:
        if self._engine_factory is None:
            raise LocalTTSServerError("engine_factory is required")
        thread = threading.Thread(target=self._load_worker, name="feiyu-model-loader", daemon=True)
        self._loader_thread = thread
        thread.start()
        if self.settings.idle_minutes > 0:
            idle_thread = threading.Thread(target=self._idle_worker, name="feiyu-idle-monitor", daemon=True)
            self._idle_thread = idle_thread
            idle_thread.start()

    def _load_worker(self) -> None:
        with self._lock:
            self._loading = True
            self._error = None
            self._state_condition.notify_all()
        _log(f"loading model style={self.settings.style} ...")
        try:
            engine = self._engine_factory()
            t0 = time.perf_counter()
            engine.load()
            load_ms = (time.perf_counter() - t0) * 1000.0
            vram = 0.0
            getter = getattr(engine, "vram_mib", None)
            if callable(getter):
                try:
                    vram = float(getter())
                except Exception:
                    vram = 0.0
            with self._lock:
                self.engine = engine
                self._ready = True
                self._loading = False
                self._error = None
                self._vram_mib = vram
                self._last_activity = time.monotonic()
                self._state_condition.notify_all()
            _log(f"ready style={self.settings.style} vram_mib={vram:.1f} load_ms={load_ms:.1f}")
        except BaseException as exc:  # noqa: BLE001
            _log(f"model load failed: {type(exc).__name__}: {exc}")
            with self._lock:
                self._ready = False
                self._loading = False
                self._error = f"{type(exc).__name__}: {exc}"
                self._state_condition.notify_all()

    def wait_until_ready(self, timeout: float | None = 120.0) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while not self._ready and self._loading and self._error is None and not self._shutdown_event.is_set():
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._state_condition.wait(timeout=min(0.5, remaining))
                else:
                    self._state_condition.wait(timeout=0.5)
            return self._ready

    def health(self) -> dict:
        self.touch()
        with self._lock:
            return {
                "ok": self._error is None and not self._shutdown_event.is_set(),
                "ready": bool(self._ready),
                "loading": bool(self._loading),
                "style": self.settings.style,
                "speed": self.settings.speed,
                "sample_rate": SAMPLE_RATE,
                "pid": os.getpid(),
                "vram_mib": round(self._vram_mib, 1),
                **({"error": self._error} if self._error else {}),
            }

    def begin_stream(self, request_id: str) -> tuple[_StreamControl, _StreamControl | None]:
        self.touch()
        now = time.monotonic()
        with self._lock:
            old = self._active
            if old is not None and not old.finished:
                old.abort_event.set()
                old.preempted_by = request_id
                self._preempt_count += 1
            control = _StreamControl(request_id=request_id)
            self._active = control
            if old is not None and not old.finished:
                self._last_preemption = {
                    "new_request_id": request_id,
                    "old_request_id": old.request_id,
                    "preempted_at": now,
                }
                _log(f"preempt old_request_id={old.request_id} new_request_id={request_id}")
            return control, old

    def end_stream(self, control: _StreamControl) -> None:
        now = time.monotonic()
        with self._lock:
            control.finished = True
            control.finished_at = now
            if self._active is control:
                self._active = None
            if control.preempted_by and self._last_preemption:
                if self._last_preemption.get("old_request_id") == control.request_id:
                    elapsed_ms = round((now - self._last_preemption["preempted_at"]) * 1000.0, 2)
                    self._last_preemption["old_released_ms"] = elapsed_ms
                    _log(
                        f"preempt_old_released old_request_id={control.request_id} "
                        f"new_request_id={control.preempted_by} old_released_ms={elapsed_ms}"
                    )
            self._last_activity = now

    def cancel_active(self, request_id: str | None = None) -> bool:
        with self._lock:
            active = self._active
            if active is None or active.finished:
                return False
            if request_id and active.request_id != request_id:
                return False
            active.abort_event.set()
            return True

    def mark_new_started(self, control: _StreamControl) -> None:
        now = time.monotonic()
        with self._lock:
            control.started_at = now
            if self._last_preemption and self._last_preemption.get("new_request_id") == control.request_id:
                preempted_at = self._last_preemption["preempted_at"]
                self._last_preemption["new_gpu_started_ms"] = round((now - preempted_at) * 1000.0, 2)
                _log(
                    f"preempt_gpu_started old_request_id={self._last_preemption.get('old_request_id')} "
                    f"new_request_id={control.request_id} "
                    f"preempt_to_gpu_ms={self._last_preemption['new_gpu_started_ms']}"
                )

    def active_request_id(self) -> str | None:
        with self._lock:
            active = self._active
            return active.request_id if active is not None and not active.finished else None

    def _idle_worker(self) -> None:
        while not self._shutdown_event.is_set():
            seconds = self.settings.idle_minutes * 60.0
            if seconds <= 0:
                return
            wait = min(1.0, max(0.05, seconds / 4.0))
            if self._shutdown_event.wait(timeout=wait):
                return
            with self._lock:
                if self._active is not None and not self._active.finished:
                    continue
                if self._loading:
                    continue
                idle = time.monotonic() - self._last_activity
            if idle >= seconds:
                _log(f"idle timeout after {idle:.1f}s, shutting down")
                self.request_shutdown("idle_timeout")
                return

    def request_shutdown(self, reason: str = "requested") -> None:
        with self._lock:
            if self._shutdown_event.is_set():
                return
            self._shutdown_reason = reason
            self._shutdown_event.set()
            active = self._active
            if active is not None and not active.finished:
                active.abort_event.set()
            server = self._server
            self._state_condition.notify_all()
        _log(f"shutdown requested reason={reason}")
        if server is not None:
            threading.Thread(
                target=server.shutdown, name="feiyu-server-shutdown", daemon=True
            ).start()

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown_event.is_set()

    def shutdown(self) -> None:
        self.request_shutdown(self._shutdown_reason or "shutdown")
        with self._lock:
            engine = self.engine
            self.engine = None
        if engine is not None:
            closer = getattr(engine, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:  # noqa: BLE001
                    _log(f"engine close failed: {exc}")
        with self._lock:
            self._ready = False
            self._loading = False


class _CosyRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    wbufsize = 0
    disable_nagle_algorithm = True
    server_version = "FeiyuCosyVoice/1.0"

    @property
    def state(self) -> ServerState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _json_response(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        self.close_connection = True

    def _read_json(self) -> tuple[dict | None, str | None]:
        try:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return {}, None
            length = int(raw_len)
        except ValueError:
            return None, "invalid Content-Length"
        if length < 0 or length > 2 * 1024 * 1024:
            return None, "request body too large"
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}, None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            return None, f"invalid JSON: {exc}"
        if not isinstance(payload, dict):
            return None, "JSON body must be an object"
        return payload, None

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            self._json_response(200, self.state.health())
            return
        self._json_response(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/stream":
            self._handle_stream()
        elif path == "/cancel":
            self._handle_cancel()
        elif path == "/shutdown":
            self._handle_shutdown()
        else:
            self._json_response(404, {"ok": False, "error": "not found"})

    def _handle_cancel(self) -> None:
        payload, error = self._read_json()
        if error:
            self._json_response(400, {"ok": False, "error": error})
            return
        request_id = payload.get("request_id") if isinstance(payload, dict) else None
        cancelled = self.state.cancel_active(str(request_id) if request_id else None)
        self._json_response(200, {"ok": True, "cancelled": cancelled})

    def _handle_shutdown(self) -> None:
        payload, error = self._read_json()
        if error:
            self._json_response(400, {"ok": False, "error": error})
            return
        self._json_response(200, {"ok": True, "shutting_down": True})
        threading.Timer(0.05, lambda: self.state.request_shutdown("api")).start()

    def _handle_stream(self) -> None:
        payload, error = self._read_json()
        if error:
            self._json_response(400, {"ok": False, "error": error})
            return
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not text.strip():
            self._json_response(400, {"ok": False, "error": "text must be a non-empty string"})
            return
        style = str(payload.get("style") or self.state.settings.style).strip().lower()
        try:
            speed = float(payload.get("speed", self.state.settings.speed))
        except (TypeError, ValueError):
            self._json_response(400, {"ok": False, "error": "invalid speed"})
            return
        if style != self.state.settings.style:
            self._json_response(
                400,
                {"ok": False, "error": f"style {style!r} is not loaded; server style is {self.state.settings.style!r}"},
            )
            return
        if not (0.25 <= speed <= 4.0):
            self._json_response(400, {"ok": False, "error": "speed must be in [0.25, 4.0]"})
            return
        request_id = str(payload.get("request_id") or uuid_module.uuid4().hex)

        if not self.state.wait_until_ready(timeout=90.0):
            error_text = self.state.error or ("server is shutting down" if self.state.shutdown_requested else "model is still loading")
            self._json_response(503, {"ok": False, "error": error_text})
            return
        engine = self.state.engine
        if engine is None:
            self._json_response(503, {"ok": False, "error": "engine unavailable"})
            return
        control, _old = self.state.begin_stream(request_id)
        generator: Iterator[bytes] | None = None
        headers_sent = False
        try:
            if not self.state.gpu_lock.acquire(timeout=5.0):
                self._json_response(503, {"ok": False, "error": "GPU busy"})
                return
            try:
                if control.abort_event.is_set():
                    self._json_response(409, {"ok": False, "error": "superseded", "request_id": request_id})
                    return
                self.state.mark_new_started(control)
                self.send_response(200)
                self.send_header("Content-Type", "audio/pcm; rate=24000; channels=1; format=s16le")
                self.send_header("X-Sample-Rate", str(SAMPLE_RATE))
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True
                self.close_connection = True
                generator = engine.stream_pcm(
                    text,
                    style=style,
                    speed=speed,
                    abort_event=control.abort_event,
                    request_id=request_id,
                )
                try:
                    for pcm in generator:
                        if control.abort_event.is_set():
                            break
                        if not pcm:
                            continue
                        frame = f"{len(pcm):X}\r\n".encode("ascii") + pcm + b"\r\n"
                        self.wfile.write(frame)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    control.abort_event.set()
                except RequestAborted:
                    pass
                except Exception as exc:  # noqa: BLE001
                    control.abort_event.set()
                    _log(f"request_id={request_id} stream error: {type(exc).__name__}: {exc}")
                finally:
                    if generator is not None:
                        try:
                            generator.close()
                        except Exception:
                            pass
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    control.abort_event.set()
            finally:
                if headers_sent:
                    self.close_connection = True
                self.state.gpu_lock.release()
        finally:
            control.abort_event.set()
            self.state.end_stream(control)


# ---------------------------------------------------------------------------
# Single-instance lock and main
# ---------------------------------------------------------------------------


class SingleInstanceLock:
    def __init__(self, path: Path):
        self.requested_path = Path(path)
        self.path = Path(path)
        self._file: Any | None = None
        self.fallback_used = False
        self.degraded = False

    def _candidate_paths(self) -> list[Path]:
        candidates: list[Path] = [self.requested_path]
        try:
            candidates.append(resolve_runtime_dir() / "feiyu_cosy_server.lock")
        except Exception:  # noqa: BLE001
            pass
        local_base = (
            os.environ.get("LOCALAPPDATA", "").strip()
            or os.environ.get("APPDATA", "").strip()
        )
        if local_base:
            candidates.append(
                Path(local_base) / "BalatroBot" / "feiyu_cosy_server.lock"
            )
        try:
            temp_base = Path(tempfile.gettempdir())
            candidates.append(temp_base / "BalatroBot" / "feiyu_cosy_server.lock")
            candidates.append(temp_base / "feiyu_cosy_server.lock")
        except Exception:  # noqa: BLE001
            pass
        unique: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            key = str(candidate)
            if key not in seen:
                seen.add(key)
                unique.append(candidate)
        return unique

    @staticmethod
    def _lock_stream(stream: Any) -> None:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            if stream.read(1) == b"":
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            if stream.read(1) == b"":
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def acquire(self) -> bool:
        unwritable: list[tuple[Path, OSError]] = []
        for index, candidate in enumerate(self._candidate_paths()):
            stream: Any | None = None
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                stream = candidate.open("a+b")
            except OSError as exc:
                unwritable.append((candidate, exc))
                if index == 0:
                    _log(
                        f"lock path {candidate} unwritable ({type(exc).__name__}: {exc}); "
                        "trying fallback lock path"
                    )
                continue
            try:
                self._lock_stream(stream)
            except OSError:
                # 文件可写但锁已被占用：说明已有实例在运行，不再尝试其它路径。
                try:
                    stream.close()
                except Exception:
                    pass
                return False
            try:
                stream.seek(0)
                stream.truncate()
                stream.write(str(os.getpid()).encode("ascii"))
                stream.flush()
            except OSError as exc:
                try:
                    stream.close()
                except Exception:
                    pass
                unwritable.append((candidate, exc))
                continue
            self.path = candidate
            self._file = stream
            self.fallback_used = index > 0
            if index > 0:
                first_error = unwritable[0][1] if unwritable else "permission denied"
                _log(
                    f"using fallback lock path {candidate} "
                    f"(requested {self.requested_path}: {first_error})"
                )
            return True
        self.degraded = True
        _log(
            "no writable lock path available; continuing without file lock "
            f"(requested {self.requested_path})"
        )
        return True

    def release(self) -> None:
        stream = self._file
        self._file = None
        if stream is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass


class CosyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 16

    def __init__(self, server_address, RequestHandlerClass, state: ServerState):
        self.state = state
        super().__init__(server_address, RequestHandlerClass)


def _lock_path() -> Path:
    override = os.environ.get("BALATRO_COSY_LOCK_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    try:
        return resolve_runtime_dir() / "feiyu_cosy_server.lock"
    except Exception:  # noqa: BLE001
        return PROJECT_ROOT / ".balatro_runtime" / "feiyu_cosy_server.lock"


def main(argv: list[str] | None = None) -> int:
    configure_server_runtime_environment()
    try:
        settings = ServerSettings.from_env(argv)
    except Exception as exc:  # noqa: BLE001
        _log(f"invalid settings: {exc}")
        return 2
    lock = SingleInstanceLock(_lock_path())
    if not lock.acquire():
        _log("another feiyu_cosy_server instance is already running; exiting")
        return 3
    state = ServerState(settings, engine_factory=lambda: CosyVoiceEngine(settings))
    try:
        httpd = CosyHTTPServer((settings.host, settings.port), _CosyRequestHandler, state)
    except OSError as exc:
        _log(f"failed to bind {settings.host}:{settings.port}: {exc}")
        lock.release()
        return 4
    state.attach_server(httpd)
    actual_port = int(httpd.server_address[1])
    _log(
        f"listening http://{settings.host}:{actual_port} pid={os.getpid()} "
        f"style={settings.style} speed={settings.speed:g} flow_steps={settings.flow_steps} "
        f"idle_minutes={settings.idle_minutes:g} schedule={settings.hop_schedule}"
    )
    state.start_loading()
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        state.request_shutdown("keyboard_interrupt")
    finally:
        try:
            httpd.server_close()
        finally:
            state.shutdown()
            lock.release()
    _log("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
