from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import thought_tts
import tts_local


def _wait_until(predicate: Any, timeout: float = 4.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待条件超时")


class FakeCosyResponse:
    def __init__(
        self,
        status: int = 200,
        *,
        json_data: Any = None,
        chunks: Any = (),
        headers: dict[str, str] | None = None,
        read_body: bytes = b"",
    ) -> None:
        self.status_code = status
        self._json = json_data
        self._chunks = chunks
        self.headers = headers or {}
        self._read_body = read_body
        self.closed = 0

    def __enter__(self) -> "FakeCosyResponse":
        return self

    def __exit__(self, *args: Any) -> bool:
        self.closed += 1
        return False

    def json(self) -> Any:
        return self._json

    def read(self) -> bytes:
        return self._read_body

    def iter_bytes(self, chunk_size: Any = None):
        for chunk in self._chunks:
            yield chunk


class FakeCosyClient:
    def __init__(
        self,
        *,
        health_plan: list[Any] | None = None,
        stream_factory: Any | None = None,
    ) -> None:
        self.health_plan = list(health_plan or [])
        self.stream_factory = stream_factory
        self.gets: list[dict[str, Any]] = []
        self.posts: list[dict[str, Any]] = []
        self.streams: list[dict[str, Any]] = []
        self.closed = 0
        self.on_cancel: Any = None

    def get(self, url: str, *, timeout: Any = None, **kwargs: Any) -> Any:
        self.gets.append({"url": url, "timeout": timeout})
        if not self.health_plan:
            raise ConnectionError("connect refused")
        item = self.health_plan.pop(0)
        if isinstance(item, BaseException):
            raise item
        if item is None:
            raise ConnectionError("connect refused")
        return FakeCosyResponse(200, json_data=item)

    def post(
        self,
        url: str,
        *,
        json: Any = None,
        timeout: Any = None,
        **kwargs: Any,
    ) -> Any:
        self.posts.append({"url": url, "json": json, "timeout": timeout})
        if url.endswith("/cancel"):
            callback = self.on_cancel
            self.on_cancel = None
            if callback is not None:
                callback()
            return FakeCosyResponse(200, json_data={"ok": True, "cancelled": True})
        if url.endswith("/shutdown"):
            return FakeCosyResponse(200, json_data={"ok": True, "shutting_down": True})
        return FakeCosyResponse(200, json_data={"ok": True})

    def stream(
        self,
        method: str,
        url: str,
        *,
        json: Any = None,
        headers: Any = None,
        **kwargs: Any,
    ) -> Any:
        self.streams.append(
            {"method": method, "url": url, "json": json, "headers": headers}
        )
        if self.stream_factory is not None:
            return self.stream_factory(url, json, headers)
        return FakeCosyResponse(
            200,
            chunks=[b"\x01\x00\x02\x00"],
            headers={"content-type": "audio/pcm; rate=24000; channels=1; format=s16le"},
        )

    def close(self) -> None:
        self.closed += 1


def _prepare_fake_project(root: Path) -> tuple[Path, Path, Path]:
    feiyu = root / "feiyu_cosyvoice"
    python_exe = feiyu / ".venv" / "Scripts" / "python.exe"
    python_exe.parent.mkdir(parents=True, exist_ok=True)
    python_exe.write_bytes(b"")
    model_dir = feiyu / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "manifest.json").write_text("{}", encoding="utf-8")
    script = root / "feiyu_cosy_server.py"
    script.write_text("", encoding="utf-8")
    return python_exe, model_dir, script


def _close_last_cosy_log_handle() -> None:
    handles = tts_local._COSY_SERVER_LOG_HANDLES
    if not handles:
        return
    handle = handles.pop()
    try:
        handle.close()
    except Exception:
        pass


def test_cosy_backend_warmup_reuses_ready_service_without_launch() -> None:
    client = FakeCosyClient(
        health_plan=[
            {"ok": True, "ready": True, "loading": False, "style": "cute", "speed": 1.1, "vram_mib": 3284.0}
        ]
    )
    launches: list[Any] = []

    def fail_popen(*args: Any, **kwargs: Any) -> Any:
        launches.append((args, kwargs))
        raise AssertionError("已就绪服务不应重复拉起")

    backend = tts_local.CosyVoiceLocalBackend(
        url="http://127.0.0.1:18923",
        client=client,
        popen=fail_popen,
    )
    started = time.monotonic()
    backend.warmup()
    elapsed = time.monotonic() - started
    assert elapsed < 0.05
    assert launches == []
    assert client.gets and client.gets[0]["url"] == "http://127.0.0.1:18923/health"


def test_cosy_backend_warmup_waits_for_loading_service() -> None:
    client = FakeCosyClient(
        health_plan=[
            {"ok": True, "ready": False, "loading": True},
            {"ok": True, "ready": True, "loading": False},
        ]
    )
    backend = tts_local.CosyVoiceLocalBackend(
        client=client,
        popen=lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应拉起")),
        sleep=lambda _s: None,
        poll_interval=0.01,
    )
    backend.warmup()
    assert len(client.gets) == 2


def test_cosy_backend_auto_launch_hidden_window_log_truncate_and_env(
    tmp_path: Path,
) -> None:
    python_exe, model_dir, script = _prepare_fake_project(tmp_path)
    log_path = tmp_path / "feiyu_cosy_server.log"
    log_path.write_bytes(b"x" * (tts_local.COSYVOICE_SERVER_LOG_MAX_BYTES + 1024))
    client = FakeCosyClient(
        health_plan=[
            None,
            {"ok": True, "ready": False, "loading": True},
            {"ok": True, "ready": True, "loading": False},
        ]
    )
    launches: list[dict[str, Any]] = []

    class FakeProcess:
        def poll(self) -> None:
            return None

    def fake_popen(args: Any, **kwargs: Any) -> Any:
        launches.append({"args": list(args), **kwargs})
        return FakeProcess()

    backend = tts_local.CosyVoiceLocalBackend(
        url="http://127.0.0.1:18999",
        client=client,
        project_root=tmp_path,
        log_path=log_path,
        popen=fake_popen,
        sleep=lambda _s: None,
        poll_interval=0.01,
        startup_timeout=5.0,
    )
    try:
        assert backend.is_local_assets_ready() is True
        backend.warmup()
        assert len(launches) == 1
        launch = launches[0]
        assert launch["args"] == [str(python_exe), str(script)]
        assert Path(launch["cwd"]) == tmp_path
        assert launch["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
        assert launch["stdout"] is launch["stderr"]
        assert launch["env"]["BALATRO_COSY_STYLE"] == "cute"
        assert launch["env"]["BALATRO_COSY_SPEED"] == "1.1"
        assert launch["env"]["BALATRO_COSY_PORT"] == "18999"
        assert launch["env"]["BALATRO_COSY_HOST"] == "127.0.0.1"
        assert log_path.exists() and log_path.stat().st_size == 0
        assert backend._process is not None
        assert model_dir.is_dir()
    finally:
        backend.close()
        _close_last_cosy_log_handle()


def test_cosy_backend_auto_launch_process_exit_raises(tmp_path: Path) -> None:
    _prepare_fake_project(tmp_path)
    client = FakeCosyClient(health_plan=[None])

    class ExitedProcess:
        def poll(self) -> int:
            return 1

    backend = tts_local.CosyVoiceLocalBackend(
        url="http://127.0.0.1:18998",
        client=client,
        project_root=tmp_path,
        log_path=tmp_path / "cosy.log",
        popen=lambda *a, **k: ExitedProcess(),
        sleep=lambda _s: None,
        startup_timeout=1.0,
    )
    try:
        with pytest.raises(tts_local.LocalTTSError, match="服务已退出"):
            backend.warmup()
    finally:
        backend.close()
        _close_last_cosy_log_handle()


def test_cosy_backend_creates_trust_env_false_persistent_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, Any]] = []
    instances: list[FakeCosyClient] = []

    class ClientWrapper:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)
            self.inner = FakeCosyClient()
            instances.append(self.inner)

        def get(self, *args: Any, **kwargs: Any) -> Any:
            return self.inner.get(*args, **kwargs)

        def post(self, *args: Any, **kwargs: Any) -> Any:
            return self.inner.post(*args, **kwargs)

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            return self.inner.stream(*args, **kwargs)

        def close(self) -> None:
            self.inner.close()

    class FakeHttpx:
        Client = ClientWrapper

        @staticmethod
        def Timeout(**kwargs: Any) -> Any:
            return ("timeout", kwargs)

    monkeypatch.setattr(tts_local, "httpx", FakeHttpx)
    backend = tts_local.CosyVoiceLocalBackend(
        url="http://localhost:18923",
        style="cute",
        speed=1.1,
        poll_interval=0.01,
    )
    assert list(backend.synthesize_stream("一")) == [b"\x01\x00\x02\x00"]
    assert list(backend.synthesize_stream("二")) == [b"\x01\x00\x02\x00"]
    assert len(created) == 1
    assert created[0]["trust_env"] is False
    assert "timeout" in created[0]
    assert len(instances) == 1
    backend.close()
    assert instances[0].closed == 1


def test_cosy_backend_synthesize_stream_contract_and_errors() -> None:
    client = FakeCosyClient(
        stream_factory=lambda url, payload, headers: FakeCosyResponse(
            200,
            chunks=[b"\x01\x00\x02\x00", b"\x03\x00"],
            headers={"content-type": "audio/pcm; rate=24000; channels=1; format=s16le"},
        )
    )
    backend = tts_local.CosyVoiceLocalBackend(
        url="http://127.0.0.1:19000/",
        style="cute",
        speed=1.1,
        client=client,
    )
    chunks = list(backend.synthesize_stream("打Boss前留红桃"))
    assert chunks == [b"\x01\x00\x02\x00", b"\x03\x00"]
    assert client.gets == []
    entry = client.streams[0]
    assert entry["method"] == "POST"
    assert entry["url"] == "http://127.0.0.1:19000/stream"
    assert entry["json"]["text"] == "打Boss前留红桃"
    assert entry["json"]["style"] == "cute"
    assert entry["json"]["speed"] == pytest.approx(1.1)
    assert entry["json"]["request_id"]
    assert entry["headers"]["Accept"] == "audio/pcm"

    pcm, sample_rate, duration_ms = backend.synthesize_clause("世界")
    assert pcm == b"\x01\x00\x02\x00\x03\x00"
    assert sample_rate == 24000
    assert duration_ms == pytest.approx(len(pcm) / 2 / 24000 * 1000)

    stop = threading.Event()
    stop.set()
    with pytest.raises(tts_local.LocalTTSCancelled):
        next(backend.synthesize_stream("取消", stop_event=stop))
    assert len(client.streams) == 2

    error_client = FakeCosyClient(
        stream_factory=lambda url, payload, headers: FakeCosyResponse(
            503, headers={}, read_body=b'{"error":"loading"}'
        )
    )
    error_backend = tts_local.CosyVoiceLocalBackend(client=error_client)
    with pytest.raises(tts_local.LocalTTSError, match="HTTP 503"):
        list(error_backend.synthesize_stream("失败"))


def test_cosy_backend_synthesize_stream_stop_event_sends_cancel() -> None:
    cancel_event = threading.Event()
    stop_event = threading.Event()

    def chunks():
        yield b"\x01\x00"
        cancel_event.wait(2.0)
        yield b"\x02\x00"

    client = FakeCosyClient(
        stream_factory=lambda url, payload, headers: FakeCosyResponse(
            200,
            chunks=chunks(),
            headers={"content-type": "audio/pcm; rate=24000"},
        )
    )
    client.on_cancel = cancel_event.set
    backend = tts_local.CosyVoiceLocalBackend(client=client)
    received: list[bytes] = []
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            for chunk in backend.synthesize_stream("取消测试", stop_event=stop_event):
                received.append(chunk)
                stop_event.set()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert received == [b"\x01\x00"]
    assert errors and isinstance(errors[0], tts_local.LocalTTSCancelled)
    assert any(post["url"].endswith("/cancel") for post in client.posts)


def test_cosy_assets_detection_and_env_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BALATRO_COSY_URL", raising=False)
    assert tts_local.cosyvoice_assets_ready(tmp_path) is False
    _prepare_fake_project(tmp_path)
    assert tts_local.cosyvoice_assets_ready(tmp_path) is True
    assert tts_local.cosyvoice_auto_available(tmp_path) is True
    monkeypatch.setenv("BALATRO_COSY_URL", "http://127.0.0.1:19003")
    assert tts_local.cosyvoice_auto_available(tmp_path / "missing") is True
    backend = tts_local.CosyVoiceLocalBackend(url="http://127.0.0.1:19003/")
    assert backend.url == "http://127.0.0.1:19003"
    assert backend.style == "cute"
    assert backend.speed == pytest.approx(1.1)


class FakeStreamBackend:
    def __init__(
        self,
        *,
        speed: float = 1.1,
        fail_warmup: bool = False,
        slow_prefix: str = "",
    ) -> None:
        self.speed = speed
        self.fail_warmup = fail_warmup
        self.slow_prefix = slow_prefix
        self.warmups = 0
        self.texts: list[str] = []
        self.stop_events: list[Any] = []
        self.closed_streams = 0

    def warmup(self) -> None:
        self.warmups += 1
        if self.fail_warmup:
            raise RuntimeError("warmup boom")

    def synthesize_stream(self, text: str, stop_event: Any = None):
        self.texts.append(text)
        self.stop_events.append(stop_event)
        if self.slow_prefix and text.startswith(self.slow_prefix):
            try:
                yield b"OLD0"
                while not stop_event.wait(0.005):
                    yield b"OLD1"
            finally:
                self.closed_streams += 1
            return
        try:
            yield b"\x01\x00" * 8
            if stop_event is not None and stop_event.is_set():
                return
            yield b"\x02\x00" * 8
        finally:
            self.closed_streams += 1

    def close(self) -> None:
        pass


class FakeStreamPlayer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.chunks: list[bytes] = []
        self.aborted = 0
        self.closed = 0
        self.volumes: list[int] = []

    def set_volume(self, value: int) -> int:
        self.volumes.append(int(value))
        return int(value)

    def play_stream(
        self,
        pcm_iter: Any,
        sample_rate: int | None = None,
        stop_event: Any = None,
    ) -> bool:
        self.calls.append({"sample_rate": sample_rate, "stop_event": stop_event})
        try:
            for chunk in pcm_iter:
                if stop_event is not None and stop_event.is_set():
                    break
                self.chunks.append(bytes(chunk))
            return not (stop_event is not None and stop_event.is_set())
        finally:
            closer = getattr(pcm_iter, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass

    def abort(self) -> None:
        self.aborted += 1

    def close(self) -> None:
        self.closed += 1


class FakePcmPlayer:
    def __init__(self) -> None:
        self.opened: list[int] = []
        self.enqueued: list[tuple[bytes, int | None]] = []
        self.aborted = 0
        self.closed = 0

    def open(self, sample_rate: int) -> None:
        self.opened.append(int(sample_rate))

    def enqueue(self, pcm: bytes, sample_rate: int | None = None) -> None:
        self.enqueued.append((bytes(pcm), sample_rate))

    def wait_until_done(self, timeout: Any = None, cancel_check: Any = None, poll_interval: Any = 0.005) -> bool:
        if cancel_check is not None and cancel_check():
            return False
        return True

    def set_volume(self, value: int) -> int:
        return int(value)

    def abort(self) -> None:
        self.aborted += 1

    def close(self) -> None:
        self.closed += 1


def test_auto_priority_cosyvoice_feiyu_fish_sapi_skips_onnx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def build(**kwargs: Any) -> thought_tts.ThoughtTTS:
        settings = thought_tts.TTSSettings(
            enabled=False,
            engine="auto",
            fish_api_key="fish-key",
            feiyu_api_url="http://127.0.0.1:9880",
        )
        return thought_tts.ThoughtTTS(settings, **kwargs)

    cosy = FakeStreamBackend()
    tts = build(
        cosy_backend=cosy,
        feiyu_backend=SimpleNamespace(),
        local_backend=SimpleNamespace(),
    )
    try:
        assert tts._engine_candidates == ["cosyvoice", "feiyu_http", "fish", "sapi"]
        assert tts.resolved_engine == "cosyvoice"
        assert "onnx" not in tts._engine_candidates
        assert "dafeiyu" not in tts._engine_candidates
        assert "edge" not in tts._engine_candidates
    finally:
        tts.close()

    monkeypatch.setattr(tts_local, "cosyvoice_auto_available", lambda *a, **k: False)
    tts2 = build(feiyu_backend=SimpleNamespace(), local_backend=SimpleNamespace())
    try:
        assert tts2._engine_candidates == ["feiyu_http", "fish", "sapi"]
        assert tts2.resolved_engine == "feiyu_http"
    finally:
        tts2.close()

    tts3 = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=False, engine="auto", fish_api_key="fish-key"),
        local_backend=SimpleNamespace(),
    )
    try:
        assert tts3._engine_candidates == ["fish", "sapi"]
    finally:
        tts3.close()

    tts4 = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=False, engine="auto"),
        local_backend=SimpleNamespace(),
    )
    try:
        assert tts4._engine_candidates == ["sapi"]
        assert tts4.resolved_engine == "sapi"
    finally:
        tts4.close()

    tts5 = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=False, engine="onnx"),
        local_backend=SimpleNamespace(),
    )
    try:
        assert tts5._engine_candidates == ["onnx"]
        assert tts5.resolved_engine == "onnx"
    finally:
        tts5.close()


def test_thought_tts_cosyvoice_streams_short_text_whole_and_logs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tts_local, "cosyvoice_auto_available", lambda *a, **k: True)
    backend = FakeStreamBackend()
    player = FakeStreamPlayer()
    starts: list[tuple[Any, str, Any]] = []
    dones: list[tuple[Any, str]] = []
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=True, engine="auto"),
        cosy_backend=backend,
        local_player=player,
        on_playback_start=lambda token, text, duration: starts.append((token, text, duration)),
        on_playback_done=lambda token, reason: dones.append((token, reason)),
    )
    try:
        assert tts.resolved_engine == "cosyvoice"
        tts.speak("打Boss前先留红桃，别乱花钱。", token="short")
        _wait_until(lambda: ("short", "completed") in dones)
        assert backend.warmups >= 1
        assert backend.texts == ["打Boss前先留红桃，别乱花钱。"]
        assert backend.closed_streams >= 1
        assert len(player.calls) == 1
        assert player.calls[0]["sample_rate"] == 24000
        assert player.chunks == [b"\x01\x00" * 8, b"\x02\x00" * 8]
        assert starts and starts[0][0] == "short"
        assert starts[0][1] == "打Boss前先留红桃，别乱花钱。"
        assert starts[0][2] and starts[0][2] > 0
        err = capsys.readouterr().err
        assert "engine=cosyvoice" in err
        assert "ttfa=" in err
        assert "ttfa_ms=" in err
        assert "total_ms=" in err
        assert "status=completed" in err
    finally:
        tts.close()


def test_thought_tts_cosyvoice_splits_only_long_text_at_sentence_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tts_local, "cosyvoice_auto_available", lambda *a, **k: True)
    long_text = (
        "第一句先打小盲稳住经济，不要乱刷新商店浪费金币，手里有黄金小丑就留着吃利息。"
        "第二句保留红桃和黑桃，听同花或者顺子，别急着把对子拆掉。"
        "第三句最后再考虑追梦多彩闪箔，但血量不够时一定要先保命。"
    )
    normalized = tts_local.normalize_balatro_speech(long_text)
    assert len(normalized) > 90
    backend = FakeStreamBackend()
    player = FakeStreamPlayer()
    dones: list[tuple[Any, str]] = []
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=True, engine="cosyvoice"),
        cosy_backend=backend,
        local_player=player,
        on_playback_done=lambda token, reason: dones.append((token, reason)),
    )
    try:
        tts.speak(long_text, token="long")
        _wait_until(lambda: ("long", "completed") in dones)
        assert len(backend.texts) >= 2
        assert "".join(backend.texts) == normalized
        assert all(piece.endswith("。") for piece in backend.texts)
        assert all(len(piece) <= 90 for piece in backend.texts)
        assert len(player.chunks) == 2 * len(backend.texts)
    finally:
        tts.close()


def test_thought_tts_cosyvoice_interrupt_preempts_old_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tts_local, "cosyvoice_auto_available", lambda *a, **k: True)
    backend = FakeStreamBackend(slow_prefix="旧")
    player = FakeStreamPlayer()
    old_started = threading.Event()
    dones: list[tuple[Any, str]] = []
    starts: list[Any] = []

    def on_start(token: Any, text: str, duration: Any) -> None:
        starts.append((token, text, duration))
        if token == "old":
            old_started.set()

    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=True, engine="cosyvoice", interrupt=True),
        cosy_backend=backend,
        local_player=player,
        on_playback_start=on_start,
        on_playback_done=lambda token, reason: dones.append((token, reason)),
    )
    try:
        tts.speak("旧思路要一直说下去。", token="old")
        assert old_started.wait(2.0)
        time.sleep(0.02)
        tts.speak("新思路马上开始。", token="new")
        _wait_until(
            lambda: ("old", "superseded") in dones
            and ("new", "completed") in dones
        )
        assert backend.texts[-1] == "新思路马上开始。"
        assert backend.stop_events[0].is_set()
        assert backend.stop_events[-1] is not backend.stop_events[0]
        assert player.aborted >= 1
        assert any(token == "new" for token, _, _ in starts)
    finally:
        tts.close()


def test_thought_tts_auto_cosyvoice_warmup_failure_falls_back_to_sapi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tts_local, "cosyvoice_auto_available", lambda *a, **k: True)
    cosy = FakeStreamBackend(fail_warmup=True)
    sapi_calls: list[str] = []

    class FakeSapi:
        def synthesize_clause(self, clause: str, *, cancel_check: Any = None) -> tuple[bytes, int, float]:
            sapi_calls.append(clause)
            return b"PCM:sapi", 44100, 500.0

        def close(self) -> None:
            pass

    player = FakePcmPlayer()
    dones: list[tuple[Any, str]] = []
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=True, engine="auto"),
        cosy_backend=cosy,
        sapi_backend=FakeSapi(),
        local_player=player,
        on_playback_done=lambda token, reason: dones.append((token, reason)),
    )
    try:
        tts.speak("回退到系统语音。", token="fallback")
        _wait_until(lambda: ("fallback", "completed") in dones)
        assert cosy.warmups >= 1
        assert cosy.texts == []
        assert sapi_calls == ["回退到系统语音。"]
        assert any(pcm == b"PCM:sapi" for pcm, _ in player.enqueued)
    finally:
        tts.close()


def test_cosy_backend_synthesize_stream_aligns_odd_http_chunks() -> None:
    client = FakeCosyClient(
        stream_factory=lambda url, payload, headers: FakeCosyResponse(
            200,
            chunks=[b"\x01\x02\x03", b"\x04\x05"],
            headers={"content-type": "audio/pcm; rate=24000"},
        )
    )
    backend = tts_local.CosyVoiceLocalBackend(
        url="http://127.0.0.1:18923",
        client=client,
        popen=lambda *a, **k: (_ for _ in ()).throw(AssertionError("不应拉起")),
    )
    chunks = list(backend.synthesize_stream("奇数长度分片测试"))
    assert all(len(chunk) > 0 and len(chunk) % 2 == 0 for chunk in chunks)
    # 跨 chunk 保留 1 字节并凑成完整的 int16 帧；流末尾孤立的奇数字节丢弃。
    assert b"".join(chunks) == b"\x01\x02\x03\x04"


def test_sync_a_cosyvoice_waits_current_complete_then_speaks_latest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tts_local, "cosyvoice_auto_available", lambda *a, **k: True)

    class GatedStreamBackend:
        def __init__(self) -> None:
            self.texts: list[str] = []
            self.stop_events: list[Any] = []
            self.closed_streams = 0
            self.warmups = 0

        def warmup(self) -> None:
            self.warmups += 1

        def synthesize_stream(self, text: str, stop_event: Any = None):
            self.texts.append(text)
            self.stop_events.append(stop_event)
            try:
                yield b"\x01\x00" * 8
                if stop_event is not None and stop_event.is_set():
                    return
                yield b"\x02\x00" * 8
            finally:
                self.closed_streams += 1

        def close(self) -> None:
            pass

    class GatedStreamPlayer:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.chunks: list[bytes] = []
            self.aborted = 0
            self.release_first = threading.Event()
            self.first_chunk_seen = threading.Event()
            self._chunk_count = 0

        def set_volume(self, value: int) -> int:
            return int(value)

        def play_stream(
            self,
            pcm_iter: Any,
            sample_rate: int | None = None,
            stop_event: Any = None,
        ) -> bool:
            first_call = not self.calls
            self.calls.append({"sample_rate": sample_rate, "stop_event": stop_event})
            try:
                for chunk in pcm_iter:
                    if stop_event is not None and stop_event.is_set():
                        break
                    self.chunks.append(bytes(chunk))
                    self._chunk_count += 1
                    if first_call and self._chunk_count == 1:
                        self.first_chunk_seen.set()
                        assert self.release_first.wait(5.0), "测试未释放首句"
            finally:
                closer = getattr(pcm_iter, "close", None)
                if callable(closer):
                    try:
                        closer()
                    except Exception:
                        pass
            return not (stop_event is not None and stop_event.is_set())

        def abort(self) -> None:
            self.aborted += 1

        def close(self) -> None:
            pass

    backend = GatedStreamBackend()
    player = GatedStreamPlayer()
    starts: list[Any] = []
    dones: list[tuple[Any, str]] = []
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(
            enabled=True, engine="cosyvoice", interrupt=False
        ),
        cosy_backend=backend,
        local_player=player,
        on_playback_start=lambda token, text, duration: starts.append(token),
        on_playback_done=lambda token, reason: dones.append((token, reason)),
    )
    try:
        tts.speak("第一段完整说完再换最新话。", token="t1")
        assert player.first_chunk_seen.wait(2.0)
        assert starts == ["t1"]
        tts.speak("过时的第二段。", token="t2")
        tts.speak("过时的第三段。", token="t3")
        tts.speak("最新第四段。", token="t4")
        _wait_until(
            lambda: ("t2", "superseded") in dones
            and ("t3", "superseded") in dones
        )
        # 当前流式句未播完前，绝不允许提前发起 t4 的 /stream（也不得发 t2/t3）。
        time.sleep(0.12)
        assert backend.texts == ["第一段完整说完再换最新话。"]
        assert player.calls and len(player.calls) == 1
        assert player.aborted == 0
        assert backend.stop_events[0].is_set() is False
        assert ("t1", "completed") not in dones

        player.release_first.set()
        _wait_until(
            lambda: ("t1", "completed") in dones
            and ("t4", "completed") in dones,
            timeout=5.0,
        )
        # t1 没有被抢占，t2/t3 被跳过，只合成并播放最新 t4。
        assert backend.texts == [
            "第一段完整说完再换最新话。",
            "最新第四段。",
        ]
        assert starts == ["t1", "t4"]
        assert player.aborted == 0
        assert len(player.calls) == 2
        assert backend.stop_events[0] is not backend.stop_events[1]
        assert ("t1", "completed") in dones
        assert ("t2", "superseded") in dones
        assert ("t3", "superseded") in dones
        assert ("t4", "completed") in dones
        assert ("t1", "superseded") not in dones
        assert ("t2", "completed") not in dones
        assert ("t3", "completed") not in dones
    finally:
        player.release_first.set()
        tts.close()
