from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx
import numpy as np
import pytest

import feiyu_cosy_server as server


class FakeEngine:
    def __init__(
        self,
        *,
        gate: threading.Event | None = None,
        chunk_delay: float = 0.0,
        chunks: int = 4,
        chunk_bytes: int = 800,
        fail_stream: bool = False,
    ) -> None:
        self.gate = gate
        self.chunk_delay = chunk_delay
        self.chunks = chunks
        self.chunk_bytes = chunk_bytes
        self.fail_stream = fail_stream
        self.loaded = False
        self.closed = 0
        self.calls: list[dict[str, Any]] = []
        self.entered = threading.Event()
        self.release_next = threading.Event()
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def load(self) -> None:
        if self.gate is not None:
            self.gate.wait(5.0)
        self.loaded = True

    def vram_mib(self) -> float:
        return 123.4

    def stream_pcm(
        self,
        text: str,
        *,
        style: str | None = None,
        speed: float | None = None,
        abort_event: threading.Event | None = None,
        request_id: str | None = None,
    ):
        assert abort_event is not None
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.calls.append(
            {
                "text": text,
                "style": style,
                "speed": speed,
                "request_id": request_id,
                "abort_event": abort_event,
            }
        )
        self.entered.set()
        try:
            if self.fail_stream:
                raise RuntimeError("stream boom")
            for index in range(self.chunks):
                if abort_event.is_set():
                    raise server.RequestAborted()
                if index == 1 and self.release_next.is_set():
                    pass
                if self.chunk_delay > 0:
                    time.sleep(self.chunk_delay)
                if abort_event.is_set():
                    raise server.RequestAborted()
                yield bytes([index % 256, 0]) * (self.chunk_bytes // 2)
        finally:
            with self.lock:
                self.active -= 1
                self.closed += 1


def _make_server(
    engine_factory: Any,
    *,
    settings: server.ServerSettings | None = None,
):
    settings = settings or server.ServerSettings(
        host="127.0.0.1",
        port=0,
        style="cute",
        speed=1.1,
        flow_steps=6,
        idle_minutes=0.0,
    )
    state = server.ServerState(settings, engine_factory=engine_factory)
    httpd = server.CosyHTTPServer(
        (settings.host, 0), server._CosyRequestHandler, state
    )
    state.attach_server(httpd)
    state.start_loading()
    thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.02},
        name="test-cosy-http",
        daemon=True,
    )
    thread.start()
    return state, httpd, thread, int(httpd.server_address[1])


def _stop_server(state: server.ServerState, httpd: Any, thread: threading.Thread) -> None:
    try:
        state.request_shutdown("test")
        httpd.shutdown()
    finally:
        httpd.server_close()
        state.shutdown()
        thread.join(timeout=2.0)


def _wait_ready(state: server.ServerState, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if state.ready:
            return
        time.sleep(0.005)
    raise AssertionError("server did not become ready")


def _tone(samples: int = 24000, frequency: float = 220.0) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32) / 24000.0
    return (0.25 * np.sin(2.0 * np.pi * frequency * t)).astype(np.float32)


def test_streaming_wsola_duration_pitch_and_streaming_output() -> None:
    speed = 1.1
    source = _tone(24000, 220.0)
    wsola = server.StreamingWSOLA(speed, frame_len=1024, search=160)
    emitted: list[np.ndarray] = []
    first_emit_index = None
    for offset in range(0, len(source), 2400):
        chunk = wsola.feed(source[offset : offset + 2400])
        if chunk.size and first_emit_index is None:
            first_emit_index = offset
        if chunk.size:
            emitted.append(chunk)
    tail = wsola.finish()
    if tail.size:
        emitted.append(tail)
    assert first_emit_index is not None and first_emit_index < len(source)
    result = np.concatenate(emitted)
    # 精确裁剪到 round(in_len / speed)，流式与整段时长一致。
    assert result.size == int(round(len(source) / speed))
    assert wsola.finish().size == 0
    # 稳态段基频仍为 220Hz（WSOLA 变速不变调）。
    steady = result[4096 : 4096 + 16384]
    spectrum = np.abs(np.fft.rfft(steady * np.hanning(steady.size)))
    freqs = np.fft.rfftfreq(steady.size, d=1.0 / 24000.0)
    peak = float(freqs[int(np.argmax(spectrum[1:]) + 1)])
    assert abs(peak - 220.0) < 5.0
    assert float(np.max(np.abs(result))) <= 1.0


def test_wsola_empty_and_invalid() -> None:
    wsola = server.StreamingWSOLA(1.1)
    assert wsola.feed(np.zeros(0, dtype=np.float32)).size == 0
    assert wsola.finish().size == 0
    with pytest.raises(RuntimeError):
        wsola.feed(np.zeros(10, dtype=np.float32))
    with pytest.raises(ValueError):
        server.StreamingWSOLA(0.0)


def test_wsola_finish_tail_safe_fade_and_short_input() -> None:
    for length in (300, 2048, 24000):
        source = (
            0.25
            * np.sin(2.0 * np.pi * 220.0 * np.arange(length) / 24000.0)
        ).astype(np.float32)
        wsola = server.StreamingWSOLA(1.1)
        emitted: list[np.ndarray] = []
        for offset in range(0, source.size, 240):
            chunk = wsola.feed(source[offset : offset + 240])
            if chunk.size:
                emitted.append(chunk)
        tail = wsola.finish()
        if tail.size:
            emitted.append(tail)
        result = np.concatenate(emitted)
        assert result.size == int(round(length / 1.1))
        assert np.all(np.isfinite(result))
        assert float(np.max(np.abs(result))) <= 1.0
        # 柔和淡出后末尾必须归零，不残留未归一化尾窗。
        assert abs(float(result[-1])) <= 1e-6
        assert wsola.finish().size == 0

    # NaN/Inf 输入不得污染尾窗输出。
    dirty = np.zeros(4096, dtype=np.float32)
    dirty[100:110] = np.nan
    dirty[200:210] = np.inf
    wsola = server.StreamingWSOLA(1.1)
    pieces = [wsola.feed(dirty), wsola.finish()]
    result = np.concatenate([piece for piece in pieces if piece.size])
    assert np.all(np.isfinite(result))


def test_server_state_loading_preemption_cancel_and_idle() -> None:
    gate = threading.Event()
    settings = server.ServerSettings(
        host="127.0.0.1",
        port=0,
        style="cute",
        speed=1.1,
        flow_steps=6,
        idle_minutes=0.0,
    )
    state = server.ServerState(settings, engine_factory=lambda: FakeEngine(gate=gate))
    state.start_loading()
    try:
        deadline = time.monotonic() + 2.0
        while not state.loading and time.monotonic() < deadline:
            time.sleep(0.005)
        health = state.health()
        assert health["ok"] is True
        assert health["ready"] is False
        assert health["loading"] is True
        assert health["style"] == "cute"
        assert health["speed"] == pytest.approx(1.1)
        assert health["sample_rate"] == 24000
        gate.set()
        deadline = time.monotonic() + 2.0
        while not state.ready and time.monotonic() < deadline:
            time.sleep(0.005)
        health = state.health()
        assert health["ok"] is True and health["ready"] is True
        assert health["loading"] is False
        assert health["vram_mib"] == pytest.approx(123.4)

        first, old = state.begin_stream("r1")
        assert old is None
        second, old = state.begin_stream("r2")
        assert old is first
        assert first.abort_event.is_set()
        assert first.preempted_by == "r2"
        assert state._last_preemption["old_request_id"] == "r1"
        state.mark_new_started(second)
        assert "new_gpu_started_ms" in state._last_preemption
        state.end_stream(first)
        state.end_stream(second)
        assert state._last_preemption["old_released_ms"] >= 0.0

        control, _ = state.begin_stream("r3")
        assert state.cancel_active() is True
        assert control.abort_event.is_set()
        assert state.cancel_active("other") is False
        state.end_stream(control)
        assert state.cancel_active() is False
    finally:
        state.shutdown()


def test_server_state_idle_timeout_requests_shutdown() -> None:
    state = server.ServerState(
        server.ServerSettings(port=0, idle_minutes=0.001),
        engine_factory=lambda: FakeEngine(),
    )
    state._last_activity = time.monotonic() - 10.0
    state._idle_worker()
    assert state.shutdown_requested is True
    state.shutdown()


def test_http_health_loading_then_ready_and_errors() -> None:
    gate = threading.Event()
    engine = FakeEngine(gate=gate)
    state, httpd, thread, port = _make_server(lambda: engine)
    base = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            response = client.get(base + "/health")
            assert response.status_code == 200
            payload = response.json()
            assert payload["ok"] is True
            assert payload["ready"] is False
            assert payload["loading"] is True
            assert payload["style"] == "cute"
            assert payload["speed"] == pytest.approx(1.1)
            assert payload["sample_rate"] == 24000
            assert isinstance(payload["pid"], int) and payload["pid"] > 0
            assert payload["vram_mib"] == 0.0

            # 加载期间 /health 立即响应，不会阻塞；/stream 等待加载就绪。
            gate.set()
            _wait_ready(state)
            response = client.get(base + "/health")
            payload = response.json()
            assert payload["ready"] is True
            assert payload["loading"] is False
            assert payload["vram_mib"] == pytest.approx(123.4)

            assert client.get(base + "/missing").status_code == 404
            response = client.post(base + "/stream", json={"text": "  "})
            assert response.status_code == 400
            response = client.post(base + "/stream", content=b"{bad")
            assert response.status_code == 400
            response = client.post(
                base + "/stream", json={"text": "你好", "style": "gentle"}
            )
            assert response.status_code == 400
            response = client.post(
                base + "/stream", json={"text": "你好", "speed": 9}
            )
            assert response.status_code == 400
    finally:
        _stop_server(state, httpd, thread)


def test_http_stream_chunked_headers_and_pcm_contract() -> None:
    engine = FakeEngine(chunks=3, chunk_bytes=1000, chunk_delay=0.01)
    state, httpd, thread, port = _make_server(lambda: engine)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_ready(state)
        with httpx.Client(trust_env=False, timeout=3.0) as client:
            with client.stream(
                "POST",
                base + "/stream",
                json={"text": "打Boss前留红桃", "style": "cute", "speed": 1.1, "request_id": "req-1"},
            ) as response:
                assert response.status_code == 200
                assert response.headers["content-type"] == (
                    "audio/pcm; rate=24000; channels=1; format=s16le"
                )
                assert response.headers["x-sample-rate"] == "24000"
                assert response.headers["transfer-encoding"] == "chunked"
                chunks = list(response.iter_bytes(chunk_size=None))
        pcm = b"".join(chunks)
        assert len(pcm) == 3000
        assert len(pcm) % 2 == 0
        assert engine.calls[0]["text"] == "打Boss前留红桃"
        assert engine.calls[0]["style"] == "cute"
        assert engine.calls[0]["speed"] == pytest.approx(1.1)
        assert engine.calls[0]["request_id"] == "req-1"
        assert engine.max_active == 1
    finally:
        _stop_server(state, httpd, thread)


def test_http_stream_cancel_and_new_stream_preemption() -> None:
    engine = FakeEngine(chunks=30, chunk_bytes=400, chunk_delay=0.01)
    state, httpd, thread, port = _make_server(lambda: engine)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_ready(state)
        client = httpx.Client(trust_env=False, timeout=5.0)
        try:
            old_chunks: list[bytes] = []
            old_done = threading.Event()

            def read_old() -> None:
                try:
                    with client.stream(
                        "POST",
                        base + "/stream",
                        json={"text": "旧文本", "request_id": "old"},
                    ) as response:
                        for chunk in response.iter_bytes(chunk_size=None):
                            old_chunks.append(chunk)
                finally:
                    old_done.set()

            old_thread = threading.Thread(target=read_old, daemon=True)
            old_thread.start()
            deadline = time.monotonic() + 2.0
            while len(old_chunks) == 0 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert old_chunks

            started = time.monotonic()
            with client.stream(
                "POST",
                base + "/stream",
                json={"text": "新文本", "request_id": "new"},
            ) as response:
                assert response.status_code == 200
                new_chunks = list(response.iter_bytes(chunk_size=None))
            elapsed = time.monotonic() - started
            assert b"".join(new_chunks)
            assert old_done.wait(2.0)
            old_aborted_event = engine.calls[0]["abort_event"]
            assert old_aborted_event.is_set()
            assert old_thread.is_alive() is False
            assert state.active_request_id() is None
            # fake 推理每个 chunk 延迟 10ms；预抢占必须在百毫秒级释放 GPU 锁。
            assert elapsed < 0.8
            assert state._last_preemption is not None
            assert state._last_preemption["old_released_ms"] < 200.0
            assert engine.max_active == 1

            # /cancel 取消当前活跃流，并返回 cancelled 状态。
            current_chunks: list[bytes] = []
            current_done = threading.Event()

            def read_current() -> None:
                try:
                    with client.stream(
                        "POST",
                        base + "/stream",
                        json={"text": "取消测试", "request_id": "cancel-me"},
                    ) as response:
                        for chunk in response.iter_bytes(chunk_size=None):
                            current_chunks.append(chunk)
                finally:
                    current_done.set()

            cancel_thread = threading.Thread(target=read_current, daemon=True)
            cancel_thread.start()
            deadline = time.monotonic() + 2.0
            while len(engine.calls) < 3 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert state.active_request_id() == "cancel-me"
            response = client.post(base + "/cancel", json={"request_id": "cancel-me"})
            assert response.status_code == 200
            assert response.json()["cancelled"] is True
            assert current_done.wait(2.0)
            assert engine.calls[-1]["abort_event"].is_set()
            response = client.post(base + "/cancel", json={"request_id": "missing"})
            assert response.json()["cancelled"] is False
        finally:
            client.close()
    finally:
        _stop_server(state, httpd, thread)


def test_http_shutdown_endpoint_stops_server() -> None:
    engine = FakeEngine(chunks=1)
    state, httpd, thread, port = _make_server(lambda: engine)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_ready(state)
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            response = client.post(base + "/shutdown", json={})
            assert response.status_code == 200
            assert response.json() == {"ok": True, "shutting_down": True}
        deadline = time.monotonic() + 2.0
        while thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not thread.is_alive()
        assert state.shutdown_requested is True
    finally:
        if thread.is_alive():
            _stop_server(state, httpd, thread)
        else:
            httpd.server_close()
            state.shutdown()


def test_http_stream_midway_disconnect_aborts_and_releases_gpu() -> None:
    engine = FakeEngine(chunks=30, chunk_bytes=400, chunk_delay=0.002)
    state, httpd, thread, port = _make_server(lambda: engine)
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_ready(state)
        with httpx.Client(trust_env=False, timeout=3.0) as client:
            with client.stream(
                "POST",
                base + "/stream",
                json={"text": "断开测试", "request_id": "disconnect"},
            ) as response:
                iterator = response.iter_bytes(chunk_size=None)
                next(iterator)
            # 关闭 response 后服务器检测到写失败或生成器取消，并释放锁。
            deadline = time.monotonic() + 2.0
            while state.gpu_lock.locked() and time.monotonic() < deadline:
                time.sleep(0.005)
            assert state.gpu_lock.locked() is False
            # 后续新请求仍可正常完成。
            with client.stream(
                "POST",
                base + "/stream",
                json={"text": "后续请求", "request_id": "after-disconnect"},
            ) as response:
                assert response.status_code == 200
                assert b"".join(response.iter_bytes(chunk_size=None))
    finally:
        _stop_server(state, httpd, thread)


def test_settings_env_and_cli_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BALATRO_COSY_HOST", "127.0.0.1")
    monkeypatch.setenv("BALATRO_COSY_PORT", "19001")
    monkeypatch.setenv("BALATRO_COSY_STYLE", "cute")
    monkeypatch.setenv("BALATRO_COSY_SPEED", "1.1")
    monkeypatch.setenv("BALATRO_COSY_FLOW_STEPS", "6")
    monkeypatch.setenv("BALATRO_COSY_IDLE_MINUTES", "30")
    monkeypatch.delenv("BALATRO_COSY_HOP_SCHEDULE", raising=False)
    settings = server.ServerSettings.from_env([])
    assert settings.host == "127.0.0.1"
    assert settings.port == 19001
    assert settings.style == "cute"
    assert settings.speed == pytest.approx(1.1)
    assert settings.flow_steps == 6
    assert settings.idle_minutes == pytest.approx(30.0)
    assert settings.hop_schedule == (18, 25, 37, 50, 100)
    override = server.ServerSettings.from_env(
        ["--port", "19002", "--style", "gentle", "--speed", "1.2", "--flow-steps", "8", "--idle-minutes", "0"]
    )
    assert override.port == 19002
    assert override.style == "gentle"
    assert override.speed == pytest.approx(1.2)
    assert override.flow_steps == 8
    assert override.idle_minutes == 0.0
    with pytest.raises(ValueError):
        server.ServerSettings.from_env(["--speed", "0"])


def test_single_instance_lock_reacquires_after_release(tmp_path: Any) -> None:
    path = tmp_path / "cosy.lock"
    first = server.SingleInstanceLock(path)
    second = server.SingleInstanceLock(path)
    assert first.acquire() is True
    try:
        assert second.acquire() is False
    finally:
        first.release()
    assert second.acquire() is True
    second.release()
