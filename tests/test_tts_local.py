from __future__ import annotations

import array
import ctypes
import io
import json
import re
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import thought_tts
import tts_local


def _wait_until(predicate: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待条件超时")


def _wav_pcm_bytes(samples: list[int], sample_rate: int = 44100) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(array.array("h", samples).tobytes())
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# 模型路径与校验
# ---------------------------------------------------------------------------


def test_model_dir_env_and_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BALATRO_TTS_MODEL_DIR", str(tmp_path / "custom"))
    assert tts_local.model_dir_path() == tmp_path / "custom"
    assert tts_local.is_dafeiyu_model_ready() is False
    root = tmp_path / "custom"
    root.mkdir()
    for name in tts_local.CORE_MODEL_FILES:
        (root / name).write_bytes(b"x")
    assert tts_local.is_dafeiyu_model_ready() is True
    (root / "number.fst").unlink()
    assert tts_local.is_dafeiyu_model_ready() is False


def test_verify_dafeiyu_model_size_and_sha_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "model"
    root.mkdir()
    a = b"hello"
    b = b"world"
    (root / "a.bin").write_bytes(a)
    (root / "b.bin").write_bytes(b)
    manifest = {
        "files": [
            {
                "path": "a.bin",
                "size": len(a),
                "sha256": tts_local.hashlib.sha256(a).hexdigest(),
            },
            {
                "path": "b.bin",
                "size": len(b),
                "sha256": tts_local.hashlib.sha256(b).hexdigest(),
            },
        ]
    }
    (root / "DaFeiYuVoice.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert tts_local.verify_dafeiyu_model(root) is True
    report = tts_local.verify_dafeiyu_model_details(root)
    assert report["ok"] is True and len(report["files"]) == 2

    (root / "b.bin").write_bytes(b"WORLD")
    assert tts_local.verify_dafeiyu_model(root) is False
    report = tts_local.verify_dafeiyu_model_details(root)
    assert report["files"][1]["size_ok"] is True
    assert report["files"][1]["sha_ok"] is False

    (root / "b.bin").unlink()
    assert tts_local.verify_dafeiyu_model(root) is False
    (root / "DaFeiYuVoice.json").write_text(
        json.dumps({"files": [{"path": "../escape", "size": 1, "sha256": "x"}]}),
        encoding="utf-8",
    )
    assert tts_local.verify_dafeiyu_model(root) is False


# ---------------------------------------------------------------------------
# 文本规范化与分句
# ---------------------------------------------------------------------------


def test_normalize_balatro_speech_defaults_to_native_english_terms() -> None:
    assert (
        tts_local.normalize_balatro_speech(
            "X3.5 x3 ×3 +20 -1 $15，打Boss进Ante 8。"
        )
        == "乘3.5 乘3 乘3 加20 减1 15块，打Boss进Ante 8。"
    )
    terms = {
        "Small Blind": "小盲",
        "Big Blind": "大盲",
        "Blind": "盲注",
        "Joker": "小丑",
        "Tarot": "塔罗",
        "Planet": "星球",
        "Spectral": "幻灵",
        "Voucher": "优惠券",
        "Skip": "跳过",
        "Reroll": "刷新",
        "Shop": "商店",
        "Hand": "手牌",
        "Discard": "弃牌",
        "Flush": "同花",
        "Straight": "顺子",
        "Full House": "葫芦",
        "Two Pair": "两对",
        "Pair": "对子",
        "High Card": "高牌",
        "Blueprint": "蓝图",
        "Brainstorm": "头脑风暴",
        "Glass": "玻璃",
        "Steel": "钢铁",
        "Gold": "黄金",
        "Lucky": "幸运",
        "Holographic": "全息",
        "Holo": "全息",
        "Foil": "闪箔",
        "Polychrome": "多彩",
        "Negative": "负片",
        "Endless": "无尽",
        "Round": "回合",
        "Chips": "筹码",
        "Mult": "倍率",
    }
    source = " ".join(terms.keys())
    # 默认不再套用旧英中词表：通用英文原样保留，但具体牌名会转成官方中文。
    default_expected = source.replace("Blueprint", "蓝图").replace(
        "Brainstorm", "头脑风暴"
    )
    assert tts_local.normalize_balatro_speech(source) == default_expected
    native_words = (
        "Boss Ante Joker Tag Reroll Skip Shop Steel Glass Gold Foil "
        "Holo Polychrome Negative Blueprint Brainstorm DNA Vampire "
        "Flush Pair Chips Mult Buff"
    )
    assert tts_local.normalize_balatro_speech(native_words) == (
        "Boss Ante Joker Tag Reroll Skip Shop Steel Glass Gold Foil "
        "Holo Polychrome Negative 蓝图 头脑风暴 DNA 吸血鬼 "
        "Flush Pair Chips Mult Buff"
    )
    # 仅旧版显式 ONNX 可 opt-in 中文词表；仍大小写不敏感且不误伤包含词。
    assert (
        tts_local.normalize_balatro_speech(
            source, translate_terms=True
        )
        == " ".join(terms.values())
    )
    assert (
        tts_local.normalize_balatro_speech(
            "打boss, joker! Bossy Jokers", translate_terms=True
        )
        == "打boss, 小丑! Bossy Jokers"
    )
    # 默认：Boss/Ante/Joker/Steel/Glass/DNA/Flush 等通用词与数字保留；
    # 具体牌名 Blueprint 转官方中文“蓝图”；仍转换 $5 / X3 / +10 / -2 等符号。
    assert (
        tts_local.normalize_balatro_speech(
            "Boss 300分，Ante 8，Joker 留 Steel 和 Glass，Blueprint 配 DNA，"
            "Flush 听 Pair，10和4，25块，$5 买 X3，+10，-2。"
        )
        == "Boss 300分，Ante 8，Joker 留 Steel 和 Glass，蓝图 配 DNA，"
        "Flush 听 Pair，10和4，25块，5块 买 乘3，加10，减2。"
    )
    # 纯中文/数字/小数与多余空白。
    assert (
        tts_local.normalize_balatro_speech("  保留   红桃2.5倍   和 70 数字  ")
        == "保留 红桃2.5倍 和 70 数字"
    )
    assert tts_local.normalize_balatro_speech(None) == ""  # type: ignore[arg-type]


def test_normalize_balatro_speech_translates_official_card_names_safely() -> None:
    source = (
        "Boss 和 DNA 配 Tag，Buff/Debuff、Reroll，Steel/Glass，J/Q/K/A，"
        "300分，10和4，25块，底注10。"
        "Hanging Chad 配 Driver's License、Mime、Riff-Raff、Turtle Bean、"
        "Photograph、Blackboard、Blueprint、Brainstorm、Vampire、Cryptid、"
        "Violet Vessel、The Needle。"
    )
    expected = (
        "Boss 和 DNA 配 Tag，Buff/Debuff、Reroll，Steel/Glass，J/Q/K/A，"
        "300分，10和4，25块，底注10。"
        "未断选票 配 驾驶执照、哑剧演员、乌合之众、黑龟豆、"
        "照片、黑板、蓝图、头脑风暴、吸血鬼、神秘生物、"
        "靛紫之杯、针。"
    )
    assert tts_local.normalize_balatro_speech(source) == expected
    assert (
        tts_local.normalize_balatro_speech(
            "打mime和driver's license，留Steel和Glass，Bossy 不动。"
        )
        == "打哑剧演员和驾驶执照，留Steel和Glass，Bossy 不动。"
    )
    assert (
        tts_local.normalize_balatro_speech("Driver’s License")
        == "驾驶执照"
    )


def test_split_clauses_punctuation_decimals_and_short_fragments() -> None:
    text = "赔率3.5倍，先打一对红桃；留红桃听同花。"
    clauses = tts_local.split_clauses(text)
    assert "".join(clauses) == text
    assert clauses[0] == "赔率3.5倍，"
    assert all("3.5" not in clause for clause in clauses[1:])
    assert all(
        not clause or tts_local._visible_len(clause) >= 4
        for clause in clauses
    )

    merged = tts_local.split_clauses("嗯，好，开始吧。")
    assert merged == ["嗯，好，开始吧。"]
    merged2 = tts_local.split_clauses("好，我们来打牌。")
    assert len(merged2) == 1
    assert tts_local._visible_len(merged2[0]) >= 6

    english_punct = tts_local.split_clauses(
        "Ante 8, small blind! Pair; check: 1.25x? ok."
    )
    assert all(
        tts_local._visible_len(clause) >= 4 for clause in english_punct
    )
    long_text = "先" * 40
    chunks = tts_local.split_clauses(long_text)
    assert len(chunks) > 1
    assert "".join(chunks) == long_text
    assert all(tts_local._visible_len(c) <= 18 for c in chunks)
    assert tts_local.split_clauses("   ") == []
    assert tts_local.split_clauses(None) == []  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# DaFeiYuOnnxBackend 契约
# ---------------------------------------------------------------------------


def test_dafeiyu_backend_contract_and_pcm_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in tts_local.CORE_MODEL_FILES:
        (model_dir / name).write_bytes(b"stub")
    captured: dict[str, Any] = {}

    class FakeVits:
        def __init__(self, **kwargs: Any) -> None:
            captured["vits"] = kwargs

    class FakeModelConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured["model"] = kwargs

    class FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured["config"] = kwargs

    class FakeOfflineTts:
        def __init__(self, config: Any) -> None:
            captured["offline_config"] = config
            self.generate_calls: list[dict[str, Any]] = []

        def generate(self, text: str, *, sid: int, speed: float) -> Any:
            self.generate_calls.append(
                {"text": text, "sid": sid, "speed": speed}
            )
            captured["generate_calls"] = self.generate_calls
            return SimpleNamespace(
                sample_rate=44100,
                samples=np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32),
            )

    fake_onnx = SimpleNamespace(
        OfflineTtsVitsModelConfig=FakeVits,
        OfflineTtsModelConfig=FakeModelConfig,
        OfflineTtsConfig=FakeConfig,
        OfflineTts=FakeOfflineTts,
    )
    monkeypatch.setattr(tts_local, "sherpa_onnx", fake_onnx)
    monkeypatch.setenv("BALATRO_LOCAL_TTS_THREADS", "6")
    monkeypatch.setenv("BALATRO_LOCAL_TTS_SPEED", "1.15")
    backend = tts_local.DaFeiYuOnnxBackend(model_dir)
    assert backend.num_threads == 6
    assert backend.speed == pytest.approx(1.15)
    backend.warmup()
    pcm, sample_rate, duration_ms = backend.synthesize_clause("测试")
    assert sample_rate == 44100
    assert duration_ms == pytest.approx(5 / 44100 * 1000)
    assert len(pcm) == 10
    samples = np.frombuffer(pcm, dtype="<i2")
    assert int(samples.min()) == -32767
    assert int(samples.max()) == 32767
    assert int(samples[2]) == 0

    vits = captured["vits"]
    assert vits["model"] == str(model_dir / "model.onnx")
    assert vits["lexicon"] == str(model_dir / "lexicon.txt")
    assert vits["tokens"] == str(model_dir / "tokens.txt")
    model_config = captured["model"]
    assert model_config["provider"] == "cpu"
    assert model_config["num_threads"] == 6
    config = captured["config"]
    expected_fsts = ",".join(
        str(model_dir / name) for name in ("phone.fst", "date.fst", "number.fst")
    )
    assert config["rule_fsts"] == expected_fsts
    calls = captured["generate_calls"]
    assert calls[0]["text"] == "你好。"
    assert calls[-1] == {"text": "测试", "sid": 0, "speed": pytest.approx(1.15)}


# ---------------------------------------------------------------------------
# FeiyuHttpBackend
# ---------------------------------------------------------------------------


class FakeHttpResponse:
    def __init__(
        self,
        status_code: int = 200,
        *,
        json_data: Any = None,
        content: bytes = b"",
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.content = content

    def json(self) -> Any:
        if self._json_data is None:
            raise ValueError("no json")
        return self._json_data


class FakeFeiyuClient:
    def __init__(
        self,
        *,
        wav: bytes,
        polls: int = 1,
        fail_audio: bool = False,
        on_get: Any = None,
    ) -> None:
        self.wav = wav
        self.polls = polls
        self.fail_audio = fail_audio
        self.on_get = on_get
        self.posts: list[dict[str, Any]] = []
        self.gets: list[dict[str, Any]] = []
        self.poll_count = 0
        self.closed = 0

    def post(self, url: str, *, headers: dict[str, str], json: Any) -> Any:
        self.posts.append({"url": url, "headers": headers, "json": json})
        return FakeHttpResponse(202, json_data={"id": "job-42"})

    def get(self, url: str, *, headers: dict[str, str] | None = None) -> Any:
        self.gets.append({"url": url, "headers": headers})
        if self.on_get is not None:
            self.on_get(url)
        if url.endswith("/audio"):
            if self.fail_audio:
                return FakeHttpResponse(500)
            return FakeHttpResponse(200, content=self.wav)
        self.poll_count += 1
        if self.poll_count <= self.polls:
            return FakeHttpResponse(200, json_data={"status": "running"})
        return FakeHttpResponse(200, json_data={"status": "succeeded"})

    def close(self) -> None:
        self.closed += 1


def test_feiyu_http_contract_poll_audio_and_persistent_client(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wav = _wav_pcm_bytes([100, -200, 300], sample_rate=16000)
    client = FakeFeiyuClient(wav=wav, polls=2)
    backend = tts_local.FeiyuHttpBackend(
        api_url="http://127.0.0.1:9880/",
        api_key="secret",
        voice="feiyu",
        style="cute",
        client=client,
        poll_interval=0.0,
        sleep=lambda _seconds: None,
    )
    pcm, sample_rate, duration_ms = backend.synthesize(" 你好，世界 ")
    assert sample_rate == 16000
    assert duration_ms == pytest.approx(3 / 16000 * 1000)
    assert pcm == array.array("h", [100, -200, 300]).tobytes()
    assert len(client.posts) == 1
    post = client.posts[0]
    assert post["url"] == "http://127.0.0.1:9880/v1/speech"
    assert post["headers"]["Authorization"] == "Bearer secret"
    assert post["json"] == {"text": " 你好，世界 ", "voice": "feiyu", "style": "cute"}
    assert [entry["url"] for entry in client.gets] == [
        "http://127.0.0.1:9880/v1/jobs/job-42",
        "http://127.0.0.1:9880/v1/jobs/job-42",
        "http://127.0.0.1:9880/v1/jobs/job-42",
        "http://127.0.0.1:9880/v1/jobs/job-42/audio",
    ]
    # 同一 backend 再次调用必须复用同一个持久化 client。
    client.poll_count = 10
    backend.synthesize("第二句")
    assert len(client.posts) == 2
    backend.close()
    assert client.closed == 1
    assert capsys.readouterr().err == ""


def test_feiyu_http_creates_trust_env_false_client_and_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav = _wav_pcm_bytes([1, 2], sample_rate=8000)
    created: list[dict[str, Any]] = []
    instances: list[FakeFeiyuClient] = []

    class ClientFactory:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)
            self.inner = FakeFeiyuClient(wav=wav, polls=0)
            instances.append(self.inner)

        def post(self, *args: Any, **kwargs: Any) -> Any:
            return self.inner.post(*args, **kwargs)

        def get(self, *args: Any, **kwargs: Any) -> Any:
            return self.inner.get(*args, **kwargs)

        def close(self) -> None:
            self.inner.close()

    monkeypatch.setattr(
        tts_local, "httpx", SimpleNamespace(Client=ClientFactory)
    )
    backend = tts_local.FeiyuHttpBackend(
        api_url="http://localhost:9880",
        poll_interval=0.0,
        sleep=lambda _seconds: None,
    )
    backend.synthesize("一")
    backend.synthesize("二")
    assert len(created) == 1
    assert created[0]["trust_env"] is False
    assert created[0]["timeout"] == pytest.approx(30.0)
    backend.close()
    assert instances[0].closed == 1

    # 取消检查：轮询期间置位后抛出 LocalTTSCancelled。
    cancel_event = threading.Event()
    client = FakeFeiyuClient(
        wav=wav,
        polls=5,
        on_get=lambda url: cancel_event.set()
        if not url.endswith("/audio")
        else None,
    )
    backend2 = tts_local.FeiyuHttpBackend(
        api_url="http://localhost:9880",
        client=client,
        poll_interval=0.01,
        sleep=lambda _seconds: None,
    )
    with pytest.raises(tts_local.LocalTTSCancelled):
        backend2.synthesize("取消", cancel_event=cancel_event)
    assert not any(entry["url"].endswith("/audio") for entry in client.gets)

    failing = tts_local.FeiyuHttpBackend(
        api_url="http://localhost:9880",
        client=FakeFeiyuClient(wav=wav, polls=0, fail_audio=True),
        poll_interval=0.0,
        sleep=lambda _seconds: None,
    )
    with pytest.raises(tts_local.LocalTTSError, match="取音频 HTTP 500"):
        failing.synthesize("失败")


def test_sapi_fallback_failure_is_silent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    backend = tts_local.SapiFallbackBackend()
    monkeypatch.setattr(
        backend, "_dispatch", lambda: (_ for _ in ()).throw(RuntimeError("no sapi"))
    )
    pcm, sample_rate, duration_ms = backend.synthesize_clause("兜底测试")
    assert (pcm, sample_rate, duration_ms) == (b"", 0, 0.0)
    assert "SAPI 合成失败" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# WinMMWaveOutPlayer
# ---------------------------------------------------------------------------


class FakeWaveOut:
    def __init__(self, *, fail_open: bool = False) -> None:
        self.calls: list[str] = []
        self.headers: list[Any] = []
        self.buffers: list[bytes] = []
        self.fail_open = fail_open
        self.opened: list[tuple[int, int, bytes]] = []

    def waveOutOpen(
        self,
        handle_ptr: Any,
        device_id: int,
        fmt_ptr: Any,
        callback: Any,
        instance: Any,
        flags: int,
    ) -> int:
        self.calls.append("open")
        if self.fail_open:
            return 5
        handle_ptr._obj.value = 0x1234
        fmt = fmt_ptr._obj
        self.opened.append(
            (
                device_id,
                fmt.nSamplesPerSec,
                bytes(ctypes.string_at(ctypes.addressof(fmt), 18)),
            )
        )
        return 0

    def waveOutPrepareHeader(
        self, handle: int, header_ptr: Any, size: int
    ) -> int:
        self.calls.append("prepare")
        assert size == 48 if ctypes.sizeof(ctypes.c_void_p) == 8 else 32
        header = header_ptr._obj
        header.dwFlags |= tts_local.WHDR_PREPARED
        self.headers.append(header)
        return 0

    def waveOutWrite(self, handle: int, header_ptr: Any, size: int) -> int:
        self.calls.append("write")
        header = header_ptr._obj
        self.buffers.append(
            ctypes.string_at(header.lpData, header.dwBufferLength)
        )
        return 0

    def waveOutUnprepareHeader(
        self, handle: int, header_ptr: Any, size: int
    ) -> int:
        self.calls.append("unprepare")
        header = header_ptr._obj
        header.dwFlags &= ~tts_local.WHDR_PREPARED
        return 0

    def waveOutReset(self, handle: int) -> int:
        self.calls.append("reset")
        for header in self.headers:
            header.dwFlags |= tts_local.WHDR_DONE
        return 0

    def waveOutClose(self, handle: int) -> int:
        self.calls.append("close")
        return 0


def test_winmm_struct_alignment_and_argtypes() -> None:
    assert ctypes.sizeof(tts_local.WAVEFORMATEX) == 18
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(tts_local.WAVEHDR) == 48
        winmm = tts_local.declare_winmm(SimpleNamespace(
            waveOutOpen=SimpleNamespace(),
            waveOutPrepareHeader=SimpleNamespace(),
            waveOutWrite=SimpleNamespace(),
            waveOutUnprepareHeader=SimpleNamespace(),
            waveOutReset=SimpleNamespace(),
            waveOutClose=SimpleNamespace(),
        ))
        assert winmm.waveOutOpen.argtypes is not None
        assert winmm.waveOutOpen.restype is ctypes.c_uint
        assert winmm.waveOutWrite.argtypes[1] == ctypes.POINTER(tts_local.WAVEHDR)
        assert winmm.waveOutClose.restype is ctypes.c_uint


def test_winmm_player_chunking_volume_lifecycle_and_abort() -> None:
    fake = FakeWaveOut()
    player = tts_local.WinMMWaveOutPlayer(
        fake,
        sample_rate=1000,
        volume=50,
        chunk_ms=100,
    )
    raw = array.array("h", [1000, -1000, 2000, -2000, 4000, -4000])
    player.enqueue(raw.tobytes(), sample_rate=1000)
    # 100ms @ 1000Hz 16-bit mono = 200 bytes = 100 个采样；6 个采样仅 1 块。
    assert fake.calls == ["open", "prepare", "write"]
    assert len(player._active) == 1
    active = player._active[0]
    assert active.scaled == array.array("h", [500, -500, 1000, -1000, 2000, -2000]).tobytes()
    # 活跃期间底层 buffer/header 引用必须一直存在，且指针可安全读取。
    assert ctypes.string_at(active.header.lpData, active.header.dwBufferLength) == active.scaled
    assert active.header.dwFlags & tts_local.WHDR_DONE == 0
    # 未完成时不得 Unprepare。
    assert player.reap_done_buffers() == 0
    assert "unprepare" not in fake.calls

    # 完成标志出现后才释放并 Unprepare。
    active.header.dwFlags |= tts_local.WHDR_DONE
    assert player.reap_done_buffers() == 1
    assert player.active_buffers == 0
    assert fake.calls[-1] == "unprepare"

    # 多块切片与实时音量。
    player.set_volume(100)
    long_pcm = array.array("h", list(range(1, 301))).tobytes()
    player.enqueue(long_pcm, sample_rate=1000)
    writes = fake.calls.count("write")
    assert writes == 1 + 3  # 300 samples = 3 块（每块 100 samples）
    assert len(player._active) == 3
    assert [len(buf) for buf in fake.buffers[-2:]] == [200, 200]

    player.abort()
    assert fake.calls[-2:] == ["reset", "unprepare"] or "reset" in fake.calls
    assert player.active_buffers == 0
    assert all(
        header.dwFlags & tts_local.WHDR_PREPARED == 0
        for header in fake.headers
    )
    player.close()
    assert fake.calls[-2:] == ["reset", "unprepare"] or "close" in fake.calls
    assert fake.calls[-1] == "close"
    assert player.is_open is False

    failing = tts_local.WinMMWaveOutPlayer(FakeWaveOut(fail_open=True))
    with pytest.raises(tts_local.LocalTTSError, match="waveOutOpen 失败"):
        failing.open()


def test_winmm_player_wait_until_done_and_close() -> None:
    fake = FakeWaveOut()
    player = tts_local.WinMMWaveOutPlayer(fake, sample_rate=8000, volume=80)
    player.enqueue(array.array("h", [10, 20]).tobytes())
    assert player.wait_until_done(timeout=0.01) is False
    player._active[0].header.dwFlags |= tts_local.WHDR_DONE
    assert player.wait_until_done(timeout=0.1) is True
    assert "unprepare" in fake.calls
    assert player.wait_until_done(timeout=0.1, cancel_check=lambda: True) is False


class ImmediateDoneWaveOut(FakeWaveOut):
    def waveOutWrite(self, handle: int, header_ptr: Any, size: int) -> int:
        code = super().waveOutWrite(handle, header_ptr, size)
        header = header_ptr._obj
        header.dwFlags |= tts_local.WHDR_DONE
        return code


class TimedResetWaveOut(FakeWaveOut):
    def __init__(self) -> None:
        super().__init__()
        self.reset_at: float | None = None

    def waveOutReset(self, handle: int) -> int:
        self.reset_at = time.monotonic()
        return super().waveOutReset(handle)


def test_winmm_play_stream_single_open_and_continuous_chunks() -> None:
    fake = ImmediateDoneWaveOut()
    player = tts_local.WinMMWaveOutPlayer(
        fake, sample_rate=24000, volume=100, chunk_ms=100
    )
    first = array.array("h", [100, -100] * 2400).tobytes()
    second = array.array("h", [200, -200] * 1200).tobytes()

    def pcm_iter():
        yield first
        time.sleep(0.005)
        yield b""
        yield second

    assert player.play_stream(pcm_iter(), 24000, stop_event=threading.Event()) is True
    # 多个 chunk 连续喂入，只打开一次设备，不重建/关闭。
    assert fake.calls.count("open") == 1
    assert fake.calls.count("close") == 0
    tail_bytes = int(round(24000 * 40 / 1000.0)) * 2
    assert b"".join(fake.buffers) == first + second + bytes(tail_bytes)
    assert player.is_open is True
    # 音量仍按入队时实时生效。
    player.set_volume(50)
    assert player.play_stream(
        iter([first]), 24000, stop_event=threading.Event(), tail_silence_ms=0
    ) is True
    assert fake.calls.count("open") == 1
    assert fake.buffers[-1] == array.array(
        "h", [50, -50] * 2400
    ).tobytes()[: len(fake.buffers[-1])]
    player.close()
    assert fake.calls[-1] == "close"


def test_winmm_play_stream_stop_event_aborts_promptly() -> None:
    fake = TimedResetWaveOut()
    player = tts_local.WinMMWaveOutPlayer(
        fake, sample_rate=24000, volume=100, chunk_ms=100
    )
    stop = threading.Event()
    entered = threading.Event()

    def pcm_iter():
        yield b"\x01\x00" * 2400
        entered.set()
        while not stop.wait(5.0):
            yield b"\x02\x00" * 2400

    results: list[bool] = []
    thread = threading.Thread(
        target=lambda: results.append(
            player.play_stream(pcm_iter(), 24000, stop_event=stop)
        ),
        daemon=True,
    )
    thread.start()
    assert entered.wait(1.0)
    _wait_until(lambda: fake.calls.count("write") >= 1)
    stop_time = time.monotonic()
    stop.set()
    thread.join(1.0)
    assert thread.is_alive() is False
    assert results == [False]
    assert fake.reset_at is not None
    assert fake.reset_at - stop_time < 0.05
    assert "reset" in fake.calls
    # 已停止的 event 不会再打开设备。
    fake2 = FakeWaveOut()
    player2 = tts_local.WinMMWaveOutPlayer(fake2, sample_rate=24000)
    already = threading.Event()
    already.set()
    assert player2.play_stream(iter([b"\x01\x00"]), 24000, stop_event=already) is False
    assert fake2.calls == []


def test_winmm_play_stream_propagates_producer_error() -> None:
    fake = ImmediateDoneWaveOut()
    player = tts_local.WinMMWaveOutPlayer(fake, sample_rate=24000, volume=100)

    def broken():
        yield b"\x01\x00" * 10
        raise tts_local.LocalTTSError("生成中断")

    with pytest.raises(tts_local.LocalTTSError, match="生成中断"):
        player.play_stream(broken(), 24000, stop_event=threading.Event())
    assert "reset" in fake.calls


def test_winmm_play_stream_aligns_odd_chunks_and_appends_tail_silence() -> None:
    fake = ImmediateDoneWaveOut()
    player = tts_local.WinMMWaveOutPlayer(
        fake, sample_rate=24000, volume=100, chunk_ms=100
    )
    # 第一块 5 字节（奇数）、第二块 3 字节（奇数），拼接后是完整的
    # 4 个 int16 采样 [1, 2, 3, 4]；不能被逐块截断导致字节错位。
    chunks = [
        b"\x01\x00\x02\x00\x03",
        b"\x00\x04\x00",
    ]
    assert player.play_stream(
        iter(chunks), 24000, stop_event=threading.Event()
    ) is True
    expected_audio = array.array("h", [1, 2, 3, 4]).tobytes()
    tail_bytes = int(round(24000 * 40 / 1000.0)) * 2
    payload = b"".join(fake.buffers)
    assert payload == expected_audio + bytes(tail_bytes)
    assert payload.endswith(bytes(tail_bytes))
    player.close()


def test_winmm_play_stream_waits_for_all_headers_done() -> None:
    fake = FakeWaveOut()
    player = tts_local.WinMMWaveOutPlayer(
        fake, sample_rate=24000, volume=100, chunk_ms=100
    )
    results: list[bool] = []
    thread = threading.Thread(
        target=lambda: results.append(
            player.play_stream(
                iter([b"\x01\x00" * 10]),
                24000,
                stop_event=threading.Event(),
                tail_silence_ms=0,
            )
        ),
        daemon=True,
    )
    thread.start()
    _wait_until(lambda: fake.calls.count("write") >= 1)
    time.sleep(0.03)
    assert thread.is_alive() is True
    assert player.active_buffers == 1
    assert "unprepare" not in fake.calls
    for header in fake.headers:
        header.dwFlags |= tts_local.WHDR_DONE
    thread.join(1.0)
    assert thread.is_alive() is False
    assert results == [True]
    assert fake.calls.count("unprepare") >= 1
    assert player.active_buffers == 0
    player.close()


def test_winmm_abort_waits_for_done_before_unprepare() -> None:
    class SlowDoneResetWaveOut(FakeWaveOut):
        def __init__(self) -> None:
            super().__init__()
            self.done_set_at: float | None = None
            self.unprepare_at: float | None = None

        def waveOutReset(self, handle: int) -> int:
            self.calls.append("reset")
            return 0

        def waveOutUnprepareHeader(
            self, handle: int, header_ptr: Any, size: int
        ) -> int:
            self.unprepare_at = time.monotonic()
            return super().waveOutUnprepareHeader(handle, header_ptr, size)

    fake = SlowDoneResetWaveOut()
    player = tts_local.WinMMWaveOutPlayer(
        fake, sample_rate=24000, volume=100, chunk_ms=100
    )
    player.enqueue(b"\x01\x00" * 10, sample_rate=24000)
    assert player.active_buffers == 1

    def mark_done() -> None:
        time.sleep(0.025)
        for header in fake.headers:
            header.dwFlags |= tts_local.WHDR_DONE
        fake.done_set_at = time.monotonic()

    marker = threading.Thread(target=mark_done, daemon=True)
    marker.start()
    started = time.monotonic()
    player.abort()
    elapsed = time.monotonic() - started
    marker.join(1.0)
    assert fake.done_set_at is not None
    assert fake.unprepare_at is not None
    assert fake.unprepare_at >= fake.done_set_at - 0.002
    assert elapsed >= 0.015
    assert fake.calls.index("reset") < fake.calls.index("unprepare")
    assert player.active_buffers == 0
    player.close()


# ---------------------------------------------------------------------------
# ThoughtTTS 本地流式流水线
# ---------------------------------------------------------------------------


class FakeLocalPlayer:
    def __init__(self, *, manual: bool = False) -> None:
        self.manual = manual
        self.opened: list[int] = []
        self.enqueued: list[tuple[bytes, int | None]] = []
        self.aborted = 0
        self.closed = 0
        self._finished = threading.Event()
        self._released_once = False

    def open(self, sample_rate: int) -> None:
        self.opened.append(int(sample_rate))

    def enqueue(self, pcm: bytes, sample_rate: int | None = None) -> None:
        self.enqueued.append((bytes(pcm), sample_rate))

    def finish_one(self) -> None:
        self._finished.set()

    def wait_until_done(
        self,
        timeout: float | None = None,
        cancel_check: Any = None,
        poll_interval: float = 0.005,
    ) -> bool:
        if cancel_check is not None and cancel_check():
            return False
        if not self.manual:
            return True
        if self._finished.wait(timeout if timeout is not None else 0.05):
            self._finished.clear()
            return True
        return False

    def abort(self) -> None:
        self.aborted += 1
        self._finished.clear()

    def close(self) -> None:
        self.closed += 1


class FakeLocalBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.warmups = 0
        self.on_clause: Any = None
        self.fail = False

    def warmup(self) -> None:
        self.warmups += 1

    def synthesize_clause(self, clause: str) -> tuple[bytes, int, float]:
        self.calls.append(clause)
        if self.on_clause is not None:
            self.on_clause(clause)
        if self.fail:
            raise RuntimeError("local boom")
        return f"PCM:{clause}".encode("utf-8"), 44100, 1000.0

    def close(self) -> None:
        pass


class FakeSapiBackend:
    def __init__(self, *, pcm: bytes = b"PCM:sapi") -> None:
        self.pcm = pcm
        self.calls: list[str] = []
        self.spoken: list[str] = []

    def synthesize_clause(
        self, clause: str, *, cancel_check: Any = None
    ) -> tuple[bytes, int, float]:
        self.calls.append(clause)
        return self.pcm, 44100, 500.0

    def speak(self, text: str) -> bool:
        self.spoken.append(text)
        return True

    def close(self) -> None:
        pass


def test_local_streaming_first_clause_starts_before_later_clauses_finish(
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = FakeLocalBackend()
    player = FakeLocalPlayer()
    second_started = threading.Event()
    release_second = threading.Event()

    def on_clause(clause: str) -> None:
        if clause == "留红桃听同花。":
            second_started.set()
            assert release_second.wait(5.0)

    backend.on_clause = on_clause
    started = threading.Event()
    starts: list[tuple[Any, str, Any]] = []
    done: list[tuple[Any, str]] = []
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(
            enabled=True, engine="dafeiyu", fish_api_key=""
        ),
        local_backend=backend,
        local_player=player,
        on_playback_start=lambda token, text, duration_ms: (
            starts.append((token, text, duration_ms)),
            started.set(),
        ),
        on_playback_done=lambda token, reason: done.append((token, reason)),
    )
    try:
        tts.speak("先打Boss这张牌，留红桃听同花。", token="first")
        assert started.wait(2.0), "首分句没有立即触发开声回调"
        assert backend.calls[0] == "先打Boss这张牌，"
        assert second_started.wait(2.0)
        # 第二分句仍卡在合成中，但 on_playback_start 已经触发。
        assert starts and starts[0][0] == "first"
        assert starts[0][1] == "先打Boss这张牌，留红桃听同花。"
        assert starts[0][2] and starts[0][2] > 0
        assert done == []
        release_second.set()
        _wait_until(lambda: ("first", "completed") in done)
        assert player.enqueued[0][0] == "PCM:先打Boss这张牌，".encode("utf-8")
        assert player.enqueued[1][0] == "PCM:留红桃听同花。".encode("utf-8")
        assert all(sr == 44100 for _, sr in player.enqueued)
        err = capsys.readouterr().err
        assert re.search(
            r"\[thought_tts\] engine=dafeiyu chars=\d+ clauses=\d+ "
            r"ttfa=\d+ms synth_total=\d+ms status=started",
            err,
        )
        assert re.search(
            r"\[thought_tts\] engine=dafeiyu .* status=completed", err
        )
    finally:
        release_second.set()
        tts.close()


def test_interrupt_during_synthesis_aborts_following_clauses_with_superseded() -> None:
    backend = FakeLocalBackend()
    player = FakeLocalPlayer()
    second_started = threading.Event()
    release_second = threading.Event()

    def on_clause(clause: str) -> None:
        if clause == "留牌听第二句，":
            second_started.set()
            assert release_second.wait(5.0)

    backend.on_clause = on_clause
    started = threading.Event()
    done_events: list[tuple[Any, str]] = []
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(
            enabled=True, engine="dafeiyu", fish_api_key="", interrupt=True
        ),
        local_backend=backend,
        local_player=player,
        on_playback_start=lambda token, text, duration_ms: started.set(),
        on_playback_done=lambda token, reason: done_events.append((token, reason)),
    )
    try:
        tts.speak("先打红桃第一句，留牌听第二句，最后冲第三句。", token="old")
        assert started.wait(2.0)
        assert second_started.wait(2.0)
        before = time.monotonic()
        tts.speak("换新思路直接冲。", token="new")
        _wait_until(lambda: ("old", "superseded") in done_events, timeout=0.5)
        assert time.monotonic() - before < 0.5
        assert player.aborted >= 1
        release_second.set()
        _wait_until(lambda: ("new", "completed") in done_events)
        assert "最后冲第三句。" not in backend.calls
        assert "换新思路直接冲。" in backend.calls
        assert ("old", "completed") not in done_events
    finally:
        release_second.set()
        tts.close()


def test_non_interrupt_pre_synthesizes_next_sentence_seamlessly() -> None:
    backend = FakeLocalBackend()
    player = FakeLocalPlayer(manual=True)
    starts: list[tuple[Any, str]] = []
    done_events: list[tuple[Any, str]] = []
    first_started = threading.Event()
    second_started = threading.Event()
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(
            enabled=True, engine="dafeiyu", fish_api_key="", interrupt=False
        ),
        local_backend=backend,
        local_player=player,
        on_playback_start=lambda token, text, duration_ms: (
            starts.append((token, text)),
            first_started.set() if token == "t1" else second_started.set(),
        ),
        on_playback_done=lambda token, reason: done_events.append((token, reason)),
    )
    try:
        tts.speak("第一句先打红桃，第二句再补同花。", token="t1")
        assert first_started.wait(2.0)
        assert ("t1", "completed") not in done_events
        tts.speak("新思路改打顺子，留关键牌等。", token="t2")
        # 当前句仍在播放时，合成线程必须已经预合成 t2。
        _wait_until(
            lambda: "新思路改打顺子，" in backend.calls
            and "留关键牌等。" in backend.calls
        )
        synth_calls_before = len(backend.calls)
        assert ("t1", "completed") not in done_events
        player.finish_one()
        _wait_until(lambda: ("t1", "completed") in done_events)
        assert second_started.wait(0.5), "预合成后下一句应几乎立即开播"
        assert len(backend.calls) == synth_calls_before
        assert starts[1] == ("t2", "新思路改打顺子，留关键牌等。")
        assert any(
            pcm.startswith("PCM:新思路".encode("utf-8"))
            for pcm, _ in player.enqueued
        )
        player.finish_one()
        _wait_until(lambda: ("t2", "completed") in done_events)
    finally:
        tts.close()


def test_non_interrupt_speak_supersedes_queued_presynth_when_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        thought_tts.ThoughtTTS, "_ensure_threads_locked", lambda self: None
    )
    done: list[tuple[Any, str]] = []
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(
            enabled=True, engine="edge", fish_api_key="", interrupt=False
        ),
        on_playback_done=lambda token, reason: done.append((token, reason)),
    )
    try:
        stale = thought_tts._TTSJob(
            seq=1,
            stop_seq=tts._stop_seq,
            token="stale",
            display_text="旧的预合成句",
            speak_time=time.monotonic(),
            chars=6,
        )
        with tts._condition:
            tts._request_seq = 1
            tts._play_queue.append(
                thought_tts._PcmSegment(
                    job=stale,
                    index=0,
                    pcm=b"OLD",
                    sample_rate=44100,
                    duration_ms=100.0,
                )
            )
            assert tts._playing_job is None
            assert tts._synth_job is None
        tts.speak("最新一句", token="latest")
        assert stale.cancel_reason == "superseded"
        assert ("stale", "superseded") in done
        assert list(tts._play_queue) == []
        with tts._condition:
            assert tts._pending_job is not None
            assert tts._pending_job.token == "latest"
    finally:
        tts.close()


def test_explicit_onnx_routes_local_and_falls_back_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) 显式 ONNX 兼容入口仍走旧本地 backend，不隐式切换 edge。
    backend = FakeLocalBackend()
    player = FakeLocalPlayer()
    done: list[tuple[Any, str]] = []
    monkeypatch.setattr(
        thought_tts,
        "synthesize_edge",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("auto 优先本地时不应调用 edge")
        ),
    )
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=True, engine="onnx", fish_api_key=""),
        local_backend=backend,
        local_player=player,
        on_playback_done=lambda token, reason: done.append((token, reason)),
    )
    try:
        assert tts.resolved_engine == "onnx"
        tts.speak("自动路由测试。", token="auto-local")
        _wait_until(lambda: ("auto-local", "completed") in done)
        assert backend.calls == ["自动路由测试。"]
    finally:
        tts.close()

    # 2) 显式旧 ONNX 引擎失败不再隐式切云端/edge；仅记录错误回调。
    monkeypatch.setattr(thought_tts, "edge_tts", None)
    failing_backend = FakeLocalBackend()
    failing_backend.fail = True
    sapi = FakeSapiBackend()
    fallback_player = FakeLocalPlayer()
    fallback_done: list[tuple[Any, str]] = []
    fallback = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=True, engine="dafeiyu", fish_api_key=""),
        local_backend=failing_backend,
        local_player=fallback_player,
        sapi_backend=sapi,
        on_playback_done=lambda token, reason: fallback_done.append(
            (token, reason)
        ),
    )
    assert fallback.resolved_engine == "dafeiyu"
    try:
        fallback.speak("本地失败兜底。", token="auto-fallback")
        _wait_until(lambda: ("auto-fallback", "error") in fallback_done)
        assert failing_backend.calls == ["本地失败兜底。"]
        assert sapi.calls == []
        assert fallback_player.enqueued == []
    finally:
        fallback.close()


def test_auto_routes_feiyu_before_fish_and_sapi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tts_local, "is_dafeiyu_model_ready", lambda *a, **k: False)
    monkeypatch.setattr(
        tts_local, "cosyvoice_auto_available", lambda *a, **k: False
    )
    monkeypatch.setattr(
        tts_local, "cosyvoice_assets_ready", lambda *a, **k: False
    )
    monkeypatch.setattr(thought_tts, "edge_tts", SimpleNamespace())
    monkeypatch.setattr(
        thought_tts,
        "synthesize_edge",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("auto 已由 feiyu_http 成功时不应调用 edge")
        ),
    )
    monkeypatch.setattr(
        thought_tts,
        "synthesize_fish",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("auto 已由 feiyu_http 成功时不应调用 fish")
        ),
    )
    class FeiyuAdapter:
        def synthesize(self, text: str, *, cancel_check: Any = None) -> tuple[bytes, int, float]:
            return b"PCM:feiyu", 44100, 600.0

        def close(self) -> None:
            pass

    player = FakeLocalPlayer()
    done: list[tuple[Any, str]] = []
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(
            enabled=True,
            engine="auto",
            fish_api_key="fish-key",
            feiyu_api_url="http://127.0.0.1:9880",
        ),
        feiyu_backend=FeiyuAdapter(),
        local_player=player,
        on_playback_done=lambda token, reason: done.append((token, reason)),
    )
    try:
        assert tts.resolved_engine == "feiyu_http"
        assert tts._engine_candidates == ["feiyu_http", "fish", "sapi"]
        tts.speak("测试 HTTP 路由。", token="feiyu")
        _wait_until(lambda: ("feiyu", "completed") in done)
        assert any(pcm == b"PCM:feiyu" for pcm, _ in player.enqueued)
    finally:
        tts.close()


def test_warmup_nonblocking_and_thread_safe() -> None:
    backend = FakeLocalBackend()
    gate = threading.Event()
    entered = threading.Event()

    def warmup() -> None:
        backend.warmups += 1
        entered.set()
        assert gate.wait(2.0)

    backend.warmup = warmup  # type: ignore[method-assign]
    player = FakeLocalPlayer()
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(enabled=True, engine="dafeiyu", fish_api_key=""),
        local_backend=backend,
        local_player=player,
    )
    try:
        started = time.monotonic()
        tts.warmup()
        assert time.monotonic() - started < 0.1, "warmup() 不应阻塞调用线程"
        assert entered.wait(2.0)
        assert backend.warmups == 1
        tts.warmup()
        gate.set()
        _wait_until(lambda: backend.warmups == 1)
    finally:
        gate.set()
        tts.close()


def test_public_interrupt_api_roundtrip() -> None:
    tts = thought_tts.ThoughtTTS(
        thought_tts.TTSSettings(
            enabled=False, engine="edge", fish_api_key=""
        )
    )
    try:
        assert tts.is_interrupt_on_new() is False
        assert tts.set_interrupt_on_new(True) is True
        assert tts.is_interrupt_on_new() is True
        assert tts.set_interrupt_on_new(False) is False
    finally:
        tts.close()


def test_load_settings_engine_local_and_feiyu_env() -> None:
    defaults = thought_tts.load_settings({})
    assert defaults.engine == "auto"
    assert defaults.interrupt is False
    assert defaults.volume == 20
    assert defaults.local_threads is None
    assert defaults.local_speed == pytest.approx(1.15)
    assert defaults.model_dir == ""
    assert defaults.feiyu_api_url == ""
    assert defaults.feiyu_voice == "feiyu"
    assert defaults.feiyu_style == "cute"

    configured = thought_tts.load_settings(
        {
            "BALATRO_TTS_ENGINE": "local",
            "BALATRO_TTS_MODEL_DIR": "D:/models/feiyu",
            "BALATRO_LOCAL_TTS_THREADS": "6",
            "BALATRO_LOCAL_TTS_SPEED": "1.2",
            "BALATRO_FEIYU_API_URL": "http://127.0.0.1:9880",
            "BALATRO_FEIYU_API_KEY": "feiyu-key",
            "BALATRO_FEIYU_VOICE": "voice-x",
            "BALATRO_FEIYU_STYLE": "warm",
            "BALATRO_TTS_INTERRUPT": "0",
        }
    )
    assert configured.engine == "local"
    assert configured.model_dir == "D:/models/feiyu"
    assert configured.local_threads == 6
    assert configured.local_speed == pytest.approx(1.2)
    assert configured.feiyu_api_url == "http://127.0.0.1:9880"
    assert configured.feiyu_api_key == "feiyu-key"
    assert configured.feiyu_voice == "voice-x"
    assert configured.feiyu_style == "warm"
    assert configured.interrupt is False
