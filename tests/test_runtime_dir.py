from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import balatro_runtime
import feiyu_cosy_server
import thought_log
import thought_overlay
import tts_local


def _make_unwritable(path: Path) -> Path:
    """用一个普通文件占住目录位置，触发 mkdir/open 的 OSError。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("blocker", encoding="utf-8")
    return path


def test_runtime_dir_prefers_workspace_under_unwritable_localappdata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    bad_local = _make_unwritable(tmp_path / "bad_localappdata")
    monkeypatch.setenv("LOCALAPPDATA", str(bad_local))
    monkeypatch.setenv("APPDATA", str(bad_local))
    runtime = balatro_runtime.resolve_runtime_dir(repo)
    assert runtime == repo / ".balatro_runtime"
    assert (runtime / "tmp").is_dir()
    assert (runtime / "cache").is_dir()
    assert balatro_runtime.resolve_runtime_dir(repo) == runtime


def test_runtime_dir_falls_back_to_localappdata_when_workspace_unwritable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_unwritable(repo / ".balatro_runtime")
    local = tmp_path / "local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    runtime = balatro_runtime.resolve_runtime_dir(repo)
    assert runtime == local / "BalatroBot"
    assert (runtime / "tmp").is_dir()
    assert (runtime / "cache").is_dir()


def test_runtime_dir_falls_back_to_tempdir_when_both_unwritable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_unwritable(repo / ".balatro_runtime")
    bad_local = _make_unwritable(tmp_path / "bad_local")
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(bad_local))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr(
        balatro_runtime.tempfile, "gettempdir", lambda: str(temp_root)
    )
    runtime = balatro_runtime.resolve_runtime_dir(repo)
    assert runtime == temp_root / "BalatroBot"
    assert (runtime / "tmp").is_dir()
    assert (runtime / "cache").is_dir()


def test_configure_runtime_environment_paths_are_workspace_writable(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    env: dict[str, str] = {"TEMP": "C:/unwritable/temp", "TMP": "x"}
    info = balatro_runtime.configure_runtime_environment(env, repo_root=repo)
    runtime = repo / ".balatro_runtime"
    tmp_dir = runtime / "tmp"
    cache_dir = runtime / "cache"
    assert info["runtime_dir"] == str(runtime)
    assert env["TEMP"] == env["TMP"] == env["TMPDIR"] == str(tmp_dir)
    assert Path(env["TORCH_HOME"]) == cache_dir / "torch"
    assert Path(env["TORCHINDUCTOR_CACHE_DIR"]) == cache_dir / "torchinductor"
    assert Path(env["HF_HOME"]) == cache_dir / "huggingface"
    assert Path(env["HUGGINGFACE_HUB_CACHE"]) == cache_dir / "huggingface" / "hub"
    assert Path(env["MODELSCOPE_CACHE"]) == cache_dir / "modelscope"
    assert Path(env["XDG_CACHE_HOME"]) == cache_dir
    for key in (
        "TEMP",
        "TMP",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "MODELSCOPE_CACHE",
        "XDG_CACHE_HOME",
    ):
        assert Path(env[key]).is_dir()


def test_thought_log_overlay_log_path_uses_runtime_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(
        thought_log, "resolve_runtime_dir", lambda *a, **k: runtime
    )
    monkeypatch.setattr(thought_log, "_OVERLAY_LOG_HANDLES", [])
    log_path = thought_log.overlay_log_path()
    assert log_path == runtime / "thought_overlay.log"
    handle = thought_log._open_overlay_stderr()
    try:
        assert handle is not os.devnull
        assert log_path.exists()
        handle.write(b"runtime-overlay-probe\n")
        handle.flush()
    finally:
        handle.close()
        thought_log._OVERLAY_LOG_HANDLES.clear()
    assert b"runtime-overlay-probe" in log_path.read_bytes()


def test_tts_local_cosy_log_path_and_open_log_use_runtime_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(
        tts_local, "resolve_runtime_dir", lambda *a, **k: runtime
    )
    monkeypatch.setattr(tts_local, "_COSY_SERVER_LOG_HANDLES", [])
    assert tts_local.cosyvoice_log_path() == runtime / "feiyu_cosy_server.log"
    handle = tts_local._open_cosyvoice_server_log()
    try:
        assert handle is not None
        handle.write(b"cosy-runtime-log-probe\n")
        handle.flush()
    finally:
        handle.close()
        tts_local._COSY_SERVER_LOG_HANDLES.clear()
    assert (runtime / "feiyu_cosy_server.log").read_bytes().endswith(
        b"cosy-runtime-log-probe\n"
    )


def test_tts_local_open_cosy_log_falls_back_when_requested_unwritable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    blocker = _make_unwritable(tmp_path / "not_a_dir")
    monkeypatch.setattr(
        tts_local, "resolve_runtime_dir", lambda *a, **k: runtime
    )
    monkeypatch.setattr(tts_local, "_COSY_SERVER_LOG_HANDLES", [])
    handle = tts_local._open_cosyvoice_server_log(blocker / "cosy.log")
    try:
        assert handle is not os.devnull
        assert (runtime / "feiyu_cosy_server.log").exists()
        assert tts_local._last_cosy_server_log_path == (
            runtime / "feiyu_cosy_server.log"
        )
    finally:
        handle.close()
        tts_local._COSY_SERVER_LOG_HANDLES.clear()


def test_tts_local_open_cosy_log_falls_back_devnull_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = _make_unwritable(tmp_path / "blocked_dir")
    monkeypatch.setattr(
        tts_local, "cosyvoice_log_path", lambda: blocker / "cosy.log"
    )
    monkeypatch.setattr(
        tts_local,
        "_append_cosy_log_file",
        lambda path: None,
    )
    handle = tts_local._open_cosyvoice_server_log(blocker / "explicit.log")
    assert handle is subprocess.DEVNULL


def test_tts_local_launch_server_injects_runtime_env_and_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BALATRO_COSY_LOCK_PATH", raising=False)
    launches: list[dict[str, Any]] = []

    class FakeProcess:
        def poll(self) -> None:
            return None

    def fake_popen(args: Any, **kwargs: Any) -> Any:
        launches.append({"args": list(args), **kwargs})
        return FakeProcess()

    backend = tts_local.CosyVoiceLocalBackend(
        url="http://127.0.0.1:19000",
        project_root=tmp_path,
        log_path=tmp_path / "cosy.log",
        popen=fake_popen,
    )
    monkeypatch.setattr(backend, "is_local_assets_ready", lambda: True)
    monkeypatch.setattr(tts_local, "_COSY_SERVER_LOG_HANDLES", [])
    try:
        backend._launch_server()
        assert len(launches) == 1
        env = launches[0]["env"]
        runtime = tmp_path / ".balatro_runtime"
        assert Path(env["TEMP"]) == runtime / "tmp"
        assert Path(env["TMP"]) == runtime / "tmp"
        assert Path(env["TORCH_HOME"]) == runtime / "cache" / "torch"
        assert Path(env["TORCHINDUCTOR_CACHE_DIR"]) == (
            runtime / "cache" / "torchinductor"
        )
        assert Path(env["HF_HOME"]) == runtime / "cache" / "huggingface"
        assert Path(env["HUGGINGFACE_HUB_CACHE"]) == (
            runtime / "cache" / "huggingface" / "hub"
        )
        assert Path(env["MODELSCOPE_CACHE"]) == runtime / "cache" / "modelscope"
        assert env["BALATRO_COSY_LOCK_PATH"] == str(
            runtime / "feiyu_cosy_server.lock"
        )
        assert (runtime / "tmp").is_dir()
        assert (runtime / "cache").is_dir()
    finally:
        for handle in tts_local._COSY_SERVER_LOG_HANDLES:
            try:
                handle.close()
            except Exception:
                pass
        tts_local._COSY_SERVER_LOG_HANDLES.clear()

    # 外部显式指定的锁路径必须保留。
    monkeypatch.setenv("BALATRO_COSY_LOCK_PATH", str(tmp_path / "custom.lock"))
    backend2 = tts_local.CosyVoiceLocalBackend(
        url="http://127.0.0.1:19000",
        project_root=tmp_path,
        log_path=tmp_path / "cosy.log",
        popen=fake_popen,
    )
    monkeypatch.setattr(backend2, "is_local_assets_ready", lambda: True)
    try:
        backend2._launch_server()
        assert launches[-1]["env"]["BALATRO_COSY_LOCK_PATH"] == str(
            tmp_path / "custom.lock"
        )
    finally:
        for handle in tts_local._COSY_SERVER_LOG_HANDLES:
            try:
                handle.close()
            except Exception:
                pass
        tts_local._COSY_SERVER_LOG_HANDLES.clear()


def test_sapi_prepare_runtime_temp_redirects_temp_and_gen_py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_dir = tmp_path / "runtime" / "tmp"
    monkeypatch.setattr(tts_local, "runtime_tmp_dir", lambda *a, **k: tmp_dir)
    monkeypatch.setenv("TEMP", str(tmp_path / "bad_temp"))
    monkeypatch.setenv("TMP", str(tmp_path / "bad_temp"))
    result = tts_local.SapiFallbackBackend._prepare_runtime_temp()
    assert result == tmp_dir
    assert tmp_dir.is_dir()
    assert os.environ["TEMP"] == str(tmp_dir)
    assert os.environ["TMP"] == str(tmp_dir)
    try:
        import win32com  # type: ignore[import-not-found]

        assert Path(win32com.__gen_path__) == tmp_dir / "gen_py"
        assert (tmp_dir / "gen_py").is_dir()
    except ImportError:
        pass


def test_single_instance_lock_falls_back_when_requested_path_unwritable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(
        feiyu_cosy_server,
        "resolve_runtime_dir",
        lambda *a, **k: runtime,
    )
    blocker = _make_unwritable(tmp_path / "not_a_dir")
    requested = blocker / "feiyu_cosy_server.lock"
    lock = feiyu_cosy_server.SingleInstanceLock(requested)
    assert lock.acquire() is True
    try:
        assert lock.fallback_used is True
        assert lock.path == runtime / "feiyu_cosy_server.lock"
        assert lock.path.exists()
        second = feiyu_cosy_server.SingleInstanceLock(requested)
        assert second.acquire() is False
    finally:
        lock.release()
    again = feiyu_cosy_server.SingleInstanceLock(requested)
    assert again.acquire() is True
    again.release()


def test_feiyu_lock_path_uses_runtime_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(
        feiyu_cosy_server,
        "resolve_runtime_dir",
        lambda *a, **k: runtime,
    )
    monkeypatch.delenv("BALATRO_COSY_LOCK_PATH", raising=False)
    assert feiyu_cosy_server._lock_path() == runtime / "feiyu_cosy_server.lock"
    monkeypatch.setenv("BALATRO_COSY_LOCK_PATH", str(tmp_path / "custom.lock"))
    assert feiyu_cosy_server._lock_path() == tmp_path / "custom.lock"


def test_server_runtime_env_configured_before_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(feiyu_cosy_server, "PROJECT_ROOT", tmp_path)
    env = {"TEMP": str(tmp_path / "blocked_temp")}
    info = feiyu_cosy_server.configure_server_runtime_environment(env)
    runtime = tmp_path / ".balatro_runtime"
    assert info["runtime_dir"] == str(runtime)
    assert env["TEMP"] == str(runtime / "tmp")
    assert Path(env["TORCH_HOME"]) == runtime / "cache" / "torch"
    assert Path(env["HF_HOME"]) == runtime / "cache" / "huggingface"
    assert Path(env["MODELSCOPE_CACHE"]) == runtime / "cache" / "modelscope"
    assert (runtime / "tmp").is_dir()
    assert (runtime / "cache").is_dir()


def test_overlay_state_path_uses_runtime_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(
        thought_overlay, "resolve_runtime_dir", lambda *a, **k: runtime
    )
    assert thought_overlay.overlay_state_path() == (
        runtime / "thought_overlay_state.json"
    )


def test_overlay_install_runtime_logging_and_warmup_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(
        thought_overlay, "resolve_runtime_dir", lambda *a, **k: runtime
    )
    monkeypatch.setattr(
        thought_overlay,
        "configure_runtime_environment",
        lambda *a, **k: {},
    )
    old_stderr = sys.stderr
    saved = thought_overlay.install_overlay_runtime_logging()
    try:
        assert saved is not None
        print("[thought_overlay] startup probe", file=sys.stderr, flush=True)
        warmups: list[int] = []
        tts = SimpleNamespace(
            warmup=lambda: warmups.append(1),
            settings=SimpleNamespace(engine="auto"),
            enabled=True,
            resolved_engine="cosyvoice",
        )
        fake_overlay = SimpleNamespace(
            _tts=tts,
            log_path=tmp_path / "live_thoughts.jsonl",
        )
        thought_overlay.ThoughtOverlay._start_tts_warmup(fake_overlay)
        assert warmups == [1]
    finally:
        thought_overlay.restore_overlay_runtime_logging(saved)
    assert sys.stderr is old_stderr
    log_path = runtime / "thought_overlay.log"
    text = log_path.read_text(encoding="utf-8")
    assert "[thought_overlay] startup probe" in text
    assert "TTS warmup requested enabled=True engine=cosyvoice" in text
