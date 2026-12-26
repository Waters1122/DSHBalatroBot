"""可写运行时目录解析：适配 DSH 低完整性（Low Integrity）沙盒。

低完整性 MCP / 悬浮框 / 子进程只能写工作区（带 Low Mandatory Label），
无法写 ``%LOCALAPPDATA%`` 或 ``%TEMP%``。本模块统一优先使用工作区
``<repo>/.balatro_runtime``，并依次回退 ``%LOCALAPPDATA%\\BalatroBot``
与 ``<tempdir>\\BalatroBot``。仅依赖标准库。
"""

from __future__ import annotations

import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Mapping, MutableMapping


REPO_ROOT = Path(__file__).resolve().parent
RUNTIME_DIR_NAME = ".balatro_runtime"
TEMP_DIR_NAME = "tmp"
CACHE_DIR_NAME = "cache"


def _probe_writable_dir(path: Path) -> bool:
    """实际创建目录并写入/删除探针文件，确认当前沙盒真的可写。"""

    probe: Path | None = None
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / (
            f".write_probe_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex}"
        )
        with probe.open("wb") as handle:
            handle.write(b"ok")
            handle.flush()
        probe.unlink()
        return True
    except OSError:
        if probe is not None:
            try:
                probe.unlink(missing_ok=True)
            except OSError:
                pass
        return False


# 兼容旧测试/外部调用的名字。
is_writable_dir = _probe_writable_dir


def runtime_dir_candidates(
    repo_root: str | os.PathLike[str] | None = None,
) -> list[Path]:
    root = Path(repo_root).expanduser() if repo_root is not None else REPO_ROOT
    candidates: list[Path] = [root / RUNTIME_DIR_NAME]
    local_base = (
        os.environ.get("LOCALAPPDATA", "").strip()
        or os.environ.get("APPDATA", "").strip()
    )
    if local_base:
        candidates.append(Path(local_base) / "BalatroBot")
    elif os.name == "nt":
        try:
            candidates.append(
                Path.home() / "AppData" / "Local" / "BalatroBot"
            )
        except Exception:  # noqa: BLE001
            pass
    try:
        candidates.append(Path(tempfile.gettempdir()) / "BalatroBot")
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


def resolve_runtime_dir(
    repo_root: str | os.PathLike[str] | None = None,
) -> Path:
    """返回第一个实际可写的运行时目录。

    优先级：``<repo>/.balatro_runtime`` → ``%LOCALAPPDATA%\\BalatroBot``
    → ``<tempdir>/BalatroBot``。若全部探测失败仍返回最后一个候选，
    由调用方按需降级处理，不在解析阶段崩溃。
    """

    candidates = runtime_dir_candidates(repo_root)
    chosen = candidates[-1]
    for candidate in candidates:
        if _probe_writable_dir(candidate):
            chosen = candidate
            break
    for name in (TEMP_DIR_NAME, CACHE_DIR_NAME):
        try:
            (chosen / name).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    return chosen


def runtime_tmp_dir(
    runtime_dir: str | os.PathLike[str] | None = None,
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> Path:
    base = Path(runtime_dir) if runtime_dir is not None else resolve_runtime_dir(repo_root)
    target = base / TEMP_DIR_NAME
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return target


def runtime_cache_dir(
    runtime_dir: str | os.PathLike[str] | None = None,
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> Path:
    base = Path(runtime_dir) if runtime_dir is not None else resolve_runtime_dir(repo_root)
    target = base / CACHE_DIR_NAME
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return target


def runtime_log_path(
    filename: str,
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> Path:
    return resolve_runtime_dir(repo_root) / filename


def configure_runtime_environment(
    environ: MutableMapping[str, str] | None = None,
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, str]:
    """把 TEMP/TMP 与各类缓存目录强制指向工作区可写运行时目录。"""

    env: MutableMapping[str, str] = os.environ if environ is None else environ
    runtime_dir = resolve_runtime_dir(repo_root)
    tmp_dir = runtime_tmp_dir(runtime_dir)
    cache_dir = runtime_cache_dir(runtime_dir)
    torch_home = cache_dir / "torch"
    inductor_dir = cache_dir / "torchinductor"
    hf_home = cache_dir / "huggingface"
    hf_hub = hf_home / "hub"
    modelscope_dir = cache_dir / "modelscope"
    for directory in (
        tmp_dir,
        cache_dir,
        torch_home,
        inductor_dir,
        hf_home,
        hf_hub,
        modelscope_dir,
    ):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    values = {
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "TORCH_HOME": str(torch_home),
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_dir),
        "HF_HOME": str(hf_home),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub),
        "MODELSCOPE_CACHE": str(modelscope_dir),
        "XDG_CACHE_HOME": str(cache_dir),
    }
    env.update(values)
    return {
        "runtime_dir": str(runtime_dir),
        "tmp_dir": str(tmp_dir),
        "cache_dir": str(cache_dir),
        **values,
    }


__all__ = [
    "CACHE_DIR_NAME",
    "REPO_ROOT",
    "RUNTIME_DIR_NAME",
    "TEMP_DIR_NAME",
    "configure_runtime_environment",
    "is_writable_dir",
    "resolve_runtime_dir",
    "runtime_cache_dir",
    "runtime_dir_candidates",
    "runtime_log_path",
    "runtime_tmp_dir",
]
