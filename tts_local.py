"""本地低延迟 TTS 支持：大肥鱼 ONNX、Feiyu HTTP、WinMM waveOut 与 SAPI 兜底。

本模块不依赖项目内其他模块，可独立用 ``python tts_local.py --verify``、
``--download``、``--bench``、``--sample`` 调用。模型默认位于
``%LOCALAPPDATA%\\BalatroBot\\models\\digitallife-dafeiyu-voice``。
"""

from __future__ import annotations

import argparse
import array
import ctypes
import hashlib
import io
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import quote

from balatro_runtime import (
    configure_runtime_environment,
    is_writable_dir,
    resolve_runtime_dir,
    runtime_tmp_dir,
)
from balatro_zh_names import EN_CARD_NAME_TO_ZH

try:  # pragma: no cover - 缺少可选依赖时延迟到实际使用时再报错
    import httpx
except Exception:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

try:  # pragma: no cover - 本地 TTS 是可选依赖
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:  # pragma: no cover - 本地 TTS 是可选依赖
    import sherpa_onnx
except Exception:  # pragma: no cover
    sherpa_onnx = None  # type: ignore[assignment]

try:
    from ctypes import wintypes
except Exception:  # pragma: no cover - 非 Windows 兜底
    wintypes = None  # type: ignore[assignment]


class LocalTTSError(RuntimeError):
    """本地/HTTP 本地 TTS 后端错误。"""


class LocalTTSCancelled(LocalTTSError):
    """调用方取消当前合成。"""


MODEL_DIR_ENV = "BALATRO_TTS_MODEL_DIR"
LOCAL_THREADS_ENV = "BALATRO_LOCAL_TTS_THREADS"
LOCAL_SPEED_ENV = "BALATRO_LOCAL_TTS_SPEED"
MANIFEST_FILENAME = "DaFeiYuVoice.json"
CORE_MODEL_FILES = (
    "model.onnx",
    "tokens.txt",
    "lexicon.txt",
    "phone.fst",
    "date.fst",
    "number.fst",
)
RULE_FST_ORDER = ("phone.fst", "date.fst", "number.fst")
DEFAULT_LOCAL_SPEED = 1.15
DEFAULT_LOCAL_SAMPLE_RATE = 44100
COSYVOICE_SAMPLE_RATE = 24000
COSYVOICE_DEFAULT_URL = "http://127.0.0.1:18923"
COSYVOICE_SERVER_LOG_MAX_BYTES = 512 * 1024
COSYVOICE_BACKEND_SPEED = 1.1
_COSY_SERVER_LOG_HANDLES: list[Any] = []

HF_RESOLVE_BASE = (
    "https://huggingface.co/yxengram/digitallife-dafeiyu-voice/resolve/main/"
)
HF_MIRROR_BASE = (
    "https://hf-mirror.com/yxengram/digitallife-dafeiyu-voice/resolve/main/"
)


def _log(message: str) -> None:
    line = f"[tts_local] {message}"
    stream = sys.stderr
    if stream is not None:
        try:
            print(line, file=stream, flush=True)
            return
        except Exception:
            pass
    try:
        with (resolve_runtime_dir() / "tts_local.log").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(line + "\n")
    except Exception:
        pass


def cosyvoice_log_path() -> Path:
    return resolve_runtime_dir() / "feiyu_cosy_server.log"


_last_cosy_server_log_path: Path | None = None


def _append_cosy_log_file(path: Path) -> Any | None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > COSYVOICE_SERVER_LOG_MAX_BYTES:
            try:
                path.unlink()
            except OSError:
                pass
        stream = path.open("ab")
        _COSY_SERVER_LOG_HANDLES.append(stream)
        return stream
    except Exception:
        return None


def _open_cosyvoice_server_log(log_path: str | os.PathLike[str] | None = None) -> Any:
    global _last_cosy_server_log_path
    candidates: list[Path] = []
    if log_path:
        candidates.append(Path(log_path).expanduser())
    try:
        candidates.append(cosyvoice_log_path())
    except Exception:
        pass
    try:
        local_base = os.environ.get("LOCALAPPDATA", "").strip()
        if local_base:
            candidates.append(
                Path(local_base) / "BalatroBot" / "feiyu_cosy_server.log"
            )
    except Exception:
        pass
    try:
        candidates.append(
            Path(tempfile.gettempdir()) / "BalatroBot" / "feiyu_cosy_server.log"
        )
    except Exception:
        pass
    seen: set[str] = set()
    errors: list[str] = []
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        stream = _append_cosy_log_file(candidate)
        if stream is not None:
            _last_cosy_server_log_path = candidate
            if candidate != candidates[0]:
                _log(f"CosyVoice 服务日志回退写入：{candidate}")
            return stream
        errors.append(str(candidate))
    _log(
        "打开 CosyVoice 服务日志失败，回退 DEVNULL："
        + "; ".join(errors[:3])
    )
    return subprocess.DEVNULL


def _cosyvoice_default_url() -> str:
    explicit = os.environ.get("BALATRO_COSY_URL", "").strip()
    if explicit:
        return explicit.rstrip("/")
    host = os.environ.get("BALATRO_COSY_HOST", "127.0.0.1").strip() or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    raw_port = os.environ.get("BALATRO_COSY_PORT", "18923").strip()
    try:
        port = int(raw_port)
        if not (1 <= port <= 65535):
            raise ValueError
    except ValueError:
        port = 18923
    return f"http://{host}:{port}"


def cosyvoice_assets_ready(project_root: str | os.PathLike[str] | None = None) -> bool:
    root = Path(project_root).expanduser() if project_root else Path(__file__).resolve().parent
    feiyu_root = root / "feiyu_cosyvoice"
    python_exe = feiyu_root / ".venv" / "Scripts" / "python.exe"
    model_dir = feiyu_root / "model"
    server_script = root / "feiyu_cosy_server.py"
    try:
        return (
            python_exe.is_file()
            and server_script.is_file()
            and model_dir.is_dir()
            and (model_dir / "manifest.json").is_file()
        )
    except OSError:
        return False


def cosyvoice_auto_available(project_root: str | os.PathLike[str] | None = None) -> bool:
    return bool(os.environ.get("BALATRO_COSY_URL", "").strip()) or cosyvoice_assets_ready(project_root)


def _local_appdata_dir() -> Path:
    raw = os.environ.get("LOCALAPPDATA", "").strip()
    if raw:
        return Path(raw)
    if os.name == "nt":
        return Path.home() / "AppData" / "Local"
    return Path.home() / ".local" / "share"


def model_dir_path(model_dir: str | os.PathLike[str] | None = None) -> Path:
    """解析大肥鱼模型目录；``BALATRO_TTS_MODEL_DIR`` 优先。"""

    if model_dir is not None and str(model_dir).strip():
        return Path(model_dir).expanduser()
    raw = os.environ.get(MODEL_DIR_ENV, "").strip()
    if raw:
        return Path(raw).expanduser()
    return _local_appdata_dir() / "BalatroBot" / "models" / "digitallife-dafeiyu-voice"


def is_dafeiyu_model_ready(
    model_dir: str | os.PathLike[str] | None = None,
) -> bool:
    root = model_dir_path(model_dir)
    try:
        return all((root / name).is_file() for name in CORE_MODEL_FILES)
    except OSError:
        return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_dafeiyu_model_details(
    model_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    root = model_dir_path(model_dir)
    report: dict[str, Any] = {
        "model_dir": str(root),
        "manifest": str(root / MANIFEST_FILENAME),
        "ok": False,
        "files": [],
        "errors": [],
    }
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        report["errors"].append(f"缺少清单 {MANIFEST_FILENAME}")
        return report
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        report["errors"].append(f"无法解析清单：{exc}")
        return report
    entries = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        report["errors"].append("清单缺少 files 数组")
        return report
    all_ok = True
    for item in entries:
        if not isinstance(item, dict):
            report["errors"].append(f"非法清单条目：{item!r}")
            all_ok = False
            continue
        rel = str(item.get("path") or "")
        if not rel or rel in {".", ".."} or "/" in rel or "\\" in rel:
            report["errors"].append(f"非法文件路径：{rel!r}")
            all_ok = False
            continue
        expected_size = item.get("size")
        expected_sha = str(item.get("sha256") or "").lower()
        entry: dict[str, Any] = {
            "path": rel,
            "expected_size": expected_size,
            "expected_sha256": expected_sha,
            "exists": False,
            "actual_size": None,
            "actual_sha256": None,
            "size_ok": False,
            "sha_ok": False,
        }
        target = root / rel
        try:
            if not target.is_file():
                report["errors"].append(f"缺少文件 {rel}")
                entry["error"] = "missing"
            else:
                entry["exists"] = True
                size = target.stat().st_size
                entry["actual_size"] = size
                entry["size_ok"] = isinstance(expected_size, int) and size == expected_size
                if not entry["size_ok"]:
                    report["errors"].append(f"{rel} 字节数不匹配")
                actual_sha = _sha256_file(target)
                entry["actual_sha256"] = actual_sha
                entry["sha_ok"] = bool(expected_sha) and actual_sha == expected_sha
                if not entry["sha_ok"]:
                    report["errors"].append(f"{rel} SHA-256 不匹配")
                if not (entry["size_ok"] and entry["sha_ok"]):
                    all_ok = False
        except OSError as exc:
            report["errors"].append(f"校验 {rel} 失败：{exc}")
            all_ok = False
        report["files"].append(entry)
    report["ok"] = all_ok and not report["errors"]
    return report


def verify_dafeiyu_model(
    model_dir: str | os.PathLike[str] | None = None,
) -> bool:
    return bool(verify_dafeiyu_model_details(model_dir)["ok"])


def _download_file(
    client: Any,
    filename: str,
    target: Path,
    *,
    bases: tuple[str, ...] = (HF_RESOLVE_BASE, HF_MIRROR_BASE),
) -> bool:
    for base in bases:
        url = base + filename
        tmp = target.with_name(target.name + ".part")
        try:
            with client.stream("GET", url) as response:
                status = int(getattr(response, "status_code", 0) or 0)
                if status != 200:
                    _log(f"下载 {filename} 返回 HTTP {status}：{url}")
                    continue
                with tmp.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            os.replace(tmp, target)
            return True
        except Exception as exc:  # noqa: BLE001
            _log(f"下载 {filename} 失败（{url}）：{exc}")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return False


def download_dafeiyu_model(
    model_dir: str | os.PathLike[str] | None = None,
) -> bool:
    """下载清单与缺失/损坏的运行时文件，并最终做全量 SHA-256 校验。"""

    if httpx is None:
        _log("缺少 httpx，无法下载大肥鱼模型")
        return False
    root = model_dir_path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / MANIFEST_FILENAME
    timeout = httpx.Timeout(180.0, connect=15.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        manifest_bytes: bytes | None = None
        for base in (HF_RESOLVE_BASE, HF_MIRROR_BASE):
            try:
                response = client.get(base + MANIFEST_FILENAME)
                if int(getattr(response, "status_code", 0) or 0) == 200:
                    manifest_bytes = bytes(response.content)
                    break
            except Exception as exc:  # noqa: BLE001
                _log(f"下载清单失败（{base}）：{exc}")
        if manifest_bytes is None:
            _log("无法下载 DaFeiYuVoice.json")
            return False
        manifest_path.write_bytes(manifest_bytes)
        try:
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            entries = manifest["files"]
        except Exception as exc:  # noqa: BLE001
            _log(f"清单解析失败：{exc}")
            return False
        for item in entries:
            rel = str(item.get("path") or "")
            if not rel or "/" in rel or "\\" in rel or rel in {".", ".."}:
                _log(f"拒绝非法路径：{rel!r}")
                return False
            target = root / rel
            expected_size = item.get("size")
            expected_sha = str(item.get("sha256") or "").lower()
            if target.is_file():
                try:
                    if (
                        target.stat().st_size == expected_size
                        and _sha256_file(target) == expected_sha
                    ):
                        continue
                except OSError:
                    pass
            _log(f"下载 {rel} ...")
            if not _download_file(client, rel, target):
                return False
    return verify_dafeiyu_model(root)


# ---------------------------------------------------------------------------
# 文本规范化与分句
# ---------------------------------------------------------------------------

_TERM_TRANSLATIONS: dict[str, str] = {
    "Small Blind": "小盲",
    "Big Blind": "大盲",
    "Full House": "葫芦",
    "High Card": "高牌",
    "Two Pair": "两对",
    "Holographic": "全息",
    "Polychrome": "多彩",
    "Blueprint": "蓝图",
    "Brainstorm": "头脑风暴",
    "Spectral": "幻灵",
    "Straight": "顺子",
    "Voucher": "优惠券",
    "Discard": "弃牌",
    "Endless": "无尽",
    "Reroll": "刷新",
    "Negative": "负片",
    "Ante": "底注",
    "Blind": "盲注",
    "Joker": "小丑",
    "Tarot": "塔罗",
    "Planet": "星球",
    "Holo": "全息",
    "Skip": "跳过",
    "Shop": "商店",
    "Hand": "手牌",
    "Flush": "同花",
    "Pair": "对子",
    "Glass": "玻璃",
    "Steel": "钢铁",
    "Gold": "黄金",
    "Lucky": "幸运",
    "Foil": "闪箔",
    "Round": "回合",
    "Chips": "筹码",
    "Mult": "倍率",
}


def _term_pattern(term: str) -> re.Pattern[str]:
    body = r"\s+".join(re.escape(part) for part in term.split())
    return re.compile(
        rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


_TERM_PATTERNS = tuple(
    (_term_pattern(term), replacement)
    for term, replacement in sorted(
        _TERM_TRANSLATIONS.items(),
        key=lambda item: (-len(item[0]), item[0]),
    )
)


def _card_name_pattern(name: str) -> re.Pattern[str]:
    """为官方英文牌名构造词边界正则；兼容中英文弯直撇号与多个空格。"""

    parts: list[str] = []
    for part in name.split():
        escaped = re.escape(part)
        if "'" in part:
            escaped = escaped.replace("\\'", "'").replace("'", "['’]")
        parts.append(escaped)
    body = r"\s+".join(parts)
    return re.compile(
        rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


# 官方具体牌名英文 → 官方简体中文名的 TTS 兜底；按长度降序且使用词边界，
# 避免误伤 Boss/DNA/Tag/Buff/Debuff/Reroll/Steel/Glass/J/Q/K/A 与数字。
_CARD_NAME_PATTERNS = tuple(
    (_card_name_pattern(name), replacement)
    for name, replacement in sorted(
        EN_CARD_NAME_TO_ZH.items(),
        key=lambda item: (-len(item[0]), item[0]),
    )
)
_MULTIPLIER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[xX×]\s*(\d+(?:\.\d+)?)"
)
_PLUS_RE = re.compile(
    r"(?<![A-Za-z0-9_])[+＋]\s*(\d+(?:\.\d+)?)"
)
_MINUS_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-－]\s*(\d+(?:\.\d+)?)"
)
_DOLLAR_RE = re.compile(r"[$＄]\s*(\d+(?:\.\d+)?)")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_balatro_speech(
    text: str, translate_terms: bool = False
) -> str:
    """把思路转成更适合中文 TTS 朗读的文本（不用于界面显示）。

    默认 ``translate_terms=False``：面向原生中英双语的 CosyVoice/wetext，
    游戏通用英文（Boss、Ante、Tag、Reroll、Steel、Glass、DNA、Flush 等）
    与阿拉伯数字原样保留直念；但具体小丑/消耗牌/Boss 的官方英文专有名词
    会先按 ``EN_CARD_NAME_TO_ZH`` 自动替换成游戏官方简体中文名（如
    ``Hanging Chad``→``未断选票``、``Mime``→``哑剧演员``），避免模型偶发
    英文牌名被直接念出。同时把 ``$5``/``X3``/``+10``/``-2`` 等符号
    口语化，避免 wetext 读成“五美元/艾克斯三/正十/负二”。
    仅旧版显式 ONNX（``translate_terms=True``）继续套用英中术语词表。
    """

    if not isinstance(text, str):
        return ""
    result = text
    result = _DOLLAR_RE.sub(r"\1块", result)
    result = _MULTIPLIER_RE.sub(r"乘\1", result)
    result = _PLUS_RE.sub(r"加\1", result)
    result = _MINUS_RE.sub(r"减\1", result)
    for pattern, replacement in _CARD_NAME_PATTERNS:
        result = pattern.sub(replacement, result)
    if translate_terms:
        for pattern, replacement in _TERM_PATTERNS:
            result = pattern.sub(replacement, result)
    return _WHITESPACE_RE.sub(" ", result).strip()


_CLAUSE_DELIMITERS = "。！？；!?;，,、：:"
_DELIMITER_CLASS = re.escape(_CLAUSE_DELIMITERS)
_CLAUSE_SPLIT_RE = re.compile(
    rf"[^{_DELIMITER_CLASS}]+[{_DELIMITER_CLASS}]*|[{_DELIMITER_CLASS}]+"
)
_PUNCT_OR_SPACE_RE = re.compile(rf"[\s{_DELIMITER_CLASS}]+")


def _visible_len(text: str) -> int:
    return len(_PUNCT_OR_SPACE_RE.sub("", text))


def _is_visible_char(char: str) -> bool:
    return bool(char) and not char.isspace() and char not in _CLAUSE_DELIMITERS


def _split_long_clause(clause: str, max_chars: int) -> list[str]:
    if _visible_len(clause) <= max_chars:
        return [clause]
    trailing_match = re.search(rf"[{_DELIMITER_CLASS}]+$", clause)
    trailing = trailing_match.group(0) if trailing_match else ""
    body = clause[: len(clause) - len(trailing)] if trailing else clause
    chunks: list[str] = []
    current: list[str] = []
    visible = 0
    for char in body:
        if _is_visible_char(char):
            if visible >= max_chars and current:
                # 保护小数（3.5）与相邻数字，避免从数字中间切断。
                prev = current[-1]
                decimal_boundary = (
                    char == "."
                    or prev == "."
                    or (
                        prev.isascii()
                        and prev.isalnum()
                        and char.isascii()
                        and (char.isalnum() or char in "._")
                    )
                )
                if not decimal_boundary:
                    chunk = "".join(current).strip()
                    if chunk:
                        chunks.append(chunk)
                    current = []
                    visible = 0
            current.append(char)
            visible += 1
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        chunks.append(tail)
    if trailing:
        if chunks:
            chunks[-1] += trailing
        else:
            chunks.append(trailing)
    return [chunk for chunk in chunks if _visible_len(chunk) > 0] or [clause]


def split_clauses(
    text: str,
    min_chars: int = 4,
    max_chars: int = 18,
) -> list[str]:
    """按中英文标点切分朗读分句，保留标点并合并 1–3 字短碎片。

    ``.`` 不在分隔符内，因此 ``3.5`` 等小数会保持完整；首分句会尽量合并到
    6 字以上，整体每句控制在 ``max_chars`` 左右，兼顾低延迟首声。
    """

    if not isinstance(text, str):
        return []
    stripped = text.strip()
    if not stripped:
        return []
    min_chars = max(1, int(min_chars))
    max_chars = max(min_chars + 1, int(max_chars))
    clauses = []
    for match in _CLAUSE_SPLIT_RE.finditer(stripped):
        clause = _WHITESPACE_RE.sub(" ", match.group(0)).strip()
        if clause and _visible_len(clause) > 0:
            clauses.append(clause)
    if not clauses:
        return []
    if len(clauses) > 1:
        if _visible_len(clauses[0]) < 6:
            clauses = [clauses[0] + clauses[1]] + clauses[2:]
    # 合并 1–3 字等过短碎片：优先并入后一句，末尾碎片并入前一句。
    changed = True
    while changed and len(clauses) > 1:
        changed = False
        merged: list[str] = []
        index = 0
        while index < len(clauses):
            current = clauses[index]
            if _visible_len(current) < min_chars:
                if index + 1 < len(clauses):
                    clauses[index + 1] = current + clauses[index + 1]
                    changed = True
                    index += 1
                    continue
                if merged:
                    merged[-1] = merged[-1] + current
                    changed = True
                    index += 1
                    continue
            merged.append(current)
            index += 1
        clauses = merged
    sized: list[str] = []
    for clause in clauses:
        sized.extend(_split_long_clause(clause, max_chars))
    # 长句切分后若最后只剩极短尾巴，回并到前一句。
    if len(sized) > 1 and _visible_len(sized[-1]) < min_chars:
        sized[-2] = sized[-2] + sized[-1]
        sized.pop()
    return [clause for clause in sized if clause.strip()]


# ---------------------------------------------------------------------------
# 大肥鱼 SherpaONNX 后端
# ---------------------------------------------------------------------------


def _env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        _log(f"{name} 不是有效整数，使用默认值 {default}")
        return default
    if value < 1:
        _log(f"{name} 必须大于 0，使用默认值 {default}")
        return default
    return value


def _env_positive_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        _log(f"{name} 不是有效数字，使用默认值 {default}")
        return default
    if not (value > 0):
        _log(f"{name} 必须为正数，使用默认值 {default}")
        return default
    return value


class DaFeiYuOnnxBackend:
    """大肥鱼 MeloTTS ONNX 后端；模型加载延迟到 warmup()/首次合成。"""

    def __init__(
        self,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        num_threads: int | None = None,
        speed: float | None = None,
        provider: str = "cpu",
        sid: int = 0,
    ) -> None:
        self.model_dir = model_dir_path(model_dir)
        default_threads = min(6, os.cpu_count() or 4)
        self.num_threads = (
            int(num_threads)
            if num_threads is not None
            else _env_positive_int(LOCAL_THREADS_ENV, default_threads)
        )
        self.num_threads = max(1, self.num_threads)
        self.speed = (
            float(speed)
            if speed is not None
            else _env_positive_float(LOCAL_SPEED_ENV, DEFAULT_LOCAL_SPEED)
        )
        if not (self.speed > 0):
            self.speed = DEFAULT_LOCAL_SPEED
        self.provider = provider
        self.sid = int(sid)
        self._load_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._tts: Any = None
        self._warmed = False

    def _ensure_loaded(self) -> Any:
        if self._tts is not None:
            return self._tts
        with self._load_lock:
            if self._tts is not None:
                return self._tts
            if not is_dafeiyu_model_ready(self.model_dir):
                raise LocalTTSError(f"大肥鱼模型未就绪：{self.model_dir}")
            if sherpa_onnx is None:
                raise LocalTTSError("未安装 sherpa-onnx，请安装 [local-tts] 可选依赖")
            if np is None:
                raise LocalTTSError("未安装 numpy，请安装 [local-tts] 可选依赖")
            vits = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(self.model_dir / "model.onnx"),
                lexicon=str(self.model_dir / "lexicon.txt"),
                tokens=str(self.model_dir / "tokens.txt"),
            )
            model_config = sherpa_onnx.OfflineTtsModelConfig(
                vits=vits,
                provider=self.provider,
                num_threads=self.num_threads,
                debug=False,
            )
            config = sherpa_onnx.OfflineTtsConfig(
                model=model_config,
                rule_fsts=",".join(
                    str(self.model_dir / name) for name in RULE_FST_ORDER
                ),
                max_num_sentences=1,
            )
            self._tts = sherpa_onnx.OfflineTts(config)
            return self._tts

    def warmup(self) -> None:
        """线程安全地加载模型并短句预热；可由后台线程调用。"""

        tts = self._ensure_loaded()
        with self._synth_lock:
            if self._warmed:
                return
            tts.generate("你好。", sid=self.sid, speed=self.speed)
            self._warmed = True

    def synthesize_clause(
        self,
        clause: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[bytes, int, float]:
        if cancel_check is not None and cancel_check():
            raise LocalTTSCancelled("合成开始前已取消")
        tts = self._ensure_loaded()
        with self._synth_lock:
            if cancel_check is not None and cancel_check():
                raise LocalTTSCancelled("合成开始前已取消")
            audio = tts.generate(str(clause), sid=self.sid, speed=self.speed)
        sample_rate = int(getattr(audio, "sample_rate", DEFAULT_LOCAL_SAMPLE_RATE))
        samples = np.asarray(audio.samples, dtype=np.float32)
        if sample_rate <= 0:
            raise LocalTTSError(f"非法采样率：{sample_rate}")
        if samples.size == 0:
            raise LocalTTSError("模型返回空音频")
        if not bool(np.isfinite(samples).all()):
            samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        clipped = np.clip(samples, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.dtype("<i2")).tobytes()
        duration_ms = (float(samples.size) / float(sample_rate)) * 1000.0
        return pcm, sample_rate, duration_ms

    def synthesize(
        self,
        text: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[bytes, int, float]:
        return self.synthesize_clause(text, cancel_check=cancel_check)

    def close(self) -> None:
        self._tts = None
        self._warmed = False


# ---------------------------------------------------------------------------
# Feiyu HTTP 后端
# ---------------------------------------------------------------------------


def _make_cancel_checker(
    cancel_check: Callable[[], bool] | None,
    cancel_event: Any | None,
) -> Callable[[], bool]:
    def cancelled() -> bool:
        if cancel_check is not None and cancel_check():
            return True
        if cancel_event is not None:
            checker = getattr(cancel_event, "is_set", None)
            if callable(checker) and checker():
                return True
            if not callable(checker) and bool(cancel_event):
                return True
        return False

    return cancelled


def parse_wav_pcm16(data: bytes) -> tuple[bytes, int, float]:
    """用标准库 wave 解析 16-bit PCM WAV，返回 (pcm_bytes, sample_rate, duration_ms)。"""

    try:
        with wave.open(io.BytesIO(bytes(data)), "rb") as wav:
            if wav.getsampwidth() != 2:
                raise LocalTTSError(
                    f"仅支持 16-bit PCM WAV，实际 {wav.getsampwidth() * 8}-bit"
                )
            if wav.getcomptype() != "NONE":
                raise LocalTTSError(f"不支持的 WAV 压缩格式：{wav.getcomptype()}")
            channels = wav.getnchannels()
            sample_rate = int(wav.getframerate())
            frames = wav.readframes(wav.getnframes())
    except LocalTTSError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LocalTTSError(f"无法解析 WAV：{exc}") from exc
    if channels > 1:
        # 简单下混为单声道，供 WinMM 播放器直接使用。
        samples = array.array("h")
        samples.frombytes(frames[: len(frames) - (len(frames) % (2 * channels))])
        if sys.byteorder == "big":
            samples.byteswap()
        mono = array.array(
            "h",
            (
                int(sum(samples[i : i + channels]) / channels)
                for i in range(0, len(samples), channels)
            ),
        )
        if sys.byteorder == "big":
            mono.byteswap()
        frames = mono.tobytes()
    duration_ms = (
        len(frames) / (2 * sample_rate) * 1000.0 if sample_rate > 0 else 0.0
    )
    return frames, sample_rate, duration_ms


class FeiyuHttpBackend:
    """可选 Feiyu HTTP 后端：POST /v1/speech → 轮询 job → GET audio。"""

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        voice: str | None = None,
        style: str | None = None,
        *,
        client: Any | None = None,
        timeout: float = 30.0,
        poll_interval: float = 0.05,
        poll_timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_url = (
            api_url
            if api_url is not None
            else os.environ.get("BALATRO_FEIYU_API_URL", "")
        ).strip().rstrip("/")
        self.api_key = (
            api_key
            if api_key is not None
            else os.environ.get("BALATRO_FEIYU_API_KEY", "")
        ).strip()
        self.voice = (
            voice
            if voice is not None
            else os.environ.get("BALATRO_FEIYU_VOICE", "feiyu")
        ).strip() or "feiyu"
        self.style = (
            style
            if style is not None
            else os.environ.get("BALATRO_FEIYU_STYLE", "cute")
        ).strip() or "cute"
        self.timeout = float(timeout)
        self.poll_interval = max(0.0, float(poll_interval))
        self.poll_timeout = max(0.01, float(poll_timeout))
        self._sleep = sleep
        self._client = client
        self._owns_client = client is None
        self._client_lock = threading.Lock()

    def _get_client(self) -> Any:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    if httpx is None:
                        raise LocalTTSError("httpx 不可用，无法调用 Feiyu HTTP")
                    self._client = httpx.Client(
                        trust_env=False,
                        timeout=self.timeout,
                    )
                    self._owns_client = True
        return self._client

    def _url(self, path: str) -> str:
        if not self.api_url:
            raise LocalTTSError("未配置 BALATRO_FEIYU_API_URL")
        return f"{self.api_url}{path}"

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json, audio/wav"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _response_json(response: Any) -> Any:
        try:
            return response.json()
        except Exception as exc:  # noqa: BLE001
            raise LocalTTSError(f"Feiyu 返回非法 JSON：{exc}") from exc

    def synthesize(
        self,
        text: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
        cancel_event: Any | None = None,
    ) -> tuple[bytes, int, float]:
        cancelled = _make_cancel_checker(cancel_check, cancel_event)
        if cancelled():
            raise LocalTTSCancelled("Feiyu 合成开始前已取消")
        client = self._get_client()
        payload = {
            "text": str(text),
            "voice": self.voice,
            "style": self.style,
        }
        response = client.post(
            self._url("/v1/speech"),
            headers=self._headers(),
            json=payload,
        )
        if cancelled():
            raise LocalTTSCancelled("Feiyu 提交后已取消")
        status = int(getattr(response, "status_code", 0) or 0)
        if status != 202:
            raise LocalTTSError(f"Feiyu /v1/speech HTTP {status}")
        body = self._response_json(response)
        if not isinstance(body, Mapping):
            raise LocalTTSError("Feiyu /v1/speech 响应不是对象")
        job_id = body.get("id") or body.get("job_id") or body.get("jobId")
        if not job_id:
            raise LocalTTSError("Feiyu /v1/speech 响应缺少 job id")
        job_path = f"/v1/jobs/{quote(str(job_id), safe='')}"
        deadline = time.monotonic() + self.poll_timeout
        success_states = {"succeeded", "success", "completed", "done", "ready", "finished"}
        failure_states = {"failed", "error", "cancelled", "canceled"}
        while True:
            if cancelled():
                raise LocalTTSCancelled("Feiyu 轮询中已取消")
            job_response = client.get(self._url(job_path), headers=self._headers())
            job_status_code = int(
                getattr(job_response, "status_code", 0) or 0
            )
            if job_status_code != 200:
                raise LocalTTSError(
                    f"Feiyu GET {job_path} HTTP {job_status_code}"
                )
            job_body = self._response_json(job_response)
            if not isinstance(job_body, Mapping):
                raise LocalTTSError("Feiyu job 响应不是对象")
            state = str(
                job_body.get("status") or job_body.get("state") or ""
            ).strip().lower()
            if state in success_states:
                break
            if state in failure_states:
                raise LocalTTSError(f"Feiyu job 失败：{state}")
            if time.monotonic() >= deadline:
                raise LocalTTSError("Feiyu job 轮询超时")
            if self.poll_interval > 0:
                self._sleep(self.poll_interval)
        if cancelled():
            raise LocalTTSCancelled("Feiyu 取音频前已取消")
        audio_response = client.get(
            self._url(job_path + "/audio"), headers=self._headers()
        )
        audio_status = int(getattr(audio_response, "status_code", 0) or 0)
        if audio_status != 200:
            raise LocalTTSError(f"Feiyu 取音频 HTTP {audio_status}")
        content = getattr(audio_response, "content", b"")
        if not isinstance(content, (bytes, bytearray)) or not content:
            raise LocalTTSError("Feiyu 返回空音频")
        if cancelled():
            raise LocalTTSCancelled("Feiyu 取音频后已取消")
        return parse_wav_pcm16(bytes(content))

    def synthesize_clause(
        self,
        clause: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
        cancel_event: Any | None = None,
    ) -> tuple[bytes, int, float]:
        return self.synthesize(
            clause, cancel_check=cancel_check, cancel_event=cancel_event
        )

    def close(self) -> None:
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None:
            closer = getattr(client, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:  # noqa: BLE001
                    _log(f"关闭 Feiyu HTTP 客户端失败：{exc}")


class CosyVoiceLocalBackend:
    """常驻本地 FeiyuVoice-CosyVoice3 流式服务客户端。"""

    def __init__(
        self,
        url: str | None = None,
        *,
        style: str | None = None,
        speed: float | None = None,
        client: Any | None = None,
        auto_launch: bool = True,
        project_root: str | os.PathLike[str] | None = None,
        python_exe: str | os.PathLike[str] | None = None,
        model_dir: str | os.PathLike[str] | None = None,
        server_script: str | os.PathLike[str] | None = None,
        log_path: str | os.PathLike[str] | None = None,
        popen: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 0.1,
        startup_timeout: float = 120.0,
        request_timeout: float = 120.0,
    ) -> None:
        self.url = (
            url.strip().rstrip("/") if url is not None else _cosyvoice_default_url()
        )
        self.style = (
            style
            if style is not None
            else os.environ.get("BALATRO_COSY_STYLE", "cute")
        ).strip().lower() or "cute"
        if speed is None:
            raw_speed = os.environ.get("BALATRO_COSY_SPEED", str(COSYVOICE_BACKEND_SPEED))
            try:
                speed = float(raw_speed)
            except (TypeError, ValueError):
                speed = COSYVOICE_BACKEND_SPEED
        self.speed = float(speed if speed > 0 else COSYVOICE_BACKEND_SPEED)
        self.auto_launch = bool(auto_launch)
        self.project_root = (
            Path(project_root).expanduser()
            if project_root is not None
            else Path(__file__).resolve().parent
        )
        self.feiyu_root = self.project_root / "feiyu_cosyvoice"
        self.python_exe = (
            Path(python_exe).expanduser()
            if python_exe is not None
            else self.feiyu_root / ".venv" / "Scripts" / "python.exe"
        )
        if model_dir is not None:
            model_path = Path(model_dir).expanduser()
        elif os.environ.get("BALATRO_COSY_MODEL_DIR", "").strip():
            model_path = Path(os.environ["BALATRO_COSY_MODEL_DIR"].strip()).expanduser()
        else:
            model_path = self.feiyu_root / "model"
        self.model_dir = model_path
        self.server_script = (
            Path(server_script).expanduser()
            if server_script is not None
            else self.project_root / "feiyu_cosy_server.py"
        )
        self._log_path = Path(log_path).expanduser() if log_path is not None else None
        self._popen = popen or subprocess.Popen
        self._sleep = sleep
        self.poll_interval = max(0.01, float(poll_interval))
        self.startup_timeout = max(0.1, float(startup_timeout))
        self.request_timeout = max(1.0, float(request_timeout))
        self._client = client
        self._owns_client = client is None
        self._client_lock = threading.Lock()
        self._warmup_lock = threading.RLock()
        self._process: Any | None = None

    @property
    def log_path(self) -> Path:
        return self._log_path if self._log_path is not None else cosyvoice_log_path()

    def is_local_assets_ready(self) -> bool:
        try:
            return (
                self.python_exe.is_file()
                and self.server_script.is_file()
                and self.model_dir.is_dir()
                and (self.model_dir / "manifest.json").is_file()
            )
        except OSError:
            return False

    def _get_client(self) -> Any:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    if httpx is None:
                        raise LocalTTSError("httpx 不可用，无法调用 CosyVoice 服务")
                    timeout_factory = getattr(httpx, "Timeout", None)
                    if callable(timeout_factory):
                        timeout = timeout_factory(
                            connect=2.0,
                            read=self.request_timeout,
                            write=10.0,
                            pool=5.0,
                        )
                    else:
                        timeout = self.request_timeout
                    self._client = httpx.Client(trust_env=False, timeout=timeout)
                    self._owns_client = True
        return self._client

    def _request_health(self, timeout: float = 0.5) -> dict[str, Any] | None:
        try:
            client = self._get_client()
            try:
                response = client.get(f"{self.url}/health", timeout=timeout)
            except TypeError:
                response = client.get(f"{self.url}/health")
            status = int(getattr(response, "status_code", 0) or 0)
            if status != 200:
                return None
            payload = response.json()
            return dict(payload) if isinstance(payload, Mapping) else None
        except Exception:
            return None

    def probe_health(self, timeout: float = 0.5) -> dict[str, Any] | None:
        return self._request_health(timeout)

    def _launch_server(self) -> Any:
        if not self.is_local_assets_ready():
            raise LocalTTSError(
                f"CosyVoice 本地资产不完整：{self.python_exe} / {self.model_dir}"
            )
        log_handle = _open_cosyvoice_server_log(self._log_path)
        env = os.environ.copy()
        runtime_info = configure_runtime_environment(
            env, repo_root=self.project_root
        )
        if not env.get("BALATRO_COSY_LOCK_PATH", "").strip():
            runtime_dir = Path(
                runtime_info.get("runtime_dir")
                or (self.project_root / ".balatro_runtime")
            )
            env["BALATRO_COSY_LOCK_PATH"] = str(
                runtime_dir / "feiyu_cosy_server.lock"
            )
        env["BALATRO_COSY_STYLE"] = self.style
        env["BALATRO_COSY_SPEED"] = str(self.speed)
        try:
            parsed = httpx.URL(self.url) if httpx is not None else None
        except Exception:
            parsed = None
        if parsed is not None:
            env["BALATRO_COSY_HOST"] = str(parsed.host or "127.0.0.1")
            env["BALATRO_COSY_PORT"] = str(parsed.port or 18923)
        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        )
        process = self._popen(
            [str(self.python_exe), str(self.server_script)],
            cwd=str(self.project_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=log_handle,
            creationflags=creationflags,
        )
        self._process = process
        return process

    def _wait_ready(self, process: Any | None) -> dict[str, Any]:
        deadline = time.monotonic() + self.startup_timeout
        while True:
            health = self._request_health(0.5)
            if health and health.get("ok") and health.get("ready"):
                return health
            if health and health.get("error"):
                raise LocalTTSError(f"CosyVoice 服务启动失败：{health['error']}")
            if process is not None:
                poll = getattr(process, "poll", None)
                exit_code = poll() if callable(poll) else None
                if exit_code is not None:
                    health = self._request_health(0.5)
                    if health and health.get("ok") and health.get("ready"):
                        return health
                    raise LocalTTSError(
                        f"CosyVoice 服务已退出（exit={exit_code}），日志：{self.log_path}"
                    )
            if time.monotonic() >= deadline:
                raise LocalTTSError("等待 CosyVoice 服务就绪超时")
            self._sleep(self.poll_interval)

    def warmup(self) -> None:
        with self._warmup_lock:
            health = self._request_health(0.5)
            if health and health.get("ok") and health.get("ready"):
                return
            if health and health.get("loading"):
                self._wait_ready(None)
                return
            if health and health.get("error"):
                raise LocalTTSError(f"CosyVoice 服务不可用：{health['error']}")
            if not self.auto_launch:
                raise LocalTTSError("CosyVoice 服务未运行且禁止自动拉起")
            process = self._launch_server()
            self._wait_ready(process)

    def _cancel_request(self, request_id: str) -> None:
        try:
            client = self._get_client()
            try:
                client.post(
                    f"{self.url}/cancel",
                    json={"request_id": request_id},
                    timeout=2.0,
                )
            except TypeError:
                client.post(f"{self.url}/cancel", json={"request_id": request_id})
        except Exception as exc:  # noqa: BLE001
            _log(f"发送 CosyVoice /cancel 失败：{exc}")

    def synthesize_stream(
        self,
        text: str,
        stop_event: Any | None = None,
    ) -> Iterable[bytes]:
        if stop_event is not None and stop_event.is_set():
            raise LocalTTSCancelled("CosyVoice 流式合成开始前已取消")
        client = self._get_client()
        request_id = uuid.uuid4().hex
        payload = {
            "text": str(text),
            "style": self.style,
            "speed": float(self.speed),
            "request_id": request_id,
        }
        done = threading.Event()
        watcher: threading.Thread | None = None
        if stop_event is not None:
            def watch() -> None:
                while not done.is_set():
                    if stop_event.wait(0.02):
                        if not done.is_set():
                            self._cancel_request(request_id)
                        return

            watcher = threading.Thread(
                target=watch, name="cosy-stream-cancel-watch", daemon=True
            )
            watcher.start()
        try:
            try:
                context = client.stream(
                    "POST",
                    f"{self.url}/stream",
                    json=payload,
                    headers={"Accept": "audio/pcm"},
                )
            except Exception as exc:
                raise LocalTTSError(f"CosyVoice /stream 请求失败：{exc}") from exc
            with context as response:
                status = int(getattr(response, "status_code", 0) or 0)
                if status != 200:
                    try:
                        raw = response.read()
                        detail = raw.decode("utf-8", errors="replace")[:200]
                    except Exception:
                        detail = ""
                    raise LocalTTSError(
                        f"CosyVoice /stream HTTP {status}" + (f"：{detail}" if detail else "")
                    )
                headers = getattr(response, "headers", {}) or {}
                content_type = str(headers.get("content-type", "")).lower()
                if content_type and "audio/pcm" not in content_type:
                    raise LocalTTSError(f"CosyVoice 返回非 PCM 内容：{content_type}")
                try:
                    iterator = response.iter_bytes(chunk_size=None)
                except TypeError:
                    iterator = response.iter_bytes()
                carry = b""
                for chunk in iterator:
                    if stop_event is not None and stop_event.is_set():
                        raise LocalTTSCancelled("CosyVoice 流式合成已取消")
                    if not chunk:
                        continue
                    data = carry + bytes(chunk) if carry else bytes(chunk)
                    if len(data) % 2:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if data:
                        # 只输出完整的 16-bit PCM 帧，避免奇数长度导致字节错位。
                        yield data
                if stop_event is not None and stop_event.is_set():
                    raise LocalTTSCancelled("CosyVoice 流式合成已取消")
        except LocalTTSCancelled:
            self._cancel_request(request_id)
            raise
        except GeneratorExit:
            self._cancel_request(request_id)
            raise
        except LocalTTSError:
            raise
        except Exception as exc:
            if stop_event is not None and stop_event.is_set():
                raise LocalTTSCancelled("CosyVoice 流式合成已取消") from exc
            raise LocalTTSError(f"CosyVoice 流式读取失败：{exc}") from exc
        finally:
            done.set()
            if watcher is not None:
                watcher.join(timeout=0.05)

    def synthesize(
        self,
        text: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
        cancel_event: Any | None = None,
    ) -> tuple[bytes, int, float]:
        stop_event = cancel_event if isinstance(cancel_event, threading.Event) else threading.Event()
        if cancel_check is not None and cancel_check():
            raise LocalTTSCancelled("CosyVoice 合成开始前已取消")
        chunks = list(self.synthesize_stream(text, stop_event=stop_event))
        if cancel_check is not None and cancel_check():
            raise LocalTTSCancelled("CosyVoice 合成已取消")
        pcm = b"".join(chunks)
        if not pcm:
            raise LocalTTSError("CosyVoice 返回空音频")
        duration_ms = len(pcm) / 2.0 / COSYVOICE_SAMPLE_RATE * 1000.0
        return pcm, COSYVOICE_SAMPLE_RATE, duration_ms

    def synthesize_clause(
        self,
        clause: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
        cancel_event: Any | None = None,
    ) -> tuple[bytes, int, float]:
        return self.synthesize(
            clause, cancel_check=cancel_check, cancel_event=cancel_event
        )

    def shutdown_server(self, timeout: float = 5.0) -> bool:
        try:
            client = self._get_client()
            try:
                response = client.post(f"{self.url}/shutdown", json={}, timeout=timeout)
            except TypeError:
                response = client.post(f"{self.url}/shutdown", json={})
            return int(getattr(response, "status_code", 0) or 0) == 200
        except Exception as exc:  # noqa: BLE001
            _log(f"关闭 CosyVoice 服务失败：{exc}")
            return False

    def close(self) -> None:
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None:
            closer = getattr(client, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:  # noqa: BLE001
                    _log(f"关闭 CosyVoice 客户端失败：{exc}")


# ---------------------------------------------------------------------------
# WinMM waveOut 流式播放器
# ---------------------------------------------------------------------------


WAVE_FORMAT_PCM = 1
WAVE_MAPPER = 0xFFFFFFFF
WHDR_DONE = 0x00000001
WHDR_PREPARED = 0x00000002


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", ctypes.c_ushort),
        ("nChannels", ctypes.c_ushort),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_ushort),
        ("wBitsPerSample", ctypes.c_ushort),
        ("cbSize", ctypes.c_ushort),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", ctypes.c_uint32),
        ("dwBytesRecorded", ctypes.c_uint32),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", ctypes.c_uint32),
        ("dwLoops", ctypes.c_uint32),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


def declare_winmm(module: Any) -> Any:
    """为所有用到的 WinMM waveOut 函数声明 64 位安全的 argtypes/restype。"""

    if module is None:
        return module
    try:
        module.waveOutOpen.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint,
            ctypes.POINTER(WAVEFORMATEX),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        module.waveOutOpen.restype = ctypes.c_uint
        for name in ("waveOutPrepareHeader", "waveOutWrite", "waveOutUnprepareHeader"):
            fn = getattr(module, name)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(WAVEHDR),
                ctypes.c_uint,
            ]
            fn.restype = ctypes.c_uint
        module.waveOutReset.argtypes = [ctypes.c_void_p]
        module.waveOutReset.restype = ctypes.c_uint
        module.waveOutClose.argtypes = [ctypes.c_void_p]
        module.waveOutClose.restype = ctypes.c_uint
    except Exception:  # noqa: BLE001 - 允许测试注入无属性限制的伪造模块
        pass
    return module


def _load_winmm() -> Any:
    if os.name != "nt":
        return None
    try:
        return declare_winmm(ctypes.WinDLL("winmm", use_last_error=True))
    except Exception as exc:  # noqa: BLE001
        _log(f"加载 winmm.dll 失败：{exc}")
        return None


@dataclass
class _ActiveWaveBuffer:
    header: WAVEHDR
    buffer: Any
    scaled: bytes


class WinMMWaveOutPlayer:
    """PCM16 单声道流式播放；活跃缓冲引用保持到完成并 Unprepare。"""

    def __init__(
        self,
        winmm_module: Any | None = None,
        *,
        winmm: Any | None = None,
        sample_rate: int = DEFAULT_LOCAL_SAMPLE_RATE,
        volume: int = 80,
        chunk_ms: int = 100,
        device_id: int | None = None,
    ) -> None:
        self._winmm = winmm_module if winmm_module is not None else winmm
        if self._winmm is None:
            self._winmm = _load_winmm()
        if self._winmm is not None:
            declare_winmm(self._winmm)
        self.sample_rate = int(sample_rate)
        self.volume = self._clamp_volume(volume)
        self.chunk_ms = max(1, int(chunk_ms))
        self.device_id = WAVE_MAPPER if device_id is None else int(device_id)
        self._handle: ctypes.c_void_p | None = None
        self._format: WAVEFORMATEX | None = None
        self._active: list[_ActiveWaveBuffer] = []
        self._lock = threading.RLock()
        self._opened = False

    @staticmethod
    def _clamp_volume(value: Any) -> int:
        try:
            numeric = int(value)
        except (TypeError, ValueError, OverflowError):
            numeric = 80
        return max(0, min(100, numeric))

    @property
    def is_open(self) -> bool:
        return bool(self._opened)

    @property
    def active_buffers(self) -> int:
        with self._lock:
            return len(self._active)

    def set_volume(self, volume: int) -> int:
        with self._lock:
            self.volume = self._clamp_volume(volume)
            return self.volume

    def _require_module(self) -> Any:
        if self._winmm is None:
            raise LocalTTSError("WinMM waveOut 不可用")
        return self._winmm

    def open(self, sample_rate: int | None = None) -> None:
        with self._lock:
            if sample_rate is not None:
                sample_rate = int(sample_rate)
                if self._opened and sample_rate != self.sample_rate:
                    self.close()
                self.sample_rate = sample_rate
            if self._opened:
                return
            module = self._require_module()
            fmt = WAVEFORMATEX(
                wFormatTag=WAVE_FORMAT_PCM,
                nChannels=1,
                nSamplesPerSec=self.sample_rate,
                nAvgBytesPerSec=self.sample_rate * 2,
                nBlockAlign=2,
                wBitsPerSample=16,
                cbSize=0,
            )
            handle = ctypes.c_void_p()
            code = int(
                module.waveOutOpen(
                    ctypes.byref(handle),
                    self.device_id,
                    ctypes.byref(fmt),
                    0,
                    0,
                    0,
                )
                or 0
            )
            if code != 0:
                raise LocalTTSError(f"waveOutOpen 失败：{code}")
            self._handle = handle
            self._format = fmt
            self._opened = True
            self._active.clear()

    @staticmethod
    def _scale_pcm16(pcm: bytes, volume: int) -> bytes:
        volume = max(0, min(100, int(volume)))
        usable = len(pcm) - (len(pcm) % 2)
        if usable <= 0:
            return b""
        raw = pcm[:usable]
        if volume == 100:
            return raw
        if volume == 0:
            return bytes(usable)
        samples = array.array("h")
        samples.frombytes(raw)
        if sys.byteorder == "big":
            samples.byteswap()
        scale = volume / 100.0
        scaled = array.array(
            "h",
            (
                max(-32768, min(32767, int(round(sample * scale))))
                for sample in samples
            ),
        )
        if sys.byteorder == "big":
            scaled.byteswap()
        return scaled.tobytes()

    def enqueue(self, pcm_bytes: bytes, sample_rate: int | None = None) -> None:
        if not pcm_bytes:
            return
        with self._lock:
            if sample_rate is not None:
                self.open(sample_rate)
            else:
                self.open()
            module = self._require_module()
            assert self._handle is not None
            usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
            if usable <= 0:
                return
            chunk_bytes = max(
                2,
                int(self.sample_rate * 2 * self.chunk_ms / 1000),
            )
            chunk_bytes -= chunk_bytes % 2
            for offset in range(0, usable, chunk_bytes):
                raw_chunk = pcm_bytes[offset : offset + chunk_bytes]
                if len(raw_chunk) < 2:
                    continue
                scaled = self._scale_pcm16(raw_chunk, self.volume)
                if not scaled:
                    continue
                buffer = ctypes.create_string_buffer(len(scaled))
                ctypes.memmove(buffer, scaled, len(scaled))
                header = WAVEHDR()
                header.lpData = ctypes.cast(buffer, ctypes.c_void_p)
                header.dwBufferLength = len(scaled)
                header.dwBytesRecorded = 0
                header.dwUser = 0
                header.dwFlags = 0
                header.dwLoops = 0
                header.lpNext = None
                header.reserved = 0
                prepare_code = int(
                    module.waveOutPrepareHeader(
                        self._handle,
                        ctypes.byref(header),
                        ctypes.sizeof(WAVEHDR),
                    )
                    or 0
                )
                if prepare_code != 0:
                    raise LocalTTSError(
                        f"waveOutPrepareHeader 失败：{prepare_code}"
                    )
                active = _ActiveWaveBuffer(
                    header=header, buffer=buffer, scaled=scaled
                )
                # 必须先保留引用，再做可能触发完成回调/检查的 Write。
                self._active.append(active)
                write_code = int(
                    module.waveOutWrite(
                        self._handle,
                        ctypes.byref(header),
                        ctypes.sizeof(WAVEHDR),
                    )
                    or 0
                )
                if write_code != 0:
                    self._safe_unprepare(header)
                    self._active.remove(active)
                    raise LocalTTSError(f"waveOutWrite 失败：{write_code}")

    def _safe_unprepare(self, header: WAVEHDR) -> None:
        if self._winmm is None or not self._opened:
            return
        try:
            code = int(
                self._winmm.waveOutUnprepareHeader(
                    self._handle,
                    ctypes.byref(header),
                    ctypes.sizeof(WAVEHDR),
                )
                or 0
            )
            if code not in (0, 33):  # 33=WAVERR_UNPREPARED，允许幂等清理
                _log(f"waveOutUnprepareHeader 返回 {code}")
        except Exception as exc:  # noqa: BLE001
                _log(f"waveOutUnprepareHeader 异常：{exc}")

    def play_stream(
        self,
        pcm_iter: Iterable[bytes],
        sample_rate: int | None = None,
        stop_event: Any | None = None,
        *,
        cancel_check: Callable[[], bool] | None = None,
        poll_interval: float = 0.005,
        queue_depth: int = 4,
        tail_silence_ms: int = 40,
    ) -> bool:
        """单次打开设备并连续播放多个到达的 PCM chunk；返回是否完整播完。

        自动跨 chunk 做 2 字节 PCM 帧对齐；全部音频提交后追加
        40ms 零值尾垫，并在所有 WAVEHDR 收到 WHDR_DONE 后才返回。
        """

        rate = int(sample_rate if sample_rate is not None else self.sample_rate)
        internal_stop = threading.Event()

        def should_stop() -> bool:
            if internal_stop.is_set():
                return True
            if stop_event is not None:
                try:
                    if stop_event.is_set():
                        return True
                except Exception:
                    return True
            if cancel_check is not None:
                try:
                    if cancel_check():
                        return True
                except Exception:
                    return True
            return False

        if should_stop():
            return False
        self.open(rate)
        pcm_queue: queue.Queue[bytes] = queue.Queue(maxsize=max(1, int(queue_depth)))
        producer_error: list[BaseException] = []
        producer_done = threading.Event()
        iterator = iter(pcm_iter)

        def producer() -> None:
            try:
                for chunk in iterator:
                    if should_stop():
                        break
                    if not chunk:
                        continue
                    while not should_stop():
                        try:
                            pcm_queue.put(bytes(chunk), timeout=0.02)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # noqa: BLE001
                if not should_stop():
                    producer_error.append(exc)
            finally:
                producer_done.set()

        thread = threading.Thread(
            target=producer, name="balatro-waveout-producer", daemon=True
        )
        thread.start()
        completed = False
        carry = b""
        enqueued_audio = False
        tail_enqueued = False
        tail_ms = max(0, int(tail_silence_ms))
        try:
            while True:
                if should_stop():
                    self.abort()
                    return False
                self.reap_done_buffers()
                while True:
                    try:
                        chunk = pcm_queue.get_nowait()
                    except queue.Empty:
                        break
                    if should_stop():
                        self.abort()
                        return False
                    data = carry + chunk if carry else chunk
                    if len(data) % 2:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if data:
                        self.enqueue(data, sample_rate=rate)
                        enqueued_audio = True
                if producer_error:
                    self.abort()
                    raise producer_error[0]
                if producer_done.is_set() and pcm_queue.empty():
                    if not tail_enqueued:
                        carry = b""
                        if enqueued_audio and tail_ms > 0:
                            tail_bytes = int(round(rate * tail_ms / 1000.0)) * 2
                            if tail_bytes > 0:
                                self.enqueue(bytes(tail_bytes), sample_rate=rate)
                        tail_enqueued = True
                    while self.active_buffers > 0:
                        if should_stop():
                            self.abort()
                            return False
                        self.reap_done_buffers()
                        if self.active_buffers <= 0:
                            break
                        time.sleep(max(0.001, poll_interval))
                    if should_stop():
                        self.abort()
                        return False
                    completed = True
                    return True
                time.sleep(max(0.001, poll_interval))
        finally:
            if not completed:
                internal_stop.set()
                closer = getattr(iterator, "close", None)
                if callable(closer):
                    try:
                        closer()
                    except Exception:
                        pass
                if thread.is_alive():
                    thread.join(timeout=0.2)

    def reap_done_buffers(self) -> int:
        """释放并 Unprepare 已完成的缓冲；返回释放数量。"""

        with self._lock:
            if not self._opened:
                return 0
            released = 0
            remaining: list[_ActiveWaveBuffer] = []
            for active in self._active:
                if int(active.header.dwFlags) & WHDR_DONE:
                    self._safe_unprepare(active.header)
                    released += 1
                else:
                    remaining.append(active)
            self._active = remaining
            return released

    def wait_until_done(
        self,
        timeout: float | None = None,
        cancel_check: Callable[[], bool] | None = None,
        poll_interval: float = 0.005,
    ) -> bool:
        """等待已入队缓冲全部播完；超时或取消返回 False。"""

        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            if cancel_check is not None and cancel_check():
                return False
            self.reap_done_buffers()
            with self._lock:
                if not self._active:
                    return True
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(max(0.001, poll_interval))

    def abort(self) -> None:
        """waveOutReset 立即停止（<10ms），随后清理全部活跃缓冲引用。"""

        with self._lock:
            if not self._opened or self._winmm is None:
                self._active.clear()
                return
            try:
                self._winmm.waveOutReset(self._handle)
            except Exception as exc:  # noqa: BLE001
                _log(f"waveOutReset 异常：{exc}")
            # Reset 后等待驱动把所有已提交缓冲标记为 WHDR_DONE，再 Unprepare；
            # 期间 active 列表持续持有 header/buffer 引用，避免 DMA 读到已释放内存。
            deadline = time.monotonic() + 0.05
            while self._active and time.monotonic() < deadline:
                if all(
                    int(active.header.dwFlags) & WHDR_DONE
                    for active in self._active
                ):
                    break
                time.sleep(0.002)
            for active in list(self._active):
                self._safe_unprepare(active.header)
            self._active.clear()

    def close(self) -> None:
        with self._lock:
            if not self._opened:
                return
            try:
                self.abort()
            finally:
                if self._winmm is not None:
                    try:
                        code = int(self._winmm.waveOutClose(self._handle) or 0)
                        if code != 0:
                            _log(f"waveOutClose 返回 {code}")
                    except Exception as exc:  # noqa: BLE001
                        _log(f"waveOutClose 异常：{exc}")
                self._handle = None
                self._format = None
                self._opened = False


# ---------------------------------------------------------------------------
# SAPI5 兜底
# ---------------------------------------------------------------------------


class SapiFallbackBackend:
    """Windows SAPI5 语音兜底；任何失败只记日志并返回空 PCM。"""

    def __init__(self, voice_name: str | None = None) -> None:
        self.voice_name = (
            voice_name
            if voice_name is not None
            else os.environ.get("BALATRO_SAPI_VOICE", "Microsoft Huihui")
        )

    @staticmethod
    def _prepare_runtime_temp() -> Path:
        """把 SAPI 临时 WAV 与 win32com gen_py 缓存切到可写运行时目录。"""

        try:
            tmp_dir = runtime_tmp_dir()
        except Exception:
            tmp_dir = Path(tempfile.gettempdir()) / "BalatroBot" / "tmp"
            try:
                tmp_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        try:
            os.environ["TEMP"] = str(tmp_dir)
            os.environ["TMP"] = str(tmp_dir)
            os.environ["TMPDIR"] = str(tmp_dir)
        except Exception:
            pass
        try:
            import win32com  # type: ignore[import-not-found]

            target = tmp_dir / "gen_py"
            try:
                target.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            win32com.__gen_path__ = str(target)
            gen_module = sys.modules.get("win32com.gen_py")
            if gen_module is not None:
                try:
                    gen_module.__path__ = [str(target)]  # type: ignore[attr-defined]
                except Exception:
                    pass
        except Exception:
            pass
        return tmp_dir

    def _dispatch(self) -> tuple[Any, Any]:
        self._prepare_runtime_temp()
        import win32com.client  # type: ignore[import-not-found]

        try:
            import pythoncom  # type: ignore[import-not-found]

            pythoncom.CoInitialize()
        except Exception:  # pragma: no cover - 部分环境无需显式初始化
            pythoncom = None
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        return voice, pythoncom

    def speak(self, text: str) -> bool:
        if os.name != "nt":
            return False
        pythoncom = None
        try:
            voice, pythoncom = self._dispatch()
            self._select_voice(voice)
            voice.Speak(str(text))
            return True
        except Exception as exc:  # noqa: BLE001 - 兜底绝不允许抛出
            _log(f"SAPI 朗读失败：{exc}")
            return False
        finally:
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:  # noqa: BLE001
                    pass

    def _select_voice(self, voice: Any) -> None:
        try:
            tokens = voice.GetVoices()
            for index in range(int(tokens.Count)):
                token = tokens.Item(index)
                description = str(token.GetDescription())
                wanted = self.voice_name.strip().lower()
                if wanted and wanted in description.lower():
                    voice.Voice = token
                    return
            # 未找到 Huihui 时尝试匹配任意中文语音，仍失败则使用默认语音。
            for index in range(int(tokens.Count)):
                token = tokens.Item(index)
                description = str(token.GetDescription()).lower()
                if "chinese" in description or "中文" in description:
                    voice.Voice = token
                    return
        except Exception:  # noqa: BLE001
            pass

    def synthesize_clause(
        self,
        clause: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[bytes, int, float]:
        if os.name != "nt":
            _log("SAPI 兜底仅在 Windows 可用")
            return b"", 0, 0.0
        if cancel_check is not None and cancel_check():
            raise LocalTTSCancelled("SAPI 合成开始前已取消")
        pythoncom = None
        tmp_path: str | None = None
        try:
            voice, pythoncom = self._dispatch()
            import win32com.client  # type: ignore[import-not-found]

            self._select_voice(voice)
            tmp_dir = self._prepare_runtime_temp()
            fd, tmp_path = tempfile.mkstemp(
                prefix="balatro_sapi_", suffix=".wav", dir=str(tmp_dir)
            )
            os.close(fd)
            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            stream.Open(tmp_path, 3, False)
            try:
                voice.AudioOutputStream = stream
                voice.Speak(str(clause))
            finally:
                try:
                    stream.Close()
                except Exception:  # noqa: BLE001
                    pass
            if cancel_check is not None and cancel_check():
                raise LocalTTSCancelled("SAPI 合成后已取消")
            wav_bytes = Path(tmp_path).read_bytes()
            if not wav_bytes:
                raise LocalTTSError("SAPI 未生成音频")
            return parse_wav_pcm16(wav_bytes)
        except LocalTTSCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - 失败静默记日志不抛异常
            _log(f"SAPI 合成失败：{exc}")
            return b"", 0, 0.0
        finally:
            if tmp_path is not None:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except OSError:
                    pass
            if pythoncom is not None:
                try:
                    pythoncom.CoUninitialize()
                except Exception:  # noqa: BLE001
                    pass

    def synthesize(
        self,
        text: str,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[bytes, int, float]:
        return self.synthesize_clause(text, cancel_check=cancel_check)

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


_CLI_SAMPLES = (
    "底注三小盲先打一对红桃，留红桃听同花，金币先攒着别乱花，稳住就能赢。",
    "先看这家商店买加倍小丑，再补一张经济小丑，别急着花光金币，稳住后期。",
    "先留顺子胚子等关键牌来，摸到关键牌再出牌，商店先补经济，后面冲高分。",
)


def _write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm)


def _run_bench(model_dir: Path | None = None) -> int:
    backend = DaFeiYuOnnxBackend(model_dir)
    t0 = time.perf_counter()
    backend.warmup()
    print(f"warmup_ms={(time.perf_counter() - t0) * 1000:.1f}")
    for index, text in enumerate(_CLI_SAMPLES, 1):
        normalized = normalize_balatro_speech(text, translate_terms=True)
        clauses = split_clauses(normalized)
        print(f"sample_{index}: clauses={len(clauses)} text={normalized}")
        t_clause = time.perf_counter()
        pcm, sample_rate, duration_ms = backend.synthesize_clause(clauses[0])
        ttfa_ms = (time.perf_counter() - t_clause) * 1000.0
        t_all = time.perf_counter()
        total_pcm = bytearray(pcm)
        total_duration = duration_ms
        for clause in clauses[1:]:
            more_pcm, _, more_ms = backend.synthesize_clause(clause)
            total_pcm.extend(more_pcm)
            total_duration += more_ms
        synth_ms = (time.perf_counter() - t_all) * 1000.0
        rtf = synth_ms / total_duration if total_duration > 0 else float("inf")
        print(
            f"  ttfa_ms={ttfa_ms:.1f} synth_total_ms={synth_ms:.1f} "
            f"audio_ms={total_duration:.1f} rtf={rtf:.4f} sr={sample_rate} "
            f"bytes={len(total_pcm)}"
        )
    return 0


def _run_sample(model_dir: Path | None = None, output_dir: Path | None = None) -> int:
    backend = DaFeiYuOnnxBackend(model_dir)
    backend.warmup()
    target = (
        output_dir
        if output_dir is not None
        else _local_appdata_dir() / "BalatroBot" / "samples"
    )
    for index, text in enumerate(_CLI_SAMPLES, 1):
        normalized = normalize_balatro_speech(text, translate_terms=True)
        clauses = split_clauses(normalized)
        all_pcm = bytearray()
        sample_rate = DEFAULT_LOCAL_SAMPLE_RATE
        for clause in clauses:
            pcm, sample_rate, _ = backend.synthesize_clause(clause)
            all_pcm.extend(pcm)
        path = target / f"sample_{index}.wav"
        _write_wav(path, bytes(all_pcm), sample_rate)
        print(f"wrote {path} sr={sample_rate} bytes={len(all_pcm)}")
        print(f"original: {text}")
        print(f"normalized: {normalized}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地「蓝色大肥鱼」TTS 模型工具")
    parser.add_argument("--download", action="store_true", help="下载模型并校验")
    parser.add_argument("--verify", action="store_true", help="按清单校验模型")
    parser.add_argument("--bench", action="store_true", help="本地推理基准")
    parser.add_argument("--sample", action="store_true", help="生成试听 WAV")
    parser.add_argument("--model-dir", default=None, help="覆盖模型目录")
    parser.add_argument("--output-dir", default=None, help="--sample 输出目录")
    args = parser.parse_args(argv)
    model_dir = Path(args.model_dir).expanduser() if args.model_dir else None
    if args.download:
        ok = download_dafeiyu_model(model_dir)
        print(f"download_ok={ok}")
        if not ok:
            return 1
    if args.verify:
        report = verify_dafeiyu_model_details(model_dir)
        for entry in report["files"]:
            print(
                f"{entry['path']}: size={entry.get('actual_size')} "
                f"size_ok={entry.get('size_ok')} "
                f"sha_ok={entry.get('sha_ok')} "
                f"sha256={entry.get('actual_sha256')}"
            )
        for error in report["errors"]:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"verify_ok={report['ok']}")
        if not report["ok"]:
            return 1
    if args.bench:
        return _run_bench(model_dir)
    if args.sample:
        output_dir = Path(args.output_dir).expanduser() if args.output_dir else None
        return _run_sample(model_dir, output_dir)
    if not any((args.download, args.verify, args.bench, args.sample)):
        parser.print_help()
    return 0


__all__ = [
    "CORE_MODEL_FILES",
    "COSYVOICE_DEFAULT_URL",
    "COSYVOICE_SAMPLE_RATE",
    "CosyVoiceLocalBackend",
    "DEFAULT_LOCAL_SAMPLE_RATE",
    "DEFAULT_LOCAL_SPEED",
    "DaFeiYuOnnxBackend",
    "FeiyuHttpBackend",
    "LocalTTSCancelled",
    "LocalTTSError",
    "MODEL_DIR_ENV",
    "SapiFallbackBackend",
    "WAVE_FORMAT_PCM",
    "WAVEHDR",
    "WAVEFORMATEX",
    "WAVE_MAPPER",
    "WHDR_DONE",
    "WHDR_PREPARED",
    "WinMMWaveOutPlayer",
    "declare_winmm",
    "download_dafeiyu_model",
    "configure_runtime_environment",
    "cosyvoice_assets_ready",
    "cosyvoice_auto_available",
    "cosyvoice_log_path",
    "is_dafeiyu_model_ready",
    "model_dir_path",
    "normalize_balatro_speech",
    "parse_wav_pcm16",
    "resolve_runtime_dir",
    "runtime_cache_dir",
    "runtime_tmp_dir",
    "split_clauses",
    "verify_dafeiyu_model",
    "verify_dafeiyu_model_details",
]


if __name__ == "__main__":
    raise SystemExit(main())
