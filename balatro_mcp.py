"""Balatro MCP Server：stdio 传输，供 DSH（或其它 MCP 客户端）调用。

所有对局操作都先通过 ``RPCBackend.call("gamestate")`` 读取最新状态，在本地
完成阶段、索引和排列校验后才发送写请求；成功时返回精简的 ``StateView``。
工具不向客户端抛异常或堆栈，只返回 ``{ok: true, ...}`` 或
``{ok: false, error: {...}}``。
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from pydantic import Field, ValidationError

from balatro_rpc import BalatroRPC, BalatroRPCError, RPCBackend, create_rpc
from models import (
    RawGameState,
    StateView,
    is_verdant_leaf_boss,
    shop_offers,
)
from run_notes import (
    RunNotesError,
    append_note as persist_note,
    read_notes as load_notes,
)
from thought_log import append_thought, ensure_overlay_running


logger = logging.getLogger("balatrobot_mcp")

MAX_SELECTED_CARDS = 5
ACTIVE_STATES = {"SELECTING_HAND", "SHOP", "SMODS_BOOSTER_OPENED"}
START_MENU_SETTLE_SECONDS = 0.5
START_MENU_POLL_INTERVAL = 0.05
START_MENU_TIMEOUT_SECONDS = 2.0
CASH_OUT_SETTLE_TIMEOUT_SECONDS = 1.0
CASH_OUT_SETTLE_POLL_INTERVAL = 0.05
CASH_OUT_SETTLE_CONFIRMATIONS = 2
SELL_SETTLE_TIMEOUT_SECONDS = 0.8
SELL_SETTLE_POLL_INTERVAL = 0.05
START_DECK_ENUMS = (
    "RED",
    "BLUE",
    "YELLOW",
    "GREEN",
    "BLACK",
    "MAGIC",
    "NEBULA",
    "GHOST",
    "ABANDONED",
    "CHECKERED",
    "ZODIAC",
    "PAINTED",
    "ANAGLYPH",
    "PLASMA",
    "ERRATIC",
)
START_STAKE_ENUMS = (
    "WHITE",
    "RED",
    "GREEN",
    "BLACK",
    "BLUE",
    "PURPLE",
    "ORANGE",
    "GOLD",
)
THOUGHT_FIELD_DESCRIPTION = (
    "请每次必传：1-2句自然口语中文（20-45字），像玩家边打牌边跟朋友吐槽/解说；"
    "所有小丑牌、塔罗/星球/幻灵消耗牌、优惠券、补充包、Boss 盲注等具体牌名"
    "（含常见小丑名、Blueprint/Brainstorm/Vampire 等英文牌名）必须直接使用状态里 "
    "zh_name 给出的游戏官方简体中文译名（如 未断选票、哑剧演员、驾驶执照、黑龟豆、"
    "乌合之众、神秘生物、靛紫之杯、针）；严禁念英文牌名、严禁自己翻译或自创外号"
    "（如禁止叫“吊挂”“拟态”“DL”“神偷”“乌龟豆”“鱼老板”）；"
    "仍允许自然使用阿拉伯数字（如 300分、10和4、25块、底注10）和非具体牌名的通用英文词"
    "（如 Boss、Ante、Tag、Reroll、Steel、Glass、DNA、Buff、Debuff、J/Q/K/A），"
    "无需硬翻成中文或把数字全写汉字；"
    "仍严禁出现 D_Q/S_T/C_A/j_xxx 等牌面代码、长算式堆砌（如 +80+55）或精确零头算账，"
    "直接说“几张杂牌/红桃同花/凑齐了大概四千分”。"
)
ThoughtText = Annotated[
    str,
    Field(description=THOUGHT_FIELD_DESCRIPTION),
]


class ActionError(Exception):
    """可直接返回给 MCP 客户端的业务校验错误。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            error["hint"] = self.hint
        return error


class StateFormatError(Exception):
    """上游返回的 gamestate 与预期的 BalatroBot 结构不符。"""


def _validation_summary(exc: ValidationError) -> str:
    parts: list[str] = []
    errors = exc.errors(include_url=False)
    for item in errors[:3]:
        location = ".".join(str(part) for part in item.get("loc", ())) or "<root>"
        parts.append(f"{location}: {item.get('msg', 'invalid')}")
    if len(errors) > 3:
        parts.append(f"另有 {len(errors) - 3} 项")
    return "; ".join(parts) or "结构校验失败"


def _raw_and_view(payload: Any) -> tuple[RawGameState, StateView]:
    if isinstance(payload, RawGameState):
        raw = payload
    elif isinstance(payload, Mapping):
        try:
            raw = RawGameState.model_validate(payload)
        except ValidationError as exc:
            raise StateFormatError(
                f"gamestate 返回结构无效（{_validation_summary(exc)}）"
            ) from exc
    else:
        raise StateFormatError(
            f"gamestate 返回应为对象，实际为 {type(payload).__name__}"
        )
    try:
        view = StateView.from_raw(raw)
    except ValidationError as exc:
        raise StateFormatError(
            f"gamestate 无法转换为精简状态（{_validation_summary(exc)}）"
        ) from exc
    return raw, view


def _state_response(view: StateView) -> dict[str, Any]:
    return {"ok": True, "state": view.to_dict()}


def _error_response(error: dict[str, Any]) -> dict[str, Any]:
    return {"ok": False, "error": error}


def _handle_exception(exc: BaseException, *, operation: str) -> dict[str, Any]:
    if isinstance(exc, ActionError):
        return _error_response(exc.to_dict())
    if isinstance(exc, BalatroRPCError):
        return _error_response(exc.to_dict())
    if isinstance(exc, RunNotesError):
        return _error_response(exc.to_dict())
    if isinstance(exc, StateFormatError):
        return _error_response(
            {
                "code": "RPC_INVALID_RESPONSE",
                "message": str(exc),
                "hint": (
                    "请核对 BalatroBot 版本；若操作已经送达游戏，"
                    "先调用 get_state 确认状态再决定是否重试。"
                ),
            }
        )
    logger.exception("Unexpected error during %s", operation)
    return _error_response(
        {
            "code": "INTERNAL_ERROR",
            "message": f"{operation} 发生内部错误，未返回堆栈信息。",
            "hint": (
                "请查看 MCP Server 的 stderr 日志；"
                "若操作可能已送达游戏，先调用 get_state 核对状态。"
            ),
        }
    )


class _OverlayLaunchTracker:
    """跟踪对局进度，在新局/主菜单/会话切换时允许重新探测悬浮窗。

    同一局进行中保持“最多自动拉起一次”，避免用户手动关窗后每步弹窗；
    当首次看到 ``MENU`` / ``GAME_OVER`` / ``round_num == 0`` 或探测到
    对局进度回退（换新局）时，允许带 ``force_retry=True`` 重新探测互斥量。
    """

    def __init__(self) -> None:
        self._fresh_token: tuple[Any, ...] | None = None
        self._last_progress: tuple[int, int] | None = None

    @staticmethod
    def _fresh_token_for(view: StateView) -> tuple[Any, ...] | None:
        if view.state == "MENU":
            return ("menu",)
        if view.state == "GAME_OVER":
            return ("game_over",)
        if view.round_num == 0:
            return ("fresh_run", view.ante_num, view.deck, view.stake)
        return None

    def should_force_retry(self, view: StateView) -> bool:
        fresh_token = self._fresh_token_for(view)
        progress = (view.ante_num, view.round_num)
        new_run_progress = (
            self._last_progress is not None
            and progress < self._last_progress
        )
        force_retry = False
        if fresh_token is not None:
            if fresh_token != self._fresh_token:
                force_retry = True
            self._fresh_token = fresh_token
        else:
            # 进入对局中段后清空新局标记，下一次新局/回合归零可再次触发。
            self._fresh_token = None
            if new_run_progress:
                force_retry = True
        self._last_progress = progress
        return force_retry

    def mark_context(self, view: StateView) -> None:
        """记录已显式强制探测过的新局上下文，避免下一步立即重复探测。"""

        self._fresh_token = self._fresh_token_for(view)
        self._last_progress = (view.ante_num, view.round_num)


async def _fetch_state(
    backend: RPCBackend,
    *,
    overlay_tracker: _OverlayLaunchTracker | None = None,
    trigger_overlay: bool = True,
) -> tuple[RawGameState, StateView]:
    payload = await backend.call("gamestate")
    raw, view = _raw_and_view(payload)
    # 只有真实拿到并解析出游戏状态后才尝试拉起悬浮窗；仅启动 MCP/DSH 不弹窗。
    if trigger_overlay:
        if overlay_tracker is not None and overlay_tracker.should_force_retry(view):
            ensure_overlay_running(force_retry=True)
        else:
            ensure_overlay_running()
    return raw, view


async def _call_and_view(
    backend: RPCBackend,
    method: str,
    params: Mapping[str, Any] | None = None,
) -> StateView:
    payload = await backend.call(method, params)
    _, view = _raw_and_view(payload)
    return view


def _record_thought(view: StateView, action: str, thought: str) -> None:
    """在写 RPC 发出前记录决策理由；失败只记 stderr，不影响对局。"""

    try:
        append_thought(
            action,
            thought,
            ante=view.ante_num,
            round_num=view.round_num,
        )
    except Exception as exc:  # noqa: BLE001 - 字幕故障不得阻断任何动作
        print(f"[thought_log] 记录思考失败: {exc}", file=sys.stderr)


async def _wait_for_stable_menu(backend: RPCBackend) -> StateView:
    """menu 后轮询至 MENU，等待约 0.5 秒缓冲并再次确认仍为 MENU。"""

    loop = asyncio.get_running_loop()
    deadline = loop.time() + START_MENU_TIMEOUT_SECONDS
    last_state = "UNKNOWN"
    while True:
        _, view = await _fetch_state(backend, trigger_overlay=False)
        last_state = view.state
        if last_state == "MENU":
            break
        if loop.time() >= deadline:
            raise ActionError(
                "INVALID_STATE",
                f"调用 menu 后等待 {START_MENU_TIMEOUT_SECONDS:.1f} 秒，"
                f"gamestate 仍未进入 MENU（最后状态: {last_state}），未发送 start。",
                hint="请先调用 get_state 确认游戏是否已回到主菜单，再重试 start_run。",
            )
        await asyncio.sleep(START_MENU_POLL_INTERVAL)

    await asyncio.sleep(START_MENU_SETTLE_SECONDS)
    _, stable_view = await _fetch_state(backend, trigger_overlay=False)
    if stable_view.state != "MENU":
        raise ActionError(
            "INVALID_STATE",
            f"等待主菜单缓冲后状态变为 {stable_view.state}，未发送 start。",
            hint="请先调用 get_state 确认当前状态后重试 start_run。",
        )
    return stable_view


def _looks_like_mock_backend(backend: Any, *, depth: int = 0) -> bool:
    """识别 MockRPC（含测试里的录制包装器），避免对其稳定快照做额外轮询。"""

    if depth > 3:
        return False
    if type(backend).__name__ == "MockRPC":
        return True
    inner = getattr(backend, "inner", None)
    if inner is not None and inner is not backend:
        return _looks_like_mock_backend(inner, depth=depth + 1)
    return False


def _cash_out_needs_settle(view: StateView, *, mock_like: bool) -> bool:
    if view.state != "SHOP":
        return False
    if len(view.shop) == 0:
        return True
    if not mock_like and view.current_score > 0:
        return True
    return False


def _cash_out_fingerprint(view: StateView) -> tuple[Any, ...]:
    return (
        view.money,
        view.current_score,
        view.reroll_cost,
        tuple(
            (offer.kind, offer.key, offer.price) for offer in view.shop
        ),
        tuple(view.used_vouchers or ()),
    )


async def _settle_cash_out_view(
    backend: RPCBackend,
    view: StateView,
    *,
    timeout: float,
    poll_interval: float,
) -> StateView:
    """短轮询确认 cash_out 后的 SHOP 已稳定，避免返回空商店/旧价格。"""

    if view.state != "SHOP":
        return view
    mock_like = _looks_like_mock_backend(backend)
    real_backend = isinstance(backend, BalatroRPC)
    if not real_backend and not _cash_out_needs_settle(
        view, mock_like=mock_like
    ):
        return view
    if timeout <= 0:
        return view

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    last = view
    previous_key: tuple[Any, ...] | None = None
    stable_reads = 0
    if (
        real_backend
        and len(view.shop) > 0
        and view.current_score <= 0
    ):
        previous_key = _cash_out_fingerprint(view)
        stable_reads = 1
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        delay = min(max(poll_interval, 0.0), remaining)
        if delay > 0:
            await asyncio.sleep(delay)
        _, candidate = await _fetch_state(backend)
        if candidate.state != "SHOP":
            return candidate
        last = candidate
        if real_backend:
            settled = (
                len(candidate.shop) > 0 and candidate.current_score <= 0
            )
        else:
            settled = len(candidate.shop) > 0
        if not settled:
            previous_key = None
            stable_reads = 0
            continue

        key = _cash_out_fingerprint(candidate)
        if key == previous_key:
            stable_reads += 1
        else:
            previous_key = key
            stable_reads = 1
        if stable_reads >= CASH_OUT_SETTLE_CONFIRMATIONS:
            return candidate
    return last


def _is_all_hand_debuffed(view: StateView) -> bool:
    return bool(view.hand) and all(card.debuff is True for card in view.hand)


def _sell_needs_verdant_settle(
    pre_view: StateView,
    post_view: StateView,
    *,
    joker_sold: bool,
) -> bool:
    if not joker_sold or pre_view.state != "SELECTING_HAND":
        return False
    if post_view.state != "SELECTING_HAND":
        return False
    if not _is_all_hand_debuffed(post_view):
        return False
    if pre_view.current_blind != "boss":
        return False
    boss = pre_view.blinds.get("boss")
    if is_verdant_leaf_boss(boss):
        return True
    return any(card.debuff is True for card in pre_view.hand)


async def _settle_verdant_leaf_sell_view(
    backend: RPCBackend,
    view: StateView,
    *,
    timeout: float,
    poll_interval: float,
    overlay_tracker: "_OverlayLaunchTracker | None" = None,
) -> StateView:
    """短轮询等待 Verdant Leaf 卖小丑后的 debuff 解除；超时返回最新状态。"""

    if timeout <= 0 or not _is_all_hand_debuffed(view):
        return view
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    last = view
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        delay = min(max(poll_interval, 0.0), remaining)
        if delay > 0:
            await asyncio.sleep(delay)
        _, candidate = await _fetch_state(
            backend, overlay_tracker=overlay_tracker
        )
        last = candidate
        if candidate.state != "SELECTING_HAND":
            return candidate
        if not _is_all_hand_debuffed(candidate):
            return candidate
    return last


def _range_hint(total: int) -> str:
    if total <= 0:
        return "当前没有有效索引"
    if total == 1:
        return "有效索引: 0"
    return f"有效索引: 0..{total - 1}"


def _require_target_index(
    target_index: int | None,
    *,
    total: int,
    label: str,
) -> int:
    if target_index is None:
        raise ActionError(
            "BAD_REQUEST",
            f"{label}需要提供 target_index",
            hint=_range_hint(total),
        )
    if (
        isinstance(target_index, bool)
        or not isinstance(target_index, int)
        or target_index < 0
        or target_index >= total
    ):
        raise ActionError(
            "BAD_REQUEST",
            f"{label}的 target_index={target_index!r} 越界或不是合法整数",
            hint=_range_hint(total),
        )
    return target_index


def _reject_target_index(target_index: int | None, *, action: str) -> None:
    if target_index is not None:
        raise ActionError(
            "BAD_REQUEST",
            f"shop_action({action!r}) 不接受 target_index",
        )


def _reject_card_indices(
    card_indices: list[int] | None, *, action: str
) -> None:
    if card_indices is not None:
        raise ActionError(
            "BAD_REQUEST",
            f"shop_action({action!r}) 不接受 card_indices",
        )


def _validate_hand_selection(
    indices: Sequence[int],
    hand_size: int,
    *,
    label: str = "indices",
) -> list[int]:
    if isinstance(indices, (str, bytes)) or not isinstance(indices, Sequence):
        raise ActionError("BAD_REQUEST", f"{label} 必须是整数列表")
    if len(indices) == 0:
        raise ActionError("BAD_REQUEST", f"{label} 不能为空，至少选择 1 张手牌")
    if len(indices) > MAX_SELECTED_CARDS:
        raise ActionError(
            "BAD_REQUEST",
            f"{label} 最多选择 {MAX_SELECTED_CARDS} 张手牌，收到 {len(indices)} 张",
        )
    normalized: list[int] = []
    seen: set[int] = set()
    for value in indices:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ActionError(
                "BAD_REQUEST", f"{label} 只能包含整数，收到 {value!r}"
            )
        if value < 0 or value >= hand_size:
            raise ActionError(
                "BAD_REQUEST",
                f"手牌索引越界: {value}",
                hint=f"当前手牌共 {hand_size} 张，" + _range_hint(hand_size),
            )
        if value in seen:
            raise ActionError(
                "BAD_REQUEST", f"{label} 包含重复的手牌索引: {value}"
            )
        seen.add(value)
        normalized.append(value)
    return normalized


def _validate_order(
    order: Sequence[int],
    item_count: int,
    item_name: str = "小丑牌",
) -> list[int]:
    if isinstance(order, (str, bytes)) or not isinstance(order, Sequence):
        raise ActionError("BAD_REQUEST", "order 必须是整数列表")
    if len(order) != item_count:
        raise ActionError(
            "BAD_REQUEST",
            f"order 长度必须等于{item_name}数量 {item_count}，收到 {len(order)}",
            hint=f"order 必须是 0..{item_count - 1} 的完整排列"
            if item_count
            else f"当前没有{item_name}，order 必须为空列表 []",
        )
    normalized: list[int] = []
    seen: set[int] = set()
    for value in order:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ActionError(
                "BAD_REQUEST", f"order 只能包含整数，收到 {value!r}"
            )
        normalized.append(value)
        seen.add(value)
    expected = set(range(item_count))
    if seen != expected or len(seen) != len(order):
        raise ActionError(
            "BAD_REQUEST",
            f"order 必须是 0..{item_count - 1} 的完整排列，收到 {normalized}",
            hint=(
                "顺序表示新位置对应的旧索引：例如 [1, 0] 表示交换前两张"
                f"{item_name}；不能重复、遗漏或越界。"
            ),
        )
    return normalized


_EDITIONLESS_JOKER_CONSUMABLES: dict[str, str] = {
    "c_ectoplasm": "Ectoplasm",
    "c_hex": "Hex",
    "c_wheel_of_fortune": "The Wheel of Fortune",
}


def _validate_consumable_use_preconditions(
    card_key: str | None,
    view: StateView,
    *,
    in_pack: bool,
) -> None:
    """按原版 can_use_consumeable/check_use 条件拦截会崩溃的消耗牌使用。"""

    if not isinstance(card_key, str) or not card_key.strip():
        return
    key = card_key.strip().lower()
    card_label = _EDITIONLESS_JOKER_CONSUMABLES.get(key)
    if card_label is not None:
        if any(joker.edition is None for joker in view.jokers):
            return
        reason = (
            "当前所有小丑牌都已有版本（FOIL/HOLO/POLYCHROME/NEGATIVE），没有无版本小丑"
            if view.jokers
            else "当前没有小丑牌，也没有无版本小丑"
        )
        hint = (
            "没有无版本小丑时使用会找不到合法目标；请改选包内其他牌或跳过（skip）。"
            if in_pack
            else "没有无版本小丑时使用会找不到合法目标；请先获得至少一张无版本小丑，或改用其他消耗牌。"
        )
        raise ActionError(
            "NOT_ALLOWED",
            f"{reason}，不能使用 {card_label}（{key}）",
            hint=hint,
        )

    if key != "c_ankh":
        return

    joker_count = len(view.jokers)
    limit = view.joker_limit
    if joker_count == 0:
        hint = (
            "Ankh 需要至少 1 张小丑且槽位上限大于 1；请改选包内其他牌或跳过（skip）。"
            if in_pack
            else "请先获得至少 1 张小丑，或改用其他消耗牌。"
        )
        raise ActionError(
            "NOT_ALLOWED",
            "当前没有小丑牌，不能使用 Ankh（原版需要至少 1 张小丑，且小丑槽位上限大于 1）",
            hint=hint,
        )
    if limit is not None and limit <= 1:
        hint = (
            "小丑槽位上限必须大于 1；请改选包内其他牌或跳过（skip）。"
            if in_pack
            else "小丑槽位上限必须大于 1；请改用其他消耗牌。"
        )
        raise ActionError(
            "NOT_ALLOWED",
            f"小丑牌槽位上限为 {limit}，不能使用 Ankh",
            hint=hint,
        )
    if limit is not None and joker_count >= limit:
        hint = (
            "小丑牌槽位已满，原版 Ankh 需要至少 1 个空槽位；请改选包内其他牌或跳过（skip）。"
            if in_pack
            else "请先腾出至少 1 个小丑槽位，或改用其他消耗牌。"
        )
        raise ActionError(
            "NOT_ALLOWED",
            f"小丑牌槽位已满（{joker_count}/{limit}），不能使用 Ankh（原版满槽时即使存在非永恒小丑也不会放行，需要至少 1 个空槽位）",
            hint=hint,
        )


def create_server(
    backend: RPCBackend | None = None,
    *,
    notes_path: str | os.PathLike[str] | None = None,
    cash_out_settle_timeout: float | None = None,
    cash_out_settle_poll_interval: float | None = None,
    sell_settle_timeout: float | None = None,
    sell_settle_poll_interval: float | None = None,
) -> FastMCP:
    """组装并返回注册了 10 个工具的 FastMCP Server。"""

    rpc = backend if backend is not None else create_rpc()
    settle_timeout = (
        CASH_OUT_SETTLE_TIMEOUT_SECONDS
        if cash_out_settle_timeout is None
        else cash_out_settle_timeout
    )
    settle_poll_interval = (
        CASH_OUT_SETTLE_POLL_INTERVAL
        if cash_out_settle_poll_interval is None
        else cash_out_settle_poll_interval
    )
    sell_timeout = (
        SELL_SETTLE_TIMEOUT_SECONDS
        if sell_settle_timeout is None
        else sell_settle_timeout
    )
    sell_poll_interval = (
        SELL_SETTLE_POLL_INTERVAL
        if sell_settle_poll_interval is None
        else sell_settle_poll_interval
    )
    overlay_tracker = _OverlayLaunchTracker()
    server = FastMCP(
        name="balatrobot-mcp",
        instructions=(
            "Balatro 对局控制。先用 get_state 读取精简状态；所有列表索引均为 "
            "0-based。写操作会再次读取最新状态校验阶段/索引，成功后返回新状态。"
            "需要目标手牌的消耗牌或开包选项使用 shop_action 的 card_indices。"
            "重排手牌顺序用 reorder_hand（仅 SELECTING_HAND 或 "
            "SMODS_BOOSTER_OPENED，order 为完整排列）。"
            "核心铁律：每次动作前先读取并处理 state.alerts；成就模式下 "
            "start_run 禁止传 seed（必须随机种子开局）；每次调用动作工具必须传 "
            "thought，用 1-2 句自然口语中文（20-45 字）说明本步决策理由，"
            "供实时悬浮窗显示并可直接朗读；"
            "对局期间只允许使用 mcp__balatro__* 工具和上下文压缩工具 compress。"
            "默认仅在 MENU 或 GAME_OVER 时可用 start_run 开新局；"
            "对局进行中传 force=True 才会主动弃局重开。"
        ),
        strict_input_validation=True,
    )

    @server.tool(
        name="get_state",
        description=(
            "读取 Balatro 当前局势的精简 StateView（手牌/小丑/消耗牌/商店/盲注"
            "目标分/当前得分等）。只读，不会改变游戏状态。"
        ),
    )
    async def get_state() -> dict[str, Any]:
        try:
            _, view = await _fetch_state(rpc, overlay_tracker=overlay_tracker)
            return _state_response(view)
        except Exception as exc:  # noqa: BLE001 - 工具边界统一转成错误信封
            return _handle_exception(exc, operation="get_state")

    @server.tool(
        name="select_blind",
        description=(
            "在 BLIND_SELECT 阶段选择 blind：action='play' 进入当前盲注并开始"
            "选牌；action='skip' 跳过当前非 Boss 盲注并留在选择界面。"
        ),
    )
    async def select_blind(
        action: Literal["play", "skip"],
        thought: ThoughtText = "",
    ) -> dict[str, Any]:
        try:
            if action not in {"play", "skip"}:
                raise ActionError(
                    "BAD_REQUEST", "action 必须是 'play' 或 'skip'"
                )
            _, view = await _fetch_state(rpc, overlay_tracker=overlay_tracker)
            if view.state != "BLIND_SELECT":
                raise ActionError(
                    "INVALID_STATE",
                    f"当前状态 {view.state} 不能选择盲注，需要 BLIND_SELECT",
                    hint="先完成当前回合，或从 ROUND_EVAL/SHOP 推进到盲注选择。",
                )
            if action == "skip":
                if view.current_blind == "boss":
                    raise ActionError(
                        "NOT_ALLOWED",
                        "Boss 盲注不能跳过，请选择 play",
                    )
                _record_thought(view, "select_blind", thought)
                new_view = await _call_and_view(rpc, "skip")
            else:
                _record_thought(view, "select_blind", thought)
                new_view = await _call_and_view(rpc, "select")
            return _state_response(new_view)
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="select_blind")

    @server.tool(
        name="play_cards",
        description=(
            "在 SELECTING_HAND 阶段打出手牌。indices 是当前 hand 的 0-based 索引，"
            "1~5 张、不可重复；可选 move_first 指定 indices 中的一张牌，出牌前"
            "先把它移到最左侧成为第 1 张计分牌（适用于 Hanging Chad / "
            "Photograph 等，已在最左时自动跳过重排）；成功后返回出牌后的新状态"
            "（可能进入 ROUND_EVAL 或 GAME_OVER）。"
        ),
    )
    async def play_cards(
        indices: list[int],
        thought: ThoughtText = "",
        move_first: int | None = None,
    ) -> dict[str, Any]:
        try:
            _, view = await _fetch_state(rpc, overlay_tracker=overlay_tracker)
            if view.state != "SELECTING_HAND":
                raise ActionError(
                    "INVALID_STATE",
                    f"当前状态 {view.state} 不能出牌，需要 SELECTING_HAND",
                )
            selected = _validate_hand_selection(indices, len(view.hand))
            if move_first is not None:
                if isinstance(move_first, bool) or not isinstance(
                    move_first, int
                ):
                    raise ActionError(
                        "BAD_REQUEST",
                        f"move_first 必须是非 bool 的整数手牌索引，收到 {move_first!r}",
                        hint=(
                            "move_first 用于指定要移到最左侧的首张计分牌，"
                            "必须是 indices 中的 0-based 整数索引。"
                        ),
                    )
                if move_first not in selected:
                    raise ActionError(
                        "BAD_REQUEST",
                        f"move_first={move_first} 必须在 indices={selected} 中",
                        hint=(
                            "move_first 只能选择本次要打出的牌（indices 内）之一，"
                            "不能指定未打出的手牌。"
                        ),
                    )
            _record_thought(view, "play_cards", thought)
            mapped_selected = selected
            if (
                move_first is not None
                and move_first != min(selected)
            ):
                new_order = [move_first] + [
                    index
                    for index in range(len(view.hand))
                    if index != move_first
                ]
                await rpc.call("rearrange", {"hand": new_order})
                position_map = {
                    old_index: new_index
                    for new_index, old_index in enumerate(new_order)
                }
                mapped_selected = [
                    position_map[index] for index in selected
                ]
            new_view = await _call_and_view(
                rpc, "play", {"cards": mapped_selected}
            )
            return _state_response(new_view)
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="play_cards")

    @server.tool(
        name="discard_cards",
        description=(
            "在 SELECTING_HAND 阶段弃掉手牌并补牌。indices 是当前 hand 的 0-based "
            "索引，1~5 张、不可重复；返回弃牌后的新状态。"
        ),
    )
    async def discard_cards(
        indices: list[int],
        thought: ThoughtText = "",
    ) -> dict[str, Any]:
        try:
            _, view = await _fetch_state(rpc, overlay_tracker=overlay_tracker)
            if view.state != "SELECTING_HAND":
                raise ActionError(
                    "INVALID_STATE",
                    f"当前状态 {view.state} 不能弃牌，需要 SELECTING_HAND",
                )
            selected = _validate_hand_selection(indices, len(view.hand))
            if view.discards_left <= 0:
                raise ActionError(
                    "NOT_ALLOWED", "本回合已没有弃牌次数（discards_left=0）"
                )
            _record_thought(view, "discard_cards", thought)
            new_view = await _call_and_view(rpc, "discard", {"cards": selected})
            return _state_response(new_view)
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="discard_cards")

    @server.tool(
        name="reorder_jokers",
        description=(
            "重排小丑牌顺序（会影响计分）。order 是新排列对应的旧 0-based 索引，"
            "必须恰为 0..len(jokers)-1 的完整排列，例如 [1,0] 表示交换前两张。"
            "可在 SELECTING_HAND、SHOP 或开卡包阶段使用。"
        ),
    )
    async def reorder_jokers(
        order: list[int],
        thought: ThoughtText = "",
    ) -> dict[str, Any]:
        try:
            _, view = await _fetch_state(rpc, overlay_tracker=overlay_tracker)
            if view.state not in ACTIVE_STATES:
                raise ActionError(
                    "INVALID_STATE",
                    f"当前状态 {view.state} 不能重排小丑牌，需要 "
                    "SELECTING_HAND、SHOP 或 SMODS_BOOSTER_OPENED",
                )
            if len(view.jokers) == 0:
                raise ActionError("NOT_ALLOWED", "当前没有小丑牌可重排")
            normalized = _validate_order(order, len(view.jokers))
            _record_thought(view, "reorder_jokers", thought)
            new_view = await _call_and_view(
                rpc, "rearrange", {"jokers": normalized}
            )
            return _state_response(new_view)
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="reorder_jokers")

    @server.tool(
        name="reorder_hand",
        description=(
            "重排手牌顺序（会影响计分与塔罗牌目标）。order 是新排列对应的旧 "
            "0-based 索引，必须恰为 0..len(hand)-1 的完整排列，例如 [1,0] 表示"
            "交换前两张；仅可在 SELECTING_HAND 或开卡包阶段使用。"
        ),
    )
    async def reorder_hand(
        order: list[int],
        thought: ThoughtText = "",
    ) -> dict[str, Any]:
        try:
            _, view = await _fetch_state(rpc, overlay_tracker=overlay_tracker)
            if view.state not in {"SELECTING_HAND", "SMODS_BOOSTER_OPENED"}:
                raise ActionError(
                    "INVALID_STATE",
                    f"当前状态 {view.state} 不能重排手牌，需要 "
                    "SELECTING_HAND 或 SMODS_BOOSTER_OPENED",
                )
            if len(view.hand) == 0:
                raise ActionError("NOT_ALLOWED", "当前没有手牌可重排")
            normalized = _validate_order(order, len(view.hand), "手牌")
            _record_thought(view, "reorder_hand", thought)
            new_view = await _call_and_view(
                rpc, "rearrange", {"hand": normalized}
            )
            return _state_response(new_view)
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="reorder_hand")

    @server.tool(
        name="shop_action",
        description=(
            "执行商店/牌局推进操作。action='buy'：SHOP 阶段；target_index 是 "
            "StateView.shop 的统一 0-based 索引（卡片→优惠券→卡包）。"
            "action='sell'：SELECTING_HAND/SHOP 阶段；target_index 先小丑牌后消耗牌。"
            "action='reroll'：SHOP 阶段，不接受任何索引。"
            "action='use'：SELECTING_HAND/SHOP 阶段使用消耗牌（target_index 为 "
            "consumables 索引）；SMODS_BOOSTER_OPENED 阶段则选择开包选项 "
            "（target_index 为 pack 索引）。需要目标手牌时在 card_indices 传入 "
            "当前 hand 的 1~5 个 0-based 索引（绝不传牌名）；不需要时不传。"
            "action='next_round'：SHOP→next_round；ROUND_EVAL→cash_out；"
            "开包阶段→跳过剩余选项（pack skip=true）；不接受 target_index/card_indices。"
        ),
    )
    async def shop_action(
        action: Literal["buy", "sell", "reroll", "use", "next_round"],
        target_index: int | None = None,
        card_indices: list[int] | None = None,
        thought: ThoughtText = "",
    ) -> dict[str, Any]:
        try:
            raw, view = await _fetch_state(rpc, overlay_tracker=overlay_tracker)

            if action == "buy":
                _reject_card_indices(card_indices, action="buy")
                if view.state != "SHOP":
                    raise ActionError(
                        "INVALID_STATE",
                        f"当前状态 {view.state} 不能购买，需要 SHOP",
                    )
                offers = shop_offers(raw)
                index = _require_target_index(
                    target_index, total=len(offers), label="商店购买"
                )
                offer = offers[index]
                _record_thought(view, "shop:buy", thought)
                new_view = await _call_and_view(
                    rpc, "buy", {offer.kind: offer.kind_index}
                )
                return _state_response(new_view)

            if action == "sell":
                _reject_card_indices(card_indices, action="sell")
                if view.state not in {"SELECTING_HAND", "SHOP"}:
                    raise ActionError(
                        "INVALID_STATE",
                        f"当前状态 {view.state} 不能出售，需要 SELECTING_HAND 或 SHOP",
                    )
                joker_count = len(view.jokers)
                total_owned = joker_count + len(view.consumables)
                index = _require_target_index(
                    target_index, total=total_owned, label="出售"
                )
                if index < joker_count:
                    params: dict[str, Any] = {"joker": index}
                    joker_sold = True
                else:
                    params = {"consumable": index - joker_count}
                    joker_sold = False
                _record_thought(view, "shop:sell", thought)
                new_view = await _call_and_view(rpc, "sell", params)
                if _sell_needs_verdant_settle(
                    view, new_view, joker_sold=joker_sold
                ):
                    new_view = await _settle_verdant_leaf_sell_view(
                        rpc,
                        new_view,
                        timeout=sell_timeout,
                        poll_interval=sell_poll_interval,
                        overlay_tracker=overlay_tracker,
                    )
                return _state_response(new_view)

            if action == "reroll":
                _reject_target_index(target_index, action="reroll")
                _reject_card_indices(card_indices, action="reroll")
                if view.state != "SHOP":
                    raise ActionError(
                        "INVALID_STATE",
                        f"当前状态 {view.state} 不能重掷商店，需要 SHOP",
                    )
                _record_thought(view, "shop:reroll", thought)
                new_view = await _call_and_view(rpc, "reroll")
                return _state_response(new_view)

            if action == "use":
                if view.state == "SMODS_BOOSTER_OPENED":
                    index = _require_target_index(
                        target_index,
                        total=len(view.pack),
                        label="卡包选项",
                    )
                    pack_card = view.pack[index]
                    _validate_consumable_use_preconditions(
                        pack_card.key, view, in_pack=True
                    )
                    params = {"card": index}
                    if card_indices is not None:
                        targets = _validate_hand_selection(
                            card_indices,
                            len(view.hand),
                            label="card_indices",
                        )
                        params["targets"] = targets
                    _record_thought(view, "shop:use", thought)
                    new_view = await _call_and_view(rpc, "pack", params)
                    return _state_response(new_view)

                if view.state in {"SELECTING_HAND", "SHOP"}:
                    index = _require_target_index(
                        target_index,
                        total=len(view.consumables),
                        label="消耗牌",
                    )
                    consumable = view.consumables[index]
                    _validate_consumable_use_preconditions(
                        consumable.key, view, in_pack=False
                    )
                    params = {"consumable": index}
                    if card_indices is not None:
                        if view.state != "SELECTING_HAND":
                            raise ActionError(
                                "INVALID_STATE",
                                "需要目标手牌的消耗牌只能在 SELECTING_HAND 阶段使用",
                                hint="请先 select_blind('play') 或下一回合再使用。",
                            )
                        params["cards"] = _validate_hand_selection(
                            card_indices,
                            len(view.hand),
                            label="card_indices",
                        )
                    _record_thought(view, "shop:use", thought)
                    new_view = await _call_and_view(rpc, "use", params)
                    return _state_response(new_view)

                raise ActionError(
                    "INVALID_STATE",
                    f"当前状态 {view.state} 不能使用消耗牌或选择卡包选项",
                )

            if action == "next_round":
                _reject_target_index(target_index, action="next_round")
                _reject_card_indices(card_indices, action="next_round")
                if view.state == "SHOP":
                    method, params = "next_round", None
                elif view.state == "ROUND_EVAL":
                    # Mod 的 cash_out 端点会在通关弹窗（won=True）时先关闭弹窗并等待结算就绪。
                    method, params = "cash_out", None
                elif view.state == "SMODS_BOOSTER_OPENED":
                    method, params = "pack", {"skip": True}
                else:
                    raise ActionError(
                        "INVALID_STATE",
                        f"当前状态 {view.state} 不能推进：next_round 需要 SHOP、"
                        "ROUND_EVAL 或 SMODS_BOOSTER_OPENED",
                    )
                _record_thought(view, "shop:next_round", thought)
                new_view = await _call_and_view(rpc, method, params)
                if method == "cash_out":
                    new_view = await _settle_cash_out_view(
                        rpc,
                        new_view,
                        timeout=settle_timeout,
                        poll_interval=settle_poll_interval,
                    )
                return _state_response(new_view)

            raise ActionError(
                "BAD_REQUEST",
                f"未知 shop_action: {action!r}",
            )
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="shop_action")

    @server.tool(
        name="save_run_note",
        description=(
            "保存一条跨局可读的对局笔记（死因、关键决策、策略教训等）到本地 "
            "memory.json，自动附加 UTC 时间戳。note 为 1~4000 字符的非空字符串。"
        ),
    )
    async def save_run_note(note: str) -> dict[str, Any]:
        try:
            entry, count = persist_note(note, path=notes_path)
            return {"ok": True, "count": count, "note": entry}
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="save_run_note")

    @server.tool(
        name="read_run_notes",
        description=(
            "读取本地 memory.json 中保存的全部对局笔记（按追加顺序，含 UTC 时间戳"
            "与总条数）。只读；文件不存在时返回空列表。"
        ),
    )
    async def read_run_notes() -> dict[str, Any]:
        try:
            notes = load_notes(path=notes_path)
            return {"ok": True, "count": len(notes), "notes": notes}
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="read_run_notes")

    @server.tool(
        name="start_run",
        description=(
            "开始新一局。MENU 直接调用 RPC start；GAME_OVER 先调用 menu 返回主菜单，"
            "轮询确认 MENU 并等待约 0.5 秒后再 start。其他对局状态默认拦截且不会发送"
            "任何写 RPC；传 force=True 会先调用 menu 回到主菜单，确认 MENU 并等待"
            "约 0.5 秒后再 start（主动弃局重开）。所有 deck/stake/seed 参数校验都在"
            "读取 gamestate 和发送任何 RPC 之前完成。deck 可选值: RED/BLUE/"
            "YELLOW/GREEN/BLACK/MAGIC/"
            "NEBULA/GHOST/ABANDONED/CHECKERED/ZODIAC/PAINTED/ANAGLYPH/PLASMA/"
            "ERRATIC。stake 可选值: WHITE/RED/GREEN/BLACK/BLUE/PURPLE/ORANGE/"
            "GOLD。seed 为可选字符串，省略或 None 表示随机种子；空字符串或纯空白"
            "会被拒绝。"
        ),
    )
    async def start_run(
        deck: str = "RED",
        stake: str = "WHITE",
        seed: str | None = None,
        force: bool = False,
        thought: ThoughtText = "",
    ) -> dict[str, Any]:
        try:
            # 参数校验必须先于读取 gamestate 和发送任何写 RPC。
            if not isinstance(deck, str) or deck not in START_DECK_ENUMS:
                raise ActionError(
                    "BAD_REQUEST",
                    f"无效的 deck={deck!r}；可选值: {', '.join(START_DECK_ENUMS)}",
                )
            if not isinstance(stake, str) or stake not in START_STAKE_ENUMS:
                raise ActionError(
                    "BAD_REQUEST",
                    f"无效的 stake={stake!r}；可选值: {', '.join(START_STAKE_ENUMS)}",
                )
            if seed is not None and not isinstance(seed, str):
                raise ActionError(
                    "BAD_REQUEST", "seed 必须是字符串或 None"
                )
            if isinstance(seed, str) and not seed.strip():
                raise ActionError(
                    "BAD_REQUEST",
                    "seed 不能为空字符串或纯空白",
                    hint="请省略 seed 或传 None 使用随机种子；本次未发送任何 RPC。",
                )
            if not isinstance(force, bool):
                raise ActionError("BAD_REQUEST", "force 必须是布尔值")

            params: dict[str, Any] = {"deck": deck, "stake": stake}
            if seed is not None:
                params["seed"] = seed

            _, view = await _fetch_state(rpc, trigger_overlay=False)
            if view.state not in {"MENU", "GAME_OVER"} and not force:
                raise ActionError(
                    "INVALID_STATE",
                    f"当前状态 {view.state} 不能开新局；只有 MENU 或 GAME_OVER "
                    "可以调用 start_run",
                    hint=(
                        "对局进行中不会自动重开；如确需放弃当前对局重开，"
                        "请传 force=True，或先手动退出到主菜单。"
                    ),
                )
            _record_thought(view, "start_run", thought)
            if view.state == "GAME_OVER" or (
                force and view.state != "MENU"
            ):
                await _call_and_view(rpc, "menu")
                await _wait_for_stable_menu(rpc)
            try:
                new_view = await _call_and_view(rpc, "start", params)
            except BalatroRPCError as exc:
                if "viewed_back" in str(exc) and "start.lua" in str(exc):
                    raise ActionError(
                        "UPSTREAM_INCOMPATIBLE",
                        "BalatroBot 的 start 端点仍因 G.GAME.viewed_back 为 nil "
                        "失败；未重试 start。",
                        hint=(
                            "这是 Steamodded 主菜单与 BalatroBot start.lua 的兼容问题："
                            "run_select_galdur 不初始化 viewed_back，并非单纯等待不足。"
                            "需在 start.lua 中当 G.GAME.viewed_back 为空时先执行 "
                            "G.GAME.viewed_back = Back(deck_data)，再重启游戏加载改动。"
                        ),
                    ) from exc
                raise
            # 开新局后强制重新探测互斥量：旧会话曾拉起/关窗也能立刻恢复。
            ensure_overlay_running(force_retry=True)
            overlay_tracker.mark_context(new_view)
            return _state_response(new_view)
        except Exception as exc:  # noqa: BLE001
            return _handle_exception(exc, operation="start_run")

    return server


def main() -> None:
    """以 stdio 启动 MCP Server；stdout 只用于协议，日志写入 stderr。"""

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    server = create_server()
    server.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
