"""本地扑克牌型识别与保守估分，供 StateView.best_plays 使用。

这里不是完整的 Balatro 计分引擎，而是帮助决策的保守估算：

- 完整枚举 1–5 张手牌组合；Wild 可补任意花色，Stone 不参与点数/花色判定；
- Debuff 牌仍参与牌型构成，但不提供自身筹码、增强、版本和重触发；
- 背面朝上的暗牌（state.hidden / face_down）不参与候选组合、留手加成或 Joker
  效果解析；暗牌的身份与数值一律不读取，避免从估分反推隐藏信息；
- 只计入无随机性的固定牌面效果、可直接解析且无条件的 Joker 数值效果；
- 支持常见确定性小丑、版本、重触发、留手效果与 Blueprint/Brainstorm 复制；
- 支持 Plasma 牌组结算、中文/英文 Joker effect 解析与常见 Boss 约束。

估分从 1 级牌型底分开始（可用 hand_levels 提供已升级牌型的等级），按
“底分 → 计分牌从左到右（含重触发/单牌触发小丑）→ 留手牌与留手小丑 →
Joker 主结算（按站位顺序）→ Plasma 平衡”结算；最后四舍五入为整数。
实际游戏还可能受随机效果、更多未建模 Joker 影响，所以结果字段命名为 est。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import combinations
import math
import re
from typing import Any, Mapping, Sequence

from joker_data import (
    JOKER_RARITIES,
    PLUS_CHIPS_JOKERS,
    PLUS_MULT_JOKERS,
    XMULT_JOKERS,
)


SUIT_CODES: tuple[str, ...] = ("S", "H", "C", "D")
RANK_STRENGTH: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}
RANK_CHIPS: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 10,
    "Q": 10,
    "K": 10,
    "A": 11,
}
FACE_RANKS: frozenset[str] = frozenset({"J", "Q", "K"})

# (1 级基础筹码, 1 级基础倍率, 每升 1 级增加的筹码, 每升 1 级增加的倍率)
HAND_LEVEL_TABLE: dict[str, tuple[int, int, int, int]] = {
    "High Card": (5, 1, 10, 1),
    "Pair": (10, 2, 15, 1),
    "Two Pair": (20, 2, 20, 1),
    "Three of a Kind": (30, 3, 20, 2),
    "Straight": (30, 4, 30, 3),
    "Flush": (35, 4, 15, 2),
    "Full House": (40, 4, 25, 2),
    "Four of a Kind": (60, 7, 30, 3),
    "Straight Flush": (100, 8, 40, 4),
    "Five of a Kind": (120, 12, 35, 3),
    "Flush House": (140, 14, 40, 4),
    "Flush Five": (160, 16, 50, 3),
}

_SUIT_NAMES = {
    "S": "S",
    "SPADE": "S",
    "SPADES": "S",
    "H": "H",
    "HEART": "H",
    "HEARTS": "H",
    "C": "C",
    "CLUB": "C",
    "CLUBS": "C",
    "D": "D",
    "DIAMOND": "D",
    "DIAMONDS": "D",
}
_RANK_NAMES = {
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "T": "T",
    "10": "T",
    "TEN": "T",
    "J": "J",
    "JACK": "J",
    "Q": "Q",
    "QUEEN": "Q",
    "K": "K",
    "KING": "K",
    "A": "A",
    "ACE": "A",
}

_ENHANCEMENT_SPECIAL_KEYS = {
    "BONUS": "bonus",
    "MULT": "mult",
    "WILD": "wild",
    "GLASS": "glass",
    "STEEL": "steel",
    "STONE": "stone",
    "GOLD": "gold",
    "LUCKY": "lucky",
}
_EDITION_SPECIAL_KEYS = {
    "FOIL": "foil",
    "HOLO": "holo",
    "POLYCHROME": "polychrome",
    "NEGATIVE": "negative",
}
_SEAL_SPECIAL_KEYS = {
    "RED": "red_seal",
    "BLUE": "blue_seal",
    "GOLD": "gold_seal",
    "PURPLE": "purple_seal",
}

_HIGH_VALUE_ENHANCEMENTS = frozenset({"BONUS", "MULT", "GLASS", "STONE"})
_HIGH_VALUE_EDITIONS = frozenset({"FOIL", "HOLO", "POLYCHROME"})
_X_SCORE_EDITIONS = frozenset({"POLYCHROME"})

_PSYCHIC_NOTE = "The Psychic 要求出满 5 张"
_GLASS_NOTE = "含玻璃牌，有碎裂风险"


def normalize_suit(value: Any) -> str | None:
    if value is None:
        return None
    key = str(value).strip().upper()
    return _SUIT_NAMES.get(key) or (key if key in SUIT_CODES else None)


def normalize_rank(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    key = str(value).strip().upper()
    return _RANK_NAMES.get(key)


def normalize_enhancement(value: Any) -> str:
    if value is None:
        return ""
    key = str(value).strip().upper()
    if key.endswith(" CARD") and len(key) > 5:
        key = key[:-5].strip()
    return key


def normalize_edition(value: Any) -> str:
    if value is None:
        return ""
    key = str(value).strip().upper()
    if key in {"HOLOGRAPHIC", "HOLOGRAM"}:
        return "HOLO"
    return key


def normalize_seal(value: Any) -> str:
    if value is None:
        return ""
    key = str(value).strip().upper()
    if key.endswith(" SEAL") and len(key) > 5:
        key = key[:-5].strip()
    return key


def _get_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _is_raw_card_shape(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(key in value for key in ("value", "modifier", "state"))
    return hasattr(value, "value") and hasattr(value, "modifier")


def _is_face_down(value: Any) -> bool:
    if isinstance(value, PlayCard):
        return bool(value.face_down)
    flag = _get_field(value, "face_down", None)
    if flag:
        return True
    state = _get_field(value, "state", None)
    if state is not None and bool(_get_field(state, "hidden", False)):
        return True
    return bool(flag)


@dataclass(frozen=True)
class PlayCard:
    """估分用的最小卡牌视图。"""

    index: int
    rank: str | None
    suit: str | None
    enhancement: str = ""
    edition: str = ""
    seal: str = ""
    debuff: bool = False
    face_down: bool = False
    highlighted: bool = False
    # STONE/WILD 被移除增强后恢复的原始点数/花色；仅用于精确模拟
    # Vampire 等“移除增强后仍按原牌计分”的规则，不参与 Stone 的牌型判定。
    original_rank: str | None = None
    original_suit: str | None = None


def parse_card(
    value: Any,
    index: int | None = None,
    *,
    mask_face_down: bool = True,
) -> PlayCard:
    """把 RawCard / CardView / dict 归一为 PlayCard。

    默认 ``mask_face_down=True``，入口即对暗牌脱敏，保证手牌/小丑的公平
    玩法；仅 ``build_deck_summary()`` 等公开聚合统计使用 ``False`` 读取
    View Deck 中可见的剩余牌堆属性（仍只做聚合计数，不暴露抽牌顺序）。
    """

    if isinstance(value, PlayCard):
        if value.face_down and mask_face_down:
            return PlayCard(
                index=value.index if index is None else int(index),
                rank=None,
                suit=None,
                face_down=True,
                highlighted=value.highlighted,
            )
        return PlayCard(
            index=value.index if index is None else int(index),
            rank=value.rank,
            suit=value.suit,
            enhancement=value.enhancement,
            edition=value.edition,
            seal=value.seal,
            debuff=value.debuff,
            face_down=value.face_down,
            highlighted=value.highlighted,
            original_rank=value.original_rank,
            original_suit=value.original_suit,
        )

    if index is None:
        own_index = _get_field(value, "i", None)
        if own_index is None:
            own_index = _get_field(value, "index", 0)
        index = int(own_index or 0)

    highlighted_value = _get_field(value, "highlighted", False)
    is_face_down = _is_face_down(value)
    if is_face_down and mask_face_down:
        # 入口脱敏：暗牌不读取/不保留任何可推断身份的属性。
        state = _get_field(value, "state", None)
        if state is not None and not highlighted_value:
            highlighted_value = _get_field(state, "highlight", False)
        return PlayCard(
            index=int(index),
            rank=None,
            suit=None,
            face_down=True,
            highlighted=bool(highlighted_value),
        )

    if _is_raw_card_shape(value):
        card_value = _get_field(value, "value")
        modifier = _get_field(value, "modifier")
        card_state = _get_field(value, "state")
        rank_value = _get_field(card_value, "rank") if card_value is not None else None
        suit_value = _get_field(card_value, "suit") if card_value is not None else None
        enhancement_value = (
            _get_field(modifier, "enhancement") if modifier is not None else None
        )
        edition_value = (
            _get_field(modifier, "edition") if modifier is not None else None
        )
        seal_value = _get_field(modifier, "seal") if modifier is not None else None
        debuff_value = (
            _get_field(card_state, "debuff", False)
            if card_state is not None
            else False
        )
        highlighted_value = bool(highlighted_value) or bool(
            _get_field(card_state, "highlight", False)
            if card_state is not None
            else False
        )
    else:
        rank_value = _get_field(value, "rank")
        suit_value = _get_field(value, "suit")
        enhancement_value = _get_field(value, "enhancement")
        edition_value = _get_field(value, "edition")
        seal_value = _get_field(value, "seal")
        debuff_value = _get_field(value, "debuff", False)

    enhancement = normalize_enhancement(enhancement_value)
    edition = normalize_edition(edition_value)
    seal = normalize_seal(seal_value)
    normalized_rank = normalize_rank(rank_value)
    normalized_suit = normalize_suit(suit_value)
    rank = normalized_rank
    suit = normalized_suit
    if enhancement == "STONE":
        rank = None
        suit = None
    return PlayCard(
        index=int(index),
        rank=rank,
        suit=suit,
        enhancement=enhancement,
        edition=edition,
        seal=seal,
        debuff=bool(debuff_value),
        face_down=is_face_down,
        highlighted=bool(highlighted_value),
        original_rank=normalized_rank,
        original_suit=normalized_suit,
    )


_CURRENT_PREFIX_RE = re.compile(
    r"^(?:当前为|当前|现在为|现在|Currently|Current)\s*",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class _JokerInfo:
    key: str
    effect: str = ""
    debuff: bool = False
    face_down: bool = False
    edition: str = ""
    rarity: str | None = None
    parsed_chips: float = 0.0
    parsed_mult: float = 0.0
    parsed_xmult: float | None = None
    target_suit: str | None = None
    target_rank: str | None = None
    dynamic_xmult: float | None = None
    current_xmult: float | None = None


def _normalize_effect_text(effect: Any) -> str:
    text = str(effect or "")
    for old, new in (
        ("（", "("),
        ("）", ")"),
        ("＋", "+"),
        ("－", "-"),
        ("Ｘ", "X"),
        ("ｘ", "x"),
        ("＊", "*"),
        ("／", "/"),
        ("\u3000", " "),
    ):
        text = text.replace(old, new)
    return " ".join(text.split())


def _unit_kind(unit: str | None) -> str | None:
    if not unit:
        return None
    value = unit.strip().lower()
    if value in {"筹码", "chip", "chips"}:
        return "chips"
    if value in {"倍率", "倍", "mult"}:
        return "mult"
    return None


def _infer_bonus_unit(context_text: str, key: str | None) -> str | None:
    lowered = context_text.lower()
    has_chips = "筹码" in context_text or "chip" in lowered
    has_mult = "倍率" in context_text or "mult" in lowered
    if has_chips and not has_mult:
        return "chips"
    if has_mult and not has_chips:
        return "mult"
    if key and key in PLUS_MULT_JOKERS:
        return "mult"
    if key and key in PLUS_CHIPS_JOKERS:
        return "chips"
    if has_chips:
        return "chips"
    if has_mult:
        return "mult"
    return None


def _driver_license_threshold(text: str) -> int:
    """从 Driver's License 条件描述中读取增强牌阈值，缺省为官方 16。"""

    match = re.search(r"至少(?:有)?\s*(\d+)", text)
    if match is None:
        match = re.search(r"at\s+least\s+(\d+)", text, flags=re.IGNORECASE)
    if match is None:
        match = re.search(
            r"(\d+)\s*(?:张)?\s*(?:增强|Enhanced)",
            text,
            flags=re.IGNORECASE,
        )
    if match is not None:
        threshold = int(match.group(1))
        if threshold > 0:
            return threshold
    return 16


def _driver_license_progress(effect: str) -> tuple[int | None, int | None]:
    """解析 Driver's License 括号中的当前进度。

    返回 ``(current, threshold)``：
    - ``5/16`` / ``16/16`` 这类比例格式返回 ``(5, 16)`` / ``(16, 16)``；
    - 官方简体中文实际输出的 ``（当前17）``、``（当前 17）`` 或英文
      ``(Currently 17)`` 返回 ``(17, None)``（阈值从正文读取，默认 16）；
    - 没有可识别的进度数字时返回 ``(None, None)``。
    """

    text = _normalize_effect_text(effect)
    for match in re.finditer(r"\(([^()]*)\)", text):
        inner = _CURRENT_PREFIX_RE.sub("", match.group(1).strip()).strip()
        inner = inner.lstrip(":：").strip()
        compact = re.sub(r"\s+", "", inner)
        ratio = re.fullmatch(r"(\d+)/(\d+)", compact)
        if ratio is not None:
            return int(ratio.group(1)), int(ratio.group(2))
        if re.fullmatch(r"\d+", compact):
            return int(compact), None
    return None, None


def _parse_effect_bonus(
    effect: str, key: str | None = None
) -> tuple[float, float, float | None]:
    """从 Joker effect 中解析当前已确认的数值。

    返回 (chips, mult, xmult)；未解析到时为 (0, 0, None)。优先读取括号内
    游戏给出的当前值（兼容中英文、全角/半角括号），不接受条件未满足时的
    计数（例如 Driver's License 的 ``当前为 5/16`` 或 ``当前17`` 但不足 16），
    也不会把条件描述正文里的 ``×3`` 误当成已生效数值。
    """

    text = _normalize_effect_text(effect)
    if not text:
        return 0.0, 0.0, None

    if key == "j_drivers_license":
        # 条件型 ×3 小丑：支持 "16/16" 比例格式以及官方简中实际输出的
        # "（当前17）" / "(当前 17)" / "(Currently 17)" 纯计数格式。
        current, required = _driver_license_progress(text)
        if current is None:
            return 0.0, 0.0, None
        if required is not None:
            if required <= 0 or current < required:
                return 0.0, 0.0, None
        elif current < _driver_license_threshold(text):
            return 0.0, 0.0, None
        body = re.sub(r"\([^()]*\)", " ", text)
        times_in_body = re.search(
            r"[×xX*]\s*(\d+(?:\.\d+)?)\s*(?:倍率|Mult)?",
            body,
            flags=re.IGNORECASE,
        )
        if times_in_body is not None:
            number = float(times_in_body.group(1))
            if number > 1:
                return 0.0, 0.0, number
        return 0.0, 0.0, 3.0

    candidates: list[tuple[bool, float, float, float | None]] = []
    for match in re.finditer(r"\(([^()]*)\)", text):
        inner = match.group(1).strip()
        explicit_current = bool(_CURRENT_PREFIX_RE.match(inner))
        cleaned = _CURRENT_PREFIX_RE.sub("", inner).strip()
        cleaned = re.sub(r"\s+", "", cleaned)
        if not cleaned or "/" in cleaned:
            continue

        plus_match = re.fullmatch(
            r"\+(\d+(?:\.\d+)?)(筹码|Chips?|倍率|倍|Mult)?",
            cleaned,
            flags=re.IGNORECASE,
        )
        if plus_match is not None:
            number = float(plus_match.group(1))
            if number <= 0:
                continue
            unit = _unit_kind(plus_match.group(2))
            if unit is None:
                context_without_parens = re.sub(r"\([^()]*\)", " ", text)
                unit = _infer_bonus_unit(context_without_parens, key)
            if unit == "chips":
                candidates.append((explicit_current, number, 0.0, None))
            elif unit == "mult":
                candidates.append((explicit_current, 0.0, number, None))
            continue

        times_match = re.fullmatch(
            r"[×xX*](\d+(?:\.\d+)?)(倍率|倍|Mult)?",
            cleaned,
            flags=re.IGNORECASE,
        )
        if times_match is not None:
            number = float(times_match.group(1))
            if number > 1:
                candidates.append((explicit_current, 0.0, 0.0, number))

    if candidates:
        chosen = next(
            (item for item in candidates if item[0]), candidates[0]
        )
        _, chips, mult, xmult = chosen
        return chips, mult, xmult

    # 句首就是当前固定加值、后面紧跟衰减说明（如 Ice Cream / Popcorn /
    # Ramen）。必须锚定句首，避免把“如果…+80筹码”“每拥有$5 +2倍率”
    # 这类带前置条件的文本误解析成无条件加值。
    leading_plus = re.match(
        r"^\+\s*(\d+(?:\.\d+)?)\s*(筹码|Chips?|倍率|倍|Mult)?(?=\s|[,，;；])",
        text,
        flags=re.IGNORECASE,
    )
    if leading_plus is not None:
        number = float(leading_plus.group(1))
        unit = _unit_kind(leading_plus.group(2))
        if unit is None:
            unit = _infer_bonus_unit(text, key)
        if number > 0 and unit == "chips":
            return number, 0.0, None
        if number > 0 and unit == "mult":
            return 0.0, number, None
    leading_times = re.match(
        r"^[×xX*]\s*(\d+(?:\.\d+)?)\s*(筹码|Chips?|倍率|倍|Mult)?(?=\s|[,，;；])",
        text,
        flags=re.IGNORECASE,
    )
    if leading_times is not None:
        number = float(leading_times.group(1))
        unit = _unit_kind(leading_times.group(2))
        if number > 1 and unit != "chips":
            return 0.0, 0.0, number

    # 没有括号时只接受整段就是简单数值的写法，避免解析条件型长句中的公式。
    stripped = text.rstrip(" .。")
    plus = re.fullmatch(
        r"\+\s*(\d+(?:\.\d+)?)\s*(筹码|Chips?|倍率|倍|Mult)?",
        stripped,
        flags=re.IGNORECASE,
    )
    if plus is not None:
        number = float(plus.group(1))
        if number <= 0:
            return 0.0, 0.0, None
        unit = _unit_kind(plus.group(2))
        if unit is None:
            unit = _infer_bonus_unit("", key)
        if unit == "chips":
            return number, 0.0, None
        if unit == "mult":
            return 0.0, number, None
        return 0.0, 0.0, None

    times = re.fullmatch(
        r"[×xX*]\s*(\d+(?:\.\d+)?)\s*(倍率|倍|Mult)?",
        stripped,
        flags=re.IGNORECASE,
    )
    if times is not None:
        number = float(times.group(1))
        if number > 1:
            return 0.0, 0.0, number
    return 0.0, 0.0, None


_CN_SUIT_TERMS: tuple[tuple[str, str], ...] = (
    ("红桃", "H"),
    ("红心", "H"),
    ("方片", "D"),
    ("方块", "D"),
    ("梅花", "C"),
    ("黑桃", "S"),
)
_EN_SUIT_RE = re.compile(
    r"\b(hearts?|diamonds?|clubs?|spades?)\b", flags=re.IGNORECASE
)
_CN_IDOL_RE = re.compile(
    r"(红桃|红心|方片|方块|梅花|黑桃)\s*(10|[2-9]|[AJKQ])(?![0-9A-Za-z])",
    flags=re.IGNORECASE,
)
_EN_IDOL_RE = re.compile(
    r"\b(Ace|King|Queen|Jack|Ten|10|[AKQJT2-9])\s+of\s+"
    r"(Hearts?|Diamonds?|Clubs?|Spades?)\b",
    flags=re.IGNORECASE,
)
_RANK_WORDS = {
    "ace": "A",
    "a": "A",
    "king": "K",
    "k": "K",
    "queen": "Q",
    "q": "Q",
    "jack": "J",
    "j": "J",
    "ten": "T",
    "t": "T",
    "10": "T",
    **{str(number): str(number) for number in range(2, 10)},
}


def _suit_code_from_word(word: str) -> str | None:
    lowered = word.strip().lower()
    if lowered.startswith("heart") or lowered in {"红桃", "红心"}:
        return "H"
    if lowered.startswith("diamond") or lowered in {"方片", "方块"}:
        return "D"
    if lowered.startswith("club") or lowered == "梅花":
        return "C"
    if lowered.startswith("spade") or lowered == "黑桃":
        return "S"
    return None


def _parse_suit_from_text(effect: str) -> str | None:
    text = _normalize_effect_text(effect)
    if not text:
        return None
    for term, code in _CN_SUIT_TERMS:
        if term in text:
            return code
    match = _EN_SUIT_RE.search(text)
    if match is not None:
        return _suit_code_from_word(match.group(1))
    return None


def _parse_idol_target(effect: str) -> tuple[str | None, str | None]:
    """解析 The Idol 当前回合目标牌的花色与点数（兼容中英文文本）。"""

    text = _normalize_effect_text(effect)
    if not text:
        return None, None
    match = _EN_IDOL_RE.search(text)
    if match is not None:
        rank = _RANK_WORDS.get(match.group(1).strip().lower())
        suit = _suit_code_from_word(match.group(2))
        return suit, rank
    match = _CN_IDOL_RE.search(text)
    if match is not None:
        rank = _RANK_WORDS.get(match.group(2).strip().lower())
        suit = _suit_code_from_word(match.group(1))
        return suit, rank
    return _parse_suit_from_text(text), None


def _parse_dynamic_xmult(effect: str, default: float) -> float:
    text = _normalize_effect_text(effect)
    for match in re.finditer(r"[×xX*]\s*(\d+(?:\.\d+)?)", text):
        number = float(match.group(1))
        if number > 1:
            return number
    return default


def _parse_current_xmult(effect: str) -> float | None:
    """解析 effect 里 ``（当前为X2.2倍率）`` / ``(Currently X2.2 Mult)``。"""

    text = _normalize_effect_text(effect)
    for match in re.finditer(r"\(([^()]*)\)", text):
        inner = match.group(1).strip()
        if not _CURRENT_PREFIX_RE.match(inner):
            continue
        cleaned = _CURRENT_PREFIX_RE.sub("", inner).strip()
        value = re.search(r"[×xX*]\s*(\d+(?:\.\d+)?)", cleaned)
        if value is not None:
            return float(value.group(1))
    value = re.search(
        r"(?:当前为|当前|目前|Currently|Current)\s*[×xX*]\s*(\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if value is not None:
        return float(value.group(1))
    return None


def _driver_license_state_known(effect: str) -> bool:
    current, _required = _driver_license_progress(effect)
    return current is not None


def _parse_joker_info(value: Any) -> _JokerInfo:
    if _is_face_down(value):
        return _JokerInfo(key="", effect="", face_down=True)
    key = str(_get_field(value, "key", "") or "")
    if _is_raw_card_shape(value):
        raw_value = _get_field(value, "value")
        raw_state = _get_field(value, "state")
        raw_modifier = _get_field(value, "modifier")
        effect = (
            str(_get_field(raw_value, "effect", "") or "")
            if raw_value is not None
            else ""
        )
        debuff = bool(
            _get_field(raw_state, "debuff", False)
            if raw_state is not None
            else False
        )
        edition_raw = (
            _get_field(raw_modifier, "edition", None)
            if raw_modifier is not None
            else None
        )
        rarity_raw = _get_field(value, "rarity", None)
    else:
        effect = str(_get_field(value, "effect", "") or "")
        debuff = bool(_get_field(value, "debuff", False))
        edition_raw = _get_field(value, "edition", None)
        rarity_raw = _get_field(value, "rarity", None)

    edition = normalize_edition(edition_raw)
    rarity = (
        rarity_raw
        if isinstance(rarity_raw, str) and rarity_raw.strip()
        else JOKER_RARITIES.get(key)
    )
    chips, mult, xmult = _parse_effect_bonus(effect, key=key)
    target_suit: str | None = None
    target_rank: str | None = None
    dynamic_xmult: float | None = None
    current_xmult: float | None = None
    if key == "j_ancient":
        target_suit = _parse_suit_from_text(effect)
        dynamic_xmult = _parse_dynamic_xmult(effect, 1.5)
    elif key == "j_idol":
        target_suit, target_rank = _parse_idol_target(effect)
        dynamic_xmult = _parse_dynamic_xmult(effect, 2.0)
    elif key == "j_triboulet":
        dynamic_xmult = _parse_dynamic_xmult(effect, 2.0)
    if key in _DYNAMIC_CURRENT_XMULT_KEYS:
        current_xmult = _parse_current_xmult(effect)
        if current_xmult is None and xmult is not None:
            current_xmult = xmult
        if current_xmult is None:
            current_xmult = 1.0
    return _JokerInfo(
        key=key,
        effect=effect,
        debuff=debuff,
        face_down=False,
        edition=edition,
        rarity=str(rarity).strip() if rarity else None,
        parsed_chips=chips,
        parsed_mult=mult,
        parsed_xmult=xmult,
        target_suit=target_suit,
        target_rank=target_rank,
        dynamic_xmult=dynamic_xmult,
        current_xmult=current_xmult,
    )


def _parse_joker(value: Any) -> tuple[str, str, bool]:
    info = _parse_joker_info(value)
    return info.key, info.effect, info.debuff


def _joker_name(joker: Any, info: _JokerInfo) -> str:
    name = _get_field(joker, "name", None)
    if name is not None:
        text = str(name).strip()
        if text:
            return text
    return info.key


def unmodeled_scoring_jokers(jokers: Sequence[Any]) -> list[str]:
    """返回当前小丑列表中未被引擎建模、且可能影响计分的小丑名称。

    - 跳过暗面（face_down / state.hidden）与 debuff 小丑，绝不读取或泄露暗面身份；
    - 跳过全部已建模小丑、可解析当前确定数值的小丑以及纯经济/生成/功能类小丑；
    - 名称优先取 ``name``，缺失时回退到 ``key``。
    """

    unmodeled: list[str] = []
    for joker in jokers:
        info = _parse_joker_info(joker)
        if info.face_down or info.debuff:
            continue
        key = info.key.strip()
        if not key:
            continue
        if key in _MODELED_JOKERS:
            continue
        if key in _ALWAYS_UNMODELED_SCORING:
            unmodeled.append(_joker_name(joker, info))
            continue
        if key in _NON_SCORING_JOKERS:
            continue
        if key == "j_drivers_license":
            # 激活时 _parse_effect_bonus 已解析出确定 X 倍率；未激活时
            # effect 中的 X/Y 计数也足以确定它当前不提供倍率。
            if info.parsed_xmult is not None and info.parsed_xmult > 1:
                continue
            if _driver_license_state_known(info.effect):
                continue
            unmodeled.append(_joker_name(joker, info))
            continue
        if (
            info.parsed_chips > 0
            or info.parsed_mult > 0
            or (info.parsed_xmult is not None and info.parsed_xmult > 1)
        ):
            continue
        unmodeled.append(_joker_name(joker, info))
    return unmodeled


# 静态分类无法说明数值时，唯一有明确通用倍率的一张小丑。
_KNOWN_STATIC_XMULT = {"j_cavendish": 3.0}
_DYNAMIC_CURRENT_XMULT_KEYS = frozenset(
    {
        "j_vampire",
        "j_steel_joker",
        "j_hologram",
        "j_constellation",
        "j_lucky_cat",
        "j_glass",
        "j_caino",
        "j_yorick",
        "j_campfire",
        "j_hit_the_road",
        "j_obelisk",
        "j_throwback",
        "j_madness",
        "j_stencil",
    }
)

_HAND_CONTAINS: dict[str, frozenset[str]] = {
    "Pair": frozenset(
        {
            "Pair",
            "Two Pair",
            "Three of a Kind",
            "Full House",
            "Four of a Kind",
            "Five of a Kind",
            "Flush House",
            "Flush Five",
        }
    ),
    "Two Pair": frozenset({"Two Pair", "Full House", "Flush House"}),
    "Three of a Kind": frozenset(
        {
            "Three of a Kind",
            "Full House",
            "Four of a Kind",
            "Five of a Kind",
            "Flush House",
            "Flush Five",
        }
    ),
    "Four of a Kind": frozenset(
        {"Four of a Kind", "Five of a Kind", "Flush Five"}
    ),
    "Straight": frozenset({"Straight", "Straight Flush"}),
    "Flush": frozenset(
        {"Flush", "Straight Flush", "Flush House", "Flush Five"}
    ),
}

_PER_CARD_KEYS = frozenset(
    {
        "j_greedy_joker",
        "j_lusty_joker",
        "j_wrathful_joker",
        "j_gluttenous_joker",
        "j_arrowhead",
        "j_onyx_agate",
        "j_scary_face",
        "j_smiley",
        "j_photograph",
        "j_scholar",
        "j_even_steven",
        "j_odd_todd",
        "j_fibonacci",
        "j_walkie_talkie",
        "j_ancient",
        "j_idol",
        "j_triboulet",
    }
)
_RETRIGGER_KEYS = frozenset(
    {
        "j_hanging_chad",
        "j_hack",
        "j_sock_and_buskin",
        "j_dusk",
        "j_selzer",
        "j_mime",
    }
)
_HELD_KEYS = frozenset({"j_baron", "j_shoot_the_moon", "j_raised_fist"})
_COPY_KEYS = frozenset({"j_blueprint", "j_brainstorm"})
_RULE_KEYS = frozenset(
    {"j_four_fingers", "j_shortcut", "j_smeared", "j_pareidolia"}
)
_NON_GENERIC_MAIN_KEYS = (
    _PER_CARD_KEYS
    | _RETRIGGER_KEYS
    | _HELD_KEYS
    | _COPY_KEYS
    | _RULE_KEYS
    | frozenset({"j_splash", "j_card_sharp"})
)

_CONTAINS_MAIN_KEYS = frozenset(
    {
        "j_jolly",
        "j_zany",
        "j_mad",
        "j_crazy",
        "j_droll",
        "j_sly",
        "j_wily",
        "j_clever",
        "j_devious",
        "j_crafty",
        "j_duo",
        "j_trio",
        "j_family",
        "j_order",
        "j_tribe",
    }
)
_MODELED_JOKERS = frozenset(
    _NON_GENERIC_MAIN_KEYS
    | _CONTAINS_MAIN_KEYS
    | {
        "j_half",
        "j_banner",
        "j_mystic_summit",
        "j_acrobat",
        "j_stuntman",
        "j_joker",
        "j_gros_michel",
        "j_cavendish",
        "j_baseball",
        "j_blackboard",
        "j_blue_joker",
        "j_ice_cream",
        "j_popcorn",
        "j_ramen",
        "j_abstract",
        "j_ceremonial",
        "j_vampire",
        "j_supernova",
        "j_triboulet",
        "j_flower_pot",
        "j_seeing_double",
        "j_steel_joker",
        "j_stone",
        "j_hologram",
        "j_constellation",
        "j_lucky_cat",
        "j_glass",
        "j_caino",
        "j_yorick",
        "j_campfire",
        "j_hit_the_road",
        "j_obelisk",
        "j_throwback",
        "j_madness",
        "j_bull",
        "j_bootstraps",
        "j_swashbuckler",
        "j_erosion",
        "j_fortune_teller",
        "j_square",
        "j_runner",
        "j_castle",
        "j_wee",
        "j_red_card",
        "j_flash",
        "j_green_joker",
        "j_ride_the_bus",
        "j_trousers",
        "j_stencil",
    }
)

# 非直接计分（经济、生成、手牌/弃牌/重掷、功能类）的小丑。
_NON_SCORING_JOKERS = frozenset(
    {
        "j_8_ball",
        "j_astronomer",
        "j_burglar",
        "j_burnt",
        "j_business",
        "j_cartomancer",
        "j_certificate",
        "j_chaos",
        "j_chicot",
        "j_cloud_9",
        "j_credit_card",
        "j_delayed_grat",
        "j_diet_cola",
        "j_dna",
        "j_drunkard",
        "j_egg",
        "j_faceless",
        "j_gift",
        "j_golden",
        "j_hallucination",
        "j_hiker",
        "j_invisible",
        "j_juggler",
        "j_luchador",
        "j_mail",
        "j_marble",
        "j_matador",
        "j_merry_andy",
        "j_midas_mask",
        "j_mr_bones",
        "j_oops",
        "j_perkeo",
        "j_reserved_parking",
        "j_riff_raff",
        "j_ring_master",
        "j_rocket",
        "j_rough_gem",
        "j_satellite",
        "j_seance",
        "j_sixth_sense",
        "j_space",
        "j_superposition",
        "j_ticket",
        "j_to_the_moon",
        "j_todo_list",
        "j_trading",
        "j_troubadour",
        "j_turtle_bean",
        "j_vagabond",
    }
)

# 即使 effect 里偶然带出可解析的当前数值，也属于随机/条件/复杂计分，
# 仍应提示为未建模。
_ALWAYS_UNMODELED_SCORING = frozenset(
    {
        "j_misprint",
        "j_bloodstone",
        "j_loyalty_card",
    }
)


def _hand_contains(hand: str, target: str) -> bool:
    return hand in _HAND_CONTAINS.get(target, frozenset())


def _card_matches_suit(
    card: PlayCard,
    suit: str,
    *,
    smeared: bool = False,
    flush: bool = False,
) -> bool:
    """对齐游戏 ``Card:is_suit`` 的花色判定（含 Wild / Smeared / debuff）。"""

    if card.enhancement == "STONE":
        return False
    if not flush and card.debuff:
        return False
    if card.enhancement == "WILD":
        # 同花计算中 debuff 的 Wild 会退回基础花色；非同花计算
        # 只会在非 debuff 计分牌上触发。
        if not (flush and card.debuff):
            return True
    if card.suit is None:
        return False
    if smeared:
        return (card.suit in {"H", "D"}) == (suit in {"H", "D"})
    return card.suit == suit


def _is_face_card(card: PlayCard, pareidolia: bool) -> bool:
    if card.enhancement == "STONE":
        return False
    if pareidolia:
        return True
    return card.rank in FACE_RANKS


def _rank_groups(nonstone: Sequence[tuple[int, PlayCard]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for position, card in nonstone:
        key = card.rank if card.rank is not None else f"?{position}"
        groups.setdefault(key, []).append(position)
    return groups


def _flush_positions(
    selected: Sequence[PlayCard],
    *,
    four_fingers: bool,
    smeared: bool,
) -> list[int] | None:
    min_length = 4 if four_fingers else 5
    if len(selected) < min_length or len(selected) > 5:
        return None
    for suit in SUIT_CODES:
        positions = [
            position
            for position, card in enumerate(selected)
            if _card_matches_suit(
                card, suit, smeared=smeared, flush=True
            )
        ]
        if len(positions) >= min_length:
            return positions
    return None


def _straight_positions(
    nonstone: Sequence[tuple[int, PlayCard]],
    *,
    four_fingers: bool,
    shortcut: bool,
) -> list[int] | None:
    min_length = 4 if four_fingers else 5
    if len(nonstone) < min_length:
        return None
    by_rank: dict[int, list[int]] = {}
    for position, card in nonstone:
        if card.rank is None or card.rank not in RANK_STRENGTH:
            continue
        by_rank.setdefault(RANK_STRENGTH[card.rank], []).append(position)

    collected: list[int] = []
    straight_length = 0
    straight = False
    skipped_rank = False
    for slot in range(1, 15):
        rank_id = 14 if slot == 1 else slot
        if rank_id in by_rank:
            straight_length += 1
            skipped_rank = False
            collected.extend(by_rank[rank_id])
        elif shortcut and not skipped_rank and slot != 14:
            skipped_rank = True
        else:
            straight_length = 0
            skipped_rank = False
            if not straight:
                collected = []
            if straight:
                break
        if straight_length >= min_length:
            straight = True
    if not straight:
        return None
    return collected


def _analyze_hand(
    selected: Sequence[PlayCard],
    *,
    four_fingers: bool = False,
    shortcut: bool = False,
    smeared: bool = False,
) -> tuple[str, set[int], frozenset[str]]:
    nonstone = [
        (position, card)
        for position, card in enumerate(selected)
        if card.enhancement != "STONE"
    ]
    groups = _rank_groups(nonstone)
    group_positions = list(groups.values())
    sizes = [len(group) for group in group_positions]
    exact2_groups = [group for group in group_positions if len(group) == 2]
    exact3_groups = [group for group in group_positions if len(group) == 3]
    triple_or_more = [group for group in group_positions if len(group) >= 3]
    four_or_more = [group for group in group_positions if len(group) >= 4]
    five_groups = [group for group in group_positions if len(group) == 5]

    has_pair = any(size >= 2 for size in sizes)
    has_three = bool(triple_or_more)
    has_four = bool(four_or_more)
    has_five = bool(five_groups)
    has_two_pair = len(exact2_groups) >= 2 or (
        len(exact3_groups) >= 1 and len(exact2_groups) >= 1
    )
    has_full_house = bool(exact3_groups) and bool(exact2_groups)

    flush_positions = _flush_positions(
        selected, four_fingers=four_fingers, smeared=smeared
    )
    straight_positions = _straight_positions(
        nonstone, four_fingers=four_fingers, shortcut=shortcut
    )
    has_flush = flush_positions is not None
    has_straight = straight_positions is not None

    present: set[str] = set()
    if selected:
        present.add("High Card")
    if has_pair:
        present.add("Pair")
    if has_two_pair:
        present.add("Two Pair")
    if has_three:
        present.add("Three of a Kind")
    if has_four:
        present.add("Four of a Kind")
    if has_five:
        present.add("Five of a Kind")
    if has_full_house:
        present.add("Full House")
    if has_flush:
        present.add("Flush")
    if has_straight:
        present.add("Straight")
    if has_flush and has_straight:
        present.add("Straight Flush")
    if has_flush and has_full_house:
        present.add("Flush House")
    if has_flush and has_five:
        present.add("Flush Five")

    if has_flush and has_five:
        hand = "Flush Five"
        scoring = set(five_groups[0]) if five_groups else set()
    elif has_flush and has_full_house:
        hand = "Flush House"
        scoring = set(exact3_groups[0]) | set(exact2_groups[0])
    elif has_five:
        hand = "Five of a Kind"
        scoring = set(five_groups[0])
    elif has_flush and has_straight:
        hand = "Straight Flush"
        scoring = set(flush_positions or ()) | set(straight_positions or ())
    elif has_four:
        hand = "Four of a Kind"
        scoring = {pos for group in four_or_more for pos in group}
    elif has_full_house:
        hand = "Full House"
        scoring = set(exact3_groups[0]) | set(exact2_groups[0])
    elif has_flush:
        hand = "Flush"
        scoring = set(flush_positions or ())
    elif has_straight:
        hand = "Straight"
        scoring = set(straight_positions or ())
    elif has_three:
        hand = "Three of a Kind"
        scoring = {pos for group in triple_or_more for pos in group}
    elif has_two_pair:
        hand = "Two Pair"
        scoring = {pos for group in exact2_groups for pos in group}
    elif has_pair:
        hand = "Pair"
        scoring = set(exact2_groups[0]) if exact2_groups else set()
    else:
        hand = "High Card"
        ranked = [
            (RANK_STRENGTH[rank], positions)
            for rank, positions in groups.items()
            if rank in RANK_STRENGTH
        ]
        scoring = (
            set(max(ranked, key=lambda pair: pair[0])[1])
            if ranked
            else set()
        )

    # 石头牌始终参与计分（不参与上方的牌型/点数/花色判定）。
    scoring.update(
        position
        for position, card in enumerate(selected)
        if card.enhancement == "STONE"
    )
    return hand, scoring, frozenset(present)


def _classify_and_mask(
    selected: Sequence[PlayCard],
) -> tuple[str, set[int]]:
    hand, scoring, _ = _analyze_hand(selected)
    return hand, scoring


def classify_hand(
    cards: Sequence[Any], *, jokers: Sequence[Any] = ()
) -> str:
    """返回所选牌的最佳牌型名（如 ``Pair``、``Flush Five``）。"""

    parsed = [
        card if isinstance(card, PlayCard) else parse_card(card, index)
        for index, card in enumerate(cards)
    ]
    four_fingers = shortcut = smeared = False
    if jokers:
        infos = tuple(_parse_joker_info(joker) for joker in jokers)
        sources = _resolve_joker_sources(infos)
        keys = {
            infos[source].key
            for source in sources
            if source is not None and infos[source].key
        }
        four_fingers = "j_four_fingers" in keys
        shortcut = "j_shortcut" in keys
        smeared = "j_smeared" in keys
    return _analyze_hand(
        parsed,
        four_fingers=four_fingers,
        shortcut=shortcut,
        smeared=smeared,
    )[0]


def _apply_scoring_trigger(
    card: PlayCard, chips: float, mult: float
) -> tuple[float, float]:
    if card.debuff:
        return chips, mult
    if card.rank in RANK_CHIPS:
        chips += RANK_CHIPS[card.rank]
    if card.enhancement == "BONUS":
        chips += 30
    elif card.enhancement == "MULT":
        mult += 4
    elif card.enhancement == "GLASS":
        mult *= 2
    elif card.enhancement == "STONE":
        chips += 50
    if card.edition == "FOIL":
        chips += 50
    elif card.edition == "HOLO":
        mult += 10
    elif card.edition == "POLYCHROME":
        mult *= 1.5
    return chips, mult


def is_psychic_boss(boss_name: str | None) -> bool:
    return bool(boss_name and "psychic" in str(boss_name).strip().lower())


@dataclass(frozen=True)
class HandEvaluation:
    hand: str
    est: int
    clears: bool
    note: str | None = None
    glass_used: int = 0
    high_value_used: int = 0
    calc: str | None = None


@dataclass(frozen=True)
class BestPlay:
    indices: tuple[int, ...]
    hand: str
    est: int
    clears: bool
    note: str | None = None
    calc: str | None = None


@dataclass(frozen=True)
class DrawHint:
    discard: tuple[int, ...]
    target: str
    outs: str
    hit_pct: int
    est_if_hit: int


@dataclass(frozen=True)
class _EvalContext:
    cards: tuple[PlayCard, ...]
    hand_levels: Mapping[str, int]
    jokers: tuple[_JokerInfo, ...]
    joker_sources: tuple[int | None, ...]
    key_counts: Mapping[str, int]
    need: int | float | None
    boss_name: str | None
    deck: str = ""
    discards_left: int | None = None
    hands_left: int | None = None
    deck_size: int | None = None
    hand_base_scores: Mapping[str, tuple[float, float]] = field(
        default_factory=dict
    )
    played_this_round: Mapping[str, int] = field(default_factory=dict)
    hand_played_counts: Mapping[str, int] = field(default_factory=dict)


def _resolve_joker_sources(
    jokers: tuple[_JokerInfo, ...],
) -> tuple[int | None, ...]:
    """把每个小丑解析为实际生效能力的来源小丑索引。

    Blueprint 复制右侧紧邻小丑，Brainstorm 复制最左侧小丑；支持链式复制，
    暗面、debuff、越界与循环复制返回 None。
    """

    def resolve(index: int, visiting: frozenset[int]) -> int | None:
        if index < 0 or index >= len(jokers):
            return None
        if index in visiting:
            return None
        info = jokers[index]
        if info.face_down or info.debuff or not info.key:
            return None
        if info.key == "j_blueprint":
            return resolve(index + 1, visiting | {index})
        if info.key == "j_brainstorm":
            return resolve(0, visiting | {index})
        return index

    return tuple(
        resolve(index, frozenset())
        for index in range(len(jokers))
    )


def _build_context(
    hand_cards: Sequence[Any],
    hand_levels: Mapping[str, int] | None,
    jokers: Sequence[Any],
    need: int | float | None,
    boss_name: str | None,
    *,
    deck: str | None = None,
    discards_left: int | None = None,
    hands_left: int | None = None,
    deck_size: int | None = None,
    hand_base_scores: Mapping[str, tuple[float, float]] | None = None,
    played_this_round: Mapping[str, int] | None = None,
    hand_played_counts: Mapping[str, int] | None = None,
) -> _EvalContext:
    cards = tuple(parse_card(card, index) for index, card in enumerate(hand_cards))
    joker_infos = tuple(_parse_joker_info(joker) for joker in jokers)
    sources = _resolve_joker_sources(joker_infos)
    counts = Counter(
        joker_infos[source].key
        for source in sources
        if source is not None and joker_infos[source].key
    )
    base_scores: dict[str, tuple[float, float]] = {}
    for name, values in (hand_base_scores or {}).items():
        try:
            base_scores[str(name)] = (float(values[0]), float(values[1]))
        except (TypeError, ValueError, IndexError):
            continue
    played = {
        str(name): int(value or 0)
        for name, value in (played_this_round or {}).items()
    }
    played_counts = {
        str(name): int(value or 0)
        for name, value in (hand_played_counts or {}).items()
    }
    normalized_deck = str(deck).strip().upper() if deck else ""
    return _EvalContext(
        cards=cards,
        hand_levels=dict(hand_levels or {}),
        jokers=joker_infos,
        joker_sources=sources,
        key_counts=dict(counts),
        need=need,
        boss_name=boss_name,
        deck=normalized_deck,
        discards_left=discards_left,
        hands_left=hands_left,
        deck_size=deck_size,
        hand_base_scores=base_scores,
        played_this_round=played,
        hand_played_counts=played_counts,
    )


def _boss_contains(boss_name: str | None, needle: str) -> bool:
    if not boss_name:
        return False
    return needle in " ".join(str(boss_name).split()).lower()


def _base_hand_score(
    context: _EvalContext, hand: str
) -> tuple[float, float]:
    base_chips, base_mult, gain_chips, gain_mult = HAND_LEVEL_TABLE[hand]
    level = max(1, int(context.hand_levels.get(hand, 1) or 1))
    table_chips = float(base_chips + gain_chips * (level - 1))
    table_mult = float(base_mult + gain_mult * (level - 1))
    chips = table_chips
    mult = table_mult

    provided = context.hand_base_scores.get(hand)
    provided_valid = False
    if provided is not None:
        p_chips, p_mult = provided
        if p_chips > 0:
            chips = p_chips
        if p_mult > 0:
            mult = p_mult
        provided_valid = p_chips > 0 and p_mult > 0

    if _boss_contains(context.boss_name, "flint"):
        # raw.hands 通常给出未受盲注修正的底分；若上游已提前减半，则按与
        # 表值的一半一致来识别，避免 The Flint 被二次减半。
        half_table_chips = float(max(1, math.floor(table_chips / 2)))
        half_table_mult = float(max(1, math.floor(table_mult / 2)))
        already_halved = (
            provided_valid
            and abs(chips - half_table_chips) < 1e-9
            and abs(mult - half_table_mult) < 1e-9
        )
        if not already_halved:
            chips = float(max(1, math.floor(chips / 2)))
            mult = float(max(1, math.floor(mult / 2)))
    return chips, mult


def _apply_joker_edition(
    edition: str, chips: float, mult: float
) -> tuple[float, float]:
    if edition == "FOIL":
        chips += 50
    elif edition == "HOLO":
        mult += 10
    elif edition == "POLYCHROME":
        mult *= 1.5
    return chips, mult


def _strip_enhancement(card: PlayCard) -> PlayCard:
    """Vampire 在 before 阶段移除增强并恢复原牌点数/花色（保留版本/蜡封）。"""

    if not card.enhancement:
        return card
    rank = card.rank
    suit = card.suit
    if card.enhancement == "STONE":
        rank = card.original_rank
        suit = card.original_suit
    return replace(
        card,
        enhancement="",
        rank=rank,
        suit=suit,
    )


def _flower_pot_active(
    scoring_cards: Sequence[PlayCard], *, smeared: bool
) -> bool:
    """Flower Pot：计分牌含四种花色（Wild 各补一个空花色）。"""

    suits = {"H": 0, "D": 0, "S": 0, "C": 0}
    for card in scoring_cards:
        if card.enhancement == "WILD":
            continue
        for suit in ("H", "D", "S", "C"):
            if _card_matches_suit(
                card, suit, smeared=smeared, flush=True
            ):
                suits[suit] += 1
                break
    for card in scoring_cards:
        if card.enhancement != "WILD" or card.debuff:
            continue
        for suit in ("H", "D", "S", "C"):
            if suits[suit] == 0 and _card_matches_suit(
                card, suit, smeared=smeared
            ):
                suits[suit] += 1
                break
    return all(count > 0 for count in suits.values())


def _seeing_double_active(
    scoring_cards: Sequence[PlayCard], *, smeared: bool
) -> bool:
    """Seeing Double：计分牌有一张梅花 + 至少一张其它花色。"""

    suits = {"H": 0, "D": 0, "S": 0, "C": 0}
    for card in scoring_cards:
        if card.enhancement == "WILD" or card.debuff:
            continue
        for suit in ("H", "D", "S", "C"):
            if _card_matches_suit(
                card, suit, smeared=smeared, flush=True
            ):
                suits[suit] += 1
    for card in scoring_cards:
        if card.enhancement != "WILD" or card.debuff:
            continue
        for suit in ("C", "D", "S", "H"):
            if suits[suit] == 0 and _card_matches_suit(
                card, suit, smeared=smeared
            ):
                suits[suit] += 1
                break
    return suits["C"] > 0 and (
        suits["H"] > 0 or suits["D"] > 0 or suits["S"] > 0
    )


def _context_rule_flags(
    context: _EvalContext,
) -> tuple[bool, bool, bool, bool]:
    counts = context.key_counts
    return (
        counts.get("j_four_fingers", 0) > 0,
        counts.get("j_shortcut", 0) > 0,
        counts.get("j_smeared", 0) > 0,
        counts.get("j_pareidolia", 0) > 0,
    )


def _apply_card_joker_effects(
    context: _EvalContext,
    card: PlayCard,
    *,
    is_first_face: bool,
    chips: float,
    mult: float,
) -> tuple[float, float]:
    rank = card.rank
    _, _, smeared, pareidolia = _context_rule_flags(context)
    is_face = _is_face_card(card, pareidolia)
    jokers = context.jokers
    for source in context.joker_sources:
        if source is None:
            continue
        info = jokers[source]
        key = info.key
        if key == "j_greedy_joker" and _card_matches_suit(
            card, "D", smeared=smeared
        ):
            mult += 3
        elif key == "j_lusty_joker" and _card_matches_suit(
            card, "H", smeared=smeared
        ):
            mult += 3
        elif key == "j_wrathful_joker" and _card_matches_suit(
            card, "S", smeared=smeared
        ):
            mult += 3
        elif key == "j_gluttenous_joker" and _card_matches_suit(
            card, "C", smeared=smeared
        ):
            mult += 3
        elif key == "j_arrowhead" and _card_matches_suit(
            card, "S", smeared=smeared
        ):
            chips += 50
        elif key == "j_onyx_agate" and _card_matches_suit(
            card, "C", smeared=smeared
        ):
            mult += 7
        elif key == "j_scary_face" and is_face:
            chips += 30
        elif key == "j_smiley" and is_face:
            mult += 5
        elif key == "j_photograph" and is_face and is_first_face:
            mult *= 2
        elif key == "j_scholar" and rank == "A":
            chips += 20
            mult += 4
        elif key == "j_even_steven" and rank in {"2", "4", "6", "8", "T"}:
            mult += 4
        elif key == "j_odd_todd" and rank in {"A", "3", "5", "7", "9"}:
            chips += 31
        elif key == "j_fibonacci" and rank in {"A", "2", "3", "5", "8"}:
            mult += 8
        elif key == "j_walkie_talkie" and rank in {"T", "4"}:
            chips += 10
            mult += 4
        elif key == "j_ancient":
            if info.target_suit and _card_matches_suit(
                card, info.target_suit, smeared=smeared
            ):
                mult *= info.dynamic_xmult or 1.5
        elif key == "j_idol":
            if (
                info.target_suit
                and info.target_rank
                and rank == info.target_rank
                and _card_matches_suit(
                    card, info.target_suit, smeared=smeared
                )
            ):
                mult *= info.dynamic_xmult or 2.0
        elif key == "j_triboulet" and rank in {"K", "Q"}:
            mult *= info.dynamic_xmult or 2.0
    return chips, mult


def _apply_held_cards(
    context: _EvalContext,
    selected_set: set[int],
    chips: float,
    mult: float,
) -> tuple[float, float]:
    mime_count = context.key_counts.get("j_mime", 0)
    baron_count = context.key_counts.get("j_baron", 0)
    shoot_count = context.key_counts.get("j_shoot_the_moon", 0)
    raised_fist_count = context.key_counts.get("j_raised_fist", 0)
    raised_position: int | None = None
    if raised_fist_count and not any(
        card.face_down for card in context.cards
    ):
        best_strength: int | None = None
        best_card: PlayCard | None = None
        for position, card in enumerate(context.cards):
            if position in selected_set:
                continue
            if card.enhancement == "STONE":
                continue
            if card.rank is None or card.rank not in RANK_STRENGTH:
                continue
            strength = RANK_STRENGTH[card.rank]
            # 同最低点数取最右侧一张（与游戏 temp_ID >= base.id 一致）。
            if best_strength is None or strength <= best_strength:
                best_strength = strength
                best_card = card
                raised_position = position
        if best_card is None or best_card.debuff:
            raised_position = None
    for position, card in enumerate(context.cards):
        if position in selected_set:
            continue
        if card.face_down or card.debuff:
            continue
        if card.enhancement == "STEEL":
            triggers = (
                1
                + (1 if card.seal == "RED" and not card.debuff else 0)
                + mime_count
            )
            for _ in range(triggers):
                mult *= 1.5
        held_triggers = (
            1
            + mime_count
            + (1 if card.seal == "RED" and not card.debuff else 0)
        )
        if card.rank == "K" and baron_count:
            for _ in range(held_triggers):
                mult *= 1.5 ** baron_count
        if card.rank == "Q" and shoot_count:
            mult += 13.0 * shoot_count * held_triggers
        if (
            raised_fist_count
            and raised_position == position
            and card.rank in RANK_CHIPS
        ):
            triggers = (
                1
                + mime_count
                + (1 if card.seal == "RED" else 0)
            )
            mult += (
                2.0
                * RANK_CHIPS[card.rank]
                * raised_fist_count
                * triggers
            )
    return chips, mult


def _apply_main_joker_ability(
    context: _EvalContext,
    key: str,
    info: _JokerInfo,
    *,
    position_index: int,
    hand: str,
    present_hands: frozenset[str],
    selected_count: int,
    selected_set: set[int],
    scoring_cards: Sequence[PlayCard] | None = None,
    chips: float,
    mult: float,
) -> tuple[float, float]:
    _, _, smeared, _ = _context_rule_flags(context)
    if key == "j_jolly" and "Pair" in present_hands:
        mult += 8
    elif key == "j_zany" and "Three of a Kind" in present_hands:
        mult += 12
    elif key == "j_mad" and "Two Pair" in present_hands:
        mult += 10
    elif key == "j_crazy" and "Straight" in present_hands:
        mult += 12
    elif key == "j_droll" and "Flush" in present_hands:
        mult += 10
    elif key == "j_sly" and "Pair" in present_hands:
        chips += 50
    elif key == "j_wily" and "Three of a Kind" in present_hands:
        chips += 100
    elif key == "j_clever" and "Two Pair" in present_hands:
        chips += 80
    elif key == "j_devious" and "Straight" in present_hands:
        chips += 100
    elif key == "j_crafty" and "Flush" in present_hands:
        chips += 80
    elif key == "j_duo" and "Pair" in present_hands:
        mult *= 2
    elif key == "j_trio" and "Three of a Kind" in present_hands:
        mult *= 3
    elif key == "j_family" and "Four of a Kind" in present_hands:
        mult *= 4
    elif key == "j_order" and "Straight" in present_hands:
        mult *= 3
    elif key == "j_tribe" and "Flush" in present_hands:
        mult *= 2
    elif key == "j_half":
        if selected_count <= 3:
            mult += 20
    elif key == "j_banner":
        if context.discards_left is not None:
            chips += float(context.discards_left) * 30
        elif info.parsed_chips > 0:
            chips += info.parsed_chips
    elif key == "j_mystic_summit":
        if context.discards_left == 0:
            mult += 15
    elif key == "j_acrobat":
        if context.hands_left == 1:
            mult *= 3
    elif key == "j_stuntman":
        chips += 250
    elif key == "j_joker":
        mult += 4
    elif key == "j_gros_michel":
        mult += 15
    elif key == "j_cavendish":
        mult *= 3
    elif key == "j_baseball":
        uncommon_count = sum(
            1
            for index, other in enumerate(context.jokers)
            if index != position_index
            and not other.debuff
            and not other.face_down
            and (other.rarity or "").lower() == "uncommon"
        )
        if uncommon_count:
            mult *= 1.5 ** uncommon_count
    elif key == "j_blackboard":
        held = [
            card
            for index, card in enumerate(context.cards)
            if index not in selected_set
        ]
        if not any(card.face_down for card in held) and all(
            _card_matches_suit(card, "S", smeared=smeared, flush=True)
            or _card_matches_suit(card, "C", smeared=smeared, flush=True)
            for card in held
        ):
            mult *= 3
    elif key == "j_blue_joker":
        if info.parsed_chips > 0:
            chips += info.parsed_chips
        elif context.deck_size is not None:
            chips += float(context.deck_size) * 2
    elif key == "j_card_sharp":
        if context.played_this_round.get(hand, 0) > 0:
            mult *= 3
    elif key == "j_flower_pot":
        if scoring_cards is not None and _flower_pot_active(
            scoring_cards, smeared=smeared
        ):
            mult *= 3
    elif key == "j_seeing_double":
        if scoring_cards is not None and _seeing_double_active(
            scoring_cards, smeared=smeared
        ):
            mult *= 2
    elif key == "j_supernova":
        played_count = context.hand_played_counts.get(
            hand, context.played_this_round.get(hand, 0)
        )
        if played_count > 0:
            mult += float(played_count)
    elif key == "j_ceremonial":
        if info.parsed_mult > 0:
            mult += info.parsed_mult
    elif key in _DYNAMIC_CURRENT_XMULT_KEYS:
        if info.current_xmult is not None and info.current_xmult > 0:
            mult *= info.current_xmult
    elif key in _NON_GENERIC_MAIN_KEYS:
        return chips, mult
    elif key in XMULT_JOKERS:
        if info.parsed_xmult is not None and info.parsed_xmult > 1:
            mult *= info.parsed_xmult
        elif key in _KNOWN_STATIC_XMULT:
            mult *= _KNOWN_STATIC_XMULT[key]
    elif key in PLUS_MULT_JOKERS:
        if info.parsed_mult > 0:
            mult += info.parsed_mult
    elif key in PLUS_CHIPS_JOKERS:
        if info.parsed_chips > 0:
            chips += info.parsed_chips
    else:
        if info.parsed_chips > 0:
            chips += info.parsed_chips
        if info.parsed_mult > 0:
            mult += info.parsed_mult
        if info.parsed_xmult is not None and info.parsed_xmult > 1:
            mult *= info.parsed_xmult
    return chips, mult


def _format_calc_number(value: float) -> str:
    rounded = round(float(value), 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return str(int(round(rounded)))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def _evaluate_indexed(
    context: _EvalContext, indices: Sequence[int]
) -> HandEvaluation:
    selected = [context.cards[index] for index in indices]
    four_fingers, shortcut, smeared, pareidolia = _context_rule_flags(
        context
    )
    hand, scoring, present_hands = _analyze_hand(
        selected,
        four_fingers=four_fingers,
        shortcut=shortcut,
        smeared=smeared,
    )
    if context.key_counts.get("j_splash", 0) > 0:
        scoring = set(range(len(selected)))

    # Vampire 在 before 阶段移除计分牌的增强，后续计分不再享受增强效果；
    # 只有第一张生效的真实 Vampire（非 Blueprint/Brainstorm 复制）吃掉增强。
    effective_selected = list(selected)
    vampire_xmult: dict[int, float] = {}
    active_vampire_positions = [
        position
        for position, joker in enumerate(context.jokers)
        if joker.key == "j_vampire"
        and not joker.face_down
        and not joker.debuff
        and context.joker_sources[position] == position
    ]
    if active_vampire_positions:
        first_vampire = active_vampire_positions[0]
        stripped_count = 0
        for position in sorted(scoring):
            card = effective_selected[position]
            if card.debuff or not card.enhancement:
                continue
            stripped_count += 1
            effective_selected[position] = _strip_enhancement(card)
        base_xmult = context.jokers[first_vampire].current_xmult
        if base_xmult is None:
            base_xmult = 1.0
        vampire_xmult[first_vampire] = base_xmult + 0.1 * stripped_count
        for other in active_vampire_positions[1:]:
            other_xmult = context.jokers[other].current_xmult
            vampire_xmult[other] = (
                other_xmult if other_xmult is not None else 1.0
            )

    glass_used = sum(
        1
        for card in effective_selected
        if not card.debuff and card.enhancement == "GLASS"
    )
    high_value_used = sum(
        1
        for card in effective_selected
        if not card.debuff
        and (
            card.enhancement in _HIGH_VALUE_ENHANCEMENTS
            or card.edition in _HIGH_VALUE_EDITIONS
            or card.seal == "RED"
        )
    )
    notes: list[str] = []
    psychic_zero = is_psychic_boss(context.boss_name) and len(indices) < 5
    eye_zero = (
        _boss_contains(context.boss_name, "eye")
        and context.played_this_round.get(hand, 0) > 0
    )
    mouth_zero = (
        _boss_contains(context.boss_name, "mouth")
        and any(
            count > 0 for count in context.played_this_round.values()
        )
        and context.played_this_round.get(hand, 0) <= 0
    )
    if psychic_zero:
        notes.append(_PSYCHIC_NOTE)
    if eye_zero:
        notes.append("The Eye 禁止重复牌型")
    if mouth_zero:
        notes.append("The Mouth 只能打出本回合首个牌型")
    if glass_used:
        notes.append(_GLASS_NOTE)
    note = "；".join(notes) if notes else None
    if psychic_zero or eye_zero or mouth_zero:
        return HandEvaluation(
            hand=hand,
            est=0,
            clears=False,
            note=note,
            glass_used=glass_used,
            high_value_used=high_value_used,
        )

    chips, mult = _base_hand_score(context, hand)

    first_scoring_position = min(scoring) if scoring else None
    face_positions = [
        position
        for position in sorted(scoring)
        if _is_face_card(effective_selected[position], pareidolia)
    ]
    first_face_position = face_positions[0] if face_positions else None
    key_counts = context.key_counts
    hanging_chad_count = key_counts.get("j_hanging_chad", 0)
    hack_count = key_counts.get("j_hack", 0)
    sock_count = key_counts.get("j_sock_and_buskin", 0)
    dusk_count = (
        key_counts.get("j_dusk", 0)
        if context.hands_left == 1
        else 0
    )
    selzer_count = key_counts.get("j_selzer", 0)
    effective_scoring = [
        effective_selected[position] for position in sorted(scoring)
    ]

    for position in sorted(scoring):
        card = effective_selected[position]
        if card.debuff:
            continue
        triggers = 1
        if card.seal == "RED":
            triggers += 1
        if position == first_scoring_position:
            triggers += 2 * hanging_chad_count
        if card.rank in {"2", "3", "4", "5"}:
            triggers += hack_count
        if _is_face_card(card, pareidolia):
            triggers += sock_count
        triggers += dusk_count + selzer_count
        for _ in range(triggers):
            chips, mult = _apply_scoring_trigger(card, chips, mult)
            chips, mult = _apply_card_joker_effects(
                context,
                card,
                is_first_face=position == first_face_position,
                chips=chips,
                mult=mult,
            )

    selected_set = set(indices)
    chips, mult = _apply_held_cards(context, selected_set, chips, mult)

    for position, joker in enumerate(context.jokers):
        if joker.face_down or joker.debuff:
            continue
        source = context.joker_sources[position]
        if source is not None:
            source_info = context.jokers[source]
            if source_info.key:
                if source_info.key == "j_vampire":
                    xmult = vampire_xmult.get(source)
                    if xmult is None:
                        xmult = source_info.current_xmult or 1.0
                    if xmult > 0:
                        mult *= xmult
                else:
                    chips, mult = _apply_main_joker_ability(
                        context,
                        source_info.key,
                        source_info,
                        position_index=position,
                        hand=hand,
                        present_hands=present_hands,
                        selected_count=len(indices),
                        selected_set=selected_set,
                        scoring_cards=effective_scoring,
                        chips=chips,
                        mult=mult,
                    )
        chips, mult = _apply_joker_edition(joker.edition, chips, mult)

    if context.deck == "PLASMA":
        average = math.floor((chips + mult) / 2)
        est = int(average * average)
        calc = (
            f"{_format_calc_number(chips)}C×"
            f"{_format_calc_number(mult)}M→等离子"
        )
    else:
        est = int(round(chips * mult))
        calc = (
            f"{_format_calc_number(chips)}C×"
            f"{_format_calc_number(mult)}M"
        )
    clears = context.need is not None and est >= context.need
    return HandEvaluation(
        hand=hand,
        est=est,
        clears=clears,
        note=note,
        glass_used=glass_used,
        high_value_used=high_value_used,
        calc=calc,
    )


def evaluate_hand(
    hand_cards: Sequence[Any],
    selected_indices: Sequence[int],
    *,
    hand_levels: Mapping[str, int] | None = None,
    jokers: Sequence[Any] = (),
    need: int | float | None = None,
    boss_name: str | None = None,
    deck: str | None = None,
    discards_left: int | None = None,
    hands_left: int | None = None,
    deck_size: int | None = None,
    hand_base_scores: Mapping[str, tuple[float, float]] | None = None,
    played_this_round: Mapping[str, int] | None = None,
    hand_played_counts: Mapping[str, int] | None = None,
) -> HandEvaluation:
    """估分一个具体出牌组合；indices 是当前手牌中的 0-based 索引。"""

    indices = sorted(int(index) for index in selected_indices)
    if not 1 <= len(indices) <= 5:
        raise ValueError("selected_indices 必须包含 1–5 张手牌")
    if len(set(indices)) != len(indices):
        raise ValueError("selected_indices 不能包含重复索引")
    if any(index < 0 or index >= len(hand_cards) for index in indices):
        raise ValueError("selected_indices 越界")
    context = _build_context(
        hand_cards,
        hand_levels,
        jokers,
        need,
        boss_name,
        deck=deck,
        discards_left=discards_left,
        hands_left=hands_left,
        deck_size=deck_size,
        hand_base_scores=hand_base_scores,
        played_this_round=played_this_round,
        hand_played_counts=hand_played_counts,
    )
    if any(context.cards[index].face_down for index in indices):
        raise ValueError("selected_indices 不能包含背面朝上的暗牌")
    evaluation = _evaluate_indexed(context, indices)
    evaluation = _maybe_reorder_note(context, evaluation, tuple(indices))
    return _maybe_joker_reorder_note(context, evaluation, tuple(indices))


def _maybe_reorder_note(
    context: _EvalContext,
    evaluation: HandEvaluation,
    indices: tuple[int, ...],
) -> HandEvaluation:
    if evaluation.est <= 0:
        return evaluation
    if not (
        context.key_counts.get("j_hanging_chad", 0)
        or context.key_counts.get("j_photograph", 0)
    ):
        return evaluation
    selected = [context.cards[index] for index in indices]
    four_fingers, shortcut, smeared, _ = _context_rule_flags(context)
    _, scoring, _ = _analyze_hand(
        selected,
        four_fingers=four_fingers,
        shortcut=shortcut,
        smeared=smeared,
    )
    if context.key_counts.get("j_splash", 0) > 0:
        scoring = set(range(len(selected)))

    best_indices: tuple[int, ...] | None = None
    best_est = evaluation.est
    for order_position, card_index in enumerate(indices):
        if order_position not in scoring:
            continue
        alternative = (card_index,) + tuple(
            index for index in indices if index != card_index
        )
        if alternative == indices:
            continue
        alt_eval = _evaluate_indexed(context, alternative)
        if alt_eval.est > best_est:
            best_est = alt_eval.est
            best_indices = alternative
    if best_indices is not None and best_est > evaluation.est * 1.05:
        hint = (
            f"传 move_first={best_indices[0]} 放最左估分可达 ~{best_est}"
        )
        note = (
            f"{evaluation.note}；{hint}"
            if evaluation.note
            else hint
        )
        return replace(evaluation, note=note)
    return evaluation


_MAX_JOKER_REORDER_CANDIDATES = 12


def _context_with_joker_order(
    context: _EvalContext,
    order: tuple[int, ...],
) -> _EvalContext:
    """按新顺序重组小丑并重新解析复制来源与生效能力计数。"""

    jokers = tuple(context.jokers[index] for index in order)
    sources = _resolve_joker_sources(jokers)
    counts = Counter(
        jokers[source].key
        for source in sources
        if source is not None and jokers[source].key
    )
    return replace(
        context,
        jokers=jokers,
        joker_sources=sources,
        key_counts=dict(counts),
    )


def _joker_reorder_options(
    context: _EvalContext,
) -> list[tuple[tuple[int, ...], _EvalContext]]:
    """生成紧凑的小丑重排候选项（公平模式：有暗牌时完全不尝试）。"""

    if any(info.face_down for info in context.jokers):
        return []
    if len(context.jokers) < 2:
        return []
    blueprint_positions = [
        position
        for position, info in enumerate(context.jokers)
        if info.key == "j_blueprint"
        and not info.face_down
        and not info.debuff
    ]
    brainstorm_positions = [
        position
        for position, info in enumerate(context.jokers)
        if info.key == "j_brainstorm"
        and not info.face_down
        and not info.debuff
    ]
    if not blueprint_positions and not brainstorm_positions:
        return []

    size = len(context.jokers)
    base_order = tuple(range(size))
    seen_orders = {base_order}
    candidate_orders: list[tuple[int, ...]] = []

    def add_order(order: list[int]) -> None:
        if len(candidate_orders) >= _MAX_JOKER_REORDER_CANDIDATES:
            return
        candidate = tuple(order)
        if candidate in seen_orders:
            return
        seen_orders.add(candidate)
        candidate_orders.append(candidate)

    # Blueprint 复制右侧紧邻小丑：把它移到每个正面可复制目标左侧。
    for blueprint_position in blueprint_positions:
        if len(candidate_orders) >= _MAX_JOKER_REORDER_CANDIDATES:
            break
        without_blueprint = [
            position
            for position in range(size)
            if position != blueprint_position
        ]
        for target_position, target in enumerate(context.jokers):
            if len(candidate_orders) >= _MAX_JOKER_REORDER_CANDIDATES:
                break
            if (
                target_position == blueprint_position
                or target.face_down
                or target.debuff
                or not target.key
            ):
                continue
            insert_at = without_blueprint.index(target_position)
            add_order(
                without_blueprint[:insert_at]
                + [blueprint_position]
                + without_blueprint[insert_at:]
            )

    # Brainstorm 复制最左侧小丑：把每个正面可复制目标移到 [0]。
    for brainstorm_position in brainstorm_positions:
        if len(candidate_orders) >= _MAX_JOKER_REORDER_CANDIDATES:
            break
        for target_position, target in enumerate(context.jokers):
            if len(candidate_orders) >= _MAX_JOKER_REORDER_CANDIDATES:
                break
            if (
                target_position == brainstorm_position
                or target.face_down
                or target.debuff
                or not target.key
            ):
                continue
            add_order(
                [target_position]
                + [
                    position
                    for position in range(size)
                    if position != target_position
                ]
            )

    return [
        (order, _context_with_joker_order(context, order))
        for order in candidate_orders
    ]


def _maybe_joker_reorder_note(
    context: _EvalContext,
    evaluation: HandEvaluation,
    indices: tuple[int, ...],
    *,
    joker_options: Sequence[
        tuple[tuple[int, ...], _EvalContext]
    ] | None = None,
) -> HandEvaluation:
    if evaluation.est <= 0:
        return evaluation
    if any(info.face_down for info in context.jokers):
        return evaluation
    if not any(
        info.key in {"j_blueprint", "j_brainstorm"}
        and not info.face_down
        and not info.debuff
        for info in context.jokers
    ):
        return evaluation
    options = (
        list(joker_options)
        if joker_options is not None
        else _joker_reorder_options(context)
    )
    if not options:
        return evaluation

    best_order: tuple[int, ...] | None = None
    best_est = evaluation.est
    best_clears = evaluation.clears
    for order, alternative_context in options:
        alt_evaluation = _evaluate_indexed(
            alternative_context, indices
        )
        if alt_evaluation.est > best_est or (
            alt_evaluation.clears
            and not best_clears
            and alt_evaluation.est >= best_est
        ):
            best_order = order
            best_est = alt_evaluation.est
            best_clears = alt_evaluation.clears
    if best_order is None:
        return evaluation
    improved = best_est > evaluation.est * 1.05
    newly_clears = not evaluation.clears and best_clears
    if not improved and not newly_clears:
        return evaluation

    hint = (
        f"先 reorder_jokers(order={list(best_order)}) "
        f"估分可达 ~{best_est}"
    )
    if newly_clears:
        hint += "，可过关"
    note = f"{evaluation.note}；{hint}" if evaluation.note else hint
    return replace(evaluation, note=note)


def best_plays(
    hand_cards: Sequence[Any],
    *,
    hand_levels: Mapping[str, int] | None = None,
    jokers: Sequence[Any] = (),
    need: int | float | None = None,
    boss_name: str | None = None,
    deck: str | None = None,
    discards_left: int | None = None,
    hands_left: int | None = None,
    deck_size: int | None = None,
    hand_base_scores: Mapping[str, tuple[float, float]] | None = None,
    played_this_round: Mapping[str, int] | None = None,
    hand_played_counts: Mapping[str, int] | None = None,
    limit: int = 4,
) -> list[BestPlay]:
    """枚举 1–5 张组合，去重并返回最有价值的前 limit 个候选。"""

    context = _build_context(
        hand_cards,
        hand_levels,
        jokers,
        need,
        boss_name,
        deck=deck,
        discards_left=discards_left,
        hands_left=hands_left,
        deck_size=deck_size,
        hand_base_scores=hand_base_scores,
        played_this_round=played_this_round,
        hand_played_counts=hand_played_counts,
    )
    highlighted = {
        index
        for index, card in enumerate(context.cards)
        if card.highlighted
    }
    if any(context.cards[index].face_down for index in highlighted):
        return []
    eligible = [
        index
        for index, card in enumerate(context.cards)
        if not card.face_down
    ]
    if (
        not eligible
        or limit <= 0
        or len(highlighted) > 5
        or not highlighted.issubset(eligible)
    ):
        return []
    minimum_size = max(1, len(highlighted))

    def candidate_key(
        evaluation: HandEvaluation,
        indices: tuple[int, ...],
    ) -> tuple[Any, ...]:
        return (
            evaluation.est,
            -evaluation.glass_used,
            -evaluation.high_value_used,
            -len(indices),
            tuple(-index for index in indices),
        )

    best_by_hand: dict[str, tuple[HandEvaluation, tuple[int, ...]]] = {}
    best_no_glass_by_hand: dict[
        str, tuple[HandEvaluation, tuple[int, ...]]
    ] = {}
    for size in range(minimum_size, min(5, len(eligible)) + 1):
        for indices in combinations(eligible, size):
            if highlighted and not highlighted.issubset(indices):
                continue
            evaluation = _evaluate_indexed(context, indices)
            current_key = candidate_key(evaluation, indices)
            previous = best_by_hand.get(evaluation.hand)
            if previous is None or current_key > candidate_key(*previous):
                best_by_hand[evaluation.hand] = (evaluation, indices)
            if evaluation.glass_used == 0:
                no_glass_previous = best_no_glass_by_hand.get(
                    evaluation.hand
                )
                if (
                    no_glass_previous is None
                    or current_key > candidate_key(*no_glass_previous)
                ):
                    best_no_glass_by_hand[evaluation.hand] = (
                        evaluation,
                        indices,
                    )

    entries: list[tuple[HandEvaluation, tuple[int, ...]]] = []
    for hand, (evaluation, indices) in best_by_hand.items():
        entries.append((evaluation, indices))
        if evaluation.glass_used > 0:
            safety = best_no_glass_by_hand.get(hand)
            if safety is not None:
                safety_evaluation, safety_indices = safety
                if safety_indices != indices and (
                    safety_evaluation.clears
                    or safety_evaluation.est >= evaluation.est * 0.5
                ):
                    entries.append((safety_evaluation, safety_indices))

    ranked: list[tuple[tuple[Any, ...], HandEvaluation, tuple[int, ...]]] = []
    for evaluation, indices in entries:
        evaluation = _maybe_reorder_note(context, evaluation, indices)
        if evaluation.clears:
            key: tuple[Any, ...] = (
                0,
                evaluation.glass_used,
                evaluation.high_value_used,
                -evaluation.est,
                len(indices),
                evaluation.hand,
                indices,
            )
        else:
            key = (
                1,
                -evaluation.est,
                evaluation.glass_used,
                len(indices),
                evaluation.hand,
                indices,
            )
        ranked.append((key, evaluation, indices))
    ranked.sort(key=lambda item: item[0])

    joker_options = _joker_reorder_options(context)
    result: list[BestPlay] = []
    for _, evaluation, indices in ranked[:limit]:
        evaluation = _maybe_joker_reorder_note(
            context,
            evaluation,
            indices,
            joker_options=joker_options,
        )
        result.append(
            BestPlay(
                indices=indices,
                hand=evaluation.hand,
                est=evaluation.est,
                clears=evaluation.clears,
                note=evaluation.note,
                calc=evaluation.calc,
            )
        )
    return result


_SUIT_CN_NAMES = {"S": "黑桃", "H": "红桃", "C": "梅花", "D": "方片"}
_STRAIGHT_RANK_BY_VALUE = {
    1: "A",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "T",
    11: "J",
    12: "Q",
    13: "K",
    14: "A",
}
_STRAIGHT_TEMPLATES: dict[tuple[int, bool], tuple[frozenset[str], ...]] = {}


def _straight_templates(
    min_length: int, shortcut: bool
) -> tuple[frozenset[str], ...]:
    cached = _STRAIGHT_TEMPLATES.get((min_length, shortcut))
    if cached is not None:
        return cached
    templates: set[frozenset[str]] = set()
    max_gap = 2 if shortcut else 1

    def walk(sequence: list[int]) -> None:
        if len(sequence) == min_length:
            ranks = frozenset(
                _STRAIGHT_RANK_BY_VALUE[value] for value in sequence
            )
            if len(ranks) == min_length:
                templates.add(ranks)
            return
        last = sequence[-1]
        for nxt in range(last + 1, min(15, last + max_gap + 1)):
            if nxt == 14 and sequence[0] == 1:
                continue
            walk(sequence + [nxt])

    for first in range(1, 15):
        walk([first])
    ordered = tuple(
        sorted(
            templates,
            key=lambda ranks: sorted(RANK_STRENGTH[rank] for rank in ranks),
        )
    )
    _STRAIGHT_TEMPLATES[(min_length, shortcut)] = ordered
    return ordered


def _display_rank(rank: str) -> str:
    return "10" if rank == "T" else rank


def _hypergeom_at_least(
    deck_size: int,
    successes: int,
    draws: int,
    needed: int,
) -> float:
    if needed <= 0:
        return 1.0
    if deck_size <= 0 or draws <= 0 or draws > deck_size:
        return 0.0
    if successes <= 0 or needed > successes or needed > draws:
        return 0.0
    total = math.comb(deck_size, draws)
    if total <= 0:
        return 0.0
    lower = max(needed, draws - (deck_size - successes))
    upper = min(successes, draws)
    favorable = 0
    for hits in range(lower, upper + 1):
        favorable += math.comb(successes, hits) * math.comb(
            deck_size - successes, draws - hits
        )
    return favorable / total


def _hypergeom_any_pair(
    deck_size: int,
    rank_counts: Mapping[str, int],
    excluded_rank: str,
    draws: int,
) -> float:
    """抽 draws 张牌时，除 excluded_rank 外任意点数至少成对的精确概率。"""

    if deck_size <= 0 or draws < 2 or draws > deck_size:
        return 0.0
    total = math.comb(deck_size, draws)
    if total <= 0:
        return 0.0
    other_counts = [
        count
        for rank, count in rank_counts.items()
        if rank != excluded_rank and count > 0
    ]
    # 点数均不超过 1 张的组合数（生成函数 ∏(1 + c_r x)）。
    distinct = [0] * (draws + 1)
    distinct[0] = 1
    for count in other_counts:
        updated = distinct[:]
        for chosen in range(draws):
            if distinct[chosen]:
                updated[chosen + 1] += distinct[chosen] * count
        distinct = updated
    excluded_count = rank_counts.get(excluded_rank, 0)
    neutral_count = max(
        0, deck_size - sum(rank_counts.values())
    )
    unconstrained = excluded_count + neutral_count
    no_pair = 0
    for used_unconstrained in range(
        0, min(unconstrained, draws) + 1
    ):
        no_pair += (
            math.comb(unconstrained, used_unconstrained)
            * distinct[draws - used_unconstrained]
        )
    pair_ways = max(0, total - no_pair)
    return min(1.0, pair_ways / total)


def _parse_deck_stats(
    deck_cards: Sequence[Any],
) -> tuple[int, dict[str, int], int, dict[str, int]]:
    deck_n, suit_counts, wild_count, rank_counts, _, _ = (
        _parse_deck_stats_full(deck_cards)
    )
    return deck_n, suit_counts, wild_count, rank_counts


def _parse_deck_stats_full(
    deck_cards: Sequence[Any],
) -> tuple[
    int,
    dict[str, int],
    int,
    dict[str, int],
    int,
    dict[tuple[str, str], int],
]:
    parsed = [
        parse_card(card, index, mask_face_down=False)
        for index, card in enumerate(deck_cards)
    ]
    suit_counts = {suit: 0 for suit in SUIT_CODES}
    rank_counts = {rank: 0 for rank in RANK_STRENGTH}
    wild_count = 0
    steel_count = 0
    rank_suit_counts: dict[tuple[str, str], int] = {}
    for card in parsed:
        if card.enhancement == "STEEL":
            steel_count += 1
        if (
            card.enhancement not in {"STONE", "WILD"}
            and card.rank
            and card.suit
        ):
            rank_suit_key = (card.rank, card.suit)
            rank_suit_counts[rank_suit_key] = (
                rank_suit_counts.get(rank_suit_key, 0) + 1
            )
        if card.enhancement == "STONE":
            continue
        if card.enhancement == "WILD":
            wild_count += 1
        elif card.suit in suit_counts:
            suit_counts[card.suit] += 1
        if card.rank in rank_counts:
            rank_counts[card.rank] += 1
    return (
        len(parsed),
        suit_counts,
        wild_count,
        rank_counts,
        steel_count,
        rank_suit_counts,
    )


def _discard_sort_key(card: PlayCard, position: int) -> tuple[int, int, int]:
    if card.face_down:
        return (0, 0, position)
    if card.debuff:
        tier = 1
    elif (
        card.enhancement in _HIGH_VALUE_ENHANCEMENTS
        or card.edition in _HIGH_VALUE_EDITIONS
        or card.seal == "RED"
    ):
        tier = 4
    elif card.enhancement or card.edition or card.seal:
        tier = 3
    else:
        tier = 2
    rank_value = (
        RANK_STRENGTH.get(card.rank, 0) if card.rank is not None else 0
    )
    return (tier, rank_value, position)


def _keep_value_key(card: PlayCard, position: int) -> tuple[int, ...]:
    high_value = int(
        card.enhancement in _HIGH_VALUE_ENHANCEMENTS
        or card.edition in _HIGH_VALUE_EDITIONS
        or card.seal == "RED"
    )
    return (
        int(not card.debuff),
        high_value,
        int(bool(card.enhancement)),
        int(bool(card.edition)),
        int(bool(card.seal)),
        RANK_CHIPS.get(card.rank or "", 0),
        -position,
    )


def _choose_discard(
    cards: Sequence[PlayCard],
    keep_positions: set[int],
    forced_positions: set[int],
    max_discard: int = 5,
) -> tuple[int, ...] | None:
    if forced_positions & keep_positions:
        return None
    candidates = [
        position
        for position in range(len(cards))
        if position not in keep_positions
    ]
    if len(forced_positions) > max_discard:
        return None
    if not forced_positions.issubset(candidates):
        return None
    optional = [
        position
        for position in candidates
        if position not in forced_positions
    ]
    optional.sort(
        key=lambda position: _discard_sort_key(
            cards[position], position
        )
    )
    remaining = max_discard - len(forced_positions)
    selected = set(forced_positions)
    selected.update(optional[:remaining])
    return tuple(sorted(selected))


def _pick_flush_ranks(
    rank_counts: Mapping[str, int], count: int
) -> list[str]:
    if count <= 0:
        return []
    picked: list[str] = []
    ordered = sorted(
        RANK_STRENGTH,
        key=lambda rank: (
            -rank_counts.get(rank, 0),
            -RANK_STRENGTH[rank],
            rank,
        ),
    )
    for rank in ordered:
        if len(picked) >= count:
            break
        if rank_counts.get(rank, 0) > 0:
            picked.append(rank)
    if len(picked) < count:
        for rank in sorted(
            RANK_STRENGTH,
            key=lambda item: (RANK_STRENGTH[item], item),
        ):
            if len(picked) >= count:
                break
            if rank not in picked:
                picked.append(rank)
    return picked[:count]


def _representative_suit(
    suit_counts: Mapping[str, int], wild_count: int
) -> str:
    if wild_count > 0 and not any(suit_counts.values()):
        return "S"
    best_suit = SUIT_CODES[0]
    best_count = -1
    for suit in SUIT_CODES:
        count = suit_counts.get(suit, 0)
        if count > best_count:
            best_count = count
            best_suit = suit
    return best_suit


def compute_draw_hints(
    hand_cards: Sequence[Any],
    deck_cards: Sequence[Any] = (),
    *,
    hand_levels: Mapping[str, int] | None = None,
    jokers: Sequence[Any] = (),
    need: int | float | None = None,
    boss_name: str | None = None,
    deck: str | None = None,
    discards_left: int | None = None,
    hands_left: int | None = None,
    deck_size: int | None = None,
    hand_base_scores: Mapping[str, tuple[float, float]] | None = None,
    played_this_round: Mapping[str, int] | None = None,
    hand_played_counts: Mapping[str, int] | None = None,
    current_best_est: int | None = None,
    limit: int = 3,
) -> list[DrawHint]:
    """基于公开剩余牌堆分布给出至多 limit 条听牌/弃牌建议。"""

    if discards_left is not None and discards_left <= 0:
        return []
    if not deck_cards or limit <= 0:
        return []
    if current_best_est is None:
        current_plays = best_plays(
            hand_cards,
            hand_levels=hand_levels,
            jokers=jokers,
            need=need,
            boss_name=boss_name,
            deck=deck,
            discards_left=discards_left,
            hands_left=hands_left,
            deck_size=deck_size,
            hand_base_scores=hand_base_scores,
            played_this_round=played_this_round,
            hand_played_counts=hand_played_counts,
        )
        current_best_est = max(
            (play.est for play in current_plays), default=0
        )
    current_best_est = int(current_best_est)

    context = _build_context(
        hand_cards,
        hand_levels,
        jokers,
        need,
        boss_name,
        deck=deck,
        discards_left=discards_left,
        hands_left=hands_left,
        deck_size=deck_size,
        hand_base_scores=hand_base_scores,
        played_this_round=played_this_round,
        hand_played_counts=hand_played_counts,
    )
    cards = list(context.cards)
    four_fingers, shortcut, smeared, _ = _context_rule_flags(context)
    (
        deck_n,
        suit_counts,
        wild_count,
        rank_counts,
        deck_steel_count,
        rank_suit_counts,
    ) = _parse_deck_stats_full(deck_cards)
    if deck_n <= 0:
        return []

    def estimate(
        synthetic: Sequence[PlayCard],
        selected_indices: Sequence[int] | None = None,
    ) -> int:
        if not synthetic:
            return 0
        indices = (
            tuple(range(len(synthetic)))
            if selected_indices is None
            else tuple(sorted(int(index) for index in selected_indices))
        )
        if not 1 <= len(indices) <= 5:
            return 0
        if any(index < 0 or index >= len(synthetic) for index in indices):
            return 0
        try:
            synthetic_context = _build_context(
                list(synthetic),
                hand_levels,
                jokers,
                need,
                boss_name,
                deck=deck,
                discards_left=discards_left,
                hands_left=hands_left,
                deck_size=deck_size,
                hand_base_scores=hand_base_scores,
                played_this_round=played_this_round,
                hand_played_counts=hand_played_counts,
            )
            evaluation = _evaluate_indexed(
                synthetic_context,
                indices,
            )
        except (ValueError, KeyError):
            return 0
        return max(0, int(evaluation.est))

    candidates: list[DrawHint] = []
    forced_positions = {
        position
        for position, card in enumerate(cards)
        if card.highlighted
    }

    def add_candidate(
        discard: tuple[int, ...] | None,
        target: str,
        outs: str,
        probability: float,
        est_if_hit: int,
    ) -> None:
        if discard is None:
            return
        hit_pct = int(round(probability * 100))
        if hit_pct < 15:
            return
        if est_if_hit <= current_best_est:
            return
        candidates.append(
            DrawHint(
                discard=discard,
                target=target,
                outs=outs,
                hit_pct=hit_pct,
                est_if_hit=int(est_if_hit),
            )
        )

    eligible_positions = [
        position
        for position, card in enumerate(cards)
        if not card.face_down
        and not card.highlighted
        and card.enhancement != "STONE"
    ]

    # 1) 追同花（支持 Four Fingers / Smeared / Wild）。
    need_suit_cards = 4 if four_fingers else 5
    if smeared:
        suit_groups = [
            ("H/D", ("H", "D"), "H", "红桃/方片"),
            ("S/C", ("S", "C"), "S", "黑桃/梅花"),
        ]
    else:
        suit_groups = [
            (
                suit,
                (suit,),
                suit,
                _SUIT_CN_NAMES[suit],
            )
            for suit in SUIT_CODES
        ]
    for label, suits, representative_suit, cn_label in suit_groups:
        matching_positions = [
            position
            for position in eligible_positions
            if _card_matches_suit(
                cards[position],
                representative_suit,
                smeared=smeared,
                flush=True,
            )
        ]
        need_more = need_suit_cards - len(matching_positions)
        if need_more not in (1, 2):
            continue
        keep_positions = set(matching_positions)
        discard = _choose_discard(
            cards, keep_positions, forced_positions
        )
        if discard is None or len(discard) < need_more:
            continue
        successes = (
            sum(suit_counts.get(suit, 0) for suit in suits)
            + wild_count
        )
        probability = _hypergeom_at_least(
            deck_n, successes, len(discard), need_more
        )
        if int(round(probability * 100)) < 15:
            continue
        drawn_ranks = _pick_flush_ranks(rank_counts, need_more)
        drawn = [
            PlayCard(
                index=0,
                rank=rank,
                suit=representative_suit,
            )
            for rank in drawn_ranks
        ]
        synthetic = [
            cards[position] for position in sorted(keep_positions)
        ] + drawn
        outs_text = (
            f"{cn_label}{'+万能' if wild_count else ''}×{successes}张"
        )
        add_candidate(
            discard,
            f"Flush({label})",
            outs_text,
            probability,
            estimate(synthetic),
        )

    # 2) 追顺子（支持 Shortcut / Four Fingers / 两头顺合并 outs）。
    rank_positions: dict[str, list[int]] = {}
    for position in eligible_positions:
        rank = cards[position].rank
        if rank in RANK_STRENGTH:
            rank_positions.setdefault(rank, []).append(position)
    hand_ranks = set(rank_positions)
    straight_min = 4 if four_fingers else 5
    skeleton_outs: dict[frozenset[str], set[str]] = {}
    for template in _straight_templates(straight_min, shortcut):
        missing = template - hand_ranks
        if len(missing) != 1:
            continue
        present = frozenset(template - missing)
        skeleton_outs.setdefault(present, set()).update(missing)
    representative_suit = _representative_suit(
        suit_counts, wild_count
    )
    for present_ranks, missing_ranks in skeleton_outs.items():
        keep_positions: set[int] = set()
        valid_skeleton = True
        for rank in present_ranks:
            positions = rank_positions.get(rank, [])
            if not positions:
                valid_skeleton = False
                break
            best_position = max(
                positions,
                key=lambda position: _keep_value_key(
                    cards[position], position
                ),
            )
            keep_positions.add(best_position)
        if not valid_skeleton:
            continue
        discard = _choose_discard(
            cards, keep_positions, forced_positions
        )
        if not discard:
            continue
        outs_count = sum(
            rank_counts.get(rank, 0) for rank in missing_ranks
        )
        probability = _hypergeom_at_least(
            deck_n, outs_count, len(discard), 1
        )
        if int(round(probability * 100)) < 15:
            continue
        representative_rank = max(
            missing_ranks,
            key=lambda rank: (
                rank_counts.get(rank, 0),
                RANK_STRENGTH[rank],
            ),
        )
        drawn_card = PlayCard(
            index=0,
            rank=representative_rank,
            suit=representative_suit,
        )
        synthetic = [
            cards[position] for position in sorted(keep_positions)
        ] + [drawn_card]
        missing_text = "/".join(
            _display_rank(rank)
            for rank in sorted(
                missing_ranks, key=lambda rank: RANK_STRENGTH[rank]
            )
        )
        add_candidate(
            discard,
            "Straight",
            f"{missing_text}×{outs_count}张",
            probability,
            estimate(synthetic),
        )

    # 3) 追葫芦 / 四条。
    pair_ranks = [
        rank
        for rank, positions in rank_positions.items()
        if len(positions) >= 2
    ]
    trip_ranks = [
        rank
        for rank, positions in rank_positions.items()
        if len(positions) >= 3
    ]
    already_full_house = (
        len(trip_ranks) >= 1 and len(pair_ranks) >= 2
    )
    if len(pair_ranks) >= 2:
        chosen_pairs = sorted(
            pair_ranks,
            key=lambda rank: -RANK_STRENGTH[rank],
        )[:2]
        keep_positions = set()
        for rank in chosen_pairs:
            positions = sorted(
                rank_positions[rank],
                key=lambda position: _keep_value_key(
                    cards[position], position
                ),
                reverse=True,
            )
            keep_positions.update(positions[:2])
        discard = _choose_discard(
            cards, keep_positions, forced_positions
        )
        if discard:
            outs_count = sum(
                rank_counts.get(rank, 0) for rank in chosen_pairs
            )
            probability = _hypergeom_at_least(
                deck_n, outs_count, len(discard), 1
            )
            if int(round(probability * 100)) >= 15:
                representative_rank = max(
                    chosen_pairs,
                    key=lambda rank: (
                        rank_counts.get(rank, 0),
                        RANK_STRENGTH[rank],
                    ),
                )
                drawn_card = PlayCard(
                    index=0,
                    rank=representative_rank,
                    suit=representative_suit,
                )
                synthetic = [
                    cards[position]
                    for position in sorted(keep_positions)
                ] + [drawn_card]
                pairs_text = "/".join(
                    _display_rank(rank)
                    for rank in sorted(
                        chosen_pairs,
                        key=lambda rank: RANK_STRENGTH[rank],
                    )
                )
                add_candidate(
                    discard,
                    "Full House",
                    f"{pairs_text}×{outs_count}张",
                    probability,
                    estimate(synthetic),
                )
    if trip_ranks:
        trip_rank = max(
            trip_ranks, key=lambda rank: RANK_STRENGTH[rank]
        )
        trip_positions = sorted(
            rank_positions[trip_rank],
            key=lambda position: _keep_value_key(
                cards[position], position
            ),
            reverse=True,
        )
        if len(trip_positions) == 3:
            keep_positions = set(trip_positions)
            discard = _choose_discard(
                cards, keep_positions, forced_positions
            )
            if discard:
                # 追第 4 张成四条
                four_outs = rank_counts.get(trip_rank, 0)
                four_probability = _hypergeom_at_least(
                    deck_n, four_outs, len(discard), 1
                )
                drawn_four = PlayCard(
                    index=0,
                    rank=trip_rank,
                    suit=representative_suit,
                )
                synthetic_four = [
                    cards[position]
                    for position in sorted(keep_positions)
                ] + [drawn_four]
                add_candidate(
                    discard,
                    "Four of a Kind",
                    f"{_display_rank(trip_rank)}×{four_outs}张",
                    four_probability,
                    estimate(synthetic_four),
                )
                # 追任意对子成葫芦
                pair_probability = _hypergeom_any_pair(
                    deck_n,
                    rank_counts,
                    trip_rank,
                    len(discard),
                )
                pair_ready = [
                    rank
                    for rank, count in rank_counts.items()
                    if rank != trip_rank and count >= 2
                ]
                if int(round(pair_probability * 100)) >= 15 and pair_ready:
                    representative_pair = max(
                        pair_ready,
                        key=lambda rank: (
                            rank_counts.get(rank, 0),
                            RANK_STRENGTH[rank],
                        ),
                    )
                    synthetic_house = [
                        cards[position]
                        for position in sorted(keep_positions)
                    ] + [
                        PlayCard(
                            index=0,
                            rank=representative_pair,
                            suit=representative_suit,
                        ),
                        PlayCard(
                            index=0,
                            rank=representative_pair,
                            suit=representative_suit,
                        ),
                    ]
                    pair_cards = sum(
                        rank_counts.get(rank, 0)
                        for rank in pair_ready
                    )
                    add_candidate(
                        discard,
                        "Full House",
                        f"任意对子×{pair_cards}张",
                        pair_probability,
                        estimate(synthetic_house),
                    )

    # 4) 手里恰好一对：保留对子弃非对子牌，追第 3 张成三条。
    if (
        len(pair_ranks) == 1
        and not trip_ranks
        and not already_full_house
    ):
        pair_rank = pair_ranks[0]
        pair_positions = rank_positions.get(pair_rank, [])
        if len(pair_positions) == 2:
            keep_positions = set(pair_positions)
            discard = _choose_discard(
                cards, keep_positions, forced_positions
            )
            if discard:
                outs_count = rank_counts.get(pair_rank, 0)
                probability = _hypergeom_at_least(
                    deck_n, outs_count, len(discard), 1
                )
                if int(round(probability * 100)) >= 15:
                    synthetic = [
                        cards[position]
                        for position in sorted(keep_positions)
                    ] + [
                        PlayCard(
                            index=0,
                            rank=pair_rank,
                            suit=representative_suit,
                        )
                    ]
                    est_if_hit = estimate(synthetic)
                    if est_if_hit > 0:
                        add_candidate(
                            discard,
                            "Three of a Kind",
                            f"{_display_rank(pair_rank)}×{outs_count}张",
                            probability,
                            est_if_hit,
                        )

    # 5) 后期留手倍率引擎（Steel / Red Seal / Baron 的 K / Shoot the Moon 的 Q）
    #    与高等级 Pair / Photograph / Card Sharp：保留核心留手牌 + 单张目标点数
    #    （人头 K/Q/J 或最高收益单牌），弃杂牌追成对；同时支持已有对子/高牌时
    #    弃杂牌摸更多 Steel / Baron K / Shoot the Moon Q 进留手区。
    key_counts = context.key_counts
    pair_level = max(1, int(context.hand_levels.get("Pair", 1) or 1))
    baron_count = key_counts.get("j_baron", 0)
    shoot_count = key_counts.get("j_shoot_the_moon", 0)
    hold_mult_cores: set[int] = set()
    for position in eligible_positions:
        card = cards[position]
        if card.debuff:
            continue
        if card.enhancement == "STEEL":
            hold_mult_cores.add(position)
        elif card.rank == "K" and baron_count:
            hold_mult_cores.add(position)
        elif card.rank == "Q" and shoot_count:
            hold_mult_cores.add(position)
    hold_engine_active = (
        bool(hold_mult_cores)
        or key_counts.get("j_photograph", 0) > 0
        or key_counts.get("j_card_sharp", 0) > 0
        or pair_level >= 3
    )
    rank_suit_groups: dict[tuple[str, str], list[int]] = {}
    for position in eligible_positions:
        card = cards[position]
        if card.rank and card.suit and card.enhancement != "WILD":
            rank_suit_groups.setdefault(
                (card.rank, card.suit), []
            ).append(position)
    if not hold_engine_active and (
        deck_steel_count > 0
        or (baron_count and rank_counts.get("K", 0) > 0)
        or (shoot_count and rank_counts.get("Q", 0) > 0)
    ):
        hold_engine_active = True
    if hold_engine_active:
        core_ranks = {
            cards[position].rank
            for position in hold_mult_cores
            if cards[position].rank
        }
        singleton_by_rank: dict[str, int] = {}
        for rank, positions in rank_positions.items():
            if rank in core_ranks:
                continue
            visible = [
                position
                for position in positions
                if position not in hold_mult_cores
                and not cards[position].debuff
            ]
            if len(visible) == 1:
                singleton_by_rank[rank] = visible[0]
        face_targets = [
            rank
            for rank in ("K", "Q", "J")
            if rank in singleton_by_rank and rank_counts.get(rank, 0) > 0
        ]
        if face_targets:
            target_ranks = face_targets[:3]
        else:
            single_with_outs = [
                rank
                for rank in singleton_by_rank
                if rank_counts.get(rank, 0) > 0
            ]
            target_ranks = (
                [
                    max(
                        single_with_outs,
                        key=lambda rank: (
                            RANK_CHIPS.get(rank, 0),
                            RANK_STRENGTH[rank],
                        ),
                    )
                ]
                if single_with_outs
                else []
            )
        if target_ranks:
            keep_positions = set(hold_mult_cores) | {
                singleton_by_rank[rank] for rank in target_ranks
            }
            discard = _choose_discard(
                cards, keep_positions, forced_positions
            )
            if discard:
                discard_set = set(discard)
                kept_positions = [
                    position
                    for position in range(len(cards))
                    if position not in discard_set
                ]
                outs_total = sum(
                    rank_counts.get(rank, 0) for rank in target_ranks
                )
                probability = _hypergeom_at_least(
                    deck_n, outs_total, len(discard), 1
                )
                if int(round(probability * 100)) >= 15:
                    estimate_rank = max(
                        target_ranks,
                        key=lambda rank: (
                            RANK_CHIPS.get(rank, 0),
                            RANK_STRENGTH[rank],
                        ),
                    )
                    synthetic = [
                        cards[position] for position in kept_positions
                    ]
                    selected = [
                        index
                        for index, card in enumerate(synthetic)
                        if card.rank == estimate_rank
                        and not card.debuff
                        and card.enhancement != "STONE"
                    ]
                    synthetic.append(
                        PlayCard(
                            index=0,
                            rank=estimate_rank,
                            suit=representative_suit,
                        )
                    )
                    selected.append(len(synthetic) - 1)
                    best_est = estimate(synthetic, selected)
                    rank_label = "/".join(
                        _display_rank(rank) for rank in target_ranks
                    )
                    add_candidate(
                        discard,
                        f"Pair({rank_label})",
                        f"{rank_label}×{outs_total}张",
                        probability,
                        best_est,
                    )

        # 已有可打对子/高牌时，弃掉非核心杂牌摸更多留手牌进留手区。
        play_pair_candidates: list[tuple[str, tuple[int, ...]]] = []
        for rank, positions in rank_positions.items():
            visible = [
                position
                for position in positions
                if not cards[position].debuff
            ]
            if len(visible) >= 2:
                ordered = sorted(
                    visible,
                    key=lambda position: (
                        int(cards[position].enhancement == "STEEL"),
                        position,
                    ),
                )
                play_pair_candidates.append((rank, tuple(ordered[:2])))
        if play_pair_candidates:
            play_pair_candidates.sort(
                key=lambda item: (
                    RANK_CHIPS.get(item[0], 0),
                    RANK_STRENGTH[item[0]],
                ),
                reverse=True,
            )
            play_positions = play_pair_candidates[0][1]
        else:
            visible_cards = [
                position
                for position in eligible_positions
                if not cards[position].debuff
                and cards[position].rank in RANK_STRENGTH
            ]
            if not visible_cards:
                visible_cards = []
            play_positions = (
                (
                    max(
                        visible_cards,
                        key=lambda position: (
                            RANK_CHIPS.get(
                                cards[position].rank or "", 0
                            ),
                            RANK_STRENGTH.get(
                                cards[position].rank or "", 0
                            ),
                        ),
                    ),
                )
                if visible_cards
                else ()
            )
        if play_positions and (
            deck_steel_count > 0
            or (baron_count and rank_counts.get("K", 0) > 0)
            or (shoot_count and rank_counts.get("Q", 0) > 0)
        ):
            keep_positions = set(hold_mult_cores) | set(play_positions)
            discard = _choose_discard(
                cards, keep_positions, forced_positions
            )
            if discard:
                discard_set = set(discard)
                kept_positions = [
                    position
                    for position in range(len(cards))
                    if position not in discard_set
                ]
                position_map = {
                    old: new
                    for new, old in enumerate(kept_positions)
                }
                selected_indices = [
                    position_map[position]
                    for position in play_positions
                    if position in position_map
                ]
                if 1 <= len(selected_indices) <= 5:
                    kept_cards = [
                        cards[position] for position in kept_positions
                    ]

                    def add_hold_gain(
                        target: str,
                        outs_count: int,
                        outs_label: str,
                        draw_card: PlayCard,
                    ) -> None:
                        if outs_count <= 0:
                            return
                        probability = _hypergeom_at_least(
                            deck_n, outs_count, len(discard), 1
                        )
                        synthetic = kept_cards + [draw_card]
                        add_candidate(
                            discard,
                            target,
                            f"{outs_label}×{outs_count}张",
                            probability,
                            estimate(synthetic, selected_indices),
                        )

                    if deck_steel_count > 0:
                        add_hold_gain(
                            "Steel留手",
                            deck_steel_count,
                            "Steel",
                            PlayCard(
                                index=0,
                                rank="2",
                                suit="S",
                                enhancement="STEEL",
                            ),
                        )
                    if baron_count and rank_counts.get("K", 0) > 0:
                        add_hold_gain(
                            "K留手(Baron)",
                            rank_counts["K"],
                            "K",
                            PlayCard(
                                index=0,
                                rank="K",
                                suit=representative_suit,
                            ),
                        )
                    if (
                        shoot_count
                        and rank_counts.get("Q", 0) > 0
                    ):
                        add_hold_gain(
                            "Q留手(Shoot the Moon)",
                            rank_counts["Q"],
                            "Q",
                            PlayCard(
                                index=0,
                                rank="Q",
                                suit=representative_suit,
                            ),
                        )

    # 6) 四条 / 五条 / 同花五条追牌（适配后期 Death / Strength 改牌构筑）。
    for rank, positions in rank_positions.items():
        visible = [
            position for position in positions
        ]
        count = len(visible)
        if count < 3:
            continue
        if count == 3 and rank_counts.get(rank, 0) > 0:
            keep_positions = set(visible) | set(hold_mult_cores)
            discard = _choose_discard(
                cards, keep_positions, forced_positions
            )
            if discard:
                discard_set = set(discard)
                kept_positions = [
                    position
                    for position in range(len(cards))
                    if position not in discard_set
                ]
                position_map = {
                    old: new
                    for new, old in enumerate(kept_positions)
                }
                synthetic = [
                    cards[position] for position in kept_positions
                ]
                selected = [
                    position_map[position]
                    for position in visible
                    if position in position_map
                ]
                synthetic.append(
                    PlayCard(
                        index=0,
                        rank=rank,
                        suit=representative_suit,
                    )
                )
                selected.append(len(synthetic) - 1)
                outs_count = rank_counts[rank]
                probability = _hypergeom_at_least(
                    deck_n, outs_count, len(discard), 1
                )
                add_candidate(
                    discard,
                    "Four of a Kind",
                    f"{_display_rank(rank)}×{outs_count}张",
                    probability,
                    estimate(synthetic, selected),
                )
        if count in (3, 4):
            needed = 5 - count
            outs_count = rank_counts.get(rank, 0)
            if outs_count >= needed:
                keep_positions = set(visible) | set(hold_mult_cores)
                discard = _choose_discard(
                    cards, keep_positions, forced_positions
                )
                if discard and len(discard) >= needed:
                    discard_set = set(discard)
                    kept_positions = [
                        position
                        for position in range(len(cards))
                        if position not in discard_set
                    ]
                    probability = _hypergeom_at_least(
                        deck_n, outs_count, len(discard), needed
                    )
                    kept_cards = [
                        cards[position] for position in kept_positions
                    ]
                    existing_suits = {
                        cards[position].suit for position in visible
                    }
                    draw_suit = (
                        next(
                            suit
                            for suit in SUIT_CODES
                            if suit not in existing_suits
                        )
                        if len(existing_suits) == 1
                        else representative_suit
                    )
                    synthetic = list(kept_cards) + [
                        PlayCard(
                            index=0,
                            rank=rank,
                            suit=draw_suit,
                        )
                        for _ in range(needed)
                    ]
                    selected = [
                        index
                        for index, card in enumerate(synthetic)
                        if card.rank == rank
                        and card.enhancement != "STONE"
                    ]
                    add_candidate(
                        discard,
                        "Five of a Kind",
                        f"{_display_rank(rank)}×{outs_count}张",
                        probability,
                        estimate(synthetic, selected),
                    )
    for (rank, suit) in rank_suit_groups:
        positions = [
            position
            for position in rank_suit_groups[(rank, suit)]
        ]
        count = len(positions)
        if count not in (3, 4):
            continue
        needed = 5 - count
        outs_count = rank_suit_counts.get((rank, suit), 0)
        if outs_count < needed:
            continue
        keep_positions = set(positions) | set(hold_mult_cores)
        discard = _choose_discard(cards, keep_positions, forced_positions)
        if not discard or len(discard) < needed:
            continue
        discard_set = set(discard)
        kept_positions = [
            position
            for position in range(len(cards))
            if position not in discard_set
        ]
        probability = _hypergeom_at_least(
            deck_n, outs_count, len(discard), needed
        )
        synthetic = [
            cards[position] for position in kept_positions
        ] + [
            PlayCard(index=0, rank=rank, suit=suit)
            for _ in range(needed)
        ]
        selected = [
            index
            for index, card in enumerate(synthetic)
            if card.rank == rank and card.suit == suit
        ]
        add_candidate(
            discard,
            "Flush Five",
            f"{_display_rank(rank)}{_SUIT_CN_NAMES[suit]}×{outs_count}张",
            probability,
            estimate(synthetic, selected),
        )

    def hint_rank(hint: DrawHint) -> tuple[int, ...]:
        can_clear = int(
            need is not None and hint.est_if_hit >= need
        )
        return (
            can_clear,
            hint.est_if_hit * hint.hit_pct,
            hint.hit_pct,
            int(hint.target == "Flush Five"),
            hint.est_if_hit,
        )

    ranked = sorted(candidates, key=hint_rank, reverse=True)
    result: list[DrawHint] = []
    for hint in ranked:
        if any(existing.target == hint.target for existing in result):
            continue
        result.append(hint)
        if len(result) >= limit:
            break
    return result


def build_deck_summary(cards: Sequence[Any]) -> dict[str, Any] | None:
    """从 raw.cards.cards 提炼剩余牌堆摘要；没有明细则返回 None。"""

    if not cards:
        return None
    suits = {code: 0 for code in SUIT_CODES}
    wild = 0
    ranks: Counter[str] = Counter()
    special: Counter[str] = Counter()

    for index, value in enumerate(cards):
        # 剩余牌堆在游戏中可通过 View Deck 公开查看；raw.cards.cards 的
        # state.hidden 只是背面显示状态，不应把聚合统计清零。
        card = parse_card(value, index, mask_face_down=False)
        if card.enhancement:
            special[
                _ENHANCEMENT_SPECIAL_KEYS.get(
                    card.enhancement, card.enhancement.lower()
                )
            ] += 1
        if card.edition:
            special[
                _EDITION_SPECIAL_KEYS.get(card.edition, card.edition.lower())
            ] += 1
        if card.seal:
            special[
                _SEAL_SPECIAL_KEYS.get(card.seal, f"{card.seal.lower()}_seal")
            ] += 1

        if card.enhancement == "STONE":
            continue
        if card.enhancement == "WILD":
            wild += 1
        elif card.suit in suits:
            suits[card.suit] += 1
        if card.rank in RANK_STRENGTH:
            ranks[card.rank] += 1

    ordered_ranks = sorted(
        ranks.items(),
        key=lambda item: (-item[1], -RANK_STRENGTH[item[0]], item[0]),
    )[:3]
    ordered_all_ranks = {
        rank: ranks[rank]
        for rank in sorted(
            RANK_STRENGTH, key=lambda rank: -RANK_STRENGTH[rank]
        )
        if ranks.get(rank, 0) > 0
    }
    summary: dict[str, Any] = {
        "suits": suits,
        "wild": wild,
        "faces": sum(ranks[rank] for rank in FACE_RANKS),
        "aces": ranks.get("A", 0),
        "top_ranks": {rank: count for rank, count in ordered_ranks},
        "ranks": ordered_all_ranks,
    }
    if special:
        summary["special"] = dict(sorted(special.items()))
    return summary


_POWER_HINT_DEFAULT_HAND = "Flush"
_POWER_HINT_BENCHMARKS: dict[str, tuple[tuple[str, str], ...]] = {
    "High Card": (("A", "S"), ("K", "H"), ("Q", "C"), ("J", "D"), ("9", "S")),
    "Pair": (("A", "S"), ("A", "H"), ("K", "C"), ("Q", "D"), ("9", "S")),
    "Two Pair": (
        ("A", "S"),
        ("A", "H"),
        ("K", "C"),
        ("K", "D"),
        ("Q", "S"),
    ),
    "Three of a Kind": (
        ("A", "S"),
        ("A", "H"),
        ("A", "C"),
        ("K", "D"),
        ("Q", "S"),
    ),
    "Straight": (
        ("9", "S"),
        ("T", "H"),
        ("J", "C"),
        ("Q", "D"),
        ("K", "S"),
    ),
    "Flush": (
        ("A", "S"),
        ("K", "S"),
        ("Q", "S"),
        ("J", "S"),
        ("9", "S"),
    ),
    "Full House": (
        ("A", "S"),
        ("A", "H"),
        ("A", "C"),
        ("K", "D"),
        ("K", "S"),
    ),
    "Four of a Kind": (
        ("A", "S"),
        ("A", "H"),
        ("A", "C"),
        ("A", "D"),
        ("K", "S"),
    ),
    "Straight Flush": (
        ("9", "S"),
        ("T", "S"),
        ("J", "S"),
        ("Q", "S"),
        ("K", "S"),
    ),
    "Five of a Kind": (
        ("A", "S"),
        ("A", "H"),
        ("A", "C"),
        ("A", "D"),
        ("A", "S"),
    ),
    "Flush House": (
        ("A", "S"),
        ("A", "S"),
        ("A", "S"),
        ("K", "S"),
        ("K", "S"),
    ),
    "Flush Five": (
        ("A", "S"),
        ("A", "S"),
        ("A", "S"),
        ("A", "S"),
        ("A", "S"),
    ),
}


def _power_stat(stat: Any, name: str, default: Any = None) -> Any:
    if stat is None:
        return default
    if isinstance(stat, Mapping):
        return stat.get(name, default)
    return getattr(stat, name, default)


def _select_power_hint_hand(
    hand_stats: Mapping[str, Any] | None,
    hand_levels: Mapping[str, int] | None,
) -> tuple[str, int]:
    stats = hand_stats or {}
    levels = hand_levels or {}
    entries: list[tuple[str, int, int]] = []
    for name in HAND_LEVEL_TABLE:
        if name not in stats and name not in levels:
            continue
        stat = stats.get(name)
        try:
            level = max(
                1,
                int(
                    _power_stat(stat, "level", levels.get(name, 1))
                    or levels.get(name, 1)
                    or 1
                ),
            )
        except (TypeError, ValueError):
            level = 1
        if name in levels:
            try:
                level = max(level, int(levels.get(name, 1) or 1))
            except (TypeError, ValueError):
                pass
        try:
            played = max(0, int(_power_stat(stat, "played", 0) or 0))
        except (TypeError, ValueError):
            played = 0
        entries.append((name, level, played))

    if not entries:
        return _POWER_HINT_DEFAULT_HAND, 1
    max_level = max(entry[1] for entry in entries)
    if max_level > 1:
        pool = [entry for entry in entries if entry[1] == max_level]
    else:
        pool = [entry for entry in entries if entry[2] > 0]
        if not pool:
            return _POWER_HINT_DEFAULT_HAND, 1
    best = max(pool, key=lambda entry: entry[2])
    return best[0], best[1]


def _power_hint_jokers(
    jokers: Sequence[Any], money: int | None
) -> list[Any]:
    """在 effect 缺失当前值时，用公开金币信息兜底 Bootstraps/Bull。"""

    if money is None:
        return list(jokers)
    try:
        current_money = max(0, int(money))
    except (TypeError, ValueError):
        return list(jokers)
    result: list[Any] = []
    for joker in jokers:
        info = _parse_joker_info(joker)
        if info.face_down or info.debuff:
            result.append(joker)
            continue
        effect = info.effect
        if info.key == "j_bootstraps" and info.parsed_mult <= 0:
            bonus = 2 * (current_money // 5)
            effect = f"每拥有 $5 +2倍率（当前为+{bonus}倍率）"
        elif info.key == "j_bull" and info.parsed_chips <= 0:
            bonus = 2 * current_money
            effect = f"每持有 $1 获得 +2筹码（当前为+{bonus}筹码）"
        else:
            result.append(joker)
            continue
        result.append(
            {
                "key": info.key,
                "effect": effect,
                "debuff": info.debuff,
                "face_down": info.face_down,
                "edition": info.edition,
                "rarity": info.rarity,
            }
        )
    return result


def compute_power_hint(
    hand_stats: Mapping[str, Any] | None = None,
    *,
    hand_levels: Mapping[str, int] | None = None,
    jokers: Sequence[Any] = (),
    deck: str | None = None,
    money: int | None = None,
    boss_score: int | float | None = None,
    hand_base_scores: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, Any] | None:
    """SHOP/BLIND_SELECT 的单手常规战力基线；有暗面小丑时返回 None。"""

    joker_infos = tuple(_parse_joker_info(joker) for joker in jokers)
    if any(info.face_down for info in joker_infos):
        return None
    hand, level = _select_power_hint_hand(hand_stats, hand_levels)
    benchmark = _POWER_HINT_BENCHMARKS[hand]
    cards = [
        PlayCard(index=index, rank=rank, suit=suit)
        for index, (rank, suit) in enumerate(benchmark)
    ]
    eval_jokers = _power_hint_jokers(jokers, money)
    levels = dict(hand_levels or {})
    levels[hand] = level
    evaluation = evaluate_hand(
        cards,
        list(range(len(cards))),
        hand_levels=levels,
        jokers=eval_jokers,
        deck=deck,
        hand_base_scores=hand_base_scores,
    )
    try:
        target = (
            max(0, int(round(float(boss_score))))
            if boss_score is not None
            else 0
        )
    except (TypeError, ValueError):
        target = 0
    est = max(0, int(evaluation.est))
    hands_est = (
        max(1, int(math.ceil(target / est))) if target > 0 and est > 0 else 0
    )
    hint: dict[str, Any] = {
        "hand": hand,
        "level": level,
        "est": est,
        "calc": evaluation.calc or "",
        "vs_boss": target,
        "hands_est": hands_est,
    }
    unmodeled = unmodeled_scoring_jokers(eval_jokers)
    if unmodeled:
        hint["unmodeled"] = unmodeled
    return hint


build_power_hint = compute_power_hint


__all__ = [
    "BestPlay",
    "DrawHint",
    "FACE_RANKS",
    "HAND_LEVEL_TABLE",
    "HandEvaluation",
    "PlayCard",
    "RANK_CHIPS",
    "RANK_STRENGTH",
    "SUIT_CODES",
    "best_plays",
    "build_deck_summary",
    "build_power_hint",
    "classify_hand",
    "compute_draw_hints",
    "compute_power_hint",
    "evaluate_hand",
    "is_psychic_boss",
    "normalize_edition",
    "normalize_enhancement",
    "normalize_rank",
    "normalize_seal",
    "normalize_suit",
    "parse_card",
    "unmodeled_scoring_jokers",
]
