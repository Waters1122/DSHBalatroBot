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

from joker_data import JOKER_RARITIES, PLUS_MULT_JOKERS, XMULT_JOKERS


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
    rank = normalize_rank(rank_value)
    suit = normalize_suit(suit_value)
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
    if value in {"倍率", "mult"}:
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
    if has_chips:
        return "chips"
    if has_mult:
        return "mult"
    return None


def _parse_effect_bonus(
    effect: str, key: str | None = None
) -> tuple[float, float, float | None]:
    """从 Joker effect 中解析当前已确认的数值。

    返回 (chips, mult, xmult)；未解析到时为 (0, 0, None)。优先读取括号内
    游戏给出的当前值（兼容中英文、全角/半角括号），不接受带 "/" 的条件计数
    （例如 Driver's License 的 ``当前为 5/16``），也不会把条件描述正文里的
    ``×3`` 误当成已生效数值。
    """

    text = _normalize_effect_text(effect)
    if not text:
        return 0.0, 0.0, None

    if key == "j_drivers_license":
        # 条件型 ×M 小丑：仅当括号里的 X/Y 计数已满足（X >= Y > 0）时，
        # 才从描述正文读取倍率；"0" 或 "5/16" 均视为未触发。
        ratio_active = False
        for match in re.finditer(r"\(([^()]*)\)", text):
            inner = _CURRENT_PREFIX_RE.sub("", match.group(1).strip())
            inner = re.sub(r"\s+", "", inner)
            ratio = re.fullmatch(r"(\d+)/(\d+)", inner)
            if ratio is None:
                continue
            numerator, denominator = int(ratio.group(1)), int(ratio.group(2))
            if denominator > 0 and numerator >= denominator:
                ratio_active = True
            break
        if not ratio_active:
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
        return 0.0, 0.0, None

    candidates: list[tuple[bool, float, float, float | None]] = []
    for match in re.finditer(r"\(([^()]*)\)", text):
        inner = match.group(1).strip()
        explicit_current = bool(_CURRENT_PREFIX_RE.match(inner))
        cleaned = _CURRENT_PREFIX_RE.sub("", inner).strip()
        cleaned = re.sub(r"\s+", "", cleaned)
        if not cleaned or "/" in cleaned:
            continue

        plus_match = re.fullmatch(
            r"\+(\d+(?:\.\d+)?)(筹码|Chips?|倍率|Mult)?",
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
            r"[×xX*](\d+(?:\.\d+)?)(倍率|Mult)?",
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

    # 没有括号时只接受整段就是简单数值的写法，避免解析条件型长句中的公式。
    stripped = text.rstrip(" .。")
    plus = re.fullmatch(
        r"\+\s*(\d+(?:\.\d+)?)\s*(筹码|Chips?|倍率|Mult)?",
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
        r"[×xX*]\s*(\d+(?:\.\d+)?)\s*(倍率|Mult)?",
        stripped,
        flags=re.IGNORECASE,
    )
    if times is not None:
        number = float(times.group(1))
        if number > 1:
            return 0.0, 0.0, number
    return 0.0, 0.0, None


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
    )


def _parse_joker(value: Any) -> tuple[str, str, bool]:
    info = _parse_joker_info(value)
    return info.key, info.effect, info.debuff


# 静态分类无法说明数值时，唯一有明确通用倍率的一张小丑。
_KNOWN_STATIC_XMULT = {"j_cavendish": 3.0}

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
_HELD_KEYS = frozenset({"j_baron", "j_shoot_the_moon"})
_COPY_KEYS = frozenset({"j_blueprint", "j_brainstorm"})
_NON_GENERIC_MAIN_KEYS = (
    _PER_CARD_KEYS
    | _RETRIGGER_KEYS
    | _HELD_KEYS
    | _COPY_KEYS
    | frozenset({"j_splash"})
)


def _hand_contains(hand: str, target: str) -> bool:
    return hand in _HAND_CONTAINS.get(target, frozenset())


def _card_matches_suit(card: PlayCard, suit: str) -> bool:
    return card.enhancement == "WILD" or card.suit == suit


def _rank_groups(nonstone: Sequence[tuple[int, PlayCard]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for position, card in nonstone:
        key = card.rank if card.rank is not None else f"?{position}"
        groups.setdefault(key, []).append(position)
    return groups


def _classify_and_mask(
    selected: Sequence[PlayCard],
) -> tuple[str, set[int]]:
    nonstone = [
        (position, card)
        for position, card in enumerate(selected)
        if card.enhancement != "STONE"
    ]
    groups = _rank_groups(nonstone)
    group_sizes = sorted((len(group) for group in groups.values()), reverse=True)
    card_count = len(nonstone)

    is_flush = card_count == 5 and any(
        all(
            card.enhancement == "WILD" or card.suit == suit
            for _, card in nonstone
        )
        for suit in SUIT_CODES
    )
    is_straight = False
    straight_ranks = [
        RANK_STRENGTH[card.rank]
        for _, card in nonstone
        if card.rank in RANK_STRENGTH
    ]
    if card_count == 5 and len(groups) == 5 and len(straight_ranks) == 5:
        values = set(straight_ranks)
        is_straight = max(values) - min(values) == 4 or values == {14, 2, 3, 4, 5}

    has_five = bool(group_sizes) and group_sizes[0] == 5
    has_full_house = (
        len(group_sizes) >= 2 and group_sizes[0] == 3 and group_sizes[1] == 2
    )
    if is_flush and has_five:
        hand = "Flush Five"
    elif is_flush and has_full_house:
        hand = "Flush House"
    elif has_five:
        hand = "Five of a Kind"
    elif is_flush and is_straight:
        hand = "Straight Flush"
    elif group_sizes and group_sizes[0] >= 4:
        hand = "Four of a Kind"
    elif has_full_house:
        hand = "Full House"
    elif is_flush:
        hand = "Flush"
    elif is_straight:
        hand = "Straight"
    elif group_sizes and group_sizes[0] == 3:
        hand = "Three of a Kind"
    elif len(group_sizes) >= 2 and group_sizes[0] == 2 and group_sizes[1] == 2:
        hand = "Two Pair"
    elif group_sizes and group_sizes[0] == 2:
        hand = "Pair"
    else:
        hand = "High Card"

    scoring: set[int] = set()
    if hand in {
        "Straight",
        "Flush",
        "Straight Flush",
        "Full House",
        "Flush House",
        "Flush Five",
        "Five of a Kind",
    }:
        if hand == "Full House":
            scoring = {
                position
                for group in groups.values()
                if len(group) >= 2
                for position in group
            }
        else:
            scoring = {position for position, _ in nonstone}
    elif hand == "High Card":
        ranked = [
            (RANK_STRENGTH[rank], positions)
            for rank, positions in groups.items()
            if rank in RANK_STRENGTH
        ]
        if ranked:
            scoring = set(max(ranked, key=lambda pair: pair[0])[1])
    elif hand in {"Pair", "Two Pair"}:
        scoring = {
            position
            for group in groups.values()
            if len(group) == 2
            for position in group
        }
    elif hand == "Three of a Kind":
        scoring = {
            position
            for group in groups.values()
            if len(group) >= 3
            for position in group
        }
    elif hand == "Four of a Kind":
        scoring = {
            position
            for group in groups.values()
            if len(group) >= 4
            for position in group
        }

    # 石头牌始终参与计分（不参与上方的牌型/点数/花色判定）。
    scoring.update(
        position
        for position, card in enumerate(selected)
        if card.enhancement == "STONE"
    )
    return hand, scoring


def classify_hand(cards: Sequence[Any]) -> str:
    """返回所选牌的最佳牌型名（如 ``Pair``、``Flush Five``）。"""

    parsed = [
        card if isinstance(card, PlayCard) else parse_card(card, index)
        for index, card in enumerate(cards)
    ]
    return _classify_and_mask(parsed)[0]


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


@dataclass(frozen=True)
class BestPlay:
    indices: tuple[int, ...]
    hand: str
    est: int
    clears: bool
    note: str | None = None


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


def _apply_card_joker_effects(
    context: _EvalContext,
    card: PlayCard,
    *,
    is_first_face: bool,
    chips: float,
    mult: float,
) -> tuple[float, float]:
    rank = card.rank
    is_face = rank in FACE_RANKS
    jokers = context.jokers
    for source in context.joker_sources:
        if source is None:
            continue
        key = jokers[source].key
        if key == "j_greedy_joker" and _card_matches_suit(card, "D"):
            mult += 3
        elif key == "j_lusty_joker" and _card_matches_suit(card, "H"):
            mult += 3
        elif key == "j_wrathful_joker" and _card_matches_suit(card, "S"):
            mult += 3
        elif key == "j_gluttenous_joker" and _card_matches_suit(card, "C"):
            mult += 3
        elif key == "j_arrowhead" and _card_matches_suit(card, "S"):
            chips += 50
        elif key == "j_onyx_agate" and _card_matches_suit(card, "C"):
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
        held_triggers = 1 + mime_count
        if card.rank == "K" and baron_count:
            for _ in range(held_triggers):
                mult *= 1.5 ** baron_count
        if card.rank == "Q" and shoot_count:
            mult += 13.0 * shoot_count * held_triggers
    return chips, mult


def _apply_main_joker_ability(
    context: _EvalContext,
    key: str,
    info: _JokerInfo,
    *,
    position_index: int,
    hand: str,
    selected_count: int,
    selected_set: set[int],
    chips: float,
    mult: float,
) -> tuple[float, float]:
    if key == "j_jolly" and _hand_contains(hand, "Pair"):
        mult += 8
    elif key == "j_zany" and _hand_contains(hand, "Three of a Kind"):
        mult += 12
    elif key == "j_mad" and _hand_contains(hand, "Two Pair"):
        mult += 10
    elif key == "j_crazy" and _hand_contains(hand, "Straight"):
        mult += 12
    elif key == "j_droll" and _hand_contains(hand, "Flush"):
        mult += 10
    elif key == "j_sly" and _hand_contains(hand, "Pair"):
        chips += 50
    elif key == "j_wily" and _hand_contains(hand, "Three of a Kind"):
        chips += 100
    elif key == "j_clever" and _hand_contains(hand, "Two Pair"):
        chips += 80
    elif key == "j_devious" and _hand_contains(hand, "Straight"):
        chips += 100
    elif key == "j_crafty" and _hand_contains(hand, "Flush"):
        chips += 80
    elif key == "j_duo" and _hand_contains(hand, "Pair"):
        mult *= 2
    elif key == "j_trio" and _hand_contains(hand, "Three of a Kind"):
        mult *= 3
    elif key == "j_family" and _hand_contains(hand, "Four of a Kind"):
        mult *= 4
    elif key == "j_order" and _hand_contains(hand, "Straight"):
        mult *= 3
    elif key == "j_tribe" and _hand_contains(hand, "Flush"):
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
            card.enhancement == "WILD" or card.suit in {"S", "C"}
            for card in held
        ):
            mult *= 3
    elif key == "j_blue_joker":
        if info.parsed_chips > 0:
            chips += info.parsed_chips
        elif context.deck_size is not None:
            chips += float(context.deck_size) * 2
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
    else:
        if info.parsed_chips > 0:
            chips += info.parsed_chips
        if info.parsed_mult > 0:
            mult += info.parsed_mult
        if info.parsed_xmult is not None and info.parsed_xmult > 1:
            mult *= info.parsed_xmult
    return chips, mult


def _evaluate_indexed(
    context: _EvalContext, indices: Sequence[int]
) -> HandEvaluation:
    selected = [context.cards[index] for index in indices]
    hand, scoring = _classify_and_mask(selected)
    if context.key_counts.get("j_splash", 0) > 0:
        scoring = set(range(len(selected)))

    glass_used = sum(
        1
        for card in selected
        if not card.debuff and card.enhancement == "GLASS"
    )
    high_value_used = sum(
        1
        for card in selected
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
        if selected[position].rank in FACE_RANKS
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

    for position in sorted(scoring):
        card = selected[position]
        triggers = 1
        if card.seal == "RED" and not card.debuff:
            triggers += 1
        if position == first_scoring_position:
            triggers += 2 * hanging_chad_count
        if card.rank in {"2", "3", "4", "5"}:
            triggers += hack_count
        if card.rank in FACE_RANKS:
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
                chips, mult = _apply_main_joker_ability(
                    context,
                    source_info.key,
                    source_info,
                    position_index=position,
                    hand=hand,
                    selected_count=len(indices),
                    selected_set=selected_set,
                    chips=chips,
                    mult=mult,
                )
        chips, mult = _apply_joker_edition(joker.edition, chips, mult)

    if context.deck == "PLASMA":
        average = math.floor((chips + mult) / 2)
        est = int(average * average)
    else:
        est = int(round(chips * mult))
    clears = context.need is not None and est >= context.need
    return HandEvaluation(
        hand=hand,
        est=est,
        clears=clears,
        note=note,
        glass_used=glass_used,
        high_value_used=high_value_used,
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
    )
    if any(context.cards[index].face_down for index in indices):
        raise ValueError("selected_indices 不能包含背面朝上的暗牌")
    evaluation = _evaluate_indexed(context, indices)
    return _maybe_reorder_note(context, evaluation, tuple(indices))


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
    _, scoring = _classify_and_mask(selected)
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
            f"把 [{best_indices[0]}] 放最左估分可达 ~{best_est}"
        )
        note = (
            f"{evaluation.note}；{hint}"
            if evaluation.note
            else hint
        )
        return replace(evaluation, note=note)
    return evaluation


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

    best_by_hand: dict[str, tuple[HandEvaluation, tuple[int, ...]]] = {}
    for size in range(minimum_size, min(5, len(eligible)) + 1):
        for indices in combinations(eligible, size):
            if highlighted and not highlighted.issubset(indices):
                continue
            evaluation = _evaluate_indexed(context, indices)
            previous = best_by_hand.get(evaluation.hand)
            candidate_key = (
                evaluation.est,
                -evaluation.glass_used,
                -evaluation.high_value_used,
                -size,
                tuple(-index for index in indices),
            )
            if previous is None:
                best_by_hand[evaluation.hand] = (evaluation, indices)
                continue
            before_eval, before_indices = previous
            before_key = (
                before_eval.est,
                -before_eval.glass_used,
                -before_eval.high_value_used,
                -len(before_indices),
                tuple(-index for index in before_indices),
            )
            if candidate_key > before_key:
                best_by_hand[evaluation.hand] = (evaluation, indices)

    ranked: list[tuple[tuple[Any, ...], HandEvaluation, tuple[int, ...]]] = []
    for evaluation, indices in best_by_hand.values():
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

    return [
        BestPlay(
            indices=indices,
            hand=evaluation.hand,
            est=evaluation.est,
            clears=evaluation.clears,
            note=evaluation.note,
        )
        for _, evaluation, indices in ranked[:limit]
    ]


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


__all__ = [
    "BestPlay",
    "FACE_RANKS",
    "HAND_LEVEL_TABLE",
    "HandEvaluation",
    "PlayCard",
    "RANK_CHIPS",
    "RANK_STRENGTH",
    "SUIT_CODES",
    "best_plays",
    "build_deck_summary",
    "classify_hand",
    "evaluate_hand",
    "is_psychic_boss",
    "normalize_edition",
    "normalize_enhancement",
    "normalize_rank",
    "normalize_seal",
    "normalize_suit",
    "parse_card",
]
