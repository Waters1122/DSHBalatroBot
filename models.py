"""BalatroBot 原始状态模型，以及面向 MCP 客户端的精简状态视图。

Raw* 模型尽量宽容 BalatroBot 的稀疏 JSON（它只在部分字段有值时才输出字段），
并忽略未来新增字段。StateView 则只保留决策所需信息，字段名固定、适合直接输出
给模型或用户。
"""

from __future__ import annotations

from typing import Any, Literal, Mapping, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

from joker_data import (
    JOKER_RARITIES,
    PLUS_MULT_JOKERS,
    XMULT_JOKERS,
    JokerRarity,
)
from balatro_zh_names import lookup_zh_name
from hand_eval import (
    best_plays as compute_best_plays,
    build_deck_summary,
    compute_draw_hints,
    compute_power_hint,
    is_psychic_boss,
    normalize_edition,
    normalize_enhancement,
    normalize_rank,
    normalize_seal,
    unmodeled_scoring_jokers,
)


def _text(value: str | None) -> str | None:
    """把空白字符串规范为 None，其余字符串仅去除首尾空白。"""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


# ---------------------------------------------------------------------------
# BalatroBot / gamestate 原始结构
# ---------------------------------------------------------------------------


class RawCardValue(BaseModel):
    model_config = ConfigDict(extra="ignore")

    suit: str | None = None
    rank: str | None = None
    effect: str | None = ""


class RawCardModifier(BaseModel):
    model_config = ConfigDict(extra="ignore")

    seal: str | None = None
    edition: str | None = None
    enhancement: str | None = None
    eternal: bool | None = False
    perishable: int | None = None
    rental: bool | None = False


class RawCardState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    debuff: bool | None = False
    hidden: bool | None = False
    highlight: bool | None = False


class RawCardCost(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sell: int = 0
    buy: int = 0


class RawCard(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int = 0
    key: str = ""
    set: str = ""
    label: str = ""
    value: RawCardValue = Field(default_factory=RawCardValue)
    modifier: RawCardModifier = Field(default_factory=RawCardModifier)
    state: RawCardState = Field(default_factory=RawCardState)
    cost: RawCardCost = Field(default_factory=RawCardCost)

    @field_validator("key", "set", "label", mode="before")
    @classmethod
    def _none_text_to_empty(cls, value: Any) -> Any:
        return "" if value is None else value

    @field_validator("value", "modifier", "state", "cost", mode="before")
    @classmethod
    def _none_model_to_empty(cls, value: Any) -> Any:
        if value is None or (isinstance(value, list) and not value):
            return {}
        return value


class RawArea(BaseModel):
    model_config = ConfigDict(extra="ignore")

    count: int = 0
    limit: int = 0
    highlighted_limit: int | None = None
    cards: list[RawCard] = Field(default_factory=list)

    @field_validator("cards", mode="before")
    @classmethod
    def _empty_object_to_list(cls, value: Any) -> Any:
        # Lua 的空表可能被序列化为 {} 或 []。
        if value is None or (isinstance(value, dict) and not value):
            return []
        return value


def _joker_rarity(key: str | None, card_set: str) -> JokerRarity | None:
    """只对 Joker 返回静态稀有度；普通扑克牌、消耗牌、优惠券等返回 None。"""
    if key is None:
        return None
    if not (key.startswith("j_") or card_set.strip().upper() == "JOKER"):
        return None
    return JOKER_RARITIES.get(key)


class RawRound(BaseModel):
    model_config = ConfigDict(extra="ignore")

    hands_left: int = 0
    hands_played: int = 0
    discards_left: int = 0
    discards_used: int = 0
    reroll_cost: int = 0
    chips: int | float = 0


class RawBlind(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: str = ""
    status: str = ""
    name: str = ""
    effect: str = ""
    score: int | float = 0
    tag_name: str = ""
    tag_effect: str = ""


class RawHandInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    order: int = 0
    level: int = 1
    chips: int | float = 0
    mult: int | float = 0
    played: int = 0
    played_this_round: int = 0
    # 两种可能的结构（键值对列表或其它 JSON 表）都不影响 StateView，直接忽略细节。
    example: Any = None


class RawTag(BaseModel):
    """BalatroBot 导出的当前待触发 Skip Tag。"""

    model_config = ConfigDict(extra="ignore")

    key: str = ""
    name: str = ""
    effect: str = ""

    @field_validator("key", "name", "effect", mode="before")
    @classmethod
    def _none_text_to_empty(cls, value: Any) -> Any:
        return "" if value is None else str(value)


class RawGameState(BaseModel):
    """BalatroBot ``gamestate`` 返回值的宽容解析模型。"""

    model_config = ConfigDict(extra="ignore")

    state: str
    round_num: int = 0
    ante_num: int = 0
    money: int = 0
    deck: str | None = None
    stake: str | None = None
    seed: str | None = None
    won: bool | None = False
    used_vouchers: dict[str, Any] = Field(default_factory=dict)
    hands: dict[str, RawHandInfo] = Field(default_factory=dict)
    tags: list[RawTag] = Field(default_factory=list)
    round: RawRound = Field(default_factory=RawRound)
    blinds: dict[str, RawBlind] = Field(default_factory=dict)
    jokers: RawArea | None = None
    consumables: RawArea | None = None
    cards: RawArea | None = None
    hand: RawArea | None = None
    shop: RawArea | None = None
    vouchers: RawArea | None = None
    packs: RawArea | None = None
    pack: RawArea | None = None

    @field_validator(
        "jokers",
        "consumables",
        "cards",
        "hand",
        "shop",
        "vouchers",
        "packs",
        "pack",
        mode="before",
    )
    @classmethod
    def _area_empty_list_to_none(cls, value: Any) -> Any:
        if isinstance(value, list) and not value:
            return None
        return value

    @field_validator(
        "used_vouchers", "hands", "round", "blinds", mode="before"
    )
    @classmethod
    def _none_to_empty_mapping(cls, value: Any) -> Any:
        # Lua 空表既可能序列化成 {}，也可能被编码成 []。
        if value is None or (isinstance(value, list) and not value):
            return {}
        return value

    @field_validator("tags", mode="before")
    @classmethod
    def _tags_empty_table_to_list(cls, value: Any) -> Any:
        # Lua 空表既可能是 []，也可能是 {}；非空也尽量宽松兼容。
        if value is None:
            return []
        if isinstance(value, dict):
            return list(value.values()) if value else []
        return value


# ---------------------------------------------------------------------------
# 商店候选统一映射（StateView 与后续传输/动作层共用）
# ---------------------------------------------------------------------------


class ShopRef(NamedTuple):
    """一个可购买项及其对应的 BalatroBot ``buy`` 参数索引。"""

    kind: Literal["card", "voucher", "pack"]
    kind_index: int
    card: RawCard


def shop_offers(raw: RawGameState) -> list[ShopRef]:
    """按 StateView.shop 的顺序展开商店候选。

    顺序：shop.cards -> vouchers.cards -> packs.cards。StateView.shop 的 ``i``
    是在这个展开列表里的连续索引；``kind_index`` 是传回 BalatroBot
    ``buy`` 时对应 ``card`` / ``voucher`` / ``pack`` 的 0-based 索引。
    """

    offers: list[ShopRef] = []
    for kind, area in (
        ("card", raw.shop),
        ("voucher", raw.vouchers),
        ("pack", raw.packs),
    ):
        if area is None:
            continue
        for kind_index, card in enumerate(area.cards):
            offers.append(ShopRef(kind, kind_index, card))  # type: ignore[arg-type]
    return offers


# ---------------------------------------------------------------------------
# 精简状态视图
# ---------------------------------------------------------------------------


class CardView(BaseModel):
    """手牌 / 小丑 / 消耗牌 / 开包候选共用的精简卡牌视图。"""

    i: int = Field(description="在所属列表中的 0-based 索引。")
    key: str | None = None
    name: str | None = None
    zh_name: str | None = Field(
        default=None,
        description="游戏官方简体中文名；由 key 查询官方 zh_CN 名表，未知时省略。",
    )
    rank: str | None = None
    suit: str | None = None
    enhancement: str | None = None
    edition: str | None = None
    seal: str | None = None
    rarity: Literal["Common", "Uncommon", "Rare", "Legendary"] | None = Field(
        default=None, description="小丑牌稀有度；仅小丑牌输出，其余卡牌省略。"
    )
    eternal: bool | None = None
    perishable: int | None = Field(
        default=None, description="易腐：仅剩的正整数回合数。"
    )
    rental: bool | None = None
    debuff: bool | None = None
    effect: str | None = Field(
        default=None, description="游戏给出的效果说明；小丑会带当前数值状态。"
    )
    sell: int | None = None
    highlighted: bool | None = Field(
        default=None,
        description="仅当前被高亮/强制选中的手牌输出 true；桌面公开状态，不泄露牌面。",
    )
    face_down: bool | None = Field(
        default=None,
        description=(
            "仅背面朝上的暗牌输出 true；此时除 i、name 外，其它可见属性已脱敏。"
        ),
    )


class ShopOfferView(CardView):
    """StateView.shop 中一个统一编号的可购买项。"""

    kind: Literal["card", "voucher", "pack"]
    price: int = Field(description="当前购买价格（cost.buy）。")


class BlindView(BaseModel):
    name: str
    zh_name: str | None = Field(
        default=None,
        description="当前盲注 / Boss 的游戏官方简体中文名。",
    )
    status: str
    score: int | float
    effect: str | None = None
    tag_name: str | None = None
    tag_zh_name: str | None = Field(
        default=None,
        description="跳过该盲注所得 Tag 的游戏官方简体中文名。",
    )
    tag_effect: str | None = None


class TagView(BaseModel):
    """当前待触发的 Skip Tag 精简视图。"""

    name: str
    effect: str | None = Field(
        default=None, description="标签效果说明；为空时省略。"
    )


class BestPlayView(BaseModel):
    """一个候选出牌组合；est 是保守估算分数，不是游戏实际结算保证。"""

    indices: list[int]
    hand: str
    est: int
    clears: bool
    note: str | None = None
    calc: str | None = Field(
        default=None,
        description="极简估分算式（如 106C×31M 或 106C×31M→等离子）；规则判 0 分时省略。",
    )


class DrawHintView(BaseModel):
    """推荐弃牌听牌路线；hit_pct 为基于公开牌堆分布的超几何命中率。"""

    discard: list[int]
    target: str
    outs: str
    hit_pct: int
    est_if_hit: int


class DeckSummaryView(BaseModel):
    """剩余牌堆的极短摘要；只统计 raw.cards.cards 的明细。"""

    suits: dict[str, int]
    wild: int = 0
    faces: int = 0
    aces: int = 0
    top_ranks: dict[str, int] = Field(default_factory=dict)
    ranks: dict[str, int] = Field(default_factory=dict)
    special: dict[str, int] | None = None


class HandStatView(BaseModel):
    """牌型当前等级与历史/本回合使用次数。"""

    level: int = 1
    chips: int | float = 0
    mult: int | float = 0
    played: int = 0
    played_this_round: int = 0


_POSITION_ALERT_STATES = frozenset(
    {"SELECTING_HAND", "SHOP", "SMODS_BOOSTER_OPENED"}
)
_FIRST_TRIGGER_JOKERS = frozenset({"j_hanging_chad", "j_photograph"})
_PLASMA_CHIP_CORE_JOKERS = frozenset(
    {
        "j_stuntman",
        "j_bull",
        "j_banner",
        "j_arrowhead",
        "j_blue_joker",
        "j_runner",
        "j_wee",
    }
)
_PLASMA_HIGH_PRESSURE_ANTE = 8
_PLASMA_HIGH_PRESSURE_SCORE = 100_000
_JOKER_TAG_NAMES = frozenset(
    {
        "buffoon tag",
        "top-up tag",
        "uncommon tag",
        "rare tag",
        "foil tag",
        "holographic tag",
        "polychrome tag",
        "negative tag",
    }
)
_BOSS_LIMIT_HINTS: dict[str, str] = {
    "cerulean bell": "每手牌强制选中 1 张手牌（出牌或弃牌都会强制带入该牌）",
    "the psychic": "必须出满 5 张牌（少于 5 张得 0 分）",
    "the eye": "本回合不能重复使用同一种牌型",
    "the mouth": "本回合只能使用同一种牌型",
    "the needle": "只剩 1 手牌，必须一手过关",
    "the water": "弃牌次数为 0，不能弃牌",
    "the club": "所有梅花牌被削弱",
    "the goad": "所有黑桃牌被削弱",
    "the window": "所有方块牌被削弱",
    "the head": "所有红桃牌被削弱",
    "the plant": "所有人头牌被削弱",
    "the arm": "打出的牌型等级 -1",
    "the pillar": "本底注此前打出过的牌被削弱",
    "the flint": "基础筹码与倍率减半",
    "the manacle": "手牌上限 -1",
    "the house": "首手牌全部背面抽出，无法预知牌面",
    "the fish": "每次出牌后补抽的牌背面朝上",
    "the wheel": "抽到的牌约 1/7 背面朝上",
    "the tooth": "每打出一张牌失去 $1",
    "the mark": "所有人头牌背面朝上抽出",
    "the hook": "每次出牌随机弃掉 2 张手牌",
    "the ox": "打出最常用的牌型后金钱归零",
    "the wall": "目标分极高，需要更强爆发",
    "the violet vessel": "目标分极高，需要更强爆发",
    "the verdant leaf": "所有牌被削弱，卖出一张小丑后解除",
    "the crimson heart": "每次出牌随机禁用一张小丑",
}


def _boss_limit_alert(boss: BlindView) -> str:
    name = " ".join((boss.name or "").split())
    effect = " ".join((boss.effect or "").split())
    hint = _BOSS_LIMIT_HINTS.get(name.lower())
    if hint is None and is_psychic_boss(name):
        hint = _BOSS_LIMIT_HINTS["the psychic"]
    detail = hint or effect
    if name and detail:
        return f"Boss 限制: {name} — {detail}"
    if name:
        return f"Boss 限制: {name}"
    if detail:
        return f"Boss 限制: {detail}"
    return "Boss 限制: 当前为 Boss 盲注，出牌前先确认其效果"


def is_verdant_leaf_boss(boss: BlindView | None) -> bool:
    """识别 Verdant Leaf（含中文效果文本的兼容匹配）。"""

    if boss is None:
        return False
    name = " ".join((boss.name or "").split()).lower()
    effect = " ".join((boss.effect or "").split()).lower()
    if "verdant leaf" in name or "翠绿之叶" in name:
        return True
    compact_effect = "".join(effect.split())
    if "直到售出1张小丑牌" in compact_effect:
        return True
    return (
        "until 1 joker sold" in effect
        or "until 1 joker is sold" in effect
    )


def _build_alerts(
    *,
    state_name: str,
    ante_num: int,
    money: int,
    current_blind: str | None,
    hand: list[CardView],
    jokers: list[CardView],
    shop: list[ShopOfferView],
    blinds: dict[str, BlindView],
    joker_limit: int | None = None,
    deck: str | None = None,
) -> list[str]:
    """生成一行动作提醒；没有命中项时调用方会把空列表转为 None。"""
    alerts: list[str] = []

    # 0) 已进入 Boss 回合：先把当前 Boss 的核心硬限制顶到第一条。
    if state_name == "SELECTING_HAND" and current_blind == "boss":
        boss = blinds.get("boss")
        if boss is not None:
            if is_verdant_leaf_boss(boss):
                if any(card.debuff is True for card in hand):
                    alerts.append(
                        "当前所有牌被削弱，立即 shop_action(sell) "
                        "卖 1 张非核心小丑解除削弱"
                    )
                    alerts.append(_boss_limit_alert(boss))
                else:
                    name = " ".join((boss.name or "").split())
                    alerts.append(
                        f"Boss 限制: {name} — 已卖出小丑解除削弱（当前手牌无 debuff）"
                        if name
                        else "Boss 限制: 已卖出小丑解除削弱（当前手牌无 debuff）"
                    )
            else:
                alerts.append(_boss_limit_alert(boss))

    # 手牌被强制选中/高亮时紧跟 Boss 限制提醒，避免误弃核心牌。
    if state_name == "SELECTING_HAND":
        forced_indices = [
            card.i for card in hand if card.highlighted is True
        ]
        if forced_indices:
            joined = ", ".join(str(index) for index in forced_indices)
            alerts.append(
                f"强制选中: 手牌 [{joined}] 当前处于高亮/强制选中状态，"
                "出牌或弃牌都会强制带入，注意避免误弃核心牌"
            )

    # 暗牌合法性提示：只暴露“有几张暗牌”这一公开事实。
    hidden_count = sum(1 for card in hand if card.face_down) + sum(
        1 for card in jokers if card.face_down
    )
    if hidden_count:
        alerts.append(
            f"公平模式: 当前含 {hidden_count} 张背面朝上暗牌，已按公平规则隐藏属性，估分仅基于明牌"
        )
    has_hidden_joker = any(bool(joker.face_down) for joker in jokers)

    # 1) 小丑站位（与 +Mult / xMult 计分顺序相关，仅提示、不阻止动作）。
    if (
        state_name in _POSITION_ALERT_STATES
        and len(jokers) >= 2
        and not has_hidden_joker
    ):
        xmult_seen = False
        order_inverted = False
        for joker in jokers:
            is_xmult = (joker.key or "") in XMULT_JOKERS or (
                joker.edition is not None
                and joker.edition.upper() == "POLYCHROME"
            )
            if xmult_seen and (joker.key or "") in PLUS_MULT_JOKERS:
                order_inverted = True
                break
            if is_xmult:
                xmult_seen = True
        if order_inverted:
            alerts.append(
                "小丑站位: ×Mult(xMult) 在 +Mult 左侧，请调整为 +Mult 在左、×Mult 在右"
            )
        if jokers[-1].key == "j_blueprint":
            alerts.append(
                "小丑站位: j_blueprint(Blueprint) 在最右侧，右边没有可复制的小丑，请调整位置"
            )
        if any(joker.key == "j_ceremonial" for joker in jokers[:-1]):
            alerts.append(
                "小丑站位: j_ceremonial(Ceremonial Dagger) 右侧有小丑，进入盲注前会吃掉它，请调整位置"
            )

    # 2) 棒球卡：持有或待购时都提示当前场上（已持有）的 Uncommon 小丑数量。
    has_baseball = any(joker.key == "j_baseball" for joker in jokers) or any(
        offer.key == "j_baseball" for offer in shop
    )
    if has_baseball and not has_hidden_joker:
        uncommon_count = sum(
            1 for joker in jokers if joker.rarity == "Uncommon"
        )
        alerts.append(f"棒球卡: 当前罕见小丑: {uncommon_count} 张")

    # 3) 进入 Boss 盲注前把名称与效果压成一条。
    if state_name == "BLIND_SELECT" and current_blind == "boss":
        boss = blinds.get("boss")
        if boss is not None:
            name = " ".join((boss.name or "").split())
            effect = " ".join((boss.effect or "").split())
            detail = " — ".join(part for part in (name, effect) if part)
            if detail:
                alerts.append(f"Boss 提醒: {detail}")

    # 3a) Verdant Leaf：商店/选盲阶段切勿提前卖小丑，必须带垫子进 Boss 后卖。
    if state_name in {"SHOP", "BLIND_SELECT"}:
        boss = blinds.get("boss")
        if (
            boss is not None
            and is_verdant_leaf_boss(boss)
            and (boss.status or "").upper() != "DEFEATED"
        ):
            alerts.append(
                "翠绿之叶警告: 切勿在商店提前卖小丑！必须进入 Boss 选牌阶段"
                "（SELECTING_HAND）后当场卖 1 张小丑才会解除削弱；"
                "商店阶段请保留/买 1 张便宜垫子小丑带进场"
            )

    # 3b) 满槽跳过带小丑奖励标签的盲注时，后续开包无法靠卖小丑腾位。
    if (
        state_name == "BLIND_SELECT"
        and current_blind in {"small", "big"}
        and joker_limit is not None
        and joker_limit > 0
        and len(jokers) >= joker_limit
    ):
        blind = blinds.get(current_blind)
        tag_name = _text(blind.tag_name) if blind is not None else None
        if tag_name is not None and tag_name.lower() in _JOKER_TAG_NAMES:
            alerts.append(
                f"满槽预警: 小丑槽已满（{len(jokers)}/{joker_limit}），"
                f"当前盲注的 {tag_name} 会直接给予小丑或开启小丑包；"
                "开包阶段无法卖小丑，满槽跳过会受限"
            )

    # 4) 防憋钱：只在 SHOP 且严格大于 $45 时提示。
    if state_name == "SHOP" and money > 45:
        alerts.append(f"资金充裕（${money}）: 优先补齐战力或升级牌型，避免憋钱")

    # 5) 经济纪律：前中期未到 $25 利息线时别盲目重掷。
    if state_name == "SHOP" and ante_num <= 6 and money < 25:
        alerts.append(
            f"经济纪律: 未达 $25 满额利息线，非刚需过渡牌勿轻易重掷（当前 ${money}）"
        )

    # 6) 中后期缺少 xMult 乘区；等离子牌组按单侧极致爆发逻辑适配。
    if (
        state_name == "SHOP"
        and ante_num >= 4
        and not has_hidden_joker
        and not any((joker.key or "") in XMULT_JOKERS for joker in jokers)
    ):
        if (deck or "").strip().upper() != "PLASMA":
            alerts.append(
                "乘区预警: 已到中后期且缺少 ×Mult 乘区，商店优先补乘倍小丑或玻璃/钢铁牌"
            )
        else:
            holds_chip_core = any(
                (joker.key or "") in _PLASMA_CHIP_CORE_JOKERS
                for joker in jokers
            )
            highest_target = max(
                (blind.score for blind in blinds.values()), default=0
            )
            high_pressure = (
                ante_num >= _PLASMA_HIGH_PRESSURE_ANTE
                or highest_target >= _PLASMA_HIGH_PRESSURE_SCORE
            )
            if ante_num <= 5:
                if not holds_chip_core:
                    alerts.append(
                        "等离子提示: 等离子牌组前中期可先围绕筹码侧单侧成长，"
                        "不必强凑三乘区，勿卖强筹码/功能牌换平庸 +Mult 牌"
                    )
            elif not holds_chip_core or high_pressure:
                alerts.append(
                    "等离子乘区预警: 等离子高底注需单侧极致爆发"
                    "（超高筹码或 ×Mult/玻璃红封重触发），勿平均分散三乘区"
                )

    # 7) 依赖首张计分牌收益的小丑 + 高收益牌在手里时，提醒先调整手牌顺序。
    if state_name == "SELECTING_HAND" and any(
        (joker.key or "") in _FIRST_TRIGGER_JOKERS for joker in jokers
    ):
        has_priority_card = False
        for card in hand:
            if card.face_down:
                continue
            enhancement = normalize_enhancement(card.enhancement)
            edition = normalize_edition(card.edition)
            seal = normalize_seal(card.seal)
            rank = normalize_rank(card.rank)
            if (
                enhancement == "GLASS"
                or edition in {"POLYCHROME", "HOLO", "FOIL"}
                or seal == "RED"
                or rank in {"J", "Q", "K"}
            ):
                has_priority_card = True
                break
        if has_priority_card:
            alerts.append(
                "手牌站位: 持有首张计分牌收益小丑（Hanging Chad/Photograph），可用 reorder_hand 把最核心高收益牌放到最左"
            )

    return alerts


def _modifier_fields(card: RawCard) -> dict[str, Any]:
    modifiers = card.modifier
    return {
        "enhancement": _text(modifiers.enhancement),
        "edition": _text(modifiers.edition),
        "seal": _text(modifiers.seal),
        "eternal": True if modifiers.eternal else None,
        "perishable": (
            modifiers.perishable
            if modifiers.perishable is not None and modifiers.perishable > 0
            else None
        ),
        "rental": True if modifiers.rental else None,
    }


def _debuff_field(card: RawCard) -> dict[str, Any]:
    return {"debuff": True if card.state.debuff else None}


def _hand_card_view(index: int, card: RawCard) -> CardView:
    if card.state.hidden:
        return CardView(
            i=index,
            rank="?",
            suit="?",
            face_down=True,
            highlighted=True if card.state.highlight else None,
        )
    rank = _text(card.value.rank)
    suit = _text(card.value.suit)
    data: dict[str, Any] = {
        "i": index,
        "key": _text(card.key),
        "rank": rank,
        "suit": suit,
        "highlighted": True if card.state.highlight else None,
        **_modifier_fields(card),
        **_debuff_field(card),
    }
    # 普通扑克牌用 rank+suit 即可；石头等无点数花色的牌补上名称方便识别。
    if rank is None and suit is None:
        data["name"] = _text(card.label)
    return CardView(**data)


def _owned_card_view(
    index: int, card: RawCard, *, hidden_name: str = "Face-down Card"
) -> CardView:
    if card.state.hidden:
        return CardView(i=index, name=hidden_name, face_down=True)
    key = _text(card.key)
    data: dict[str, Any] = {
        "i": index,
        "key": key,
        "name": _text(card.label) or key,
        "zh_name": lookup_zh_name(key, card.label),
        "rarity": _joker_rarity(key, card.set),
        "effect": _text(card.value.effect),
        **_modifier_fields(card),
        **_debuff_field(card),
        "sell": card.cost.sell,
    }
    return CardView(**data)


def _pack_card_view(index: int, card: RawCard) -> CardView:
    key = _text(card.key)
    data: dict[str, Any] = {
        "i": index,
        "key": key,
        "name": _text(card.label) or key,
        "zh_name": lookup_zh_name(key, card.label),
        "rarity": _joker_rarity(key, card.set),
        "rank": _text(card.value.rank),
        "suit": _text(card.value.suit),
        "effect": _text(card.value.effect),
        **_modifier_fields(card),
        **_debuff_field(card),
    }
    return CardView(**data)


class StateView(BaseModel):
    """供决策使用的精简状态。

    - ``hand`` / ``jokers`` / ``consumables`` / ``pack`` 中每张牌的 ``i`` 是所属
      列表里的 0-based 索引，可直接用于对应的对局操作。
    - ``shop`` 是购买用统一候选列表：商店卡牌、优惠券、卡包依次展开，``i`` 用于
      ``buy``；具体类型见 ``kind``。
    - ``hand_levels`` 只列出已升级（等级 > 1）的牌型，未列出者均为 1 级。
    - ``blinds`` 始终包含 small / big / boss 三个键；Boss 的 ``name`` 与
      ``effect`` 即 Boss 名称和效果描述，小型/大型盲注的 ``tag_name`` /
      ``tag_effect`` 表示跳过奖励。
    - ``alerts`` 只在命中站位、棒球卡、Boss 或资金提醒时出现；它不改变任何
      动作是否被允许，调用方应优先处理这些提醒再决定下一步。
    """

    state: str
    round_num: int = 0
    ante_num: int = 0
    money: int = 0
    deck: str | None = None
    stake: str | None = None
    deck_size: int | None = Field(
        default=None,
        description="当前牌堆张数（raw.cards.count，不含手牌与弃牌区）；无 cards 时省略。",
    )
    deck_summary: DeckSummaryView | None = Field(
        default=None,
        description="SELECTING_HAND/SHOP/SMODS_BOOSTER_OPENED 阶段剩余牌堆的极短摘要；仅有 raw.cards 明细时输出。",
    )
    won: bool | None = None
    current_blind: Literal["small", "big", "boss"] | None = Field(
        default=None,
        description=(
            "BLIND_SELECT 时为 SELECT 的盲注；对局中为 CURRENT 的盲注；"
            "ROUND_EVAL 结算时为刚击败的盲注。"
        ),
    )
    blind_target: int | float | None = Field(
        default=None, description="当前（或正在选择的）盲注目标分。"
    )
    current_score: int | float = Field(
        default=0, description="当前盲注已得分（round.chips）。"
    )
    hands_left: int = 0
    discards_left: int = 0
    reroll_cost: int | None = None
    joker_limit: int | None = Field(
        default=None, description="小丑牌槽位上限（raw.jokers.limit）。"
    )
    consumable_limit: int | None = Field(
        default=None, description="消耗牌槽位上限（raw.consumables.limit）。"
    )
    hand: list[CardView] = Field(default_factory=list)
    jokers: list[CardView] = Field(default_factory=list)
    consumables: list[CardView] = Field(default_factory=list)
    pack: list[CardView] = Field(default_factory=list)
    shop: list[ShopOfferView] = Field(default_factory=list)
    blinds: dict[str, BlindView] = Field(default_factory=dict)
    active_tags: list[TagView] | None = Field(
        default=None,
        description="当前待触发的 Skip Tags；没有时省略。",
    )
    hand_levels: dict[str, int] = Field(default_factory=dict)
    hand_stats: dict[str, HandStatView] | None = Field(
        default=None,
        description=(
            "牌型等级与使用次数；只收录已升级、本回合用过，或 Boss 为 "
            "The Ox/The Eye/The Mouth 时的相关牌型。"
        ),
    )
    used_vouchers: list[str] | None = Field(
        default=None,
        description="已使用的优惠券 key 列表（按字母排序）；没有时省略。",
    )
    best_plays: list[BestPlayView] | None = Field(
        default=None,
        description="仅 SELECTING_HAND：前 4 个最有价值的合法候选出牌组合；est 为保守估算分数，不是实际结算保证。",
    )
    eval_unmodeled: list[str] | None = Field(
        default=None,
        description=(
            "仅 SELECTING_HAND 且存在未建模的计分相关小丑时，列出其名称；"
            "空列表时省略。"
        ),
    )
    draw_hints: list[DrawHintView] | None = Field(
        default=None,
        description=(
            "仅 SELECTING_HAND 且还有弃牌次数、牌堆非空、当前没有可过关出牌时，"
            "给出至多 3 条基于公开牌堆分布的听牌/弃牌建议；为空时省略。"
        ),
    )
    power_hint: dict[str, Any] | None = Field(
        default=None,
        description=(
            "仅 SHOP/BLIND_SELECT 的单手常规战力基线：参考主牌型、等级、"
            "估分、calc、Boss 目标分与预计手数；有暗面小丑时省略。"
        ),
    )
    alerts: list[str] | None = Field(
        default=None, description="当前值得优先处理的一行提醒；没有提醒时省略。"
    )

    @classmethod
    def from_raw(
        cls, raw: RawGameState | Mapping[str, Any]
    ) -> "StateView":
        if not isinstance(raw, RawGameState):
            raw = RawGameState.model_validate(raw)

        # 真实 BalatroBot 的 blinds 键可能是 SMALL/BIG/BOSS，也可能是小写；
        # 统一规范化为小写，保证 StateView.blinds 的键稳定。
        blinds_by_lower = {k.lower(): v for k, v in raw.blinds.items()}
        ordered_blinds: list[tuple[str, RawBlind]] = []
        for key in ("small", "big", "boss"):
            if key in blinds_by_lower:
                ordered_blinds.append((key, blinds_by_lower[key]))
        for key, value in raw.blinds.items():
            lowered = key.lower()
            if lowered not in {"small", "big", "boss"}:
                ordered_blinds.append((lowered, value))

        blind_views: dict[str, BlindView] = {}
        for key, blind in ordered_blinds:
            blind_views[key] = BlindView(
                name=blind.name,
                zh_name=lookup_zh_name(None, blind.name),
                status=blind.status,
                score=blind.score,
                effect=_text(blind.effect),
                tag_name=_text(blind.tag_name),
                tag_zh_name=lookup_zh_name(None, blind.tag_name),
                tag_effect=_text(blind.tag_effect),
            )

        active_tags = [
            TagView(
                name=_text(tag.name) or _text(tag.key) or "",
                effect=_text(tag.effect),
            )
            for tag in raw.tags
        ]

        state_name = raw.state
        current_blind: str | None = None
        if state_name in {"BLIND_SELECT", "SELECTING_HAND", "ROUND_EVAL", "GAME_OVER"}:
            for key, blind in ordered_blinds:
                if blind.status.upper() == "CURRENT":
                    current_blind = key
                    break
            if current_blind is None and state_name == "BLIND_SELECT":
                for key, blind in ordered_blinds:
                    if blind.status.upper() == "SELECT":
                        current_blind = key
                        break
            # 打赢盲注后，BalatroBot 会把状态从 CURRENT 改成 DEFEATED。
            # 同一底注内早先击败的小盲/大盲也会保留 DEFEATED，因此结算界面
            # 取进度最靠后的已击败盲注，才是刚打完的那一个。
            if current_blind is None and state_name == "ROUND_EVAL":
                for key, blind in reversed(ordered_blinds):
                    if blind.status.upper() == "DEFEATED":
                        current_blind = key
                        break

        blind_target: int | float | None = None
        if current_blind is not None:
            blind_target = blind_views[current_blind].score

        hand_cards = raw.hand.cards if raw.hand is not None else []
        joker_cards = raw.jokers.cards if raw.jokers is not None else []
        consumable_cards = (
            raw.consumables.cards if raw.consumables is not None else []
        )
        pack_cards = raw.pack.cards if raw.pack is not None else []

        shop: list[ShopOfferView] = []
        for unified_index, offer in enumerate(shop_offers(raw)):
            card = offer.card
            key = _text(card.key)
            shop.append(
                ShopOfferView(
                    i=unified_index,
                    kind=offer.kind,
                    key=key,
                    name=_text(card.label) or key,
                    zh_name=lookup_zh_name(key, card.label),
                    rank=_text(card.value.rank),
                    suit=_text(card.value.suit),
                    rarity=_joker_rarity(key, card.set),
                    price=card.cost.buy,
                    effect=_text(card.value.effect),
                    **_modifier_fields(card),
                    **_debuff_field(card),
                )
            )

        hand_levels = {
            name: info.level
            for name, info in raw.hands.items()
            if info.level > 1
        }
        upcoming_boss = blind_views.get("boss")
        upcoming_boss_name = (
            " ".join(upcoming_boss.name.split()).lower()
            if upcoming_boss is not None and upcoming_boss.name
            else ""
        )
        ox_boss = upcoming_boss_name == "the ox"
        rule_boss = upcoming_boss_name in {"the eye", "the mouth"}
        hand_stats: dict[str, HandStatView] = {}
        shop_like_state = state_name in {"SHOP", "SMODS_BOOSTER_OPENED"}
        for name, info in raw.hands.items():
            if not (
                info.level > 1
                or info.played_this_round > 0
                or rule_boss
                or (ox_boss and info.played > 0)
                or (shop_like_state and info.played > 0)
            ):
                continue
            hand_stats[name] = HandStatView(
                level=info.level,
                chips=info.chips,
                mult=info.mult,
                played=info.played,
                played_this_round=info.played_this_round,
            )

        hand_views = [
            _hand_card_view(index, card)
            for index, card in enumerate(hand_cards)
        ]
        joker_views = [
            _owned_card_view(index, card, hidden_name="Face-down Joker")
            for index, card in enumerate(joker_cards)
        ]
        consumable_views = [
            _owned_card_view(index, card)
            for index, card in enumerate(consumable_cards)
        ]
        pack_views = [
            _pack_card_view(index, card)
            for index, card in enumerate(pack_cards)
        ]

        best_play_views: list[BestPlayView] | None = None
        eval_unmodeled: list[str] | None = None
        draw_hint_views: list[DrawHintView] | None = None
        if state_name == "SELECTING_HAND":
            need: int | float | None = None
            if blind_target is not None:
                need = max(0, blind_target - raw.round.chips)
            boss_name = (
                blind_views["boss"].name
                if current_blind == "boss" and "boss" in blind_views
                else None
            )
            hand_base_scores = {
                name: (info.chips, info.mult)
                for name, info in raw.hands.items()
            }
            played_this_round = {
                name: info.played_this_round
                for name, info in raw.hands.items()
            }
            hand_played_counts = {
                name: info.played
                for name, info in raw.hands.items()
            }
            evaluations = compute_best_plays(
                hand_views,
                hand_levels=hand_levels,
                jokers=joker_views,
                need=need,
                boss_name=boss_name,
                deck=raw.deck,
                discards_left=raw.round.discards_left,
                hands_left=raw.round.hands_left,
                deck_size=(
                    raw.cards.count if raw.cards is not None else None
                ),
                hand_base_scores=hand_base_scores,
                played_this_round=played_this_round,
                hand_played_counts=hand_played_counts,
                limit=4,
            )
            best_play_views = [
                BestPlayView(
                    indices=list(item.indices),
                    hand=item.hand,
                    est=item.est,
                    clears=item.clears,
                    note=item.note,
                    calc=item.calc,
                )
                for item in evaluations
            ]
            unmodeled = unmodeled_scoring_jokers(joker_views)
            eval_unmodeled = unmodeled or None
            if (
                raw.round.discards_left > 0
                and raw.cards is not None
                and len(raw.cards.cards) > 0
                and not any(
                    play.clears for play in best_play_views
                )
            ):
                hints = compute_draw_hints(
                    hand_views,
                    raw.cards.cards,
                    hand_levels=hand_levels,
                    jokers=joker_views,
                    need=need,
                    boss_name=boss_name,
                    deck=raw.deck,
                    discards_left=raw.round.discards_left,
                    hands_left=raw.round.hands_left,
                    deck_size=raw.cards.count,
                    hand_base_scores=hand_base_scores,
                    played_this_round=played_this_round,
                    hand_played_counts=hand_played_counts,
                    current_best_est=max(
                        (play.est for play in best_play_views),
                        default=0,
                    ),
                    limit=3,
                )
                if hints:
                    draw_hint_views = [
                        DrawHintView(
                            discard=list(hint.discard),
                            target=hint.target,
                            outs=hint.outs,
                            hit_pct=hint.hit_pct,
                            est_if_hit=hint.est_if_hit,
                        )
                        for hint in hints
                    ]

        deck_summary_view: DeckSummaryView | None = None
        if (
            state_name in {"SELECTING_HAND", "SHOP", "SMODS_BOOSTER_OPENED"}
            and raw.cards is not None
        ):
            summary = build_deck_summary(raw.cards.cards)
            if summary is not None:
                deck_summary_view = DeckSummaryView(**summary)

        joker_limit = (
            raw.jokers.limit if raw.jokers is not None else None
        )
        alerts = _build_alerts(
            state_name=state_name,
            ante_num=raw.ante_num,
            money=raw.money,
            deck=_text(raw.deck),
            current_blind=current_blind,
            hand=hand_views,
            jokers=joker_views,
            shop=shop,
            blinds=blind_views,
            joker_limit=joker_limit,
        )

        power_hint_view: dict[str, Any] | None = None
        if (
            state_name in {"SHOP", "BLIND_SELECT"}
            and not any(joker.face_down for joker in joker_views)
        ):
            boss_view = blind_views.get("boss")
            power_stats = {
                name: {
                    "level": info.level,
                    "played": info.played,
                    "chips": info.chips,
                    "mult": info.mult,
                }
                for name, info in raw.hands.items()
            }
            power_hint_view = compute_power_hint(
                power_stats,
                hand_levels=hand_levels,
                jokers=joker_views,
                deck=raw.deck,
                money=raw.money,
                boss_score=(
                    boss_view.score if boss_view is not None else None
                ),
                hand_base_scores={
                    name: (info.chips, info.mult)
                    for name, info in raw.hands.items()
                },
            )

        won_value: bool | None = True if raw.won else None
        if (
            state_name == "GAME_OVER"
            and blind_target is not None
            and raw.round.chips < blind_target
            and raw.ante_num <= 8
        ):
            won_value = False
        used_vouchers = (
            sorted(raw.used_vouchers) if raw.used_vouchers else None
        )

        return cls(
            state=state_name,
            round_num=raw.round_num,
            ante_num=raw.ante_num,
            money=raw.money,
            deck=_text(raw.deck),
            stake=_text(raw.stake),
            deck_size=raw.cards.count if raw.cards is not None else None,
            deck_summary=deck_summary_view,
            won=won_value,
            current_blind=current_blind,  # type: ignore[arg-type]
            blind_target=blind_target,
            current_score=raw.round.chips,
            hands_left=raw.round.hands_left,
            discards_left=raw.round.discards_left,
            reroll_cost=(
                raw.round.reroll_cost if raw.round.reroll_cost > 0 else None
            ),
            joker_limit=joker_limit,
            consumable_limit=(
                raw.consumables.limit
                if raw.consumables is not None
                else None
            ),
            hand=hand_views,
            jokers=joker_views,
            consumables=consumable_views,
            pack=pack_views,
            shop=shop,
            blinds=blind_views,
            active_tags=active_tags or None,
            hand_levels=hand_levels,
            hand_stats=hand_stats or None,
            used_vouchers=used_vouchers,
            best_plays=best_play_views,
            eval_unmodeled=eval_unmodeled,
            draw_hints=draw_hint_views,
            power_hint=power_hint_view,
            alerts=alerts or None,
        )

    def to_dict(self) -> dict[str, Any]:
        """输出可直接 JSON 序列化、省略空值字段的字典。"""
        return self.model_dump(mode="json", exclude_none=True)
