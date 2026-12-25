"""hand_eval.py 的牌型识别、保守估分、候选排序与牌堆摘要测试。"""

from __future__ import annotations

from typing import Any

import pytest

import hand_eval
from hand_eval import (
    BestPlay,
    HandEvaluation,
    best_plays,
    build_deck_summary,
    classify_hand,
    evaluate_hand,
    parse_card,
)


def C(
    rank: str | None,
    suit: str | None = "S",
    *,
    enhancement: str = "",
    edition: str = "",
    seal: str = "",
    debuff: bool = False,
    face_down: bool = False,
    highlighted: bool = False,
) -> dict[str, Any]:
    return {
        "rank": rank,
        "suit": suit,
        "enhancement": enhancement,
        "edition": edition,
        "seal": seal,
        "debuff": debuff,
        "face_down": face_down,
        "highlighted": highlighted,
    }


def J(
    key: str,
    effect: str = "",
    *,
    debuff: bool = False,
    edition: str = "",
    face_down: bool = False,
    rarity: str | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "key": key,
        "effect": effect,
        "debuff": debuff,
        "edition": edition,
        "face_down": face_down,
    }
    if rarity is not None:
        data["rarity"] = rarity
    return data


@pytest.mark.parametrize(
    ("expected", "cards"),
    [
        ("High Card", [C("A", "S"), C("K", "H"), C("Q", "C"), C("J", "D"), C("9", "S")]),
        ("Pair", [C("A", "S"), C("A", "H"), C("K", "C"), C("Q", "D"), C("2", "S")]),
        ("Two Pair", [C("A", "S"), C("A", "H"), C("K", "C"), C("K", "D"), C("2", "S")]),
        ("Three of a Kind", [C("A", "S"), C("A", "H"), C("A", "C"), C("K", "D"), C("2", "S")]),
        ("Straight", [C("5", "S"), C("6", "H"), C("7", "C"), C("8", "D"), C("9", "S")]),
        ("Straight", [C("A", "S"), C("2", "H"), C("3", "C"), C("4", "D"), C("5", "S")]),
        ("Flush", [C("A", "S"), C("J", "S"), C("8", "S"), C("4", "S"), C("2", "S")]),
        ("Full House", [C("A", "S"), C("A", "H"), C("A", "C"), C("K", "D"), C("K", "S")]),
        ("Four of a Kind", [C("A", "S"), C("A", "H"), C("A", "C"), C("A", "D"), C("K", "C")]),
        ("Straight Flush", [C("5", "D"), C("6", "D"), C("7", "D"), C("8", "D"), C("9", "D")]),
        ("Straight Flush", [C("T", "S"), C("J", "S"), C("Q", "S"), C("K", "S"), C("A", "S")]),
        ("Five of a Kind", [C("A", "S"), C("A", "H"), C("A", "C"), C("A", "D"), C("A", "S")]),
        ("Flush House", [C("A", "S"), C("A", "S"), C("A", "S"), C("K", "S"), C("K", "S")]),
        ("Flush Five", [C("A", "S")] * 5),
    ],
)
def test_classify_standard_poker_hands(expected: str, cards: list[dict[str, Any]]) -> None:
    assert classify_hand(cards) == expected


def test_wild_stone_and_debuff_modify_hand_detection_and_scoring() -> None:
    wild_flush = [
        C("A", "S"),
        C("K", "S"),
        C("Q", "S"),
        C("J", "S"),
        C("2", "H", enhancement="Wild"),
    ]
    assert classify_hand(wild_flush) == "Flush"

    # 石头既不计入点数也不计入花色：这手不再构成葫芦，只是三条。
    with_stone = [
        C("A", "S"),
        C("A", "H"),
        C("A", "C"),
        C("K", "D"),
        C(None, None, enhancement="Stone"),
    ]
    assert classify_hand(with_stone) == "Three of a Kind"
    stone_eval = evaluate_hand(with_stone, [0, 1, 2, 3, 4])
    # 三条 30×3；三张 A 各 +11；石头始终计分 +50。
    assert stone_eval.est == (30 + 3 * 11 + 50) * 3 == 339

    # 被削弱的牌仍参与牌型构成，但不提供自身筹码/增强/版本。
    weakened_pair = [C("9", "S", debuff=True), C("9", "H")]
    assert classify_hand(weakened_pair) == "Pair"
    assert evaluate_hand(weakened_pair, [0, 1]).est == (10 + 9) * 2 == 38
    assert evaluate_hand(weakened_pair, [0, 1]).est < evaluate_hand(
        [C("9", "S"), C("9", "H")], [0, 1]
    ).est
    disabled = C(
        "9",
        "S",
        enhancement="Bonus",
        edition="Polychrome",
        seal="Red",
        debuff=True,
    )
    assert evaluate_hand([disabled], [0]).est == 5


def test_base_score_hand_levels_and_need_clears_threshold() -> None:
    pair = [C("5", "S"), C("5", "H")]
    default = evaluate_hand(pair, [0, 1])
    assert default.hand == "Pair"
    assert default.est == (10 + 5 + 5) * 2 == 40
    assert default.clears is False

    upgraded = evaluate_hand(pair, [0, 1], hand_levels={"Pair": 2})
    assert upgraded.est == (25 + 5 + 5) * 3 == 105

    single = evaluate_hand([C("9", "S")], [0])
    assert single.est == 14
    assert evaluate_hand([C("9", "S")], [0], need=14).clears is True
    assert evaluate_hand([C("9", "S")], [0], need=15).clears is False


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"enhancement": "Bonus"}, 44),
        ({"enhancement": "Mult"}, 70),
        ({"enhancement": "Glass"}, 28),
        ({"edition": "Foil"}, 64),
        ({"edition": "Holographic"}, 154),
        ({"edition": "Polychrome"}, 21),
        ({"seal": "Red"}, 23),
        ({"enhancement": "Bonus", "seal": "Red"}, 83),
        ({"enhancement": "Glass", "seal": "Red"}, 92),
    ],
)
def test_card_enhancement_edition_and_red_seal_estimates(
    kwargs: dict[str, Any], expected: int
) -> None:
    card = C("9", "S", **kwargs)
    result = evaluate_hand([card], [0])
    assert result.est == expected
    assert result.hand == "High Card"


def test_stone_single_and_glass_risk_note() -> None:
    stone_only = C(None, None, enhancement="Stone")
    assert classify_hand([stone_only]) == "High Card"
    assert evaluate_hand([stone_only], [0]).est == 55

    glass = C("9", "S", enhancement="Glass")
    result = evaluate_hand([glass], [0])
    assert result.glass_used == 1
    assert result.note is not None and "玻璃" in result.note


def test_held_steel_and_red_seal_retrigger() -> None:
    pair = [C("9", "S"), C("9", "H")]
    steel_only = evaluate_hand(
        pair + [C("8", "C", enhancement="Steel")], [0, 1]
    )
    assert steel_only.est == 28 * 2 * 1.5 == 84

    steel_red = evaluate_hand(
        pair
        + [
            C("8", "C", enhancement="Steel"),
            C("T", "D", enhancement="Steel", seal="Red"),
        ],
        [0, 1],
    )
    assert steel_red.est == int(28 * 2 * 1.5 * 1.5 * 1.5) == 189

    debuffed_steel = evaluate_hand(
        pair + [C("8", "C", enhancement="Steel", debuff=True)], [0, 1]
    )
    assert debuffed_steel.est == 28 * 2 == 56


def test_static_joker_effects_parse_and_respect_order() -> None:
    hand = [C("9", "S")]
    assert evaluate_hand(hand, [0]).est == 14
    assert evaluate_hand(hand, [0], jokers=[J("j_joker", "+4 Mult")]).est == 70
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_abstract", "+3 Mult for each Joker card (+9 Mult)")],
        ).est
        == 140
    )
    assert (
        evaluate_hand(hand, [0], jokers=[J("j_blue_joker", "+88 Chips")]).est
        == 102
    )
    assert (
        evaluate_hand(hand, [0], jokers=[J("j_cavendish", "×3 Mult")]).est
        == 42
    )
    # 条件型、无法静态确认的 ×Mult 不计入，避免虚高估分。
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_baron", "Each King held in hand gives ×1.5 Mult")],
        ).est
        == 14
    )
    # 小丑效果按持有顺序累计：+Mult 在 ×Mult 左侧与右侧结果不同。
    plus_then_x = [J("j_joker", "+4 Mult"), J("j_cavendish", "×3 Mult")]
    x_then_plus = list(reversed(plus_then_x))
    assert evaluate_hand(hand, [0], jokers=plus_then_x).est == 14 * 5 * 3 == 210
    assert evaluate_hand(hand, [0], jokers=x_then_plus).est == 14 * (3 + 4) == 98
    assert (
        evaluate_hand(
            hand, [0], jokers=[J("j_joker", "+4 Mult", debuff=True)]
        ).est
        == 14
    )


def test_best_plays_returns_unique_hand_types_and_sorted_estimates() -> None:
    hand = [
        C("T", "S"),
        C("T", "H"),
        C("T", "C"),
        C("T", "D"),
        C("K", "S"),
        C("K", "H"),
        C("2", "C"),
        C("3", "D"),
    ]
    plays = best_plays(hand, need=1)
    assert 1 <= len(plays) <= 4
    assert len({play.hand for play in plays}) == len(plays)
    for play in plays:
        assert isinstance(play, BestPlay)
        assert list(play.indices) == sorted(play.indices)
        detail = evaluate_hand(hand, play.indices, need=1)
        assert isinstance(detail, HandEvaluation)
        assert (play.hand, play.est, play.clears, play.note) == (
            detail.hand,
            detail.est,
            detail.clears,
            detail.note,
        )

    def order_key(play: BestPlay) -> tuple[Any, ...]:
        detail = evaluate_hand(hand, play.indices, need=1)
        if play.clears:
            return (
                0,
                detail.glass_used,
                detail.high_value_used,
                -play.est,
                len(play.indices),
                play.hand,
                play.indices,
            )
        return (1, -play.est, detail.glass_used, len(play.indices), play.hand)

    assert [order_key(play) for play in plays] == sorted(
        order_key(play) for play in plays
    )
    assert best_plays([], need=1) == []


def test_best_plays_prefers_non_glass_clear_then_glass_estimate_with_note() -> None:
    hand = [
        C("9", "S", enhancement="Glass"),
        C("T", "S"),
        C("J", "S"),
        C("Q", "S"),
        C("K", "S"),
        C("K", "H"),
    ]
    plays = best_plays(hand, need=30)
    assert plays
    # 一对 K 无玻璃、无高价值牌且能过关，应排在分数更高但消耗玻璃的顺子之前。
    assert plays[0].hand == "Pair"
    assert plays[0].indices == (4, 5)
    assert plays[0].clears is True and plays[0].note is None
    straight_flush = next(p for p in plays if p.hand == "Straight Flush")
    assert straight_flush.clears is True
    assert straight_flush.est > plays[0].est
    assert straight_flush.note is not None and "玻璃" in straight_flush.note
    assert plays.index(plays[0]) < plays.index(straight_flush)


def test_best_plays_respects_the_psychic_five_card_rule() -> None:
    hand = [
        C("A", "S"),
        C("A", "H"),
        C("A", "C"),
        C("K", "C"),
        C("K", "D"),
    ]
    plays = best_plays(hand, need=200, boss_name="The Psychic")
    assert plays
    assert plays[0].hand == "Full House"
    assert len(plays[0].indices) == 5 and plays[0].clears is True
    for play in plays:
        if len(play.indices) < 5:
            assert play.est == 0
            assert play.clears is False
            assert play.note is not None and "Psychic" in play.note
    for play in plays:
        if play.clears:
            assert len(play.indices) == 5
    # 非 Boss 时两张 A 的 Pair 可以正常估分。
    assert evaluate_hand(hand, [0, 1], need=20).est > 0


def test_build_deck_summary_counts_suits_ranks_and_nonzero_special() -> None:
    cards = [
        C("A", "S", enhancement="Glass", seal="Red"),
        C("K", "H", enhancement="Steel"),
        C("Q", "H", edition="Polychrome"),
        C("7", "C"),
        C("7", "D"),
        C("7", "D"),
        C("4", "S", enhancement="Wild"),
        C(None, None, enhancement="Stone"),
        C("3", "S", seal="Blue"),
    ]
    summary = build_deck_summary(cards)
    assert summary is not None
    assert summary["suits"] == {"S": 2, "H": 2, "C": 1, "D": 2}
    assert summary["wild"] == 1
    assert summary["faces"] == 2
    assert summary["aces"] == 1
    assert summary["top_ranks"] == {"7": 3, "A": 1, "K": 1}
    assert summary["ranks"] == {
        "A": 1,
        "K": 1,
        "Q": 1,
        "7": 3,
        "4": 1,
        "3": 1,
    }
    assert list(summary["ranks"]) == ["A", "K", "Q", "7", "4", "3"]
    assert summary["special"] == {
        "blue_seal": 1,
        "glass": 1,
        "polychrome": 1,
        "red_seal": 1,
        "steel": 1,
        "stone": 1,
        "wild": 1,
    }

    plain = build_deck_summary([C("2", "S")])
    assert plain == {
        "suits": {"S": 1, "H": 0, "C": 0, "D": 0},
        "wild": 0,
        "faces": 0,
        "aces": 0,
        "top_ranks": {"2": 1},
        "ranks": {"2": 1},
    }
    assert "special" not in plain
    assert build_deck_summary([]) is None


def test_build_deck_summary_counts_hidden_deck_and_parse_card_mask_option() -> None:
    def raw_hidden(
        rank: str | None,
        suit: str | None,
        *,
        enhancement: str | None = None,
        edition: str | None = None,
        seal: str | None = None,
    ) -> dict[str, Any]:
        return {
            "key": f"hidden_{rank}_{suit}",
            "value": {"rank": rank, "suit": suit, "effect": ""},
            "modifier": {
                "enhancement": enhancement,
                "edition": edition,
                "seal": seal,
            },
            "state": {"hidden": True, "debuff": True},
        }

    hidden_cards = [
        raw_hidden("Ace", "Spades", enhancement="Glass Card", seal="Red Seal"),
        raw_hidden("King", "Hearts", enhancement="Steel Card"),
        raw_hidden("Queen", "Hearts", edition="Polychrome"),
        raw_hidden("7", "Clubs"),
        raw_hidden("7", "Diamonds"),
        raw_hidden("4", "Spades", enhancement="Wild Card"),
        raw_hidden(None, None, enhancement="Stone Card"),
        raw_hidden("3", "Spades", seal="Blue Seal"),
    ]
    assert build_deck_summary(hidden_cards) == {
        "suits": {"S": 2, "H": 2, "C": 1, "D": 1},
        "wild": 1,
        "faces": 2,
        "aces": 1,
        "top_ranks": {"7": 2, "A": 1, "K": 1},
        "ranks": {
            "A": 1,
            "K": 1,
            "Q": 1,
            "7": 2,
            "4": 1,
            "3": 1,
        },
        "special": {
            "blue_seal": 1,
            "glass": 1,
            "polychrome": 1,
            "red_seal": 1,
            "steel": 1,
            "stone": 1,
            "wild": 1,
        },
    }

    # 默认 mask_face_down=True 仍严格脱敏；False 仅用于公开牌堆聚合统计。
    masked = parse_card(hidden_cards[0], 0)
    assert masked == hand_eval.PlayCard(
        index=0,
        rank=None,
        suit=None,
        face_down=True,
    )
    assert masked.debuff is False

    unmasked = parse_card(hidden_cards[0], 0, mask_face_down=False)
    assert (unmasked.rank, unmasked.suit) == ("A", "S")
    assert (unmasked.enhancement, unmasked.seal) == ("GLASS", "RED")
    assert unmasked.debuff is True and unmasked.face_down is True

    play_card = hand_eval.PlayCard(
        index=1,
        rank="K",
        suit="H",
        enhancement="STEEL",
        face_down=True,
    )
    assert parse_card(play_card).rank is None
    unmasked_play_card = parse_card(play_card, mask_face_down=False)
    assert (unmasked_play_card.rank, unmasked_play_card.enhancement) == ("K", "STEEL")
    assert unmasked_play_card.face_down is True


def test_parse_card_accepts_raw_gamestate_shape_and_rejects_bad_selection() -> None:
    raw = {
        "key": "H_K",
        "value": {"rank": "King", "suit": "Hearts"},
        "modifier": {"enhancement": "Bonus Card", "edition": "Holographic", "seal": "Red Seal"},
        "state": {"debuff": False},
    }
    parsed = parse_card(raw, 2)
    assert (parsed.index, parsed.rank, parsed.suit) == (2, "K", "H")
    assert (parsed.enhancement, parsed.edition, parsed.seal) == (
        "BONUS",
        "HOLO",
        "RED",
    )
    with pytest.raises(ValueError):
        evaluate_hand([C("A", "S")], [])
    with pytest.raises(ValueError):
        evaluate_hand([C("A", "S")], [0, 0])


def test_face_down_hand_cards_are_excluded_from_best_plays_and_held_steel() -> None:
    visible = [
        C("A", "S"),
        C("K", "S"),
        C("Q", "S"),
        C("J", "S"),
        C("T", "S"),
    ]
    hidden = [
        C(
            "A",
            "S",
            enhancement="Glass",
            edition="Polychrome",
            seal="Red",
            face_down=True,
        ),
        C("9", "S", enhancement="Steel", seal="Red", face_down=True),
        C("8", "C", enhancement="Stone", face_down=True),
    ]
    baseline = best_plays(visible, need=10)
    mixed = best_plays(visible + hidden, need=10)
    assert mixed == baseline
    assert all(index < len(visible) for play in mixed for index in play.indices)

    pair = [C("9", "S"), C("9", "H")]
    hidden_steel = [C("9", "C", enhancement="Steel", seal="Red", face_down=True)]
    assert best_plays(pair + hidden_steel, need=10) == best_plays(pair, need=10)
    pair_play = next(p for p in best_plays(pair + hidden_steel) if p.hand == "Pair")
    # 暗面钢铁牌既不能计入留手 ×1.5，也不能按已知点数参与任何牌型。
    assert pair_play.est == 56
    assert evaluate_hand(pair + hidden_steel, [0, 1]) == evaluate_hand(pair, [0, 1])
    assert best_plays(hidden, need=10, boss_name="The Psychic") == []
    for play in mixed:
        assert set(play.indices) <= set(range(len(visible)))


def test_parse_card_and_evaluate_hand_never_expose_face_down_identity() -> None:
    raw_hidden = {
        "key": "S_A",
        "value": {"rank": "Ace", "suit": "Spades", "effect": "Glass Card"},
        "modifier": {
            "enhancement": "Glass Card",
            "edition": "Polychrome",
            "seal": "Red Seal",
        },
        "state": {"hidden": True, "debuff": True},
    }
    parsed = parse_card(raw_hidden, 4)
    assert parsed == hand_eval.PlayCard(
        index=4,
        rank=None,
        suit=None,
        face_down=True,
    )
    direct = parse_card(
        C(
            "A",
            "H",
            enhancement="Glass",
            edition="Polychrome",
            seal="Red",
            face_down=True,
        ),
        2,
    )
    assert direct.rank is None and direct.suit is None
    assert (direct.enhancement, direct.edition, direct.seal) == ("", "", "")
    assert direct.face_down is True and direct.debuff is False

    as_play_card = parse_card(
        hand_eval.PlayCard(
            index=1,
            rank="K",
            suit="H",
            enhancement="STEEL",
            edition="POLYCHROME",
            seal="RED",
            face_down=True,
        )
    )
    assert as_play_card.rank is None and as_play_card.enhancement == ""
    assert as_play_card.face_down is True

    with pytest.raises(ValueError, match="背面朝上"):
        evaluate_hand([C("9", "S", face_down=True)], [0])
    with pytest.raises(ValueError, match="背面朝上"):
        evaluate_hand([C("9", "S"), C("9", "H", face_down=True)], [0, 1])


def test_face_down_jokers_do_not_affect_estimation() -> None:
    pair = [C("5", "S"), C("5", "H")]
    plain = evaluate_hand(pair, [0, 1])
    visible_xmult = J("j_cavendish", "×3 Mult")
    boosted = evaluate_hand(pair, [0, 1], jokers=[visible_xmult])
    assert boosted.est == plain.est * 3

    hidden_joker = {
        "key": "j_cavendish",
        "value": {"effect": "×3 Mult"},
        "state": {"hidden": True, "debuff": False},
        "modifier": {"edition": "Polychrome"},
    }
    hidden = evaluate_hand(pair, [0, 1], jokers=[hidden_joker])
    hidden_flag = evaluate_hand(
        pair, [0, 1], jokers=[{"key": "j_abstract", "face_down": True, "effect": "+9 Mult"}]
    )
    assert hidden == plain
    assert hidden_flag == plain
    assert best_plays(pair + [C("A", "S", face_down=True)], jokers=[hidden_joker]) == best_plays(
        pair, jokers=[]
    )


@pytest.mark.parametrize(
    ("effect", "key", "expected"),
    [
        ("（当前为+50筹码）", "j_bull", (50.0, 0.0, None)),
        ("（当前为+12倍率）", "j_joker", (0.0, 12.0, None)),
        ("（当前为×2.5倍率）", "j_cavendish", (0.0, 0.0, 2.5)),
        ("（当前为X2.5倍率）", "j_cavendish", (0.0, 0.0, 2.5)),
        ("(+50 Chips)", "j_bull", (50.0, 0.0, None)),
        ("(+12 Mult)", "j_joker", (0.0, 12.0, None)),
        ("(+12倍率)", "j_joker", (0.0, 12.0, None)),
        ("（当前为+1）", "j_joker", (0.0, 1.0, None)),
        (
            "每张打出的牌提供 +1 倍率（当前为+1）",
            "j_unknown",
            (0.0, 1.0, None),
        ),
        ("（当前为0）", "j_drivers_license", (0.0, 0.0, None)),
        ("（当前为 5/16）", "j_drivers_license", (0.0, 0.0, None)),
        (
            "如果牌组中至少有16张增强牌，X3倍率（当前为 5/16）",
            "j_drivers_license",
            (0.0, 0.0, None),
        ),
        (
            "X3 Mult if you have at least 16 Enhanced cards (Currently 5/16)",
            "j_drivers_license",
            (0.0, 0.0, None),
        ),
        (
            "如果牌组中至少有16张增强牌，X3倍率（当前为 16/16）",
            "j_drivers_license",
            (0.0, 0.0, 3.0),
        ),
    ],
)
def test_parse_effect_bonus_supports_chinese_english_and_guard(
    effect: str,
    key: str,
    expected: tuple[float, float, float | None],
) -> None:
    assert hand_eval._parse_effect_bonus(effect, key=key) == expected


def test_chinese_bull_erosion_and_drivers_license_evaluation() -> None:
    hand = [C("9", "S")]
    bull = evaluate_hand(
        hand,
        [0],
        jokers=[
            J(
                "j_bull",
                "每持有 $1 获得 +2筹码（当前为+60筹码）",
            )
        ],
    )
    erosion = evaluate_hand(
        hand,
        [0],
        jokers=[
            J(
                "j_erosion",
                "牌组每少一张牌 +4倍率（当前为+12倍率）",
            )
        ],
    )
    assert bull.est == 14 + 60
    assert erosion.est == 14 * (1 + 12)

    for effect in (
        "如果牌组中至少有16张增强牌，X3倍率（当前为0）",
        "如果牌组中至少有16张增强牌，X3倍率（当前为 5/16）",
    ):
        license_eval = evaluate_hand(
            hand,
            [0],
            jokers=[J("j_drivers_license", effect)],
        )
        assert license_eval.est == 14


def test_joker_edition_scoring_and_skips_hidden_or_debuffed_jokers() -> None:
    hand = [C("9", "S")]
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_joker", "+4 Mult", edition="Foil")],
        ).est
        == (14 + 50) * 5
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_joker", "+4 Mult", edition="Holographic")],
        ).est
        == 14 * (1 + 4 + 10)
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_joker", "+4 Mult", edition="Polychrome")],
        ).est
        == int(round(14 * (1 + 4) * 1.5))
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[
                J(
                    "j_joker",
                    "+4 Mult",
                    debuff=True,
                    edition="Polychrome",
                )
            ],
        ).est
        == 14
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[
                J(
                    "j_joker",
                    "+4 Mult",
                    face_down=True,
                    edition="Polychrome",
                )
            ],
        ).est
        == 14
    )


def test_contains_main_jokers_and_blue_joker_fallback() -> None:
    pair_fives = [C("5", "S"), C("5", "H")]
    assert (
        evaluate_hand(pair_fives, [0, 1], jokers=[J("j_jolly", "")]).est
        == 20 * (2 + 8)
    )
    full_house = [
        C("K", "S"),
        C("K", "H"),
        C("K", "C"),
        C("9", "D"),
        C("9", "S"),
    ]
    plain_fh = evaluate_hand(full_house, [0, 1, 2, 3, 4]).est
    assert plain_fh == 88 * 4
    # Full House 包含 Two Pair 与 Three of a Kind，但不包含 Four of a Kind。
    assert (
        evaluate_hand(
            full_house, [0, 1, 2, 3, 4], jokers=[J("j_mad", "")]
        ).est
        == 88 * (4 + 10)
    )
    assert (
        evaluate_hand(
            full_house, [0, 1, 2, 3, 4], jokers=[J("j_clever", "")]
        ).est
        == (88 + 80) * 4
    )
    assert (
        evaluate_hand(
            full_house, [0, 1, 2, 3, 4], jokers=[J("j_family", "")]
        ).est
        == plain_fh
    )
    hand = [C("9", "S")]
    assert evaluate_hand(hand, [0], jokers=[J("j_half", "")]).est == 14 * 21
    assert (
        evaluate_hand(
            hand, [0], jokers=[J("j_banner", "")], discards_left=5
        ).est
        == 14 + 150
    )
    assert (
        evaluate_hand(
            hand, [0], jokers=[J("j_mystic_summit", "")], discards_left=0
        ).est
        == 14 * 16
    )
    assert (
        evaluate_hand(
            hand, [0], jokers=[J("j_mystic_summit", "")], discards_left=1
        ).est
        == 14
    )
    assert (
        evaluate_hand(
            hand, [0], jokers=[J("j_acrobat", "")], hands_left=1
        ).est
        == 14 * 3
    )
    assert (
        evaluate_hand(
            hand, [0], jokers=[J("j_acrobat", "")], hands_left=2
        ).est
        == 14
    )
    assert (
        evaluate_hand(hand, [0], jokers=[J("j_stuntman", "")]).est
        == 14 + 250
    )
    assert (
        evaluate_hand(hand, [0], jokers=[J("j_gros_michel", "")]).est
        == 14 * 16
    )

    # Baseball 只统计场上其他非 debuff / 非暗面 Uncommon 小丑。
    baseball = evaluate_hand(
        hand,
        [0],
        jokers=[J("j_baseball", ""), J("j_steel_joker", "")],
    )
    assert baseball.est == int(round(14 * 1.5))
    hidden_uncommon = evaluate_hand(
        hand,
        [0],
        jokers=[
            J("j_baseball", ""),
            J("j_steel_joker", "", debuff=True),
        ],
    )
    assert hidden_uncommon.est == 14

    # Blackboard：所有留手牌为黑桃/梅花/万能牌时 ×3。
    blackboard_hand = [
        C("5", "S"),
        C("5", "H"),
        C("7", "S"),
        C("9", "C"),
    ]
    assert (
        evaluate_hand(
            blackboard_hand, [0, 1], jokers=[J("j_blackboard", "")]
        ).est
        == 20 * 2 * 3
    )
    blackboard_hand[3] = C("9", "H")
    assert (
        evaluate_hand(
            blackboard_hand, [0, 1], jokers=[J("j_blackboard", "")]
        ).est
        == 20 * 2
    )
    blackboard_hand[3] = C("9", "C", face_down=True)
    assert (
        evaluate_hand(
            blackboard_hand, [0, 1], jokers=[J("j_blackboard", "")]
        ).est
        == 20 * 2
    )

    # Blue Joker：effect 已给当前筹码时不叠加 deck_size；否则用 deck_size*2。
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_blue_joker", "")],
            deck_size=40,
        ).est
        == 14 + 80
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_blue_joker", "+88 Chips")],
            deck_size=40,
        ).est
        == 14 + 88
    )


def test_retriggers_splash_and_per_card_jokers() -> None:
    single_three = evaluate_hand(
        [C("3", "S")],
        [0],
        jokers=[J("j_hanging_chad", ""), J("j_hack", "")],
    )
    assert single_three.est == 5 + 3 * 4

    single_king = evaluate_hand(
        [C("K", "S")], [0], jokers=[J("j_sock_and_buskin", "")]
    )
    assert single_king.est == 5 + 10 * 2

    assert (
        evaluate_hand(
            [C("9", "S")],
            [0],
            jokers=[J("j_dusk", "")],
            hands_left=1,
        ).est
        == 5 + 9 * 2
    )
    assert (
        evaluate_hand(
            [C("9", "S")], [0], jokers=[J("j_selzer", "")]
        ).est
        == 5 + 9 * 2
    )

    pair_with_kicker = [C("9", "S"), C("9", "H"), C("K", "C")]
    assert evaluate_hand(pair_with_kicker, [0, 1, 2]).est == 28 * 2
    assert (
        evaluate_hand(
            pair_with_kicker,
            [0, 1, 2],
            jokers=[J("j_splash", "")],
        ).est
        == 38 * 2
    )

    wild = evaluate_hand(
        [C("9", "S", enhancement="WILD")],
        [0],
        jokers=[
            J("j_greedy_joker", ""),
            J("j_lusty_joker", ""),
            J("j_wrathful_joker", ""),
            J("j_gluttenous_joker", ""),
        ],
    )
    assert wild.est == 14 * (1 + 12)

    def check(card: dict[str, Any], joker_key: str, expected: int) -> None:
        result = evaluate_hand(
            [card], [0], jokers=[J(joker_key, "")]
        )
        assert result.est == expected

    for card, joker_key, expected in [
        (C("9", "S"), "j_arrowhead", 64),
        (C("9", "C"), "j_onyx_agate", 112),
        (C("K", "S"), "j_scary_face", 45),
        (C("K", "S"), "j_smiley", 90),
        (C("K", "S"), "j_photograph", 30),
        (C("A", "S"), "j_scholar", 180),
        (C("4", "S"), "j_even_steven", 45),
        (C("3", "S"), "j_odd_todd", 39),
        (C("5", "S"), "j_fibonacci", 90),
        (C("T", "S"), "j_walkie_talkie", 125),
    ]:
        check(card, joker_key, expected)

    pair_kings = [C("K", "S"), C("K", "H")]
    assert (
        evaluate_hand(
            pair_kings,
            [0, 1],
            jokers=[J("j_photograph", "")],
        ).est
        == 30 * 4
    )


def test_held_mime_baron_and_shoot_the_moon() -> None:
    pair = [C("5", "S"), C("5", "H")]
    assert (
        evaluate_hand(
            pair + [C("K", "C")],
            [0, 1],
            jokers=[J("j_baron", "")],
        ).est
        == int(round(20 * 2 * 1.5))
    )
    assert (
        evaluate_hand(
            pair + [C("K", "C")],
            [0, 1],
            jokers=[J("j_baron", ""), J("j_mime", "")],
        ).est
        == int(round(20 * 2 * 1.5 * 1.5))
    )
    assert (
        evaluate_hand(
            pair + [C("Q", "C")],
            [0, 1],
            jokers=[J("j_shoot_the_moon", "")],
        ).est
        == 20 * (2 + 13)
    )
    assert (
        evaluate_hand(
            pair + [C("Q", "C")],
            [0, 1],
            jokers=[J("j_shoot_the_moon", ""), J("j_mime", "")],
        ).est
        == 20 * (2 + 26)
    )
    assert (
        evaluate_hand(
            pair + [C("8", "C", enhancement="STEEL")],
            [0, 1],
            jokers=[J("j_mime", "")],
        ).est
        == int(round(20 * 2 * 1.5 * 1.5))
    )


def test_copy_jokers_chain_and_cycle_protection() -> None:
    hand = [C("9", "S")]
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_blueprint", ""), J("j_hanging_chad", "")],
        ).est
        == 5 + 9 * 5
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_blueprint", ""), J("j_arrowhead", "")],
        ).est
        == 14 + 100
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_joker", "+4 Mult"), J("j_brainstorm", "")],
        ).est
        == 14 * (1 + 8)
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[
                J("j_blueprint", ""),
                J("j_abstract", "+3 Mult for each Joker card (+9 Mult)"),
            ],
        ).est
        == 14 * (1 + 18)
    )
    # 循环复制（Blueprint <-> Brainstorm）必须安全失效而不是无限递归。
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[J("j_blueprint", ""), J("j_brainstorm", "")],
        ).est
        == 14
    )
    # Blueprint 链式复制右侧 Blueprint，最终三张牌都复制同一张小丑。
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[
                J("j_blueprint", ""),
                J("j_blueprint", ""),
                J("j_joker", "+4 Mult"),
            ],
        ).est
        == 14 * (1 + 12)
    )


def test_boss_flint_eye_mouth_and_hand_base_score_priority() -> None:
    pair = [C("5", "S"), C("5", "H")]
    assert evaluate_hand(pair, [0, 1]).est == 40
    assert (
        evaluate_hand(
            pair,
            [0, 1],
            hand_base_scores={"Pair": (100, 5)},
        ).est
        == (100 + 5 + 5) * 5
    )
    assert (
        evaluate_hand(
            pair,
            [0, 1],
            hand_base_scores={"Pair": (0, 0)},
        ).est
        == 40
    )

    assert evaluate_hand(pair, [0, 1], boss_name="The Flint").est == 15
    assert (
        evaluate_hand(
            pair,
            [0, 1],
            boss_name="The Flint",
            hand_base_scores={"Pair": (5, 1)},
        ).est
        == 15
    )
    assert (
        evaluate_hand(
            pair,
            [0, 1],
            boss_name="The Flint",
            hand_base_scores={"Pair": (10, 2)},
        ).est
        == 15
    )

    hand = [C("9", "S")]
    eye_blocked = evaluate_hand(
        hand,
        [0],
        boss_name="The Eye",
        played_this_round={"High Card": 1},
    )
    assert eye_blocked.est == 0 and eye_blocked.clears is False
    assert eye_blocked.note is not None and "The Eye 禁止重复牌型" in eye_blocked.note
    assert (
        evaluate_hand(
            hand,
            [0],
            boss_name="The Eye",
            played_this_round={"Pair": 1},
        ).est
        == 14
    )

    mouth_blocked = evaluate_hand(
        hand,
        [0],
        boss_name="The Mouth",
        played_this_round={"Pair": 1},
    )
    assert mouth_blocked.est == 0 and mouth_blocked.clears is False
    assert (
        mouth_blocked.note is not None
        and "The Mouth 只能打出本回合首个牌型" in mouth_blocked.note
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            boss_name="The Mouth",
            played_this_round={"High Card": 1},
        ).est
        == 14
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            boss_name="The Mouth",
            played_this_round={"Pair": 0},
        ).est
        == 14
    )


def test_highlighted_cards_forced_into_best_plays() -> None:
    hand = [
        C("K", "H"),
        C("Q", "S"),
        C("7", "C", highlighted=True),
        C("2", "D"),
    ]
    plays = best_plays(hand, need=10)
    assert plays
    assert all(2 in play.indices for play in plays)
    assert all(
        play.est >= 0 for play in plays
    )

    hidden_forced = [
        C("9", "S"),
        C("A", "S", face_down=True, highlighted=True),
    ]
    assert best_plays(hidden_forced, need=10) == []


def test_reorder_hint_note_for_hanging_chad_and_photograph() -> None:
    chad_hand = [
        C("9", "S"),
        C("9", "H"),
        C("K", "C", enhancement="BONUS"),
        C("K", "D"),
    ]
    plays = best_plays(chad_hand, jokers=[J("j_hanging_chad", "")])
    two_pair = next(play for play in plays if play.hand == "Two Pair")
    assert two_pair.est == 212
    assert two_pair.note is not None
    assert "把 [2] 放最左估分可达 ~336" in two_pair.note

    photo_hand = [C("K", "S"), C("K", "H", enhancement="MULT")]
    photo_plays = best_plays(
        photo_hand, jokers=[J("j_photograph", "")]
    )
    pair_play = next(play for play in photo_plays if play.hand == "Pair")
    assert pair_play.est == 240
    assert pair_play.note is not None
    assert "把 [1] 放最左估分可达 ~360" in pair_play.note


def test_real_snapshot_ante1_plasma_flush() -> None:
    hand = [
        C("K", "H"),
        C("Q", "H"),
        C("T", "H"),
        C("9", "H"),
        C("6", "H"),
    ]
    result = evaluate_hand(hand, [0, 1, 2, 3, 4], deck="PLASMA", need=300)
    assert result.hand == "Flush"
    assert result.est == 1764
    assert result.clears is True

    plays = best_plays(hand, deck="PLASMA", need=300)
    flush_play = next(play for play in plays if play.hand == "Flush")
    assert flush_play.est == 1764
    assert flush_play.clears is True


def test_real_snapshot_ante2_goad_plasma_two_pair() -> None:
    hand = [
        C("8", "S", debuff=True),
        C("8", "H"),
        C("6", "C"),
        C("6", "D"),
    ]
    jokers = [J("j_clever", "Two Pair gives +80 Chips")]
    result = evaluate_hand(
        hand,
        [0, 1, 2, 3],
        jokers=jokers,
        hand_levels={"Two Pair": 2},
        need=1800,
        boss_name="The Goad",
        deck="PLASMA",
    )
    assert result.hand == "Two Pair"
    assert result.est == 5041
    assert result.clears is True


def _fish_jokers() -> list[dict[str, Any]]:
    return [
        J("j_clever", "Two Pair gives +80 Chips"),
        J("j_banner", "+30 Chips for each remaining discard"),
        J("j_hanging_chad", "Retrigger first played card used in scoring"),
        J("j_splash", "Every played card counts in scoring"),
        J("j_bull", "每持有 $1 获得 +2筹码（当前为+60筹码）"),
    ]


def test_real_snapshot_ante7_fish_plasma_two_pair_beats_pair() -> None:
    hand = [
        C("7", "C", enhancement="BONUS", seal="RED"),
        C("7", "C"),
        C("T", "S"),
        C("T", "S"),
    ]
    result = evaluate_hand(
        hand,
        [0, 1, 2, 3],
        jokers=_fish_jokers(),
        hand_levels={"Two Pair": 4},
        need=60000,
        boss_name="The Fish",
        deck="PLASMA",
        discards_left=5,
    )
    assert result.hand == "Two Pair"
    assert result.est == 75625
    assert result.clears is True

    plays = best_plays(
        hand,
        jokers=_fish_jokers(),
        hand_levels={"Two Pair": 4},
        need=60000,
        boss_name="The Fish",
        deck="PLASMA",
        discards_left=5,
    )
    hands = [play.hand for play in plays]
    assert "Two Pair" in hands and "Pair" in hands
    assert hands.index("Two Pair") < hands.index("Pair")
    assert plays[0].hand == "Two Pair" and plays[0].est == 75625


def test_real_snapshot_ante7_fish_plasma_full_house() -> None:
    hand = [
        C("K", "C"),
        C("K", "H", enhancement="MULT"),
        C("9", "S", enhancement="MULT"),
        C("9", "C", enhancement="MULT"),
        C("9", "D"),
    ]
    result = evaluate_hand(
        hand,
        [0, 1, 2, 3, 4],
        jokers=_fish_jokers(),
        hand_levels={"Full House": 5},
        need=60000,
        boss_name="The Fish",
        deck="PLASMA",
        discards_left=5,
    )
    assert result.hand == "Full House"
    assert result.est == 67600
    assert result.clears is True


def test_real_snapshot_ante8_blueprint_arrowhead_half_wrathful_plasma() -> None:
    hand = [C("8", "S"), C("8", "S")]
    jokers = [
        J("j_blueprint", "Copies Joker to the right"),
        J("j_arrowhead", "+50 Chips for each Spade card scored"),
        J("j_half", "+20 Mult if played hand contains 3 or fewer cards"),
        J(
            "j_wrathful_joker",
            "Played cards with Spade suit give +3 Mult when scored",
        ),
    ]
    result = evaluate_hand(
        hand,
        [0, 1],
        jokers=jokers,
        deck="PLASMA",
        need=1,
    )
    # Pair Lv1 (10,2) + 两张 8S 的筹码 16 = 26；
    # 两张 8S 各触发两次 Arrowhead = +200 筹码，各触发一次 Wrathful = +6 倍率，
    # 再加 Half +20 倍率；Plasma floor((226+28)/2)=127，127²=16129。
    assert result.est == 16129
    assert result.clears is True
