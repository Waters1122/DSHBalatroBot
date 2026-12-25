"""hand_eval.py 的牌型识别、保守估分、候选排序与牌堆摘要测试。"""

from __future__ import annotations

import math
import time
from typing import Any

import pytest

import hand_eval
from hand_eval import (
    BestPlay,
    DrawHint,
    HandEvaluation,
    best_plays,
    build_deck_summary,
    classify_hand,
    compute_draw_hints,
    compute_power_hint,
    evaluate_hand,
    parse_card,
    unmodeled_scoring_jokers,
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
    name: str | None = None,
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
    if name is not None:
        data["name"] = name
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


def test_best_plays_keeps_no_glass_full_house_safety_candidate() -> None:
    hand = [
        C("A", "C", enhancement="GLASS"),
        C("A", "D"),
        C("K", "H"),
        C("K", "C"),
        C("K", "D"),
        C("T", "C"),
        C("T", "D"),
        C("3", "H"),
        C("2", "D"),
    ]
    jokers = [
        J("j_gluttenous_joker", "打出的 梅花花色牌 在计分时给予+3倍率"),
        J("j_smiley", "打出的人头牌 在计分时 给予+5倍率"),
        J("j_juggler", "手牌上限+1"),
        J("j_blueprint", "复制 右侧小丑牌的能力"),
        J("j_trio", "如果打出的牌中 包含三条 X3倍率"),
    ]
    plays = best_plays(
        hand,
        jokers=jokers,
        need=20000,
        hand_levels={"Full House": 3},
        deck="PLASMA",
    )
    assert len(plays) <= 4
    full_houses = [play for play in plays if play.hand == "Full House"]
    assert len(full_houses) == 2
    non_glass = next(
        play
        for play in full_houses
        if play.indices == (2, 3, 4, 5, 6)
    )
    glass = next(
        play
        for play in full_houses
        if play.indices == (0, 1, 2, 3, 4)
    )
    assert non_glass.est == 40000 and non_glass.clears is True
    assert glass.est == 56169 and glass.clears is True
    assert glass.note is not None and "玻璃" in glass.note
    assert non_glass.note is None
    assert evaluate_hand(
        hand,
        non_glass.indices,
        jokers=jokers,
        hand_levels={"Full House": 3},
        deck="PLASMA",
    ).glass_used == 0
    assert evaluate_hand(
        hand,
        glass.indices,
        jokers=jokers,
        hand_levels={"Full House": 3},
        deck="PLASMA",
    ).glass_used == 1
    assert plays.index(non_glass) < plays.index(glass)

    # 无玻璃版低于含玻璃最优候选 50% 且不能过关时不额外保留。
    plain_hand = [
        C("A", "S", enhancement="GLASS"),
        C("A", "H"),
        C("K", "S"),
        C("K", "H"),
        C("K", "C"),
        C("T", "S"),
        C("T", "H"),
    ]
    low_need_plays = best_plays(plain_hand, need=1000)
    assert any(
        play.hand == "Full House"
        and evaluate_hand(plain_hand, play.indices).glass_used == 1
        for play in low_need_plays
    )
    assert all(
        not (
            play.hand == "Full House"
            and evaluate_hand(plain_hand, play.indices).glass_used == 0
        )
        for play in low_need_plays
    )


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
        ("+60筹码 每次出牌后 -5筹码", "j_ice_cream", (60.0, 0.0, None)),
        (
            "+100 Chips, -5 Chips for every hand played",
            "j_ice_cream",
            (100.0, 0.0, None),
        ),
        ("+20倍率 每回合结束时 -4倍率", "j_popcorn", (0.0, 20.0, None)),
        (
            "+20 Mult, -4 Mult per round played",
            "j_popcorn",
            (0.0, 20.0, None),
        ),
        (
            "X2倍率 每弃掉1张牌失去X0.01倍率",
            "j_ramen",
            (0.0, 0.0, 2.0),
        ),
        (
            "X2 Mult, loses X0.01 Mult per card discarded",
            "j_ramen",
            (0.0, 0.0, 2.0),
        ),
        (
            "如果打出的牌中包含同花 +80筹码",
            "j_crafty",
            (0.0, 0.0, None),
        ),
        ("每拥有$5 +2倍率", "j_bootstraps", (0.0, 0.0, None)),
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


def test_decay_jokers_model_and_plasma_estimation() -> None:
    hand = [C("9", "S")]
    ice = J(
        "j_ice_cream",
        "+60筹码 每次出牌后 -5筹码",
        name="Ice Cream",
    )
    popcorn = J(
        "j_popcorn",
        "+20倍率 每回合结束时 -4倍率",
        name="Popcorn",
    )
    bootstrap = J(
        "j_bootstraps",
        "每拥有$5 +2倍率 （当前为+14倍率）",
        name="Bootstraps",
    )
    combined = evaluate_hand(
        hand,
        [0],
        jokers=[ice, popcorn, bootstrap],
        deck="PLASMA",
        need=3000,
    )
    # 单张 9 高牌：14 筹码 × 1 倍率；Ice Cream +60 筹码，
    # Popcorn +20 倍率，Bootstraps 当前 +14 倍率；等离子 (74+35)//2=54。
    assert combined.est == 54 * 54 == 2916
    assert combined.calc == "74C×35M→等离子"
    assert combined.clears is False
    assert unmodeled_scoring_jokers([ice, popcorn, bootstrap]) == []

    ice_en = J(
        "j_ice_cream",
        "+100 Chips, -5 Chips for every hand played",
        name="Ice Cream",
    )
    popcorn_en = J(
        "j_popcorn",
        "+20 Mult, -4 Mult per round played",
        name="Popcorn",
    )
    ramen_zh = J(
        "j_ramen",
        "X2倍率 每弃掉1张牌失去X0.01倍率",
        name="Ramen",
    )
    ramen_en = J(
        "j_ramen",
        "X2 Mult, loses X0.01 Mult per card discarded",
        name="Ramen",
    )
    assert unmodeled_scoring_jokers(
        [ice_en, popcorn_en, ramen_zh, ramen_en]
    ) == []
    assert (
        evaluate_hand(hand, [0], jokers=[ice_en]).est
        == 14 + 100
    )
    assert (
        evaluate_hand(hand, [0], jokers=[popcorn_en]).est
        == 14 * (1 + 20)
    )
    assert evaluate_hand(hand, [0], jokers=[ramen_zh]).est == 14 * 2
    assert evaluate_hand(hand, [0], jokers=[ramen_en]).est == 14 * 2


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
    assert "传 move_first=2 放最左估分可达 ~336" in two_pair.note

    photo_hand = [C("K", "S"), C("K", "H", enhancement="MULT")]
    photo_plays = best_plays(
        photo_hand, jokers=[J("j_photograph", "")]
    )
    pair_play = next(play for play in photo_plays if play.hand == "Pair")
    assert pair_play.est == 240
    assert pair_play.note is not None
    assert "传 move_first=1 放最左估分可达 ~360" in pair_play.note


def test_joker_reorder_note_blueprint_brainstorm_fairness_and_performance() -> None:
    jokers = [
        J("j_smiley", "打出的人头牌 在计分时 给予+5倍率"),
        J(
            "j_lusty_joker",
            "打出的 红桃花色牌 在计分时给予+3倍率",
            edition="HOLO",
        ),
        J("j_photograph", "打出的第一张人头牌 在计分时 会给予X2倍率"),
        J("j_blueprint", "复制 右侧小丑牌的能力"),
        J("j_trio", "如果打出的牌中 包含三条 X3倍率"),
    ]
    straight = [
        C("J", "S"),
        C("T", "C"),
        C("9", "D"),
        C("8", "C"),
        C("7", "C"),
    ]
    evaluation = evaluate_hand(
        straight,
        [0, 1, 2, 3, 4],
        jokers=jokers,
        deck="PLASMA",
    )
    assert evaluation.hand == "Straight"
    assert evaluation.est == 2601
    assert evaluation.clears is False
    assert evaluation.note is not None
    assert (
        "先 reorder_jokers(order=[0, 1, 3, 2, 4]) 估分可达 ~3600"
        in evaluation.note
    )
    assert "可过关" not in evaluation.note

    need_evaluation = evaluate_hand(
        straight,
        [0, 1, 2, 3, 4],
        jokers=jokers,
        deck="PLASMA",
        need=3000,
    )
    assert need_evaluation.est == 2601 and need_evaluation.clears is False
    assert need_evaluation.note is not None
    assert "估分可达 ~3600，可过关" in need_evaluation.note

    plays = best_plays(straight, jokers=jokers, deck="PLASMA")
    straight_play = next(play for play in plays if play.hand == "Straight")
    assert straight_play.est == 2601
    assert straight_play.note is not None
    assert "先 reorder_jokers(order=[0, 1, 3, 2, 4])" in straight_play.note
    assert "~3600" in straight_play.note

    # 44477 葫芦当前已在 The Trio 左侧最优，不应报多余的小丑换位提示。
    full_house = [
        C("4", "S"),
        C("4", "H"),
        C("4", "C"),
        C("7", "D"),
        C("7", "S"),
    ]
    full_house_evaluation = evaluate_hand(
        full_house,
        [0, 1, 2, 3, 4],
        jokers=jokers,
        deck="PLASMA",
    )
    assert full_house_evaluation.hand == "Full House"
    assert full_house_evaluation.est == 11881
    assert "reorder_jokers" not in (full_house_evaluation.note or "")
    full_house_play = next(
        play
        for play in best_plays(
            full_house,
            jokers=jokers,
            deck="PLASMA",
        )
        if play.hand == "Full House"
    )
    assert "reorder_jokers" not in (full_house_play.note or "")

    # Brainstorm：把 The Trio 移到 [0]，让 Brainstorm 复制它。
    brainstorm_jokers = [
        J("j_smiley", "打出的人头牌 在计分时 给予+5倍率"),
        J("j_brainstorm", "复制 最左侧小丑牌的能力"),
        J("j_trio", "如果打出的牌中 包含三条 X3倍率"),
    ]
    brainstorm_evaluation = evaluate_hand(
        full_house,
        [0, 1, 2, 3, 4],
        jokers=brainstorm_jokers,
        deck="PLASMA",
    )
    assert brainstorm_evaluation.est == 1521
    assert brainstorm_evaluation.note is not None
    assert (
        "先 reorder_jokers(order=[2, 0, 1]) 估分可达 ~2601"
        in brainstorm_evaluation.note
    )

    # 公平模式：只要场上存在翻面小丑，就不尝试利用复制关系换位。
    for hidden_jokers in (
        jokers + [J("j_unknown", face_down=True)],
        jokers[:-1] + [J("j_trio", face_down=True)],
    ):
        hidden_evaluation = evaluate_hand(
            straight,
            [0, 1, 2, 3, 4],
            jokers=hidden_jokers,
            deck="PLASMA",
        )
        assert hidden_evaluation.est == 2601
        assert "reorder_jokers" not in (hidden_evaluation.note or "")
        hidden_plays = best_plays(
            straight,
            jokers=hidden_jokers,
            deck="PLASMA",
        )
        assert all(
            "reorder_jokers" not in (play.note or "")
            for play in hidden_plays
        )

    for _ in range(10):
        best_plays(straight, jokers=jokers, deck="PLASMA")
    start = time.perf_counter()
    for _ in range(100):
        best_plays(straight, jokers=jokers, deck="PLASMA")
    average = (time.perf_counter() - start) / 100
    assert average < 0.002, f"best_plays 单次耗时 {average * 1000:.3f}ms"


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


def _bc67392b_jokers() -> list[dict[str, Any]]:
    return [
        J(
            "j_jolly",
            "如果打出的牌中 包含对子 +8倍率",
            edition="FOIL",
        ),
        J("j_four_fingers", "所有同花和 顺子都可以 由4张牌组成"),
        J("j_wrathful_joker", "打出的 黑桃花色牌 在计分时给予+3倍率"),
        J("j_riff_raff", "在选择盲注时 生成2张普通小丑牌 （必须有空间）"),
        J("j_hallucination", "打开任一补充包时 有1/2几率 生成一张塔罗牌 （必须有空位）"),
    ]


def test_real_snapshot_bc67392b_four_fingers_jolly_plasma() -> None:
    hand = [
        C("A", "H"),
        C("A", "C"),
        C("T", "H"),
        C("6", "H"),
        C("5", "H"),
    ]
    jokers = _bc67392b_jokers()
    result = evaluate_hand(
        hand,
        [0, 1, 2, 3, 4],
        jokers=jokers,
        deck="PLASMA",
        need=8000,
        boss_name="The Fish",
    )
    # 四指只让 4 张红桃计分（梅花 A 不计筹码），但整手牌仍包含对子，
    # 因此 Jolly +8 与 Foil +50 均生效：67+50=117 筹码，4+8=12 倍率，
    # 等离子 floor((117+12)/2)=64，64²=4096。
    assert result.hand == "Flush"
    assert result.est == 4096
    assert result.calc == "117C×12M→等离子"
    assert result.clears is False
    assert unmodeled_scoring_jokers(jokers) == []


def test_real_snapshot_bc67392b_four_fingers_straight_best_plays() -> None:
    hand = [
        C("A", "S"),
        C("Q", "H"),
        C("8", "C"),
        C("7", "S"),
        C("6", "D"),
        C("5", "S"),
        C("5", "D"),
        C("2", "D"),
    ]
    jokers = _bc67392b_jokers()
    plays = best_plays(
        hand,
        jokers=jokers,
        hand_levels={"Straight": 2},
        need=2431,
        deck="PLASMA",
    )
    straight = next(play for play in plays if play.hand == "Straight")
    assert straight.indices == (2, 3, 4, 5, 6)
    assert straight.est == 6561
    assert straight.calc == "141C×21M→等离子"
    assert straight.clears is True
    assert plays[0] == straight

    detail = evaluate_hand(
        hand,
        [2, 3, 4, 5, 6],
        jokers=jokers,
        hand_levels={"Straight": 2},
        need=2431,
        deck="PLASMA",
    )
    assert (detail.hand, detail.est, detail.clears) == (
        "Straight",
        6561,
        True,
    )
    assert detail.calc == "141C×21M→等离子"
    assert unmodeled_scoring_jokers(jokers) == []


def test_real_snapshot_bc67392b_ancient_abstract_plasma() -> None:
    hand = [
        C("Q", "S"),
        C("J", "S"),
        C("J", "H"),
        C("T", "H"),
        C("9", "C"),
        C("5", "H"),
        C("4", "H"),
        C("4", "C"),
    ]
    jokers = [
        J(
            "j_jolly",
            "如果打出的牌中 包含对子 +8倍率",
            edition="FOIL",
        ),
        J("j_four_fingers", "所有同花和 顺子都可以 由4张牌组成"),
        J("j_wrathful_joker", "打出的 黑桃花色牌 在计分时给予+3倍率"),
        J(
            "j_abstract",
            "每有一张小丑牌 +3倍率 （当前为+15倍率）",
        ),
        J(
            "j_ancient",
            "打出的红桃牌 在计分时 会给予X1.5倍率 回合结束时改变需求花色",
        ),
    ]
    result = evaluate_hand(
        hand,
        [0, 1, 2, 3, 4],
        jokers=jokers,
        hand_levels={"Straight": 4},
        deck="PLASMA",
        need=22000,
    )
    # Straight Lv4 = 120C×13M；9/T/J/J/Q 全 5 张计分 = +49C；
    # 两张黑桃各 +3M、两张红桃各 ×1.5、Jolly 含对子 +8M、Abstract +15M、
    # Jolly Foil +50C：219C×65.75M，等离子 floor((219+65.75)/2)=142，142²=20164。
    assert result.hand == "Straight"
    assert result.est == 20164
    assert result.calc == "219C×65.75M→等离子"
    assert result.clears is False
    assert unmodeled_scoring_jokers(jokers) == []


def test_four_fingers_flush_and_straight_scoring_masks() -> None:
    four = J("j_four_fingers")
    flush_kicker = [
        C("A", "H"),
        C("A", "C"),
        C("T", "H"),
        C("6", "H"),
        C("5", "H"),
    ]
    plain = evaluate_hand(
        flush_kicker, [0, 1, 2, 3, 4], jokers=[four]
    )
    assert plain.hand == "Flush"
    assert plain.est == (35 + 11 + 10 + 6 + 5) * 4 == 268
    assert plain.calc == "67C×4M"
    with_jolly = evaluate_hand(
        flush_kicker,
        [0, 1, 2, 3, 4],
        jokers=[four, J("j_jolly")],
    )
    assert with_jolly.est == 67 * 12 == 804

    four_card_flush = [
        C("A", "H"),
        C("K", "H"),
        C("9", "H"),
        C("4", "H"),
    ]
    flush_eval = evaluate_hand(
        four_card_flush, [0, 1, 2, 3], jokers=[four]
    )
    assert flush_eval.hand == "Flush"
    assert flush_eval.est == (35 + 11 + 10 + 9 + 4) * 4 == 276

    four_card_straight = [
        C("8", "C"),
        C("7", "S"),
        C("6", "D"),
        C("5", "S"),
    ]
    straight_eval = evaluate_hand(
        four_card_straight, [0, 1, 2, 3], jokers=[four]
    )
    assert straight_eval.hand == "Straight"
    assert straight_eval.est == (30 + 8 + 7 + 6 + 5) * 4 == 224

    # 4 张同花与 4 张顺子可以来自不同子集：Straight Flush 计分取两者并集。
    same_five = evaluate_hand(
        [C("5", "H"), C("6", "H"), C("7", "H"), C("8", "H"), C("9", "C")],
        [0, 1, 2, 3, 4],
        jokers=[four],
    )
    assert same_five.hand == "Straight Flush"
    assert same_five.est == (100 + 35) * 8 == 1080

    union_all = evaluate_hand(
        [C("5", "H"), C("6", "H"), C("7", "H"), C("K", "H"), C("8", "C")],
        [0, 1, 2, 3, 4],
        jokers=[four],
    )
    assert union_all.hand == "Straight Flush"
    assert union_all.est == (100 + 5 + 6 + 7 + 10 + 8) * 8 == 1088

    union_four = evaluate_hand(
        [C("5", "H"), C("6", "H"), C("7", "H"), C("8", "H"), C("2", "C")],
        [0, 1, 2, 3, 4],
        jokers=[four],
    )
    assert union_four.hand == "Straight Flush"
    assert union_four.est == (100 + 5 + 6 + 7 + 8) * 8 == 1008


def test_shortcut_supports_gaps_ace_low_high_and_four_fingers() -> None:
    shortcut = J("j_shortcut", "让顺子可以相隔1个点数组成")
    four = J("j_four_fingers")
    gapped = [C("T", "S"), C("8", "H"), C("6", "C"), C("5", "D"), C("3", "S")]
    assert classify_hand(gapped) == "High Card"
    gapped_eval = evaluate_hand(
        gapped, [0, 1, 2, 3, 4], jokers=[shortcut]
    )
    assert gapped_eval.hand == "Straight"
    assert gapped_eval.est == (30 + 10 + 8 + 6 + 5 + 3) * 4 == 248
    assert gapped_eval.calc == "62C×4M"

    ace_low = [C("A", "S"), C("3", "H"), C("5", "C"), C("7", "D"), C("9", "S")]
    assert classify_hand(ace_low, jokers=[shortcut]) == "Straight"
    assert classify_hand(ace_low) == "High Card"

    four_card_ace_high = [C("T", "S"), C("J", "H"), C("Q", "C"), C("A", "D")]
    assert classify_hand(four_card_ace_high, jokers=[four]) == "High Card"
    assert (
        classify_hand(four_card_ace_high, jokers=[four, shortcut])
        == "Straight"
    )
    combined = evaluate_hand(
        four_card_ace_high, [0, 1, 2, 3], jokers=[four, shortcut]
    )
    assert combined.est == (30 + 10 + 10 + 10 + 11) * 4 == 284


def test_smeared_merges_suits_for_flush_and_suit_jokers() -> None:
    smeared = J("j_smeared", "红桃和方片视作同一花色 黑桃和梅花也视作同一花色")
    red_hand = [
        C("A", "H"),
        C("K", "D"),
        C("8", "H"),
        C("4", "D"),
        C("2", "H"),
    ]
    assert classify_hand(red_hand) == "High Card"
    assert classify_hand(red_hand, jokers=[smeared]) == "Flush"
    red_eval = evaluate_hand(red_hand, [0, 1, 2, 3, 4], jokers=[smeared])
    assert red_eval.hand == "Flush"

    suit_cases = [
        ("j_greedy_joker", "H", 56),
        ("j_lusty_joker", "D", 56),
        ("j_wrathful_joker", "C", 56),
        ("j_gluttenous_joker", "S", 56),
        ("j_arrowhead", "C", 64),
        ("j_onyx_agate", "S", 112),
    ]
    for key, suit, expected in suit_cases:
        assert evaluate_hand([C("9", suit)], [0], jokers=[J(key)]).est == 14
        assert (
            evaluate_hand(
                [C("9", suit)], [0], jokers=[smeared, J(key)]
            ).est
            == expected
        )

    blackboard_pair = [
        C("5", "S"),
        C("5", "H"),
        C("7", "S"),
        C("9", "C"),
    ]
    assert (
        evaluate_hand(
            blackboard_pair,
            [0, 1],
            jokers=[smeared, J("j_blackboard")],
        ).est
        == 120
    )
    red_held = [
        C("5", "S"),
        C("5", "H"),
        C("7", "H"),
        C("9", "D"),
    ]
    assert (
        evaluate_hand(
            red_held, [0, 1], jokers=[smeared, J("j_blackboard")]
        ).est
        == 40
    )


def test_ancient_idol_dynamic_targets_copies_and_smeared() -> None:
    ancient_cn = "打出的红桃牌 在计分时 会给予X1.5倍率 回合结束时改变需求花色"
    ancient_en = "Each played card with Heart suit gives X1.5 Mult when scored"
    for effect in (ancient_cn, ancient_en):
        result = evaluate_hand(
            [C("9", "H")], [0], jokers=[J("j_ancient", effect)]
        )
        assert result.est == 21
        assert result.calc == "14C×1.5M"
        copied = evaluate_hand(
            [C("9", "H")],
            [0],
            jokers=[J("j_blueprint"), J("j_ancient", effect)],
        )
        assert copied.est == 32
        assert copied.calc == "14C×2.25M"
        brainstorm = evaluate_hand(
            [C("9", "H")],
            [0],
            jokers=[J("j_ancient", effect), J("j_brainstorm")],
        )
        assert brainstorm.est == 32

    idol_cn = "每张打出的 红桃A 在计分时给予 X2倍率"
    idol_en = "Each played Ace of Hearts gives X2 Mult when scored"
    for effect in (idol_cn, idol_en):
        result = evaluate_hand(
            [C("A", "H")], [0], jokers=[J("j_idol", effect)]
        )
        assert result.est == 32
        assert result.calc == "16C×2M"
        copied = evaluate_hand(
            [C("A", "H")],
            [0],
            jokers=[J("j_blueprint"), J("j_idol", effect)],
        )
        assert copied.est == 64
        assert copied.calc == "16C×4M"

    # 未计分的踢脚红桃 A 不触发 The Idol。
    kicker = evaluate_hand(
        [C("9", "S"), C("9", "H"), C("A", "H")],
        [0, 1, 2],
        jokers=[J("j_idol", idol_cn)],
    )
    assert kicker.est == 56
    assert kicker.calc == "28C×2M"

    smeared = J("j_smeared")
    assert (
        evaluate_hand(
            [C("9", "D")],
            [0],
            jokers=[smeared, J("j_ancient", ancient_cn)],
        ).est
        == 21
    )
    assert (
        evaluate_hand(
            [C("A", "D")],
            [0],
            jokers=[smeared, J("j_idol", idol_cn)],
        ).est
        == 32
    )


def test_card_sharp_uses_played_this_round_and_copy_jokers() -> None:
    sharp = J(
        "j_card_sharp",
        "如果打出的牌型已经在本回合打出过则X3倍率",
    )
    hand = [C("9", "S")]
    assert evaluate_hand(hand, [0], jokers=[sharp]).est == 14
    active = evaluate_hand(
        hand,
        [0],
        jokers=[sharp],
        played_this_round={"High Card": 1},
    )
    assert active.est == 42
    assert active.calc == "14C×3M"
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[sharp],
            played_this_round={"Pair": 1},
        ).est
        == 14
    )
    assert (
        evaluate_hand(
            hand,
            [0],
            jokers=[sharp],
            played_this_round={"High Card": 0},
        ).est
        == 14
    )
    copied = evaluate_hand(
        hand,
        [0],
        jokers=[J("j_blueprint"), sharp],
        played_this_round={"High Card": 1},
    )
    assert copied.est == 126
    assert copied.calc == "14C×9M"


def test_pareidolia_treats_non_stone_cards_as_face_cards() -> None:
    pareidolia = J("j_pareidolia", "所有卡牌均视为人头牌")
    assert (
        evaluate_hand(
            [C("9", "S")],
            [0],
            jokers=[pareidolia, J("j_smiley", "+5 Mult")],
        ).est
        == 84
    )
    assert (
        evaluate_hand(
            [C("9", "S")], [0], jokers=[J("j_smiley", "+5 Mult")]
        ).est
        == 14
    )
    assert (
        evaluate_hand(
            [C("9", "S")],
            [0],
            jokers=[pareidolia, J("j_scary_face", "+30 Chips")],
        ).est
        == 44
    )
    assert (
        evaluate_hand(
            [C("9", "S")],
            [0],
            jokers=[pareidolia, J("j_photograph", "First face ×2")],
        ).est
        == 28
    )
    assert (
        evaluate_hand(
            [C("9", "S")],
            [0],
            jokers=[pareidolia, J("j_sock_and_buskin", "")],
        ).est
        == 23
    )
    assert (
        evaluate_hand(
            [C("9", "S")],
            [0],
            jokers=[J("j_sock_and_buskin", "")],
        ).est
        == 14
    )
    # 石头牌不是人头牌，不触发人脸相关小丑。
    stone = evaluate_hand(
        [C(None, None, enhancement="Stone")],
        [0],
        jokers=[
            pareidolia,
            J("j_scary_face", "+30 Chips"),
            J("j_smiley", "+5 Mult"),
            J("j_photograph", "First face ×2"),
        ],
    )
    assert stone.est == 55
    assert stone.calc == "55C×1M"


def test_raised_fist_held_lowest_ties_debuff_hidden_and_retriggers() -> None:
    pair = [C("5", "S"), C("5", "H")]
    raised = J("j_raised_fist", "将留在手牌中点数最小牌点数的两倍加到倍率上")
    base = evaluate_hand(
        pair + [C("2", "S"), C("3", "C")],
        [0, 1],
        jokers=[raised],
    )
    assert base.est == 20 * (2 + 4) == 120
    assert base.calc == "20C×6M"

    tie_debuffed = evaluate_hand(
        pair + [C("2", "S"), C("2", "H", debuff=True)],
        [0, 1],
        jokers=[raised],
    )
    assert tie_debuffed.est == 40
    tie_debuffed_left = evaluate_hand(
        pair + [C("2", "S", debuff=True), C("2", "H")],
        [0, 1],
        jokers=[raised],
    )
    assert tie_debuffed_left.est == 120

    hidden = evaluate_hand(
        pair + [C("2", "S"), C("A", "C", face_down=True)],
        [0, 1],
        jokers=[raised],
    )
    assert hidden.est == 40

    stone_and_three = evaluate_hand(
        pair + [C(None, None, enhancement="Stone"), C("3", "H")],
        [0, 1],
        jokers=[raised],
    )
    assert stone_and_three.est == 20 * (2 + 6) == 160

    mime_red = evaluate_hand(
        pair + [C("2", "S", seal="RED")],
        [0, 1],
        jokers=[raised, J("j_mime")],
    )
    assert mime_red.est == 20 * (2 + 12) == 280
    assert mime_red.calc == "20C×14M"

    copied = evaluate_hand(
        pair + [C("2", "S")],
        [0, 1],
        jokers=[J("j_blueprint"), raised],
    )
    assert copied.est == 20 * (2 + 8) == 200
    assert copied.calc == "20C×10M"


def test_calc_formats_numbers_and_is_omitted_on_boss_zero() -> None:
    assert evaluate_hand([C("9", "S")], [0]).calc == "14C×1M"
    poly = evaluate_hand([C("9", "S", edition="POLYCHROME")], [0])
    assert poly.est == 21
    assert poly.calc == "14C×1.5M"
    plasma = evaluate_hand(
        [C("K", "H"), C("Q", "H"), C("T", "H"), C("9", "H"), C("6", "H")],
        [0, 1, 2, 3, 4],
        deck="PLASMA",
    )
    assert plasma.est == 1764
    assert plasma.calc == "80C×4M→等离子"

    blocked = evaluate_hand(
        [C("9", "S")],
        [0],
        boss_name="The Eye",
        played_this_round={"High Card": 1},
    )
    assert blocked.est == 0
    assert blocked.calc is None
    assert blocked.note is not None and "The Eye" in blocked.note

    assert hand_eval._format_calc_number(34.5) == "34.5"
    assert hand_eval._format_calc_number(34.50) == "34.5"
    assert hand_eval._format_calc_number(34.556) == "34.56"
    assert hand_eval._format_calc_number(31.0) == "31"


def test_unmodeled_scoring_jokers_filters_and_masks_fairly() -> None:
    non_scoring_keys = [
        "j_riff_raff",
        "j_hallucination",
        "j_burglar",
        "j_golden",
        "j_credit_card",
        "j_egg",
        "j_chaos",
        "j_drunkard",
        "j_juggler",
        "j_troubadour",
        "j_turtle_bean",
        "j_cloud_9",
        "j_rocket",
        "j_satellite",
        "j_to_the_moon",
        "j_delayed_grat",
        "j_business",
        "j_reserved_parking",
        "j_mail",
        "j_trading",
        "j_faceless",
        "j_gift",
        "j_cartomancer",
        "j_astronomer",
        "j_space",
        "j_dna",
        "j_sixth_sense",
        "j_superposition",
        "j_seance",
        "j_8_ball",
        "j_vagabond",
        "j_midas_mask",
        "j_luchador",
        "j_mr_bones",
        "j_diet_cola",
        "j_invisible",
        "j_ring_master",
        "j_certificate",
        "j_burnt",
        "j_perkeo",
        "j_chicot",
        "j_todo_list",
        "j_matador",
        "j_ticket",
        "j_rough_gem",
        "j_oops",
        "j_hiker",
        "j_marble",
        "j_merry_andy",
    ]
    assert unmodeled_scoring_jokers([J(key) for key in non_scoring_keys]) == []

    ancient_cn = "打出的红桃牌 在计分时 会给予X1.5倍率 回合结束时改变需求花色"
    idol_cn = "每张打出的 红桃A 在计分时给予 X2倍率"
    modeled = [
        J("j_jolly", "如果打出的牌中 包含对子 +8倍率"),
        J("j_four_fingers"),
        J("j_shortcut"),
        J("j_smeared"),
        J("j_pareidolia"),
        J("j_raised_fist"),
        J("j_ancient", ancient_cn),
        J("j_idol", idol_cn),
        J("j_card_sharp"),
        J("j_blueprint"),
        J("j_brainstorm"),
        J("j_bull", "每持有 $1 获得 +2筹码（当前为+60筹码）"),
        J("j_erosion", "牌组每少一张牌 +4倍率（当前为+12倍率）"),
        J("j_abstract", "每有一张小丑牌 +3倍率 （当前为+15倍率）"),
        J(
            "j_green_joker",
            "每次出牌，这张小丑牌+1倍率 每次弃牌，这张小丑牌-1倍率 （当前为+9倍）",
        ),
        J("j_ceremonial", "将其售价的两倍 永久添加至这张牌的倍率 （当前为+4倍）"),
        J("j_cavendish", "×3倍率"),
    ]
    assert unmodeled_scoring_jokers(modeled) == []

    unknown = [
        {"key": "j_misprint", "name": "Misprint", "effect": ""},
        J("j_bloodstone", "打出的 红桃牌 在计分时有1/2几率 给予X3倍率"),
        {
            "key": "j_vampire",
            "name": "Vampire",
            "effect": "每打出一张计分的增强卡牌 获得X0.1倍率 （当前为X1.5倍率）",
        },
        {"key": "j_flower_pot", "name": "Flower Pot", "effect": ""},
        {"key": "j_seeing_double", "name": "Seeing Double", "effect": ""},
        {
            "key": "j_hit_the_road",
            "name": "Hit the Road",
            "effect": "本回合中每弃掉一张J获得X0.5倍率（当前为X2倍率）",
        },
        {
            "key": "j_obelisk",
            "name": "Obelisk",
            "effect": "连续打出时获得X0.1倍率（当前为X1.5倍率）",
        },
        {
            "key": "j_campfire",
            "name": "Campfire",
            "effect": "每售出一张牌获得X0.1倍率（当前为X2倍率）",
        },
        {
            "key": "j_loyalty_card",
            "name": "Loyalty Card",
            "effect": "每第7次出牌时给予X4倍率（3/7）",
        },
        {"key": "j_triboulet", "name": "Triboulet", "effect": ""},
        {
            "key": "j_misprint",
            "name": "Hidden Misprint",
            "effect": "随机倍率",
            "face_down": True,
        },
        {
            "key": "j_cavendish",
            "label": "Cavendish",
            "value": {"effect": "×3倍率"},
            "modifier": {},
            "state": {"hidden": True},
        },
        {
            "key": "j_misprint",
            "name": "Debuffed Misprint",
            "effect": "",
            "debuff": True,
        },
    ]
    assert unmodeled_scoring_jokers(unknown) == [
        "Misprint",
        "j_bloodstone",
        "Vampire",
        "Flower Pot",
        "Seeing Double",
        "Hit the Road",
        "Obelisk",
        "Campfire",
        "Loyalty Card",
        "Triboulet",
    ]
    # Driver's License 无论激活（16/16）还是未激活（5/16）都已有确定结论。
    licenses = [
        J(
            "j_drivers_license",
            "如果牌组中至少有16张增强牌，X3倍率（当前为 5/16）",
            name="Driver's License",
        ),
        J(
            "j_drivers_license",
            "如果牌组中至少有16张增强牌，X3倍率（当前为0）",
            name="Driver's License",
        ),
        J(
            "j_drivers_license",
            "如果牌组中至少有16张增强牌，X3倍率（当前为 16/16）",
            name="Driver's License",
        ),
    ]
    assert unmodeled_scoring_jokers(licenses) == []


_ALL_RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]


def _flush_draw_deck() -> list[dict[str, Any]]:
    return (
        [C(rank, "H") for rank in ["2", "3", "5", "6", "7", "9", "T", "J", "Q"]]
        + [C(rank, "S") for rank in _ALL_RANKS]
        + [C(rank, "C") for rank in _ALL_RANKS]
        + [C(rank, "D") for rank in _ALL_RANKS[:5]]
    )


def test_compute_draw_hints_flush_hypergeometric_and_four_fingers() -> None:
    hand = [
        C("A", "H"),
        C("K", "H"),
        C("8", "H"),
        C("4", "H"),
        C("9", "S"),
        C("7", "S"),
        C("6", "C"),
        C("3", "D"),
    ]
    deck = _flush_draw_deck()
    assert len(deck) == 40
    hints = compute_draw_hints(
        hand, deck, discards_left=3, current_best_est=0
    )
    flush = next(hint for hint in hints if hint.target == "Flush(H)")
    assert isinstance(flush, DrawHint)
    assert flush.discard == (4, 5, 6, 7)
    expected_pct = round(
        (1 - math.comb(31, 4) / math.comb(40, 4)) * 100
    )
    assert expected_pct == 66
    assert flush.hit_pct == expected_pct
    assert "红桃" in flush.outs and "9" in flush.outs
    assert flush.est_if_hit > 0

    four_hand = [
        C("A", "H"),
        C("K", "H"),
        C("8", "H"),
        C("9", "S"),
        C("7", "S"),
        C("6", "C"),
        C("3", "D"),
        C("2", "C"),
    ]
    ff_hints = compute_draw_hints(
        four_hand,
        deck,
        jokers=[J("j_four_fingers")],
        discards_left=3,
        current_best_est=0,
    )
    ff_flush = next(
        hint for hint in ff_hints if hint.target == "Flush(H)"
    )
    assert ff_flush.discard == (3, 4, 5, 6, 7)
    expected_ff_pct = round(
        (1 - math.comb(31, 5) / math.comb(40, 5)) * 100
    )
    assert expected_ff_pct == 74
    assert ff_flush.hit_pct == expected_ff_pct
    assert ff_flush.est_if_hit > 0


def test_compute_draw_hints_smeared_flush() -> None:
    hand = [
        C("A", "H"),
        C("K", "D"),
        C("8", "H"),
        C("4", "D"),
        C("9", "S"),
        C("7", "C"),
        C("6", "S"),
        C("3", "C"),
    ]
    deck = (
        [C(rank, "H") for rank in ["2", "3", "5", "6", "7"]]
        + [C(rank, "D") for rank in ["8", "9", "T", "J"]]
        + [C(rank, "S") for rank in _ALL_RANKS]
        + [C(rank, "C") for rank in _ALL_RANKS]
        + [C(rank, "S") for rank in _ALL_RANKS[:5]]
    )
    assert len(deck) == 40
    hints = compute_draw_hints(
        hand,
        deck,
        jokers=[J("j_smeared")],
        discards_left=3,
        current_best_est=0,
    )
    red_flush = next(
        hint for hint in hints if hint.target == "Flush(H/D)"
    )
    assert red_flush.discard == (4, 5, 6, 7)
    assert red_flush.hit_pct == round(
        (1 - math.comb(31, 4) / math.comb(40, 4)) * 100
    )
    assert "红桃/方片" in red_flush.outs
    assert red_flush.est_if_hit > 0


def test_compute_draw_hints_straight_open_ended_four_fingers_shortcut() -> None:
    hand = [
        C("5", "S"),
        C("6", "H"),
        C("7", "C"),
        C("8", "D"),
        C("K", "S"),
        C("A", "H"),
        C("Q", "D"),
        C("K", "C"),
    ]
    deck = (
        [C(rank, suit) for rank in ("4", "9") for suit in "SHCD"]
        + [
            C(rank, suit)
            for rank in _ALL_RANKS
            if rank not in {"4", "9"}
            for suit in "SHCD"
        ][:32]
    )
    assert len(deck) == 40
    hints = compute_draw_hints(
        hand, deck, discards_left=3, current_best_est=0
    )
    straight = next(hint for hint in hints if hint.target == "Straight")
    assert straight.discard == (4, 5, 6, 7)
    expected_pct = round(
        (1 - math.comb(32, 4) / math.comb(40, 4)) * 100
    )
    assert expected_pct == 61
    assert straight.hit_pct == expected_pct
    assert "4/9" in straight.outs and "8" in straight.outs
    assert straight.est_if_hit > 0

    four_hand = [
        C("5", "S"),
        C("6", "H"),
        C("7", "C"),
        C("2", "D"),
        C("2", "C"),
        C("K", "D"),
        C("A", "D"),
        C("T", "D"),
    ]
    ff_hints = compute_draw_hints(
        four_hand,
        deck,
        jokers=[J("j_four_fingers")],
        discards_left=3,
        current_best_est=0,
    )
    ff_straight = next(
        hint for hint in ff_hints if hint.target == "Straight"
    )
    assert ff_straight.discard == (3, 4, 5, 6, 7)
    assert ff_straight.hit_pct == round(
        (1 - math.comb(32, 5) / math.comb(40, 5)) * 100
    )
    assert ff_straight.est_if_hit > 0

    shortcut_hand = [
        C("5", "S"),
        C("7", "H"),
        C("9", "C"),
        C("J", "S"),
        C("5", "H"),
        C("7", "C"),
        C("9", "D"),
        C("J", "D"),
    ]
    shortcut_deck = (
        [C(rank, suit) for rank in ("3", "K") for suit in "SHCD"]
        + [
            C(rank, suit)
            for rank in _ALL_RANKS
            if rank not in {"3", "K"}
            for suit in "SHCD"
        ][:32]
    )
    shortcut_hints = compute_draw_hints(
        shortcut_hand,
        shortcut_deck,
        jokers=[J("j_shortcut")],
        discards_left=3,
        current_best_est=0,
    )
    shortcut_straight = next(
        hint for hint in shortcut_hints if hint.target == "Straight"
    )
    assert shortcut_straight.discard == (4, 5, 6, 7)
    shortcut_pct = round(
        (1 - math.comb(16, 4) / math.comb(40, 4)) * 100
    )
    assert shortcut_pct == 98
    assert shortcut_straight.hit_pct == shortcut_pct
    assert "3/4/6/8/10/Q/K" in shortcut_straight.outs
    assert "24" in shortcut_straight.outs
    assert shortcut_straight.est_if_hit > 0


def test_compute_draw_hints_full_house_and_trips_routes() -> None:
    hand = [
        C("5", "S"),
        C("5", "H"),
        C("K", "C"),
        C("K", "D"),
        C("2", "S"),
        C("3", "H"),
        C("7", "C"),
        C("9", "D"),
    ]
    deck = (
        [C("5", "C"), C("5", "D"), C("K", "S"), C("K", "H")]
        + [
            C(rank, suit)
            for rank in _ALL_RANKS
            if rank not in {"5", "K"}
            for suit in "SHCD"
        ][:36]
    )
    assert len(deck) == 40
    hints = compute_draw_hints(
        hand, deck, discards_left=3, current_best_est=0
    )
    full_house = next(
        hint for hint in hints if hint.target == "Full House"
    )
    assert full_house.discard == (4, 5, 6, 7)
    expected_pct = round(
        (1 - math.comb(36, 4) / math.comb(40, 4)) * 100
    )
    assert expected_pct == 36
    assert full_house.hit_pct == expected_pct
    assert "5/K" in full_house.outs
    assert full_house.est_if_hit > 0

    trips_hand = [
        C("5", "S"),
        C("5", "H"),
        C("5", "C"),
        C("2", "S"),
        C("3", "H"),
        C("7", "C"),
        C("9", "D"),
        C("J", "S"),
    ]
    # 无剩余 5，四条路线不存在；其余点数有充足对子，追葫芦。
    pair_deck = [
        C(rank, suit)
        for rank in _ALL_RANKS
        if rank != "5"
        for suit in "SHCD"
    ][:24]
    pair_deck += [
        C(rank, suit)
        for rank, suit in [
            ("2", "S"),
            ("3", "H"),
            ("7", "C"),
            ("9", "D"),
            ("J", "S"),
            ("Q", "C"),
        ]
    ]
    assert len(pair_deck) == 30
    trips_hints = compute_draw_hints(
        trips_hand,
        pair_deck,
        discards_left=3,
        current_best_est=0,
    )
    trips_house = next(
        hint for hint in trips_hints if hint.target == "Full House"
    )
    assert trips_house.discard == (3, 4, 5, 6, 7)
    assert trips_house.hit_pct >= 15
    assert "对子" in trips_house.outs
    assert trips_house.est_if_hit > 0

    small_deck = [C("5", "D"), C("5", "H")] + [
        C(rank, "S")
        for rank in ["2", "3", "4", "6", "7", "8", "9", "T"]
    ]
    assert len(small_deck) == 10
    four_hints = compute_draw_hints(
        trips_hand,
        small_deck,
        discards_left=3,
        current_best_est=0,
    )
    four_kind = next(
        hint for hint in four_hints if hint.target == "Four of a Kind"
    )
    assert four_kind.discard == (3, 4, 5, 6, 7)
    assert four_kind.hit_pct == round(
        (1 - math.comb(8, 5) / math.comb(10, 5)) * 100
    )
    assert four_kind.hit_pct == 78
    assert four_kind.est_if_hit > 0


def test_compute_draw_hints_highlighted_forced_discard_and_hidden_fairness() -> None:
    deck = _flush_draw_deck()
    four = J("j_four_fingers")

    hand = [
        C("A", "H"),
        C("K", "H"),
        C("8", "H"),
        C("4", "H", highlighted=True),
        C("9", "S"),
        C("7", "S"),
        C("6", "C"),
        C("3", "D"),
    ]
    hints = compute_draw_hints(
        hand,
        deck,
        discards_left=3,
        current_best_est=0,
    )
    flush = next(hint for hint in hints if hint.target == "Flush(H)")
    assert 3 in flush.discard
    assert flush.discard == (3, 4, 5, 6, 7)
    assert 0 not in flush.discard and 1 not in flush.discard
    assert 2 not in flush.discard
    assert flush.hit_pct == round(
        (
            1
            - (
                math.comb(31, 5)
                + 9 * math.comb(31, 4)
            )
            / math.comb(40, 5)
        )
        * 100
    )

    forced_hand = [
        C("A", "H"),
        C("8", "H"),
        C("2", "S"),
        C("3", "C"),
        C("4", "D"),
        C("5", "S"),
        C("6", "C"),
        C("K", "S", highlighted=True),
    ]
    forced_hints = compute_draw_hints(
        forced_hand,
        deck,
        jokers=[four],
        discards_left=3,
        current_best_est=0,
    )
    forced_flush = next(
        hint for hint in forced_hints if hint.target == "Flush(H)"
    )
    assert forced_flush.discard == (2, 3, 4, 5, 7)
    assert 7 in forced_flush.discard and len(forced_flush.discard) == 5
    assert forced_flush.hit_pct == round(
        (
            1
            - (
                math.comb(31, 5)
                + 9 * math.comb(31, 4)
            )
            / math.comb(40, 5)
        )
        * 100
    )

    hidden_a = [
        C("A", "H"),
        C("K", "H"),
        C("8", "H"),
        C("4", "H", face_down=True),
        C("9", "S"),
        C("7", "S"),
        C("6", "C"),
        C("3", "D"),
    ]
    hidden_b = list(hidden_a)
    hidden_b[3] = C(
        "2",
        "S",
        enhancement="BONUS",
        seal="RED",
        face_down=True,
    )
    hints_a = compute_draw_hints(
        hidden_a,
        deck,
        jokers=[four],
        discards_left=3,
        current_best_est=0,
    )
    hints_b = compute_draw_hints(
        hidden_b,
        deck,
        jokers=[four],
        discards_left=3,
        current_best_est=0,
    )
    assert hints_a == hints_b
    hidden_flush = next(
        hint for hint in hints_a if hint.target == "Flush(H)"
    )
    assert 3 in hidden_flush.discard
    assert hidden_flush.hit_pct == round(
        (1 - math.comb(31, 5) / math.comb(40, 5)) * 100
    )
    assert compute_draw_hints(
        hand, deck, discards_left=0, current_best_est=0
    ) == []


def test_compute_draw_hints_pair_to_trips_snapshot_fairness_and_performance() -> None:
    jokers = [
        J("j_smiley", "打出的人头牌 在计分时 给予+5倍率"),
        J(
            "j_lusty_joker",
            "打出的 红桃花色牌 在计分时给予+3倍率",
            edition="HOLO",
        ),
        J("j_photograph", "打出的第一张人头牌 在计分时 会给予X2倍率"),
        J("j_blueprint", "复制 右侧小丑牌的能力"),
        J("j_trio", "如果打出的牌中 包含三条 X3倍率"),
    ]
    hand = [
        C("A", "H"),
        C("K", "H"),
        C("Q", "C"),
        C("9", "H"),
        C("8", "C", enhancement="GLASS"),
        C("7", "S"),
        C("7", "H"),
        C("5", "D"),
    ]
    rank_counts = {
        "A": 1,
        "K": 3,
        "Q": 1,
        "J": 3,
        "T": 1,
        "9": 3,
        "8": 2,
        "7": 2,
        "6": 2,
        "5": 3,
        "4": 6,
        "3": 4,
        "2": 4,
    }
    suit_counts = {"S": 10, "H": 6, "C": 10, "D": 9}
    ranks = [
        rank
        for rank, count in rank_counts.items()
        for _ in range(count)
    ]
    suits = [
        suit
        for suit, count in suit_counts.items()
        for _ in range(count)
    ]
    deck = [C(rank, suit) for rank, suit in zip(ranks, suits)]
    assert len(deck) == 35
    assert rank_counts["7"] == 2

    def draw_hints(**overrides: Any) -> list[DrawHint]:
        options: dict[str, Any] = {
            "hand_levels": {"Full House": 3},
            "jokers": jokers,
            "need": 44000,
            "deck": "PLASMA",
            "discards_left": 1,
            "hands_left": 4,
            "deck_size": 35,
            "current_best_est": 441,
        }
        options.update(overrides)
        return compute_draw_hints(
            hand,
            deck,
            **options,
        )

    hints = draw_hints()
    three_kind = next(
        hint for hint in hints if hint.target == "Three of a Kind"
    )
    flush = next(hint for hint in hints if hint.target == "Flush(H)")
    assert len(three_kind.discard) == 5
    assert 5 not in three_kind.discard
    assert 6 not in three_kind.discard
    assert three_kind.outs == "7×2张"
    assert three_kind.hit_pct == 27
    assert three_kind.est_if_hit == 9409
    assert flush.est_if_hit == 3844
    assert three_kind.est_if_hit > flush.est_if_hit * 2
    assert hints[0] == three_kind

    # 命中率不足 15% / est 不够高时不会挤进候选。
    assert all(
        hint.target != "Three of a Kind"
        for hint in draw_hints(current_best_est=10000)
    )
    # 能达到过关线时，即使未超过当前最佳 1.5 倍也允许纳入。
    reachable = draw_hints(current_best_est=7000, need=9000)
    assert any(
        hint.target == "Three of a Kind" and hint.est_if_hit == 9409
        for hint in reachable
    )

    # 蔚蓝之铃的高亮牌必须被弃掉；对子含高亮牌时不能保留该对子。
    highlighted_hand = [dict(card) for card in hand]
    highlighted_hand[4]["highlighted"] = True
    highlighted_hints = compute_draw_hints(
        highlighted_hand,
        deck,
        hand_levels={"Full House": 3},
        jokers=jokers,
        need=44000,
        deck="PLASMA",
        discards_left=1,
        hands_left=4,
        deck_size=35,
        current_best_est=441,
    )
    highlighted_three = next(
        hint
        for hint in highlighted_hints
        if hint.target == "Three of a Kind"
    )
    assert 4 in highlighted_three.discard
    assert len(highlighted_three.discard) == 5

    highlighted_pair_hand = [dict(card) for card in hand]
    highlighted_pair_hand[5]["highlighted"] = True
    highlighted_pair_hints = compute_draw_hints(
        highlighted_pair_hand,
        deck,
        hand_levels={"Full House": 3},
        jokers=jokers,
        need=44000,
        deck="PLASMA",
        discards_left=1,
        hands_left=4,
        deck_size=35,
        current_best_est=441,
    )
    assert all(
        hint.target != "Three of a Kind"
        for hint in highlighted_pair_hints
    )

    # 暗牌公平模式：不读取暗牌身份。
    hidden_a = [dict(card) for card in hand]
    hidden_a[0] = C("A", "H", face_down=True)
    hidden_b = [dict(card) for card in hand]
    hidden_b[0] = C("2", "S", face_down=True)
    hidden_hints_a = compute_draw_hints(
        hidden_a,
        deck,
        hand_levels={"Full House": 3},
        jokers=jokers,
        need=44000,
        deck="PLASMA",
        discards_left=1,
        hands_left=4,
        deck_size=35,
        current_best_est=441,
    )
    hidden_hints_b = compute_draw_hints(
        hidden_b,
        deck,
        hand_levels={"Full House": 3},
        jokers=jokers,
        need=44000,
        deck="PLASMA",
        discards_left=1,
        hands_left=4,
        deck_size=35,
        current_best_est=441,
    )
    assert hidden_hints_a == hidden_hints_b
    assert any(
        hint.target == "Three of a Kind" for hint in hidden_hints_a
    )

    for _ in range(10):
        draw_hints()
    start = time.perf_counter()
    for _ in range(200):
        draw_hints()
    average = (time.perf_counter() - start) / 200
    assert average < 0.001, f"draw_hints 单次耗时 {average * 1000:.3f}ms"


def test_compute_power_hint_selection_estimation_and_performance() -> None:
    hint = compute_power_hint(
        {
            "Pair": {"level": 3, "played": 2},
            "Flush": {"level": 1, "played": 10},
        },
        hand_levels={"Pair": 3},
        jokers=[
            J(
                "j_abstract",
                "+3 Mult for each Joker card (+9 Mult)",
            )
        ],
        boss_score=3000,
    )
    assert hint is not None
    assert hint["hand"] == "Pair"
    assert hint["level"] == 3
    assert hint["est"] == 806
    assert hint["calc"] == "62C×13M"
    assert hint["vs_boss"] == 3000
    assert hint["hands_est"] == 4
    assert "unmodeled" not in hint

    # 全为 1 级时按历史 played 选择；都没有则默认 Flush。
    played_hint = compute_power_hint(
        {
            "Flush": {"level": 1, "played": 5},
            "Pair": {"level": 1, "played": 2},
        },
        boss_score=600,
    )
    assert played_hint is not None
    assert played_hint["hand"] == "Flush"
    assert played_hint["level"] == 1
    assert played_hint["est"] == 340
    assert played_hint["hands_est"] == 2

    default_hint = compute_power_hint({}, boss_score=600)
    assert default_hint is not None
    assert default_hint["hand"] == "Flush"
    assert default_hint["level"] == 1

    # 等离子牌组 + 衰减小丑：Flush 基准 85 筹码 ×4 倍率，
    # Ice Cream +60C、Popcorn +20M、Bootstraps +14M -> 145C×38M -> 91²。
    plasma_hint = compute_power_hint(
        {},
        jokers=[
            J(
                "j_ice_cream",
                "+60筹码 每次出牌后 -5筹码",
                name="Ice Cream",
            ),
            J(
                "j_popcorn",
                "+20倍率 每回合结束时 -4倍率",
                name="Popcorn",
            ),
            J(
                "j_bootstraps",
                "每拥有$5 +2倍率 （当前为+14倍率）",
                name="Bootstraps",
            ),
        ],
        deck="PLASMA",
        boss_score=6000,
    )
    assert plasma_hint is not None
    assert plasma_hint["est"] == 91 * 91 == 8281
    assert plasma_hint["calc"] == "145C×38M→等离子"
    assert plasma_hint["hands_est"] == 1
    assert "unmodeled" not in plasma_hint

    # 公平模式：有翻面小丑时不输出基线。
    assert (
        compute_power_hint(
            {},
            jokers=[J("j_cavendish", "×3 Mult", face_down=True)],
        )
        is None
    )

    unmodeled_hint = compute_power_hint(
        {},
        jokers=[J("j_misprint", "", name="Misprint")],
    )
    assert unmodeled_hint is not None
    assert unmodeled_hint["unmodeled"] == ["Misprint"]

    jokers = [
        J("j_abstract", "每有一张小丑牌 +3倍率（当前为+9倍率）"),
        J("j_popcorn", "+20 Mult, -4 Mult per round played"),
    ]
    start = time.perf_counter()
    for _ in range(200):
        compute_power_hint(
            {"Pair": {"level": 3, "played": 2}},
            hand_levels={"Pair": 3},
            jokers=jokers,
            deck="PLASMA",
            boss_score=3000,
        )
    average = (time.perf_counter() - start) / 200
    assert average < 0.001, f"power_hint 单次耗时 {average * 1000:.3f}ms"
