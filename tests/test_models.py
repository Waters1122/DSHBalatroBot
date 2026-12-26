"""models.py 的空表兼容、数值类型和 StateView 投影边界测试。"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from models import (
    RawArea,
    RawCard,
    RawCardCost,
    RawCardModifier,
    RawCardState,
    RawCardValue,
    RawGameState,
    RawRound,
    StateView,
)


@pytest.mark.parametrize("empty_table", [None, []], ids=["none", "empty_list"])
def test_game_state_normalizes_empty_top_level_tables(empty_table: Any) -> None:
    raw = RawGameState.model_validate(
        {
            "state": "SELECTING_HAND",
            "used_vouchers": empty_table,
            "hands": empty_table,
            "round": empty_table,
            "blinds": empty_table,
            "jokers": empty_table,
            "consumables": empty_table,
            "cards": empty_table,
            "hand": empty_table,
            "shop": empty_table,
            "vouchers": empty_table,
            "packs": empty_table,
            "pack": empty_table,
        }
    )

    assert raw.used_vouchers == {}
    assert raw.hands == {}
    assert raw.round == RawRound()
    assert raw.blinds == {}
    assert raw.jokers is None
    assert raw.consumables is None
    assert raw.cards is None
    assert raw.hand is None
    assert raw.shop is None
    assert raw.vouchers is None
    assert raw.packs is None
    assert raw.pack is None

    view = StateView.from_raw(raw)
    assert view.state == "SELECTING_HAND"
    assert view.joker_limit is None
    assert view.consumable_limit is None


@pytest.mark.parametrize("empty_table", [None, []], ids=["none", "empty_list"])
def test_raw_card_normalizes_nested_empty_tables(empty_table: Any) -> None:
    card = RawCard.model_validate(
        {
            "id": 3,
            "key": "c_test",
            "set": "TAROT",
            "label": "Test Card",
            "value": empty_table,
            "modifier": empty_table,
            "state": empty_table,
            "cost": empty_table,
        }
    )

    assert card.value == RawCardValue()
    assert card.modifier == RawCardModifier()
    assert card.state == RawCardState()
    assert card.cost == RawCardCost()


@pytest.mark.parametrize("cards_value", [None, {}], ids=["none", "empty_object"])
def test_raw_area_cards_accepts_none_and_empty_object(cards_value: Any) -> None:
    area = RawArea.model_validate(
        {"count": 0, "limit": 5, "highlighted_limit": None, "cards": cards_value}
    )

    assert area.cards == []
    assert area.count == 0
    assert area.limit == 5


def test_large_float_scores_are_accepted_and_preserved() -> None:
    current_score = 12_345_678_901.25
    target_score = 9_007_199_254_740.5
    hand_chips = 5_432_109_876_543.75
    hand_mult = 1_024.5
    raw = RawGameState.model_validate(
        {
            "state": "SELECTING_HAND",
            "round": {"chips": current_score, "hands_left": 2},
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "CURRENT",
                    "name": "The Wall",
                    "effect": "Very large target",
                    "score": target_score,
                }
            },
            "hands": {
                "Pair": {
                    "order": 1,
                    "level": 3,
                    "chips": hand_chips,
                    "mult": hand_mult,
                }
            },
        }
    )

    assert raw.round.chips == current_score
    assert isinstance(raw.round.chips, float)
    assert raw.blinds["boss"].score == target_score
    assert isinstance(raw.blinds["boss"].score, float)
    assert raw.hands["Pair"].chips == hand_chips
    assert isinstance(raw.hands["Pair"].chips, float)
    assert raw.hands["Pair"].mult == hand_mult
    assert isinstance(raw.hands["Pair"].mult, float)

    view = StateView.from_raw(raw)
    assert view.current_score == current_score
    assert view.blind_target == target_score
    assert view.current_blind == "boss"
    assert view.hand_levels == {"Pair": 3}
    dumped = view.to_dict()
    assert dumped["current_score"] == current_score
    assert dumped["blind_target"] == target_score


def test_state_view_exposes_joker_and_consumable_limits() -> None:
    raw = RawGameState.model_validate(
        {
            "state": "SELECTING_HAND",
            "jokers": {"count": 0, "limit": 5, "cards": []},
            "consumables": {"count": 0, "limit": 2, "cards": []},
        }
    )

    view = StateView.from_raw(raw)
    assert view.joker_limit == 5
    assert view.consumable_limit == 2
    dumped = view.to_dict()
    assert dumped["joker_limit"] == 5
    assert dumped["consumable_limit"] == 2

    missing = StateView.from_raw(RawGameState(state="SELECTING_HAND"))
    assert missing.joker_limit is None
    assert missing.consumable_limit is None
    assert "joker_limit" not in missing.to_dict()
    assert "consumable_limit" not in missing.to_dict()


def test_state_view_exposes_deck_size_from_cards_count() -> None:
    raw = RawGameState.model_validate(
        {
            "state": "SELECTING_HAND",
            "cards": {"count": 44, "limit": 0, "cards": []},
        }
    )

    view = StateView.from_raw(raw)
    assert view.deck_size == 44
    assert view.to_dict()["deck_size"] == 44

    missing = StateView.from_raw(RawGameState(state="SELECTING_HAND"))
    assert missing.deck_size is None
    assert "deck_size" not in missing.to_dict()


def test_shop_card_offer_exposes_rank_and_suit() -> None:
    raw = RawGameState.model_validate(
        {
            "state": "SHOP",
            "shop": {
                "count": 1,
                "limit": 2,
                "cards": [
                    {
                        "id": 7,
                        "key": "H_K",
                        "set": "DEFAULT",
                        "label": "King of Hearts",
                        "value": {
                            "rank": "King",
                            "suit": "Hearts",
                            "effect": "",
                        },
                        "cost": {"buy": 7, "sell": 3},
                    }
                ],
            },
        }
    )

    view = StateView.from_raw(raw)
    assert len(view.shop) == 1
    offer = view.shop[0]
    assert offer.i == 0
    assert offer.kind == "card"
    assert offer.key == "H_K"
    assert offer.name == "King of Hearts"
    assert offer.rank == "King"
    assert offer.suit == "Hearts"
    assert offer.price == 7

    dumped = view.to_dict()["shop"][0]
    assert dumped["rank"] == "King"
    assert dumped["suit"] == "Hearts"


def test_used_vouchers_preserves_non_string_values() -> None:
    vouchers: dict[str, Any] = {
        "v_overstock": {"label": "Overstock", "level": 2},
        "v_seed_money": 123,
        "v_grabber": True,
        "v_blank": None,
        "v_entries": ["a", "b"],
    }
    raw = RawGameState(state="SHOP", used_vouchers=vouchers)

    assert raw.used_vouchers == vouchers
    assert raw.used_vouchers["v_overstock"]["level"] == 2
    assert StateView.from_raw(raw).state == "SHOP"


def _round_eval_view(statuses: dict[str, str]) -> StateView:
    scores = {"small": 300, "big": 450, "boss": 600}
    types = {"small": "SMALL_BLIND", "big": "BIG_BLIND", "boss": "BOSS_BLIND"}
    blinds = {
        key: {
            "type": types[key],
            "status": status,
            "name": key.title(),
            "effect": "No special effect",
            "score": scores[key],
        }
        for key, status in statuses.items()
    }
    raw = RawGameState.model_validate({"state": "ROUND_EVAL", "blinds": blinds})
    return StateView.from_raw(raw)


@pytest.mark.parametrize(
    ("statuses", "expected_blind", "expected_target"),
    [
        (
            {"small": "DEFEATED", "big": "UPCOMING", "boss": "UPCOMING"},
            "small",
            300,
        ),
        (
            {"small": "DEFEATED", "big": "DEFEATED", "boss": "UPCOMING"},
            "big",
            450,
        ),
        (
            {"small": "DEFEATED", "big": "DEFEATED", "boss": "DEFEATED"},
            "boss",
            600,
        ),
        (
            {"small": "UPCOMING", "big": "UPCOMING", "boss": "UPCOMING"},
            None,
            None,
        ),
    ],
    ids=["small_defeated", "big_defeated", "boss_defeated", "none_defeated"],
)
def test_round_eval_backtracks_latest_defeated_blind(
    statuses: dict[str, str],
    expected_blind: str | None,
    expected_target: int | None,
) -> None:
    view = _round_eval_view(statuses)

    assert view.current_blind == expected_blind
    assert view.blind_target == expected_target


def test_uppercase_blind_keys_are_ordered_and_backtracked() -> None:
    raw = RawGameState.model_validate(
        {
            "state": "ROUND_EVAL",
            "blinds": {
                "BOSS": {
                    "type": "BOSS",
                    "status": "DEFEATED",
                    "name": "The Wall",
                    "effect": "Very large blind",
                    "score": 600,
                },
                "SMALL": {
                    "type": "SMALL",
                    "status": "DEFEATED",
                    "name": "Small Blind",
                    "score": 300,
                },
                "BIG": {
                    "type": "BIG",
                    "status": "DEFEATED",
                    "name": "Big Blind",
                    "score": 450,
                },
            },
        }
    )

    view = StateView.from_raw(raw)
    assert list(view.blinds) == ["small", "big", "boss"]
    assert view.current_blind == "boss"
    assert view.blind_target == 600


def _raw_play_card(
    rank: str | None = "2",
    suit: str | None = "Spades",
    *,
    enhancement: str | None = None,
    edition: str | None = None,
    seal: str | None = None,
    debuff: bool = False,
    hidden: bool = False,
    highlight: bool = False,
) -> dict[str, Any]:
    return {
        "id": 0,
        "key": f"raw_{rank}_{suit}",
        "set": "DEFAULT",
        "label": "",
        "value": {"rank": rank, "suit": suit, "effect": ""},
        "modifier": {
            "enhancement": enhancement,
            "edition": edition,
            "seal": seal,
        },
        "state": {
            "debuff": debuff,
            "hidden": hidden,
            "highlight": highlight,
        },
        "cost": {},
    }


def _raw_joker(
    key: str,
    *,
    hidden: bool = False,
    effect: str = "",
    label: str | None = None,
    edition: str | None = None,
    sell: int = 2,
) -> dict[str, Any]:
    return {
        "id": 0,
        "key": key,
        "set": "JOKER",
        "label": key if label is None else label,
        "value": {"effect": effect},
        "modifier": {"edition": edition} if edition else {},
        "state": {"hidden": hidden},
        "cost": {"sell": sell},
    }


def _selecting_view(
    hand: list[dict[str, Any]],
    *,
    joker_keys: list[str] | None = None,
    joker_cards: list[dict[str, Any]] | None = None,
    blinds: dict[str, dict[str, Any]] | None = None,
    ante_num: int = 1,
    money: int = 10,
) -> StateView:
    jokers = (
        joker_cards
        if joker_cards is not None
        else [_raw_joker(key) for key in (joker_keys or [])]
    )
    return StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "ante_num": ante_num,
            "money": money,
            "hand": {
                "count": len(hand),
                "limit": 8,
                "highlighted_limit": 5,
                "cards": hand,
            },
            "jokers": {"count": len(jokers), "limit": 5, "cards": jokers},
            "blinds": blinds or {},
        }
    )


def test_state_view_exposes_best_plays_and_compact_deck_summary() -> None:
    cards = [
        _raw_play_card("Ace", "Spades"),
        _raw_play_card("Ace", "Hearts"),
        _raw_play_card("King", "Clubs"),
        _raw_play_card("Queen", "Clubs"),
        _raw_play_card("2", "Diamonds"),
    ]
    view = _selecting_view(cards, ante_num=1, money=10)
    assert view.best_plays is not None
    assert 1 <= len(view.best_plays) <= 4
    assert all(1 <= len(play.indices) <= 5 for play in view.best_plays)
    dumped = view.to_dict()
    assert "best_plays" in dumped
    assert set(dumped["best_plays"][0]) <= {
        "indices",
        "hand",
        "est",
        "clears",
        "note",
        "calc",
    }
    assert "calc" in dumped["best_plays"][0]

    raw = RawGameState.model_validate(
        {
            "state": "SELECTING_HAND",
            "cards": {
                "count": 6,
                "limit": 0,
                "cards": [
                    _raw_play_card(
                        "Ace",
                        "Spades",
                        enhancement="Glass Card",
                        seal="Red Seal",
                    ),
                    _raw_play_card("King", "Hearts", enhancement="Steel Card"),
                    _raw_play_card("Queen", "Hearts", edition="Polychrome"),
                    _raw_play_card("7", "Clubs"),
                    _raw_play_card("7", "Diamonds"),
                    _raw_play_card(
                        "4", "Spades", enhancement="Wild Card"
                    ),
                ],
            },
        }
    )
    summary_view = StateView.from_raw(raw)
    assert summary_view.deck_size == 6
    assert summary_view.deck_summary is not None
    summary = summary_view.to_dict()["deck_summary"]
    # Wild Card 计入 wild 计数，不重复计入原始花色分布。
    assert summary["suits"] == {"S": 1, "H": 2, "C": 1, "D": 1}
    assert summary["wild"] == 1
    assert summary["aces"] == 1
    assert summary["faces"] == 2
    assert summary["ranks"] == {
        "A": 1,
        "K": 1,
        "Q": 1,
        "7": 2,
        "4": 1,
    }
    assert list(summary["ranks"]) == ["A", "K", "Q", "7", "4"]
    assert "special" in summary
    assert summary["special"]["glass"] == 1
    assert summary["special"]["red_seal"] == 1

    # 非 SELECTING_HAND 不输出 best_plays；SHOP / 开包阶段与 SELECTING_HAND 都有牌堆摘要。
    for state_name in ("SHOP", "SMODS_BOOSTER_OPENED"):
        raw = RawGameState.model_validate(
            {
                "state": state_name,
                "cards": {"count": 1, "limit": 0, "cards": [_raw_play_card("9")]},
            }
        )
        stage_view = StateView.from_raw(raw)
        assert "best_plays" not in stage_view.to_dict()
        assert stage_view.deck_summary is not None
        assert stage_view.deck_summary.suits["S"] == 1

    for state_name in ("BLIND_SELECT", "ROUND_EVAL"):
        raw = RawGameState.model_validate(
            {
                "state": state_name,
                "cards": {"count": 1, "limit": 0, "cards": [_raw_play_card("9")]},
            }
        )
        stage_view = StateView.from_raw(raw)
        assert "best_plays" not in stage_view.to_dict()
        assert "deck_summary" not in stage_view.to_dict()

    # count 仍是牌堆张数，但 raw.cards.cards 没有明细时不生成 deck_summary。
    empty_detail = StateView.from_raw(
        RawGameState.model_validate(
            {"state": "SHOP", "cards": {"count": 44, "limit": 0, "cards": []}}
        )
    )
    assert empty_detail.deck_size == 44
    assert empty_detail.deck_summary is None
    assert "deck_summary" not in empty_detail.to_dict()
    missing_cards = StateView.from_raw(RawGameState(state="SHOP"))
    assert "deck_size" not in missing_cards.to_dict()
    assert "deck_summary" not in missing_cards.to_dict()


def test_selecting_hand_boss_limit_alert_is_first_and_hides_duplicate_preview() -> None:
    blinds = {
        "boss": {
            "type": "BOSS",
            "status": "CURRENT",
            "name": "The Psychic",
            "effect": "Must play 5 cards",
            "score": 600,
        }
    }
    view = _selecting_view(
        [_raw_play_card("King", "Spades")],
        joker_keys=["j_hanging_chad"],
        blinds=blinds,
        ante_num=2,
        money=10,
    )
    alerts = view.alerts or []
    assert alerts
    assert alerts[0].startswith("Boss 限制:")
    assert "The Psychic" in alerts[0]
    assert "5 张" in alerts[0]
    assert not any(alert.startswith("Boss 提醒") for alert in alerts)
    # 其他提醒仍保留在 Boss 限制之后。
    assert any("reorder_hand" in alert for alert in alerts[1:])

    # 进入 SELECTING_HAND 的 Boss 告警把限制细节置顶。
    for name, effect, fragment in [
        ("The Eye", "No repeat hand types this round", "不能重复"),
        ("The Needle", "Start with 1 hand", "只剩 1 手"),
        ("The Club", "All Club cards are debuffed", "梅花"),
        ("The Arm", "Decrease level of played poker hand", "等级 -1"),
        ("Unknown Boss", "A custom rule for this table", "A custom rule"),
    ]:
        blinds["boss"]["name"] = name
        blinds["boss"]["effect"] = effect
        current = _selecting_view(
            [_raw_play_card("2", "Hearts")], blinds=blinds
        )
        assert current.alerts is not None
        assert current.alerts[0].startswith("Boss 限制:")
        assert fragment in current.alerts[0]

    # BLIND_SELECT 仍保留旧的 Boss 预告格式。
    preview = StateView.from_raw(
        {
            "state": "BLIND_SELECT",
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "SELECT",
                    "name": "The Psychic",
                    "effect": "Must play 5 cards",
                    "score": 600,
                }
            },
        }
    )
    assert preview.alerts is not None
    assert any(alert.startswith("Boss 提醒:") for alert in preview.alerts)


@pytest.mark.parametrize(
    ("ante_num", "money", "expected"),
    [
        (1, 0, True),
        (3, 10, True),
        (6, 24, True),
        (6, 25, False),
        (7, 10, False),
    ],
)
def test_shop_economy_discipline_alert(
    ante_num: int, money: int, expected: bool
) -> None:
    view = StateView.from_raw(
        {"state": "SHOP", "ante_num": ante_num, "money": money}
    )
    alerts = view.alerts or []
    assert any("未达 $25 满额利息线" in alert for alert in alerts) is expected
    if expected:
        assert any("非刚需过渡牌勿轻易重掷" in alert for alert in alerts)


def test_shop_xmult_warning_uses_static_joker_classification() -> None:
    def shop_alerts(ante_num: int, joker_keys: list[str]) -> list[str]:
        jokers = [_raw_joker(key) for key in joker_keys]
        view = StateView.from_raw(
            {
                "state": "SHOP",
                "ante_num": ante_num,
                "money": 30,
                "jokers": {
                    "count": len(jokers),
                    "limit": 5,
                    "cards": jokers,
                },
            }
        )
        return view.alerts or []

    assert any("缺少 ×Mult 乘区" in a for a in shop_alerts(4, []))
    assert any("缺少 ×Mult 乘区" in a for a in shop_alerts(4, ["j_abstract"]))
    assert not any("缺少 ×Mult 乘区" in a for a in shop_alerts(4, ["j_cavendish"]))
    assert not any("缺少 ×Mult 乘区" in a for a in shop_alerts(3, []))


@pytest.mark.parametrize(
    ("joker_key", "card_kwargs", "expected"),
    [
        ("j_hanging_chad", {"rank": "King"}, True),
        ("j_photograph", {"enhancement": "Glass Card"}, True),
        ("j_hanging_chad", {"edition": "Foil"}, True),
        ("j_hanging_chad", {}, False),
    ],
)
def test_selecting_hand_first_trigger_joker_reorder_alert(
    joker_key: str, card_kwargs: dict[str, Any], expected: bool
) -> None:
    if not card_kwargs:
        card = _raw_play_card("2", "Spades")
    elif "rank" in card_kwargs:
        card = _raw_play_card(card_kwargs["rank"], "Spades")
    else:
        card = _raw_play_card("2", "Spades", **card_kwargs)
    view = _selecting_view([card], joker_keys=[joker_key])
    alerts = view.alerts or []
    assert any("reorder_hand" in alert for alert in alerts) is expected

    # 没有依赖首张计分牌的小丑时，即使手里有人头牌也不提示。
    without_joker = _selecting_view([_raw_play_card("King", "Spades")], joker_keys=[])
    assert not any(
        "reorder_hand" in alert for alert in (without_joker.alerts or [])
    )


def test_face_down_hand_and_joker_views_are_redacted() -> None:
    hidden_hand = _raw_play_card(
        "Ace",
        "Spades",
        enhancement="Glass Card",
        edition="Polychrome",
        seal="Red Seal",
        debuff=True,
        hidden=True,
    )
    hidden_joker = _raw_joker(
        "j_cavendish",
        hidden=True,
        effect="×3 Mult",
        label="Cavendish",
        edition="Polychrome",
        sell=9,
    )
    view = _selecting_view(
        [_raw_play_card("9", "Hearts"), hidden_hand],
        joker_cards=[_raw_joker("j_abstract"), hidden_joker],
    )
    data = view.to_dict()

    assert data["hand"][1] == {
        "i": 1,
        "rank": "?",
        "suit": "?",
        "face_down": True,
    }
    assert data["jokers"][1] == {
        "i": 1,
        "name": "Face-down Joker",
        "face_down": True,
    }
    assert "face_down" not in data["hand"][0]
    assert "face_down" not in data["jokers"][0]
    assert data["jokers"][0]["key"] == "j_abstract"

    serialized = json.dumps(data, ensure_ascii=False)
    for forbidden in (
        "Ace",
        "Spades",
        "Glass",
        "Polychrome",
        "Red Seal",
        "Cavendish",
        "j_cavendish",
        "×3 Mult",
        "raw_Ace_Spades",
    ):
        assert forbidden not in serialized

    assert view.best_plays is not None
    assert all(
        index == 0
        for play in view.best_plays
        for index in play.indices
    )
    assert view.alerts is not None
    assert any(
        "公平模式" in alert
        and "当前含 2 张背面朝上暗牌" in alert
        and "估分仅基于明牌" in alert
        for alert in view.alerts
    )


def test_swapping_hidden_identities_never_changes_state_view() -> None:
    visible_hand = [
        _raw_play_card("9", "Spades"),
        _raw_play_card("9", "Hearts"),
        _raw_play_card("8", "Clubs"),
    ]
    hand_a = [
        visible_hand[0],
        _raw_play_card(
            "Ace",
            "Spades",
            enhancement="Glass Card",
            edition="Polychrome",
            seal="Red Seal",
            hidden=True,
        ),
        visible_hand[1],
        visible_hand[2],
    ]
    hand_b = [
        visible_hand[0],
        _raw_play_card("2", "Diamonds", enhancement="Steel Card", hidden=True),
        visible_hand[1],
        visible_hand[2],
    ]
    joker_a = _raw_joker(
        "j_cavendish", hidden=True, effect="×3 Mult", edition="Polychrome"
    )
    joker_b = _raw_joker(
        "j_photograph", hidden=True, effect="Retrigger first face card", sell=8
    )
    view_a = _selecting_view(
        hand_a,
        joker_cards=[_raw_joker("j_abstract"), joker_a],
    )
    view_b = _selecting_view(
        hand_b,
        joker_cards=[_raw_joker("j_abstract"), joker_b],
    )
    assert view_a.to_dict() == view_b.to_dict()
    assert json.dumps(view_a.to_dict(), sort_keys=True) == json.dumps(
        view_b.to_dict(), sort_keys=True
    )


def test_face_down_cards_skip_reorder_alert_and_all_hidden_best_plays() -> None:
    boss_blinds = {
        "boss": {
            "type": "BOSS",
            "status": "CURRENT",
            "name": "The Psychic",
            "effect": "Must play 5 cards",
            "score": 600,
        }
    }
    hidden_glass = _raw_play_card(
        "Ace",
        "Spades",
        enhancement="Glass Card",
        edition="Polychrome",
        seal="Red Seal",
        hidden=True,
    )
    mixed = _selecting_view(
        [_raw_play_card("2", "Hearts"), hidden_glass],
        joker_keys=["j_hanging_chad"],
        blinds=boss_blinds,
    )
    mixed_alerts = mixed.alerts or []
    assert mixed_alerts[0].startswith("Boss 限制:")
    assert mixed_alerts[1].startswith("公平模式: 当前含 1 张")
    assert "估分仅基于明牌" in mixed_alerts[1]
    assert not any("reorder_hand" in alert for alert in mixed_alerts)

    control = _selecting_view(
        [
            _raw_play_card("2", "Hearts"),
            _raw_play_card(
                "Ace", "Spades", enhancement="Glass Card"
            ),
        ],
        joker_keys=["j_hanging_chad"],
        blinds=boss_blinds,
    )
    assert any("reorder_hand" in alert for alert in (control.alerts or []))

    all_hidden = _selecting_view(
        [
            hidden_glass,
            _raw_play_card(
                "King", "Hearts", enhancement="Steel Card", hidden=True
            ),
        ],
        joker_keys=["j_hanging_chad"],
        blinds=boss_blinds,
    )
    assert all_hidden.best_plays == []
    dumped = all_hidden.to_dict()
    assert dumped.get("best_plays") == []
    hidden_alerts = all_hidden.alerts or []
    assert hidden_alerts[0].startswith("Boss 限制:")
    assert "当前含 2 张背面朝上暗牌" in hidden_alerts[1]
    assert not any("reorder_hand" in alert for alert in hidden_alerts)

    # 连依赖首张计分牌的小丑本人被翻面时，也不能借提醒暴露身份。
    hidden_joker_view = _selecting_view(
        [_raw_play_card("King", "Spades")],
        joker_cards=[_raw_joker("j_photograph", hidden=True)],
    )
    assert not any(
        "reorder_hand" in alert for alert in (hidden_joker_view.alerts or [])
    )


def test_face_down_jokers_suppress_identity_alerts() -> None:
    hidden_joker = _raw_joker(
        "j_cavendish", hidden=True, effect="×3 Mult", edition="Polychrome"
    )

    # 中后期商店里存在翻面小丑时，不能判断“缺少 ×Mult 乘区”。
    def shop_alerts(cards: list[dict[str, Any]]) -> list[str]:
        return StateView.from_raw(
            {
                "state": "SHOP",
                "ante_num": 4,
                "money": 30,
                "jokers": {
                    "count": len(cards),
                    "limit": 5,
                    "cards": cards,
                },
            }
        ).alerts or []

    assert any("缺少 ×Mult 乘区" in alert for alert in shop_alerts([]))
    hidden_shop_alerts = shop_alerts([hidden_joker])
    assert any("当前含 1 张背面朝上暗牌" in alert for alert in hidden_shop_alerts)
    assert not any("缺少 ×Mult 乘区" in alert for alert in hidden_shop_alerts)

    # 小丑站位提醒：有翻面小丑时整段跳过，即使其中夹着可见的 +Mult。
    order_hidden = _selecting_view(
        [_raw_play_card("2", "Hearts")],
        joker_cards=[hidden_joker, _raw_joker("j_abstract")],
    )
    assert not any(
        "小丑站位" in alert for alert in (order_hidden.alerts or [])
    )
    order_visible = _selecting_view(
        [_raw_play_card("2", "Hearts")],
        joker_cards=[_raw_joker("j_cavendish"), _raw_joker("j_abstract")],
    )
    assert any("小丑站位" in alert for alert in (order_visible.alerts or []))

    # 棒球卡计数会因暗面 Uncommon 是否计入而泄漏，因此有暗面小丑时不提示。
    def baseball_alerts(second_joker: dict[str, Any]) -> list[str]:
        return StateView.from_raw(
            {
                "state": "SELECTING_HAND",
                "ante_num": 2,
                "money": 10,
                "jokers": {
                    "count": 2,
                    "limit": 5,
                    "cards": [_raw_joker("j_baseball"), second_joker],
                },
            }
        ).alerts or []

    visible_baseball = baseball_alerts(_raw_joker("j_steel_joker"))
    assert any("棒球卡: 当前罕见小丑: 1 张" in alert for alert in visible_baseball)
    hidden_baseball = baseball_alerts(
        _raw_joker("j_steel_joker", hidden=True)
    )
    assert not any("棒球卡" in alert for alert in hidden_baseball)
    assert any("当前含 1 张背面朝上暗牌" in alert for alert in hidden_baseball)


def test_highlighted_hand_cards_and_cerulean_bell_alert() -> None:
    blinds = {
        "boss": {
            "type": "BOSS",
            "status": "CURRENT",
            "name": "Cerulean Bell",
            "effect": "Forces 1 card to always be selected",
            "score": 600,
        }
    }
    hidden_ace = _raw_play_card(
        "Ace",
        "Spades",
        enhancement="Glass Card",
        edition="Polychrome",
        seal="Red Seal",
        hidden=True,
        highlight=True,
    )
    view = _selecting_view(
        [
            _raw_play_card("King", "Hearts", highlight=True),
            _raw_play_card("7", "Clubs"),
            hidden_ace,
        ],
        blinds=blinds,
    )
    data = view.to_dict()
    assert data["hand"][0]["highlighted"] is True
    assert "highlighted" not in data["hand"][1]
    assert data["hand"][2] == {
        "i": 2,
        "rank": "?",
        "suit": "?",
        "face_down": True,
        "highlighted": True,
    }
    serialized_hidden = json.dumps(data["hand"][2], ensure_ascii=False)
    for forbidden in ("Ace", "Spades", "Glass", "Polychrome", "Red Seal"):
        assert forbidden not in serialized_hidden

    alerts = view.alerts or []
    assert alerts[0].startswith("Boss 限制: Cerulean Bell")
    assert "强制选中 1 张手牌" in alerts[0]
    assert alerts[1].startswith("强制选中: 手牌 [0, 2]")
    assert "高亮/强制选中" in alerts[1]
    assert "注意避免误弃核心牌" in alerts[1]

    # 非 Boss 回合也提示高亮状态，且只有一张时索引格式为 [0]。
    plain = _selecting_view([_raw_play_card("Ace", "Hearts", highlight=True)])
    assert plain.alerts == [
        "强制选中: 手牌 [0] 当前处于高亮/强制选中状态，"
        "出牌或弃牌都会强制带入，注意避免误弃核心牌"
    ]


def test_game_over_loss_never_reports_won_true() -> None:
    loss_raw = RawGameState.model_validate(
        {
            "state": "GAME_OVER",
            "ante_num": 8,
            "won": True,
            "round": {"chips": 93071, "hands_left": 0},
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "CURRENT",
                    "name": "The Wall",
                    "score": 200000,
                }
            },
        }
    )
    loss_view = StateView.from_raw(loss_raw)
    assert loss_view.current_blind == "boss"
    assert loss_view.blind_target == 200000
    assert loss_view.won is False
    assert loss_view.to_dict()["won"] is False

    win_view = StateView.from_raw(
        RawGameState.model_validate(
            {
                "state": "GAME_OVER",
                "ante_num": 8,
                "won": True,
                "round": {"chips": 200000, "hands_left": 0},
                "blinds": {
                    "boss": {
                        "type": "BOSS",
                        "status": "CURRENT",
                        "name": "The Wall",
                        "score": 200000,
                    }
                },
            }
        )
    )
    assert win_view.won is True
    assert win_view.to_dict()["won"] is True

    in_progress = StateView.from_raw(
        RawGameState.model_validate(
            {
                "state": "SELECTING_HAND",
                "round": {"chips": 0},
                "blinds": {
                    "small": {
                        "type": "SMALL",
                        "status": "CURRENT",
                        "score": 300,
                    }
                },
            }
        )
    )
    assert in_progress.won is None
    assert "won" not in in_progress.to_dict()


def test_used_vouchers_and_hand_stats_projection() -> None:
    raw = RawGameState.model_validate(
        {
            "state": "SHOP",
            "used_vouchers": {
                "v_overstock": {"level": 1},
                "v_blank": None,
                "v_grabber": True,
            },
            "hands": {
                "High Card": {
                    "order": 1,
                    "level": 1,
                    "chips": 5,
                    "mult": 1,
                    "played": 7,
                    "played_this_round": 0,
                },
                "Pair": {
                    "order": 2,
                    "level": 3,
                    "chips": 40,
                    "mult": 4,
                    "played": 2,
                    "played_this_round": 0,
                },
                "Flush": {
                    "order": 3,
                    "level": 1,
                    "chips": 35,
                    "mult": 4,
                    "played": 1,
                    "played_this_round": 2,
                },
                "Straight": {
                    "order": 4,
                    "level": 1,
                    "chips": 30,
                    "mult": 4,
                    "played": 0,
                    "played_this_round": 0,
                },
            },
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "UPCOMING",
                    "name": "The Hook",
                    "score": 600,
                }
            },
        }
    )
    view = StateView.from_raw(raw)
    assert view.used_vouchers == ["v_blank", "v_grabber", "v_overstock"]
    assert view.hand_levels == {"Pair": 3}
    assert view.hand_stats is not None
    assert set(view.hand_stats) == {"High Card", "Pair", "Flush"}
    assert view.hand_stats["High Card"].played == 7
    pair = view.hand_stats["Pair"]
    assert (pair.level, pair.chips, pair.mult, pair.played) == (3, 40, 4, 2)
    assert view.hand_stats["Flush"].played_this_round == 2
    dumped = view.to_dict()
    assert dumped["used_vouchers"] == [
        "v_blank",
        "v_grabber",
        "v_overstock",
    ]
    assert dumped["hand_stats"]["Pair"] == {
        "level": 3,
        "chips": 40,
        "mult": 4,
        "played": 2,
        "played_this_round": 0,
    }

    # 空 used_vouchers 省略；无命中 hand_stats 时也省略。
    empty = StateView.from_raw(RawGameState(state="SHOP"))
    assert empty.used_vouchers is None
    assert empty.hand_stats is None
    assert "used_vouchers" not in empty.to_dict()
    assert "hand_stats" not in empty.to_dict()

    # The Ox：收录 played > 0 的最常用牌型。
    ox_raw = RawGameState.model_validate(
        {
            "state": "SELECTING_HAND",
            "hands": {
                "High Card": {"played": 7},
                "Pair": {"played": 0},
                "Flush": {"played": 0, "played_this_round": 1},
            },
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "UPCOMING",
                    "name": "The Ox",
                    "score": 600,
                }
            },
        }
    )
    ox_view = StateView.from_raw(ox_raw)
    assert ox_view.hand_stats is not None
    assert set(ox_view.hand_stats) == {"High Card", "Flush"}

    # The Eye / The Mouth：收录全部牌型，便于选牌型。
    eye_raw = RawGameState.model_validate(
        {
            "state": "SELECTING_HAND",
            "hands": {
                "High Card": {"played": 0},
                "Pair": {"played": 0},
                "Straight": {"played": 0},
            },
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "CURRENT",
                    "name": "The Eye",
                    "score": 600,
                }
            },
        }
    )
    eye_view = StateView.from_raw(eye_raw)
    assert eye_view.hand_stats is not None
    assert set(eye_view.hand_stats) == {"High Card", "Pair", "Straight"}


@pytest.mark.parametrize(
    ("tag_name", "expected"),
    [
        ("Buffoon Tag", True),
        ("Top-up Tag", True),
        ("Uncommon Tag", True),
        ("Charm Tag", False),
        ("", False),
    ],
)
def test_blind_select_full_joker_slot_tag_warning(
    tag_name: str, expected: bool
) -> None:
    jokers = [_raw_joker("j_joker") for _ in range(5)]
    view = StateView.from_raw(
        {
            "state": "BLIND_SELECT",
            "blinds": {
                "small": {
                    "type": "SMALL_BLIND",
                    "status": "SELECT",
                    "name": "Small Blind",
                    "score": 300,
                    "tag_name": tag_name,
                },
                "big": {
                    "type": "BIG_BLIND",
                    "status": "UPCOMING",
                    "name": "Big Blind",
                    "score": 450,
                },
                "boss": {
                    "type": "BOSS_BLIND",
                    "status": "UPCOMING",
                    "name": "The Hook",
                    "score": 600,
                },
            },
            "jokers": {"count": 5, "limit": 5, "cards": jokers},
        }
    )
    assert view.current_blind == "small"
    alerts = view.alerts or []
    warning_hit = any(
        "满槽预警" in alert and "开包阶段无法卖小丑" in alert
        for alert in alerts
    )
    assert warning_hit is expected
    if expected:
        assert any(tag_name in alert for alert in alerts)
        assert all("满槽跳过会受限" in alert for alert in alerts if "满槽预警" in alert)

    # 未满槽时不提示。
    not_full = StateView.from_raw(
        {
            "state": "BLIND_SELECT",
            "blinds": {
                "small": {
                    "type": "SMALL_BLIND",
                    "status": "SELECT",
                    "name": "Small Blind",
                    "score": 300,
                    "tag_name": "Buffoon Tag",
                }
            },
            "jokers": {
                "count": 4,
                "limit": 5,
                "cards": jokers[:4],
            },
        }
    )
    assert not any(
        "满槽预警" in alert for alert in (not_full.alerts or [])
    )


def test_selecting_hand_best_plays_forwards_plasma_and_raw_hand_data() -> None:
    plasma_view = StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "deck": "PLASMA",
            "round": {
                "chips": 0,
                "hands_left": 4,
                "discards_left": 3,
            },
            "blinds": {
                "small": {
                    "type": "SMALL",
                    "status": "CURRENT",
                    "name": "Small Blind",
                    "score": 300,
                }
            },
            "hand": {
                "count": 5,
                "limit": 8,
                "cards": [
                    _raw_play_card("King", "Hearts"),
                    _raw_play_card("Queen", "Hearts"),
                    _raw_play_card("T", "Hearts"),
                    _raw_play_card("9", "Hearts"),
                    _raw_play_card("6", "Hearts"),
                ],
            },
            "hands": {
                "Flush": {
                    "order": 5,
                    "level": 1,
                    "chips": 35,
                    "mult": 4,
                    "played": 0,
                    "played_this_round": 0,
                }
            },
        }
    )
    assert plasma_view.best_plays is not None
    flush = next(
        play for play in plasma_view.best_plays if play.hand == "Flush"
    )
    assert flush.est == 1764
    assert flush.clears is True

    custom_base = StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "round": {"chips": 0, "hands_left": 4, "discards_left": 3},
            "hand": {
                "count": 2,
                "limit": 8,
                "cards": [
                    _raw_play_card("9", "Spades"),
                    _raw_play_card("9", "Hearts"),
                ],
            },
            "hands": {
                "Pair": {
                    "level": 1,
                    "chips": 100,
                    "mult": 5,
                    "played": 0,
                    "played_this_round": 0,
                }
            },
        }
    )
    assert custom_base.best_plays is not None
    pair = next(
        play for play in custom_base.best_plays if play.hand == "Pair"
    )
    assert pair.est == (100 + 9 + 9) * 5

    eye_view = StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "round": {"chips": 0, "hands_left": 4, "discards_left": 3},
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "CURRENT",
                    "name": "The Eye",
                    "score": 600,
                }
            },
            "hand": {
                "count": 1,
                "limit": 8,
                "cards": [_raw_play_card("9", "Spades")],
            },
            "hands": {
                "High Card": {
                    "level": 1,
                    "chips": 5,
                    "mult": 1,
                    "played": 1,
                    "played_this_round": 1,
                }
            },
        }
    )
    assert eye_view.best_plays is not None
    assert eye_view.best_plays[0].est == 0
    assert eye_view.best_plays[0].clears is False
    assert eye_view.best_plays[0].note is not None
    assert "The Eye" in eye_view.best_plays[0].note
    assert eye_view.best_plays[0].calc is None
    assert "calc" not in eye_view.to_dict()["best_plays"][0]


@pytest.mark.parametrize(
    "empty_tags",
    [None, [], {}],
    ids=["none", "empty_list", "empty_object"],
)
def test_raw_tags_accepts_empty_tables_and_omits_active_tags(
    empty_tags: Any,
) -> None:
    raw = RawGameState.model_validate(
        {"state": "SHOP", "tags": empty_tags}
    )
    assert raw.tags == []
    view = StateView.from_raw(raw)
    assert view.active_tags is None
    assert "active_tags" not in view.to_dict()


def test_state_view_exposes_active_tags_and_omits_empty_effect() -> None:
    raw = RawGameState.model_validate(
        {
            "state": "BLIND_SELECT",
            "tags": [
                {
                    "key": "tag_buffoon",
                    "name": "Buffoon Tag",
                    "effect": "Shop has a free Mega Buffoon Pack",
                },
                {
                    "key": "tag_orbital",
                    "name": "Orbital Tag",
                    "effect": "Upgrade Pair by 3 levels",
                },
                {"key": "tag_blank", "name": "", "effect": None},
            ],
        }
    )
    assert [tag.key for tag in raw.tags] == [
        "tag_buffoon",
        "tag_orbital",
        "tag_blank",
    ]
    assert raw.tags[2].effect == ""

    view = StateView.from_raw(raw)
    assert view.active_tags is not None
    assert len(view.active_tags) == 3
    assert view.active_tags[0].name == "Buffoon Tag"
    assert view.active_tags[0].effect == "Shop has a free Mega Buffoon Pack"
    assert view.active_tags[1].name == "Orbital Tag"
    dumped = view.to_dict()
    assert dumped["active_tags"] == [
        {
            "name": "Buffoon Tag",
            "effect": "Shop has a free Mega Buffoon Pack",
        },
        {
            "name": "Orbital Tag",
            "effect": "Upgrade Pair by 3 levels",
        },
        {"name": "tag_blank"},
    ]


_STANDARD_XMULT_ALERT = (
    "乘区预警: 已到中后期且缺少 ×Mult 乘区，商店优先补乘倍小丑或玻璃/钢铁牌"
)
_PLASMA_XMULT_ALERT = (
    "等离子乘区预警: 等离子高底注需单侧极致爆发"
    "（超高筹码或 ×Mult/玻璃红封重触发），勿平均分散三乘区"
)


def _shop_mult_alerts(
    *,
    deck: str | None,
    ante_num: int,
    joker_cards: list[dict[str, Any]] | None = None,
    boss_score: int = 600,
) -> list[str]:
    jokers = joker_cards or []
    payload: dict[str, Any] = {
        "state": "SHOP",
        "ante_num": ante_num,
        "money": 30,
        "jokers": {"count": len(jokers), "limit": 5, "cards": jokers},
        "blinds": {
            "boss": {
                "type": "BOSS",
                "status": "UPCOMING",
                "name": "The Wall",
                "score": boss_score,
            }
        },
    }
    if deck is not None:
        payload["deck"] = deck
    return StateView.from_raw(payload).alerts or []


def test_shop_xmult_warning_non_plasma_behavior_is_unchanged() -> None:
    assert _STANDARD_XMULT_ALERT in _shop_mult_alerts(deck=None, ante_num=4)
    assert _STANDARD_XMULT_ALERT in _shop_mult_alerts(deck="RED", ante_num=4)
    # 非 PLASMA 牌组即使持有高筹码核心，仍保留原有三乘区补齐提醒。
    assert _STANDARD_XMULT_ALERT in _shop_mult_alerts(
        deck="RED",
        ante_num=6,
        joker_cards=[_raw_joker("j_stuntman")],
    )
    assert not any(
        "乘区预警" in alert
        for alert in _shop_mult_alerts(deck="RED", ante_num=3)
    )
    assert not any(
        "乘区预警" in alert
        for alert in _shop_mult_alerts(
            deck="RED",
            ante_num=6,
            joker_cards=[_raw_joker("j_cavendish")],
        )
    )
    hidden_alerts = _shop_mult_alerts(
        deck="RED",
        ante_num=6,
        joker_cards=[_raw_joker("j_stuntman", hidden=True)],
    )
    assert any("公平模式" in alert for alert in hidden_alerts)
    assert not any("乘区预警" in alert for alert in hidden_alerts)


def test_shop_xmult_warning_adapts_to_plasma_deck() -> None:
    # 前中期没有 ×Mult 时不再套用普通牌组“必须三乘区均配”的文案。
    early_alerts = _shop_mult_alerts(deck="PLASMA", ante_num=4)
    assert not any(_STANDARD_XMULT_ALERT in alert for alert in early_alerts)
    assert any(
        "等离子提示" in alert and "不必强凑三乘区" in alert
        for alert in early_alerts
    )
    assert not any("等离子乘区预警" in alert for alert in early_alerts)

    # 前中期已有强筹码引擎时，不再催着补 ×Mult/三乘区。
    chip_core_early = _shop_mult_alerts(
        deck="PLASMA",
        ante_num=5,
        joker_cards=[_raw_joker("j_blue_joker")],
    )
    assert not any(
        "乘区预警" in alert or "等离子" in alert
        for alert in chip_core_early
    )

    # ante >= 6 且缺少高筹码核心时，改为等离子高底注单侧爆发提示。
    mid_alerts = _shop_mult_alerts(
        deck="PLASMA",
        ante_num=6,
        joker_cards=[_raw_joker("j_abstract")],
    )
    assert any(alert == _PLASMA_XMULT_ALERT for alert in mid_alerts)
    assert not any(_STANDARD_XMULT_ALERT in alert for alert in mid_alerts)

    # 牌组大小写与首尾空白不影响识别。
    assert _PLASMA_XMULT_ALERT in _shop_mult_alerts(
        deck=" plasma ", ante_num=6
    )

    # 已持有 ×Mult 小丑时所有牌组都不提示。
    assert not any(
        "乘区预警" in alert
        for alert in _shop_mult_alerts(
            deck="PLASMA",
            ante_num=8,
            joker_cards=[_raw_joker("j_cavendish")],
            boss_score=200_000,
        )
    )

    # 公平模式存在翻面小丑时，不能臆断缺少 ×Mult。
    hidden_alerts = _shop_mult_alerts(
        deck="PLASMA",
        ante_num=8,
        joker_cards=[_raw_joker("j_stuntman", hidden=True)],
        boss_score=200_000,
    )
    assert any("公平模式" in alert for alert in hidden_alerts)
    assert not any("乘区预警" in alert for alert in hidden_alerts)


@pytest.mark.parametrize(
    "chip_core_key",
    [
        "j_stuntman",
        "j_bull",
        "j_banner",
        "j_arrowhead",
        "j_blue_joker",
        "j_runner",
        "j_wee",
    ],
)
def test_plasma_chip_core_suppresses_xmult_warning_until_pressure(
    chip_core_key: str,
) -> None:
    core = [_raw_joker(chip_core_key)]
    # 常规 ante 6/7 目标分下，已有高筹码核心则不提示。
    for ante_num in (6, 7):
        alerts = _shop_mult_alerts(
            deck="PLASMA", ante_num=ante_num, joker_cards=core
        )
        assert not any(
            "乘区预警" in alert or "等离子" in alert for alert in alerts
        )

    # 高底注目标分压力大（boss >= 100000 或 ante >= 8）时恢复等离子提醒。
    score_pressure = _shop_mult_alerts(
        deck="PLASMA",
        ante_num=7,
        joker_cards=core,
        boss_score=100_000,
    )
    assert _PLASMA_XMULT_ALERT in score_pressure
    assert _PLASMA_XMULT_ALERT in _shop_mult_alerts(
        deck="PLASMA",
        ante_num=8,
        joker_cards=core,
        boss_score=600,
    )
    assert not any(
        "乘区预警" in alert
        for alert in _shop_mult_alerts(
            deck="PLASMA",
            ante_num=7,
            joker_cards=core,
            boss_score=99_999,
        )
    )


def test_deck_summary_counts_hidden_deck_while_hand_and_jokers_stay_masked() -> None:
    hidden_deck = [
        _raw_play_card(
            "Ace",
            "Spades",
            enhancement="Glass Card",
            seal="Red Seal",
            hidden=True,
        ),
        _raw_play_card(
            "King", "Hearts", enhancement="Steel Card", hidden=True
        ),
        _raw_play_card("Queen", "Hearts", edition="Polychrome", hidden=True),
        _raw_play_card("7", "Clubs", hidden=True),
        _raw_play_card("7", "Diamonds", hidden=True),
        _raw_play_card(
            "4", "Spades", enhancement="Wild Card", hidden=True
        ),
        _raw_play_card(
            None, None, enhancement="Stone Card", hidden=True
        ),
        _raw_play_card("3", "Spades", seal="Blue Seal", hidden=True),
    ]
    hidden_hand_card = _raw_play_card(
        "Ace",
        "Spades",
        enhancement="Glass Card",
        edition="Polychrome",
        seal="Red Seal",
        hidden=True,
        highlight=True,
    )
    hidden_joker = _raw_joker(
        "j_cavendish",
        hidden=True,
        effect="×3 Mult",
        edition="Polychrome",
        sell=9,
    )
    raw = RawGameState.model_validate(
        {
            "state": "SELECTING_HAND",
            "cards": {
                "count": len(hidden_deck),
                "limit": 0,
                "cards": hidden_deck,
            },
            "hand": {
                "count": 2,
                "limit": 8,
                "cards": [_raw_play_card("9", "Hearts"), hidden_hand_card],
            },
            "jokers": {
                "count": 2,
                "limit": 5,
                "cards": [_raw_joker("j_abstract"), hidden_joker],
            },
        }
    )
    view = StateView.from_raw(raw)
    assert view.deck_size == 8
    assert view.deck_summary is not None
    dumped = view.to_dict()
    assert dumped["deck_summary"] == {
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

    # 手牌与小丑仍严格脱敏，暗牌不进入 best_plays。
    assert dumped["hand"][1] == {
        "i": 1,
        "rank": "?",
        "suit": "?",
        "face_down": True,
        "highlighted": True,
    }
    assert dumped["jokers"][1] == {
        "i": 1,
        "name": "Face-down Joker",
        "face_down": True,
    }
    hidden_hand_json = json.dumps(dumped["hand"][1], ensure_ascii=False)
    hidden_joker_json = json.dumps(dumped["jokers"][1], ensure_ascii=False)
    for forbidden in (
        "Ace",
        "Spades",
        "Glass",
        "Polychrome",
        "Red Seal",
        "raw_Ace_Spades",
    ):
        assert forbidden not in hidden_hand_json
    for forbidden in (
        "Cavendish",
        "j_cavendish",
        "×3 Mult",
        "Polychrome",
    ):
        assert forbidden not in hidden_joker_json
    assert view.best_plays is not None
    assert all(play.indices == [0] for play in view.best_plays)

    all_hidden = StateView.from_raw(
        RawGameState.model_validate(
            {
                "state": "SELECTING_HAND",
                "cards": {
                    "count": len(hidden_deck),
                    "limit": 0,
                    "cards": hidden_deck,
                },
                "hand": {
                    "count": 1,
                    "limit": 8,
                    "cards": [hidden_hand_card],
                },
            }
        )
    )
    assert all_hidden.best_plays == []
    assert all_hidden.deck_summary is not None
    assert all_hidden.deck_summary.aces == 1


def test_state_view_eval_unmodeled_is_redacted_and_omitted_when_clean() -> None:
    visible = _selecting_view(
        [_raw_play_card("9", "Spades")],
        joker_cards=[
            _raw_joker("j_misprint", label="Misprint", effect="随机倍率")
        ],
    )
    assert visible.eval_unmodeled == ["Misprint"]
    dumped = visible.to_dict()
    assert dumped["eval_unmodeled"] == ["Misprint"]
    assert dumped["best_plays"][0]["calc"] == "14C×1M"

    hidden_a = _selecting_view(
        [_raw_play_card("9", "Spades")],
        joker_cards=[
            _raw_joker(
                "j_bloodstone",
                hidden=True,
                label="Bloodstone",
                effect="打出的 红桃牌 有1/2几率 给予X3倍率",
            )
        ],
    )
    hidden_b = _selecting_view(
        [_raw_play_card("9", "Spades")],
        joker_cards=[
            _raw_joker(
                "j_misprint",
                hidden=True,
                label="Misprint",
                effect="随机倍率",
            )
        ],
    )
    assert hidden_a.to_dict() == hidden_b.to_dict()
    assert hidden_a.eval_unmodeled is None
    assert "eval_unmodeled" not in hidden_a.to_dict()
    serialized = json.dumps(hidden_a.to_dict(), ensure_ascii=False)
    for forbidden in ("Misprint", "Bloodstone", "j_misprint", "j_bloodstone"):
        assert forbidden not in serialized

    clean = _selecting_view(
        [_raw_play_card("9", "Spades")],
        joker_cards=[
            _raw_joker(
                "j_jolly",
                effect="如果打出的牌中 包含对子 +8倍率",
            ),
            _raw_joker("j_four_fingers"),
            _raw_joker(
                "j_ancient",
                effect="打出的红桃牌 在计分时 会给予X1.5倍率",
            ),
            _raw_joker(
                "j_abstract",
                effect="每有一张小丑牌 +3倍率 （当前为+3倍率）",
            ),
        ],
    )
    assert clean.eval_unmodeled is None
    assert "eval_unmodeled" not in clean.to_dict()

    shop = StateView.from_raw(
        RawGameState.model_validate(
            {
                "state": "SHOP",
                "jokers": {
                    "count": 1,
                    "limit": 5,
                    "cards": [
                        _raw_joker(
                            "j_misprint",
                            label="Misprint",
                            effect="随机倍率",
                        )
                    ],
                },
            }
        )
    )
    assert shop.eval_unmodeled is None
    assert "eval_unmodeled" not in shop.to_dict()


def test_state_view_bc67392b_ancient_snapshot_projects_calc_and_no_unmodeled() -> None:
    hand = [
        _raw_play_card("Queen", "Spades"),
        _raw_play_card("Jack", "Spades"),
        _raw_play_card("Jack", "Hearts"),
        _raw_play_card("T", "Hearts"),
        _raw_play_card("9", "Clubs"),
        _raw_play_card("5", "Hearts"),
        _raw_play_card("4", "Hearts"),
        _raw_play_card("4", "Clubs"),
    ]
    jokers = [
        _raw_joker(
            "j_jolly",
            effect="如果打出的牌中 包含对子 +8倍率",
            edition="FOIL",
        ),
        _raw_joker(
            "j_four_fingers",
            effect="所有同花和 顺子都可以 由4张牌组成",
        ),
        _raw_joker(
            "j_wrathful_joker",
            effect="打出的 黑桃花色牌 在计分时给予+3倍率",
        ),
        _raw_joker(
            "j_abstract",
            effect="每有一张小丑牌 +3倍率 （当前为+15倍率）",
        ),
        _raw_joker(
            "j_ancient",
            effect="打出的红桃牌 在计分时 会给予X1.5倍率 回合结束时改变需求花色",
        ),
    ]
    view = StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "round_num": 7,
            "ante_num": 5,
            "money": 19,
            "deck": "PLASMA",
            "hands": {
                "Flush": {
                    "level": 2,
                    "chips": 50,
                    "mult": 6,
                    "played": 3,
                    "played_this_round": 0,
                },
                "Straight": {
                    "level": 4,
                    "chips": 120,
                    "mult": 13,
                    "played": 5,
                    "played_this_round": 0,
                },
            },
            "round": {
                "chips": 0,
                "hands_left": 4,
                "discards_left": 0,
            },
            "blinds": {
                "small": {
                    "type": "SMALL",
                    "status": "CURRENT",
                    "name": "Small Blind",
                    "score": 22000,
                }
            },
            "hand": {
                "count": len(hand),
                "limit": 8,
                "cards": hand,
            },
            "jokers": {
                "count": len(jokers),
                "limit": 5,
                "cards": jokers,
            },
        }
    )
    assert view.eval_unmodeled is None
    dumped = view.to_dict()
    assert "eval_unmodeled" not in dumped
    assert view.best_plays is not None and view.best_plays
    top = view.best_plays[0]
    assert top.indices == [0, 1, 2, 3, 4]
    assert top.hand == "Straight"
    assert top.est == 20164
    assert top.calc == "219C×65.75M→等离子"
    assert dumped["best_plays"][0]["calc"] == "219C×65.75M→等离子"


def _draw_hint_deck_raw() -> list[dict[str, Any]]:
    ranks = ["2", "3", "5", "6", "7", "9", "T", "J", "Q"]
    all_ranks = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
    return (
        [_raw_play_card(rank, "Hearts") for rank in ranks]
        + [_raw_play_card(rank, "Spades") for rank in all_ranks]
        + [_raw_play_card(rank, "Clubs") for rank in all_ranks]
        + [_raw_play_card(rank, "Diamonds") for rank in all_ranks[:5]]
    )


def _draw_hint_hand_raw(
    *,
    hidden_identity: tuple[str, str] | None = None,
    highlighted_index: int | None = None,
) -> list[dict[str, Any]]:
    cards = [
        _raw_play_card("Ace", "Hearts"),
        _raw_play_card("King", "Hearts"),
        _raw_play_card("8", "Hearts"),
        _raw_play_card("4", "Hearts"),
        _raw_play_card("9", "Spades"),
        _raw_play_card("7", "Spades"),
        _raw_play_card("6", "Clubs"),
        _raw_play_card("3", "Diamonds"),
    ]
    if hidden_identity is not None:
        rank, suit = hidden_identity
        cards[3] = _raw_play_card(
            rank, suit, enhancement="Bonus Card", hidden=True
        )
    if highlighted_index is not None:
        cards[highlighted_index] = _raw_play_card(
            "4", "Hearts", highlight=True
        )
    return cards


def _draw_hint_state(
    *,
    target_score: int = 10000,
    discards_left: int = 3,
    include_cards: bool = True,
    deck_cards: list[dict[str, Any]] | None = None,
    hand: list[dict[str, Any]] | None = None,
    jokers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "state": "SELECTING_HAND",
        "deck": "RED",
        "round": {
            "chips": 0,
            "hands_left": 4,
            "discards_left": discards_left,
        },
        "blinds": {
            "small": {
                "type": "SMALL",
                "status": "CURRENT",
                "name": "Small Blind",
                "score": target_score,
            }
        },
        "hand": {
            "count": 8,
            "limit": 8,
            "cards": hand if hand is not None else _draw_hint_hand_raw(),
        },
        "jokers": {
            "count": len(jokers or []),
            "limit": 5,
            "cards": jokers or [],
        },
    }
    if include_cards:
        cards = deck_cards if deck_cards is not None else _draw_hint_deck_raw()
        payload["cards"] = {
            "count": len(cards),
            "limit": 0,
            "cards": cards,
        }
    return payload


def test_state_view_draw_hints_exposure_and_trigger_conditions() -> None:
    view = StateView.from_raw(_draw_hint_state())
    assert view.draw_hints is not None and view.draw_hints
    flush = next(
        hint for hint in view.draw_hints if hint.target == "Flush(H)"
    )
    assert flush.discard == [4, 5, 6, 7]
    assert flush.hit_pct == 66
    assert flush.est_if_hit > 0
    assert "红桃" in flush.outs
    dumped = view.to_dict()
    assert set(dumped["draw_hints"][0]) == {
        "discard",
        "target",
        "outs",
        "hit_pct",
        "est_if_hit",
    }
    assert dumped["draw_hints"][0]["discard"] == [4, 5, 6, 7]

    # 已有可过关出牌时不再给听牌建议。
    cleared = StateView.from_raw(_draw_hint_state(target_score=1))
    assert cleared.best_plays and any(
        play.clears for play in cleared.best_plays
    )
    assert cleared.draw_hints is None
    assert "draw_hints" not in cleared.to_dict()

    # 没有弃牌次数 / 没有公开牌堆明细 -> 省略。
    no_discards = StateView.from_raw(
        _draw_hint_state(discards_left=0)
    )
    assert no_discards.draw_hints is None
    assert "draw_hints" not in no_discards.to_dict()
    no_cards = StateView.from_raw(_draw_hint_state(include_cards=False))
    assert no_cards.draw_hints is None
    assert "draw_hints" not in no_cards.to_dict()
    empty_cards = StateView.from_raw(_draw_hint_state(deck_cards=[]))
    assert empty_cards.draw_hints is None

    # 没有任何听牌路线时也省略。
    no_route_hand = [
        _raw_play_card("2", "Spades"),
        _raw_play_card("4", "Hearts"),
        _raw_play_card("6", "Clubs"),
        _raw_play_card("8", "Diamonds"),
        _raw_play_card("T", "Spades"),
    ]
    no_route = StateView.from_raw(
        _draw_hint_state(hand=no_route_hand)
    )
    assert no_route.draw_hints is None
    assert "draw_hints" not in no_route.to_dict()


def test_state_view_draw_hints_highlighted_and_hidden_are_fair() -> None:
    highlighted = StateView.from_raw(
        _draw_hint_state(
            hand=_draw_hint_hand_raw(highlighted_index=3)
        )
    )
    assert highlighted.draw_hints is not None
    flush = next(
        hint
        for hint in highlighted.draw_hints
        if hint.target == "Flush(H)"
    )
    assert 3 in flush.discard
    assert flush.discard == [3, 4, 5, 6, 7]

    four_fingers = [
        _raw_joker(
            "j_four_fingers",
            effect="所有同花和 顺子都可以 由4张牌组成",
        )
    ]
    view_a = StateView.from_raw(
        _draw_hint_state(
            hand=_draw_hint_hand_raw(
                hidden_identity=("4", "Hearts")
            ),
            jokers=four_fingers,
        )
    )
    view_b = StateView.from_raw(
        _draw_hint_state(
            hand=_draw_hint_hand_raw(
                hidden_identity=("2", "Spades")
            ),
            jokers=four_fingers,
        )
    )
    assert view_a.draw_hints is not None and view_b.draw_hints is not None
    assert view_a.draw_hints == view_b.draw_hints
    assert view_a.to_dict()["draw_hints"] == view_b.to_dict()["draw_hints"]
    hidden_flush = next(
        hint
        for hint in view_a.draw_hints
        if hint.target == "Flush(H)"
    )
    assert 3 in hidden_flush.discard
    assert hidden_flush.hit_pct == round(
        (1 - math.comb(31, 5) / math.comb(40, 5)) * 100
    )


def test_state_view_projects_joker_reorder_and_no_glass_safety_candidates() -> None:
    straight_view = StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "deck": "PLASMA",
            "round": {"chips": 0, "hands_left": 4, "discards_left": 3},
            "blinds": {
                "small": {
                    "type": "SMALL",
                    "status": "CURRENT",
                    "name": "Small Blind",
                    "score": 3000,
                }
            },
            "hand": {
                "count": 5,
                "limit": 8,
                "cards": [
                    _raw_play_card("J", "Spades"),
                    _raw_play_card("T", "Clubs"),
                    _raw_play_card("9", "Diamonds"),
                    _raw_play_card("8", "Clubs"),
                    _raw_play_card("7", "Clubs"),
                ],
            },
            "jokers": {
                "count": 5,
                "limit": 5,
                "cards": [
                    _raw_joker(
                        "j_smiley",
                        effect="打出的人头牌 在计分时 给予+5倍率",
                    ),
                    _raw_joker(
                        "j_lusty_joker",
                        effect="打出的 红桃花色牌 在计分时给予+3倍率",
                        edition="HOLO",
                    ),
                    _raw_joker(
                        "j_photograph",
                        effect="打出的第一张人头牌 在计分时 会给予X2倍率",
                    ),
                    _raw_joker(
                        "j_blueprint",
                        effect="复制 右侧小丑牌的能力",
                    ),
                    _raw_joker(
                        "j_trio",
                        effect="如果打出的牌中 包含三条 X3倍率",
                    ),
                ],
            },
        }
    )
    assert straight_view.best_plays is not None
    straight = next(
        play
        for play in straight_view.best_plays
        if play.hand == "Straight"
    )
    assert straight.est == 2601 and straight.clears is False
    assert straight.note is not None
    assert "reorder_jokers(order=[0, 1, 3, 2, 4])" in straight.note
    assert "~3600" in straight.note and "可过关" in straight.note
    dumped_straight = next(
        play
        for play in straight_view.to_dict()["best_plays"]
        if play["hand"] == "Straight"
    )
    assert dumped_straight["note"] == straight.note

    hand = [
        _raw_play_card("A", "Clubs", enhancement="Glass Card"),
        _raw_play_card("A", "Diamonds"),
        _raw_play_card("K", "Hearts"),
        _raw_play_card("K", "Clubs"),
        _raw_play_card("K", "Diamonds"),
        _raw_play_card("T", "Clubs"),
        _raw_play_card("T", "Diamonds"),
        _raw_play_card("3", "Hearts"),
        _raw_play_card("2", "Diamonds"),
    ]
    full_house_view = StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "deck": "PLASMA",
            "round": {"chips": 0, "hands_left": 4, "discards_left": 3},
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "CURRENT",
                    "name": "The Pillar",
                    "effect": "在这一底注中 打出过的牌都被削弱",
                    "score": 20000,
                }
            },
            "hand": {"count": 9, "limit": 9, "cards": hand},
            "jokers": {
                "count": 5,
                "limit": 5,
                "cards": [
                    _raw_joker(
                        "j_gluttenous_joker",
                        effect="打出的 梅花花色牌 在计分时给予+3倍率",
                    ),
                    _raw_joker(
                        "j_smiley",
                        effect="打出的人头牌 在计分时 给予+5倍率",
                    ),
                    _raw_joker("j_juggler", effect="手牌上限+1"),
                    _raw_joker(
                        "j_blueprint",
                        effect="复制 右侧小丑牌的能力",
                    ),
                    _raw_joker(
                        "j_trio",
                        effect="如果打出的牌中 包含三条 X3倍率",
                    ),
                ],
            },
            "hands": {
                "Full House": {
                    "order": 7,
                    "level": 3,
                    "chips": 90,
                    "mult": 8,
                    "played": 3,
                    "played_this_round": 0,
                }
            },
        }
    )
    assert full_house_view.best_plays is not None
    assert len(full_house_view.best_plays) <= 4
    full_houses = [
        play
        for play in full_house_view.best_plays
        if play.hand == "Full House"
    ]
    assert len(full_houses) == 2
    assert full_houses[0].indices == [2, 3, 4, 5, 6]
    assert full_houses[0].est == 40000 and full_houses[0].clears is True
    assert full_houses[0].note is None
    assert full_houses[1].indices == [0, 1, 2, 3, 4]
    assert full_houses[1].est == 56169 and full_houses[1].clears is True
    assert full_houses[1].note is not None
    assert "玻璃" in full_houses[1].note
    dumped_full_houses = [
        play
        for play in full_house_view.to_dict()["best_plays"]
        if play["hand"] == "Full House"
    ]
    assert [play["indices"] for play in dumped_full_houses] == [
        [2, 3, 4, 5, 6],
        [0, 1, 2, 3, 4],
    ]


def test_state_view_projects_draw_hints_pair_to_trips_from_snapshot() -> None:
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
    suit_counts = {
        "Spades": 10,
        "Hearts": 6,
        "Clubs": 10,
        "Diamonds": 9,
    }
    deck = [
        _raw_play_card(rank, suit)
        for rank, suit in zip(
            [
                rank
                for rank, count in rank_counts.items()
                for _ in range(count)
            ],
            [
                suit
                for suit, count in suit_counts.items()
                for _ in range(count)
            ],
        )
    ]
    assert len(deck) == 35
    view = StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "deck": "PLASMA",
            "round": {"chips": 0, "hands_left": 4, "discards_left": 1},
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "CURRENT",
                    "name": "The Wheel",
                    "effect": "抽到的牌 会是背面朝上",
                    "score": 44000,
                }
            },
            "hand": {
                "count": 8,
                "limit": 8,
                "cards": [
                    _raw_play_card("A", "Hearts"),
                    _raw_play_card("K", "Hearts"),
                    _raw_play_card("Q", "Clubs"),
                    _raw_play_card("9", "Hearts"),
                    _raw_play_card(
                        "8", "Clubs", enhancement="Glass Card"
                    ),
                    _raw_play_card("7", "Spades"),
                    _raw_play_card("7", "Hearts"),
                    _raw_play_card("5", "Diamonds"),
                ],
            },
            "jokers": {
                "count": 5,
                "limit": 5,
                "cards": [
                    _raw_joker(
                        "j_smiley",
                        effect="打出的人头牌 在计分时 给予+5倍率",
                    ),
                    _raw_joker(
                        "j_lusty_joker",
                        effect="打出的 红桃花色牌 在计分时给予+3倍率",
                        edition="HOLO",
                    ),
                    _raw_joker(
                        "j_photograph",
                        effect="打出的第一张人头牌 在计分时 会给予X2倍率",
                    ),
                    _raw_joker(
                        "j_blueprint",
                        effect="复制 右侧小丑牌的能力",
                    ),
                    _raw_joker(
                        "j_trio",
                        effect="如果打出的牌中 包含三条 X3倍率",
                    ),
                ],
            },
            "cards": {"count": 35, "limit": 0, "cards": deck},
            "hands": {
                "Full House": {
                    "order": 7,
                    "level": 3,
                    "chips": 90,
                    "mult": 8,
                    "played": 4,
                    "played_this_round": 0,
                }
            },
        }
    )
    assert view.best_plays is not None
    assert all(not play.clears for play in view.best_plays)
    assert view.draw_hints is not None
    three_kind = next(
        hint for hint in view.draw_hints if hint.target == "Three of a Kind"
    )
    flush = next(
        hint for hint in view.draw_hints if hint.target == "Flush(H)"
    )
    assert three_kind.discard == [0, 1, 2, 3, 7]
    assert three_kind.outs == "7×2张"
    assert three_kind.hit_pct == 27
    assert three_kind.est_if_hit == 9409
    assert flush.est_if_hit == 3844
    assert view.draw_hints[0].target == "Three of a Kind"
    dumped = view.to_dict()
    assert dumped["draw_hints"][0]["target"] == "Three of a Kind"
    assert dumped["draw_hints"][0]["est_if_hit"] == 9409


@pytest.mark.parametrize("state_name", ["SHOP", "SMODS_BOOSTER_OPENED"])
def test_shop_like_states_include_played_hand_stats(
    state_name: str,
) -> None:
    hands = {
        "High Card": {
            "level": 1,
            "chips": 5,
            "mult": 1,
            "played": 7,
            "played_this_round": 0,
        },
        "Pair": {
            "level": 3,
            "chips": 40,
            "mult": 4,
            "played": 2,
            "played_this_round": 0,
        },
        "Flush": {
            "level": 1,
            "chips": 35,
            "mult": 4,
            "played": 1,
            "played_this_round": 0,
        },
        "Straight": {
            "level": 1,
            "chips": 30,
            "mult": 4,
            "played": 0,
            "played_this_round": 0,
        },
    }
    view = StateView.from_raw(
        RawGameState.model_validate(
            {"state": state_name, "hands": hands}
        )
    )
    assert view.hand_stats is not None
    assert set(view.hand_stats) == {"High Card", "Pair", "Flush"}
    assert view.hand_stats["High Card"].played == 7
    assert view.hand_stats["Pair"].chips == 40

    selecting = StateView.from_raw(
        RawGameState.model_validate(
            {"state": "SELECTING_HAND", "hands": hands}
        )
    )
    assert selecting.hand_stats is not None
    assert set(selecting.hand_stats) == {"Pair"}


def test_verdant_leaf_alerts_in_shop_blind_select_and_selecting_hand() -> None:
    boss = {
        "type": "BOSS",
        "status": "UPCOMING",
        "name": "The Verdant Leaf",
        "effect": "All cards are debuffed until 1 Joker sold",
        "score": 1200,
    }
    shop = StateView.from_raw(
        {
            "state": "SHOP",
            "ante_num": 3,
            "money": 10,
            "blinds": {"boss": boss},
        }
    )
    shop_alerts = shop.alerts or []
    warning = next(
        alert for alert in shop_alerts if alert.startswith("翠绿之叶警告")
    )
    assert "切勿在商店提前卖小丑" in warning
    assert "SELECTING_HAND" in warning
    assert "当场卖 1 张小丑" in warning
    assert "垫子小丑" in warning

    # 通过中文效果文本也能识别（即便 Boss 名称不是 The Verdant Leaf）。
    preview = StateView.from_raw(
        {
            "state": "BLIND_SELECT",
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "SELECT",
                    "name": "Custom Boss",
                    "effect": "所有牌被削弱，直到售出1张小丑牌",
                    "score": 1200,
                }
            },
        }
    )
    assert any(
        alert.startswith("翠绿之叶警告")
        for alert in (preview.alerts or [])
    )

    current_blinds = {
        "boss": {
            "type": "BOSS",
            "status": "CURRENT",
            "name": "The Verdant Leaf",
            "effect": "All cards are debuffed until 1 Joker sold",
            "score": 600,
        }
    }
    active = _selecting_view(
        [_raw_play_card("9", "Hearts", debuff=True)],
        blinds=current_blinds,
    )
    active_alerts = active.alerts or []
    assert active_alerts[0].startswith("当前所有牌被削弱")
    assert "shop_action(sell)" in active_alerts[0]
    assert "非核心小丑" in active_alerts[0]
    assert any(
        alert.startswith("Boss 限制:")
        for alert in active_alerts[1:]
    )

    cleared = _selecting_view(
        [_raw_play_card("9", "Hearts", debuff=False)],
        blinds=current_blinds,
    )
    cleared_alerts = cleared.alerts or []
    assert not any(
        "当前所有牌被削弱" in alert or "shop_action(sell)" in alert
        for alert in cleared_alerts
    )
    assert any("已卖出小丑解除削弱" in alert for alert in cleared_alerts)


def test_decay_jokers_are_clean_in_eval_unmodeled() -> None:
    view = _selecting_view(
        [_raw_play_card("9", "Hearts")],
        joker_cards=[
            _raw_joker(
                "j_ice_cream",
                effect="+60筹码 每次出牌后 -5筹码",
                label="Ice Cream",
            ),
            _raw_joker(
                "j_popcorn",
                effect="+20倍率 每回合结束时 -4倍率",
                label="Popcorn",
            ),
            _raw_joker(
                "j_ramen",
                effect="X2倍率 每弃掉1张牌失去X0.01倍率",
                label="Ramen",
            ),
            _raw_joker(
                "j_bootstraps",
                effect="每拥有$5 +2倍率 （当前为+14倍率）",
                label="Bootstraps",
            ),
        ],
    )
    assert view.eval_unmodeled is None
    assert "eval_unmodeled" not in view.to_dict()


def test_power_hint_projection_fairness_and_stage_boundaries() -> None:
    shop = StateView.from_raw(
        {
            "state": "SHOP",
            "money": 20,
            "hands": {
                "Pair": {
                    "level": 3,
                    "chips": 40,
                    "mult": 4,
                    "played": 2,
                },
                "Flush": {
                    "level": 1,
                    "chips": 35,
                    "mult": 4,
                    "played": 10,
                },
            },
            "jokers": {
                "count": 1,
                "limit": 5,
                "cards": [
                    _raw_joker(
                        "j_abstract",
                        effect="+3 Mult for each Joker card (+9 Mult)",
                    )
                ],
            },
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "UPCOMING",
                    "name": "The Hook",
                    "score": 3000,
                }
            },
        }
    )
    assert shop.power_hint == {
        "hand": "Pair",
        "level": 3,
        "est": 806,
        "calc": "62C×13M",
        "vs_boss": 3000,
        "hands_est": 4,
    }
    assert shop.to_dict()["power_hint"] == shop.power_hint

    blind_select = StateView.from_raw(
        {
            "state": "BLIND_SELECT",
            "hands": {
                "High Card": {
                    "level": 1,
                    "chips": 5,
                    "mult": 1,
                    "played": 7,
                },
                "Flush": {
                    "level": 1,
                    "chips": 35,
                    "mult": 4,
                    "played": 10,
                },
            },
            "blinds": {
                "boss": {
                    "type": "BOSS",
                    "status": "SELECT",
                    "name": "The Hook",
                    "score": 600,
                }
            },
        }
    )
    assert blind_select.power_hint is not None
    assert blind_select.power_hint["hand"] == "Flush"
    assert blind_select.power_hint["est"] == 340
    assert blind_select.power_hint["hands_est"] == 2

    selecting = _selecting_view([_raw_play_card("9", "Hearts")])
    assert selecting.power_hint is None
    assert "power_hint" not in selecting.to_dict()

    hidden_shop = StateView.from_raw(
        {
            "state": "SHOP",
            "jokers": {
                "count": 1,
                "limit": 5,
                "cards": [
                    _raw_joker(
                        "j_cavendish",
                        hidden=True,
                        effect="×3 Mult",
                        label="Cavendish",
                    )
                ],
            },
        }
    )
    assert hidden_shop.power_hint is None
    assert "power_hint" not in hidden_shop.to_dict()

    unmodeled_shop = StateView.from_raw(
        {
            "state": "SHOP",
            "jokers": {
                "count": 1,
                "limit": 5,
                "cards": [
                    _raw_joker("j_misprint", effect="", label="Misprint")
                ],
            },
        }
    )
    assert unmodeled_shop.power_hint is not None
    assert unmodeled_shop.power_hint["unmodeled"] == ["Misprint"]


def test_state_view_passes_total_played_counts_to_supernova_best_plays_and_hints() -> None:
    hand = [
        _raw_play_card("2", "Spades"),
        _raw_play_card("2", "Hearts"),
        _raw_play_card("K", "Clubs"),
        _raw_play_card("7", "Diamonds"),
        _raw_play_card("8", "Spades"),
        _raw_play_card("9", "Hearts"),
        _raw_play_card("3", "Clubs"),
        _raw_play_card("4", "Diamonds"),
    ]
    deck = [
        _raw_play_card("2", "Clubs"),
        _raw_play_card("2", "Diamonds"),
    ] + [
        _raw_play_card(rank, "Spades")
        for rank in ["5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
    ]
    view = StateView.from_raw(
        {
            "state": "SELECTING_HAND",
            "round": {"chips": 0, "hands_left": 4, "discards_left": 2},
            "blinds": {
                "big": {
                    "type": "BIG",
                    "status": "CURRENT",
                    "name": "Big Blind",
                    "effect": "",
                    "score": 100000,
                }
            },
            "hand": {
                "count": len(hand),
                "limit": 8,
                "highlighted_limit": 5,
                "cards": hand,
            },
            "jokers": {
                "count": 1,
                "limit": 5,
                "cards": [
                    _raw_joker(
                        "j_supernova",
                        effect="把本牌型本赛局打出次数加到倍率上",
                    )
                ],
            },
            "cards": {"count": len(deck), "limit": 0, "cards": deck},
            "hands": {
                "Pair": {
                    "order": 1,
                    "level": 1,
                    "chips": 10,
                    "mult": 2,
                    "played": 5,
                    "played_this_round": 1,
                },
                "Three of a Kind": {
                    "order": 2,
                    "level": 1,
                    "chips": 30,
                    "mult": 3,
                    "played": 4,
                    "played_this_round": 0,
                },
            },
        }
    )
    assert view.best_plays is not None
    pair_play = next(play for play in view.best_plays if play.hand == "Pair")
    # 10+2+2=14 筹码；倍率 2 + Pair 本赛局总打出 5 次 = 7 => 98。
    assert pair_play.est == 98
    assert view.eval_unmodeled is None
    assert view.draw_hints is not None
    trips = next(
        hint for hint in view.draw_hints if hint.target == "Three of a Kind"
    )
    # 三条 10+2+2+2=36 筹码；倍率 3 + 三条总打出 4 次 = 7 => 252。
    assert trips.est_if_hit == 252


def test_state_view_exposes_official_zh_names_for_cards_shop_pack_blinds() -> None:
    def card(key: str, label: str, card_set: str = "JOKER", buy: int = 5) -> dict[str, Any]:
        return {
            "id": 1,
            "key": key,
            "set": card_set,
            "label": label,
            "value": {"effect": ""},
            "state": {},
            "cost": {"buy": buy, "sell": 2},
        }

    raw = RawGameState.model_validate(
        {
            "state": "SHOP",
            "ante_num": 5,
            "jokers": {
                "count": 1,
                "cards": [card("j_hanging_chad", "Hanging Chad")],
            },
            "consumables": {
                "count": 1,
                "cards": [card("c_cryptid", "Cryptid", "CONSUMABLE")],
            },
            "pack": {
                "count": 1,
                "cards": [card("j_drivers_license", "Driver's License")],
            },
            "shop": {
                "count": 1,
                "cards": [card("j_mime", "Mime")],
            },
            "vouchers": {
                "count": 1,
                "cards": [card("v_magic_trick", "Magic Trick", "VOUCHER", 10)],
            },
            "packs": {
                "count": 1,
                "cards": [card("p_arcana_normal_4", "Arcana Pack", "BOOSTER", 4)],
            },
            "blinds": {
                "small": {
                    "type": "SMALL",
                    "status": "UPCOMING",
                    "name": "Small Blind",
                    "score": 300,
                    "tag_name": "Voucher Tag",
                },
                "big": {
                    "type": "BIG",
                    "status": "UPCOMING",
                    "name": "Big Blind",
                    "score": 450,
                    "tag_name": "D6 Tag",
                },
                "boss": {
                    "type": "BOSS",
                    "status": "UPCOMING",
                    "name": "Violet Vessel",
                    "effect": "Very large blind",
                    "score": 600,
                },
            },
        }
    )
    view = StateView.from_raw(raw)
    assert view.jokers[0].zh_name == "未断选票"
    assert view.consumables[0].zh_name == "神秘生物"
    assert view.pack[0].zh_name == "驾驶执照"

    shop_by_key = {offer.key: offer for offer in view.shop}
    assert shop_by_key["j_mime"].zh_name == "哑剧演员"
    assert shop_by_key["v_magic_trick"].zh_name == "魔术"
    assert shop_by_key["p_arcana_normal_4"].zh_name == "秘术包"

    assert view.blinds["small"].zh_name == "小盲注"
    assert view.blinds["small"].tag_zh_name == "优惠券标签"
    assert view.blinds["big"].zh_name == "大盲注"
    assert view.blinds["big"].tag_zh_name == "D6标签"
    assert view.blinds["boss"].zh_name == "靛紫之杯"
    assert view.blinds["boss"].tag_zh_name is None

    dumped = view.to_dict()
    assert dumped["jokers"][0]["zh_name"] == "未断选票"
    assert dumped["consumables"][0]["zh_name"] == "神秘生物"
    assert dumped["pack"][0]["zh_name"] == "驾驶执照"
    assert dumped["blinds"]["small"]["zh_name"] == "小盲注"
    assert dumped["blinds"]["small"]["tag_zh_name"] == "优惠券标签"
    assert "tag_zh_name" not in dumped["blinds"]["boss"]

    # 未知普通扑克牌不会凭空生成官方中文名。
    unknown = RawGameState.model_validate(
        {
            "state": "SHOP",
            "shop": {
                "count": 1,
                "cards": [card("H_K", "King of Hearts", "DEFAULT")],
            },
        }
    )
    assert StateView.from_raw(unknown).shop[0].zh_name is None
    assert "zh_name" not in StateView.from_raw(unknown).to_dict()["shop"][0]
