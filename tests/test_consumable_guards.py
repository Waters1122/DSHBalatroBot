from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from balatro_mcp import create_server
from mock_rpc import MockRPC


class RecordingBackend:
    def __init__(self) -> None:
        self.inner = MockRPC(seed=0)
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    async def call(
        self, method: str, params: dict[str, Any] | None = None
    ) -> Any:
        self.calls.append(
            (method, dict(params) if params is not None else None)
        )
        return await self.inner.call(method, params)

    def clear(self) -> None:
        self.calls.clear()

    def writes(self) -> list[tuple[str, dict[str, Any] | None]]:
        return [
            (method, params)
            for method, params in self.calls
            if method != "gamestate"
        ]


@pytest.fixture(autouse=True)
def isolated_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BALATRO_MEMORY_PATH", str(tmp_path / "memory.json"))
    monkeypatch.setenv(
        "BALATRO_THOUGHT_LOG_PATH", str(tmp_path / "live_thoughts.jsonl")
    )
    monkeypatch.setenv("BALATRO_AUTO_OVERLAY", "0")


async def _payload(
    client: Client, name: str, arguments: dict[str, Any] | None = None
) -> dict[str, Any]:
    result = await client.call_tool(name, arguments or {})
    payload = result.structured_content
    assert isinstance(payload, dict), payload
    return payload


def _make_jokers(
    inner: MockRPC,
    editions: tuple[str | None, ...],
    *,
    eternal: bool = False,
) -> list[dict[str, Any]]:
    jokers: list[dict[str, Any]] = []
    for index, edition in enumerate(editions):
        joker = inner._new_joker(
            "j_joker" if index % 2 == 0 else "j_abstract",
            edition=edition,
        )
        if eternal:
            joker["modifier"]["eternal"] = True
        jokers.append(joker)
    return jokers


def _setup_use_scenario(
    inner: MockRPC,
    card_key: str,
    mode: str,
    editions: tuple[str | None, ...],
    *,
    joker_limit: int = 5,
    eternal: bool = False,
) -> None:
    inner.jokers = _make_jokers(inner, editions, eternal=eternal)
    inner.joker_limit = joker_limit
    if mode == "pack":
        inner.phase = "SMODS_BOOSTER_OPENED"
        inner.pack_cards = [inner._new_consumable(card_key)]
        inner._pack_choices_left = 1
    elif mode == "selecting_hand":
        inner.phase = "SELECTING_HAND"
        inner.consumables = [inner._new_consumable(card_key)]
    elif mode == "shop":
        inner.phase = "SHOP"
        inner.consumables = [inner._new_consumable(card_key)]
    else:  # pragma: no cover
        raise AssertionError(mode)


@pytest.mark.parametrize("mode", ["pack", "selecting_hand", "shop"])
@pytest.mark.parametrize(
    "card_key", ["c_ectoplasm", "c_hex", "c_wheel_of_fortune"]
)
def test_editionless_guard_blocks_without_rpc(
    card_key: str, mode: str
) -> None:
    async def scenario() -> None:
        backend = RecordingBackend()
        inner = backend.inner
        server = create_server(backend)
        invalid_edition_sets: tuple[tuple[str | None, ...], ...] = (
            (),
            ("FOIL",),
            ("HOLO",),
            ("POLYCHROME",),
            ("NEGATIVE",),
            ("FOIL", "HOLO", "POLYCHROME", "NEGATIVE"),
        )
        async with Client(server) as client:
            for editions in invalid_edition_sets:
                _setup_use_scenario(inner, card_key, mode, editions)
                backend.clear()
                payload = await _payload(
                    client,
                    "shop_action",
                    {"action": "use", "target_index": 0},
                )
                assert payload["ok"] is False, (card_key, mode, editions)
                error = payload["error"]
                assert error["code"] == "NOT_ALLOWED", error
                assert "无版本" in error["message"], error
                assert backend.writes() == [], (
                    card_key,
                    mode,
                    editions,
                    backend.calls,
                )
                assert [method for method, _ in backend.calls] == [
                    "gamestate"
                ]
                if mode == "pack":
                    assert "skip" in error["hint"], error
                else:
                    assert "无版本" in error["hint"], error

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["pack", "selecting_hand", "shop"])
@pytest.mark.parametrize(
    "card_key", ["c_ectoplasm", "c_hex", "c_wheel_of_fortune"]
)
def test_editionless_guard_allows_when_one_joker_is_editionless(
    card_key: str, mode: str
) -> None:
    async def scenario() -> None:
        backend = RecordingBackend()
        inner = backend.inner
        _setup_use_scenario(
            inner,
            card_key,
            mode,
            (None, "FOIL", "POLYCHROME"),
            joker_limit=5,
        )
        server = create_server(backend)
        async with Client(server) as client:
            payload = await _payload(
                client,
                "shop_action",
                {"action": "use", "target_index": 0},
            )
        assert payload["ok"] is True, payload
        expected = (
            ("pack", {"card": 0})
            if mode == "pack"
            else ("use", {"consumable": 0})
        )
        assert backend.writes() == [expected]

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["pack", "selecting_hand", "shop"])
def test_ankh_invalid_boundaries_blocked_without_rpc(mode: str) -> None:
    async def scenario() -> None:
        backend = RecordingBackend()
        inner = backend.inner
        server = create_server(backend)
        cases = [
            ("no_jokers", (), 5, False, "没有小丑"),
            ("limit_one", (None,), 1, False, "槽位上限为 1"),
            ("full_non_eternal", (None, None), 2, False, "槽位已满"),
            ("full_all_eternal", (None, None), 2, True, "槽位已满"),
        ]
        async with Client(server) as client:
            for label, editions, limit, eternal, message_part in cases:
                _setup_use_scenario(
                    inner,
                    "c_ankh",
                    mode,
                    editions,
                    joker_limit=limit,
                    eternal=eternal,
                )
                backend.clear()
                payload = await _payload(
                    client,
                    "shop_action",
                    {"action": "use", "target_index": 0},
                )
                assert payload["ok"] is False, (mode, label)
                error = payload["error"]
                assert error["code"] == "NOT_ALLOWED", error
                assert message_part in error["message"], error
                assert backend.writes() == [], (mode, label, backend.calls)
                assert [method for method, _ in backend.calls] == [
                    "gamestate"
                ]
                if mode == "pack":
                    assert "skip" in error["hint"], error

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["pack", "selecting_hand", "shop"])
@pytest.mark.parametrize(
    ("editions", "limit", "eternal"),
    [
        ((None,), 5, False),
        ((None, None), 3, True),
    ],
)
def test_ankh_valid_boundaries_are_allowed(
    mode: str,
    editions: tuple[str | None, ...],
    limit: int,
    eternal: bool,
) -> None:
    async def scenario() -> None:
        backend = RecordingBackend()
        inner = backend.inner
        _setup_use_scenario(
            inner,
            "c_ankh",
            mode,
            editions,
            joker_limit=limit,
            eternal=eternal,
        )
        server = create_server(backend)
        async with Client(server) as client:
            payload = await _payload(
                client,
                "shop_action",
                {"action": "use", "target_index": 0},
            )
        assert payload["ok"] is True, payload
        expected = (
            ("pack", {"card": 0})
            if mode == "pack"
            else ("use", {"consumable": 0})
        )
        assert backend.writes() == [expected]

    asyncio.run(scenario())


def test_pack_joker_is_not_blocked_by_consumable_guard() -> None:
    async def scenario() -> None:
        backend = RecordingBackend()
        inner = backend.inner
        inner.phase = "SMODS_BOOSTER_OPENED"
        inner.pack_cards = [inner._new_joker("j_joker")]
        inner._pack_choices_left = 1
        server = create_server(backend)
        async with Client(server) as client:
            payload = await _payload(
                client,
                "shop_action",
                {"action": "use", "target_index": 0},
            )
        assert payload["ok"] is True, payload
        assert backend.writes() == [("pack", {"card": 0})]

    asyncio.run(scenario())


def test_pack_playing_card_is_not_blocked_by_consumable_guard() -> None:
    async def scenario() -> None:
        backend = RecordingBackend()
        inner = backend.inner
        inner.phase = "SMODS_BOOSTER_OPENED"
        inner.pack_cards = [inner._new_playing_card("S", "A")]
        inner._pack_choices_left = 1
        server = create_server(backend)
        async with Client(server) as client:
            payload = await _payload(
                client,
                "shop_action",
                {"action": "use", "target_index": 0},
            )
        assert payload["ok"] is True, payload
        assert backend.writes() == [("pack", {"card": 0})]

    asyncio.run(scenario())
