"""Tests for Task 4: Per-user MessageDebouncer (coalescing rapid bubbles, max-wait ceiling, inflight isolation)."""

from __future__ import annotations

import asyncio

from app.debouncer import MessageDebouncer


def test_debouncer_merges_three_rapid_bubbles_into_single_callback() -> None:
    async def _run() -> list[tuple[str, list[str], bool]]:
        debouncer = MessageDebouncer(idle_sec=0.08, max_wait_sec=0.5)
        received: list[tuple[str, list[str], bool]] = []

        async def cb(text: str, images: list[str], is_sticker: bool) -> None:
            received.append((text, images, is_sticker))

        await debouncer.enqueue("fb_u1", "em ơi", callback=cb)
        await asyncio.sleep(0.02)
        await debouncer.enqueue("fb_u1", "yến cho bé 5 tuổi", callback=cb)
        await asyncio.sleep(0.02)
        await debouncer.enqueue("fb_u1", "giá sao", callback=cb)
        await asyncio.sleep(0.14)
        return received

    out = asyncio.run(_run())
    assert len(out) == 1
    assert out[0][0] == "em ơi\nyến cho bé 5 tuổi\ngiá sao"
    assert out[0][1] == []
    assert out[0][2] is False


def test_debouncer_respects_max_wait_ceiling() -> None:
    async def _run() -> list[str]:
        debouncer = MessageDebouncer(idle_sec=0.09, max_wait_sec=0.14)
        received: list[str] = []

        async def cb(text: str, _images: list[str], _is_sticker: bool) -> None:
            received.append(text)

        for i in range(5):
            await debouncer.enqueue("fb_u2", f"msg{i}", callback=cb)
            await asyncio.sleep(0.045)
        await asyncio.sleep(0.16)
        return received

    out = asyncio.run(_run())
    assert len(out) >= 2
    joined_all = "\n".join(out)
    for i in range(5):
        assert f"msg{i}" in joined_all


def test_debouncer_isolates_distinct_users() -> None:
    async def _run() -> dict[str, list[str]]:
        debouncer = MessageDebouncer(idle_sec=0.05, max_wait_sec=0.3)
        by_user: dict[str, list[str]] = {"u1": [], "u2": []}

        async def cb_u1(text: str, _imgs: list[str], _st: bool) -> None:
            by_user["u1"].append(text)

        async def cb_u2(text: str, _imgs: list[str], _st: bool) -> None:
            by_user["u2"].append(text)

        await debouncer.enqueue("u1", "a1", callback=cb_u1)
        await debouncer.enqueue("u2", "b1", callback=cb_u2)
        await debouncer.enqueue("u1", "a2", callback=cb_u1)
        await asyncio.sleep(0.12)
        return by_user

    out = asyncio.run(_run())
    assert out["u1"] == ["a1\na2"]
    assert out["u2"] == ["b1"]


def test_debouncer_new_bubble_during_inflight_callback_starts_fresh_batch() -> None:
    async def _run() -> list[str]:
        debouncer = MessageDebouncer(idle_sec=0.05, max_wait_sec=0.3)
        received: list[str] = []
        started_first = asyncio.Event()

        async def cb(text: str, _imgs: list[str], _st: bool) -> None:
            if not started_first.is_set():
                started_first.set()
                await asyncio.sleep(0.12)
            received.append(text)

        await debouncer.enqueue("fb_u3", "đặt 2 lốc", callback=cb)
        await asyncio.wait_for(started_first.wait(), timeout=1.0)
        # Bubble arrives while first batch callback is still running
        await debouncer.enqueue("fb_u3", "0901234567", callback=cb)
        await asyncio.sleep(0.25)
        return received

    out = asyncio.run(_run())
    assert len(out) == 2
    assert "đặt 2 lốc" in out
    assert "0901234567" in out


def test_debouncer_flush_all_drains_pending_on_shutdown() -> None:
    async def _run() -> list[str]:
        debouncer = MessageDebouncer(idle_sec=5.0, max_wait_sec=10.0)
        received: list[str] = []

        async def cb(text: str, _imgs: list[str], _st: bool) -> None:
            received.append(text)

        await debouncer.enqueue("fb_u4", "chờ lâu", callback=cb)
        await debouncer.flush_all()
        return received

    out = asyncio.run(_run())
    assert out == ["chờ lâu"]
