"""Bộ gom tin nhắn rời theo từng user_id cho webhook Messenger & Zalo (idle debounce + trần max_wait)."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

logger = logging.getLogger(__name__)

DebounceCallback = Callable[[str, list[str], bool], Awaitable[None]]


@dataclass
class _PendingBucket:
    first_ts: float
    callback: DebounceCallback
    texts: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    is_sticker: bool = False
    timer_task: asyncio.Task[None] | None = None


class MessageDebouncer:
    """Gom nhiều bong bóng tin nhắn rời thành 1 lượt gọi Agent duy nhất cho mỗi user_id."""

    def __init__(self, idle_sec: float = 2.8, max_wait_sec: float = 7.0) -> None:
        self.idle_sec = max(0.0, float(idle_sec))
        self.max_wait_sec = max(self.idle_sec, float(max_wait_sec))
        self._buckets: dict[str, _PendingBucket] = {}
        self._key_locks: dict[str, asyncio.Lock] = {}
        self._inflight: set[asyncio.Task[None]] = set()

    def configure(self, idle_sec: float, max_wait_sec: float) -> None:
        self.idle_sec = max(0.0, float(idle_sec))
        self.max_wait_sec = max(self.idle_sec, float(max_wait_sec))

    def _get_key_lock(self, key: str) -> asyncio.Lock:
        lk = self._key_locks.get(key)
        if lk is None:
            if len(self._key_locks) >= 512:
                for k in list(self._key_locks.keys()):
                    if not self._key_locks[k].locked() and k not in self._buckets:
                        self._key_locks.pop(k, None)
            lk = asyncio.Lock()
            self._key_locks[key] = lk
        return lk

    async def enqueue(
        self,
        key: str,
        text: str,
        *,
        images: list[str] | None = None,
        is_sticker: bool = False,
        callback: DebounceCallback,
    ) -> bool:
        """Đẩy bong bóng vào buffer theo user_id; trả True nếu vừa mở batch mới (bong bóng đầu tiên)."""
        now = time.monotonic()
        bucket = self._buckets.get(key)
        is_new = bucket is None
        if bucket is None:
            bucket = _PendingBucket(first_ts=now, callback=callback)
            self._buckets[key] = bucket
        else:
            bucket.callback = callback
            if bucket.timer_task and not bucket.timer_task.done():
                bucket.timer_task.cancel()

        clean_text = (text or "").strip()
        if clean_text:
            bucket.texts.append(clean_text)
        if images:
            bucket.images.extend(u for u in images if u)
        if is_sticker:
            bucket.is_sticker = True

        elapsed = now - bucket.first_ts
        remaining_max = max(0.0, self.max_wait_sec - elapsed)
        delay = min(self.idle_sec, remaining_max)
        bucket.timer_task = asyncio.create_task(self._wait_and_flush(key, bucket, delay))
        return is_new

    async def _wait_and_flush(self, key: str, bucket: _PendingBucket, delay: float) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        if self._buckets.get(key) is not bucket:
            return
        # Tách bucket khỏi dict TRƯỚC khi chạy callback để bong bóng đến trong lúc xử lý luôn mở batch mới
        self._buckets.pop(key, None)
        task = asyncio.create_task(self._run_bucket(key, bucket))
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)

    async def _run_bucket(self, key: str, bucket: _PendingBucket) -> None:
        merged_text = "\n".join(bucket.texts).strip()
        merged_images = list(dict.fromkeys(bucket.images))
        async with self._get_key_lock(key):
            try:
                await bucket.callback(merged_text, merged_images, bucket.is_sticker)
            except Exception:
                logger.exception("MessageDebouncer callback failed for key=%s", key)

    async def flush_all(self) -> None:
        pending = list(self._buckets.items())
        self._buckets.clear()
        tasks: list[asyncio.Task[None]] = []
        for key, bucket in pending:
            if bucket.timer_task and not bucket.timer_task.done():
                bucket.timer_task.cancel()
            t = asyncio.create_task(self._run_bucket(key, bucket))
            self._inflight.add(t)
            t.add_done_callback(self._inflight.discard)
            tasks.append(t)
        all_tasks = list(self._inflight) + tasks
        if all_tasks:
            await asyncio.gather(*dict.fromkeys(all_tasks), return_exceptions=True)
