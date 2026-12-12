"""Stream models from a listing iterator into a bounded worker pool."""

from __future__ import annotations

import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from functools import partial
from typing import Any, Callable, Iterable


def run_streaming_pool(
    models: Iterable[dict[str, Any]],
    *,
    worker: Callable[[dict[str, Any]], str | None],
    concurrency: int,
    limit: int,
    should_stop: Callable[[], bool],
    on_listed: Callable[[int, dict[str, Any]], None],
    on_worker_crash: Callable[[dict[str, Any], BaseException], None],
    on_abort: Callable[[], None] | None = None,
    on_result: Callable[[str, dict[str, int]], None] | None = None,
) -> tuple[dict[str, int], bool, int]:
    """
    Process models as they arrive. Returns (counts, cancelled, listed).
    Backpressure: at most concurrency*2 in-flight futures.
    The producer and workers both poll should_stop. Only the producer
    reports results; skipped work (None) does not count as processed.
    """
    source = iter(models)
    counts: dict[str, int] = {}
    stopped = threading.Event()
    listed = 0

    def stop_requested() -> bool:
        if not stopped.is_set() and should_stop():
            stopped.set()
        return stopped.is_set()

    def bump(status: str) -> None:
        counts[status] = counts.get(status, 0) + 1
        if on_result is not None:
            on_result(status, dict(counts))

    def dispatch(model: dict[str, Any]) -> str | None:
        # Latch before the thread returns to its queue. Waiting for the
        # producer to notice a finished future is a damn fine way to race it.
        if stop_requested():
            return None
        status = worker(model)
        if status in {"disk_full", "cancelled"}:
            stopped.set()
        return status

    def take_result(result: Callable[[], str | None], model: dict[str, Any]) -> None:
        try:
            status = result()
        except Exception as e:
            on_worker_crash(model, e)
            status = "error"
        if status is not None:
            bump(status)

    futs: dict[Future[str | None], dict[str, Any]] = {}

    def collect() -> None:
        done, _ = wait(futs, return_when=FIRST_COMPLETED)
        for fut in done:
            take_result(fut.result, futs.pop(fut))

    with ThreadPoolExecutor(max_workers=concurrency) if concurrency > 1 else nullcontext() as ex:
        try:
            while not limit or listed < limit:
                if ex is not None and len(futs) >= concurrency * 2:
                    collect()
                if stop_requested():
                    break
                model = next(source, None)
                if model is None or stop_requested():
                    break
                listed += 1
                on_listed(listed, model)
                if ex is None:
                    take_result(partial(dispatch, model), model)
                else:
                    futs[ex.submit(dispatch, model)] = model

            while futs:
                collect()
        except BaseException:
            # Shutdown joins threads but doesn't report their results. Close
            # the queue and wake paused picks before waiting for either.
            stopped.set()
            if on_abort is not None:
                on_abort()
            while futs:
                collect()
            raise

    cancelled = "disk_full" not in counts and stop_requested()
    return counts, cancelled, listed
