# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

import logging
import queue
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter

logger = logging.getLogger(__name__)


class PoolExhausted(Exception):
    """No worker became available before the timeout expired."""

    def __init__(self, name: str, waited: float):
        super().__init__(f"No free '{name}' worker after {waited:.2f}s")
        self.name = name
        self.waited = waited


@dataclass
class PoolStats:
    """Counters to see where the dispatcher bottlenecks under load."""

    started: float = field(default_factory=perf_counter)
    size: int = 0
    leases: int = 0
    timeouts: int = 0
    in_flight: int = 0
    max_in_flight: int = 0
    total_wait: float = 0.0
    max_wait: float = 0.0
    total_busy: float = 0.0

    def snapshot(self) -> dict:
        window = max(perf_counter() - self.started, 1e-9)

        return {
            "size": self.size,
            "leases": self.leases,
            "timeouts": self.timeouts,
            "in_flight": self.in_flight,
            "max_in_flight": self.max_in_flight,
            "avg_wait_ms": round(1000 * self.total_wait / self.leases, 2) if self.leases else 0.0,
            "max_wait_ms": round(1000 * self.max_wait, 2),
            "avg_busy_ms": round(1000 * self.total_busy / self.leases, 2) if self.leases else 0.0,
            # fraction of time the workers were busy: 1.0 means the stage
            # never had a free worker
            "utilization": round(self.total_busy / (self.size * window), 4) if self.size else 0.0,
            "window_s": round(window, 2),
        }


@dataclass
class Lease:
    """A worker borrowed from the pool, with the time spent in the queue."""

    model: object
    waited: float = 0.0
    busy: float = 0.0

    @property
    def waited_ms(self) -> float:
        return round(1000 * self.waited, 3)


class ModelPool:
    """N instances per model lent to the threads: the queue is the concurrency
    limiter, the wait statistics tell which stage bottlenecks."""

    def __init__(self):
        self._queues: dict[str, queue.Queue] = {}
        self._stats: dict[str, PoolStats] = {}
        self._lock = threading.Lock()

    def add_model(self, name: str, model):
        with self._lock:
            if name not in self._queues:
                self._queues[name] = queue.Queue()
                self._stats[name] = PoolStats()
            self._stats[name].size += 1

        self._queues[name].put(model)

    def has(self, name: str) -> bool:
        return self.size(name) > 0

    def size(self, name: str) -> int:
        with self._lock:
            return self._stats[name].size if name in self._stats else 0

    def stadi_caricati(self) -> list[str]:
        """The stages that have at least one worker in the pool, here and now
        (runtime). This is the list of the models *actually loaded* in this process
        — different from the component catalog (`xaipool_li.modelli_disponibili`),
        which says what the package KNOWS how to serve."""
        with self._lock:
            return sorted(name for name, s in self._stats.items() if s.size > 0)

    @contextmanager
    def lease(self, name: str, timeout: float | None = None):
        """Lends a worker and always returns it; PoolExhausted after `timeout`."""
        if name not in self._queues:
            raise KeyError(f"No pool registered for '{name}'")

        pool = self._queues[name]
        started = perf_counter()

        try:
            model = pool.get(timeout=timeout)
        except queue.Empty:
            waited = perf_counter() - started
            with self._lock:
                self._stats[name].timeouts += 1
            raise PoolExhausted(name, waited) from None

        lease = Lease(model=model, waited=perf_counter() - started)

        with self._lock:
            stats = self._stats[name]
            stats.leases += 1
            stats.in_flight += 1
            stats.max_in_flight = max(stats.max_in_flight, stats.in_flight)
            stats.total_wait += lease.waited
            stats.max_wait = max(stats.max_wait, lease.waited)

        acquired = perf_counter()
        try:
            yield lease
        finally:
            lease.busy = perf_counter() - acquired
            with self._lock:
                stats = self._stats[name]
                stats.in_flight -= 1
                stats.total_busy += lease.busy
            pool.put(model)

    def stats(self) -> dict:
        with self._lock:
            return {name: stats.snapshot() for name, stats in self._stats.items()}

    def reset_stats(self):
        with self._lock:
            for name, stats in self._stats.items():
                self._stats[name] = PoolStats(size=stats.size)
