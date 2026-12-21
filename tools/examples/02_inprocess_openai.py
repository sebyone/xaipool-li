#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
"""Example 02 — the in-process OpenAI interface (`InProcessAI`), no HTTP.

Calls models through a real OpenAI shape — `client.chat.completions.create(...)` —
served from the pool, with no socket. Shows the response shape, `usage` (and its
`estimated` flag), `waited_ms`, concurrency from several threads, and the
`CapacityError` backpressure. Uses the real `tox` stage if available, else a fake.

Run:  python tools/examples/02_inprocess_openai.py
"""

from __future__ import annotations

import threading
import time

from xaipool_li import InProcessAI, ModelPool, CapacityError


def make_tox_pool(n: int) -> ModelPool:
    try:
        from xaipool_li import ToxicityClassifier
        base = ToxicityClassifier()
        factory = base.copy
    except Exception as e:
        print(f"(real tox unavailable: {e!r} — using a fake model with a small delay)")

        class FakeTox:
            def score(self, text: str) -> float:
                time.sleep(0.1)                     # simulate inference
                return min(1.0, len(text) / 100.0)
            def copy(self):
                return FakeTox()

        factory = FakeTox
    pool = ModelPool()
    for _ in range(n):
        pool.add_model("tox", factory())
    return pool


def main() -> int:
    client = InProcessAI(make_tox_pool(3))        # 3 instances -> 3 concurrent calls
    print("models:", client.modelli(), "| tox instances:", client.istanze("tox"))

    r = client.chat.completions.create(
        model="tox",
        messages=[{"role": "user", "content": "you are wonderful"}],
    )
    print("content:", r.choices[0].message.content)
    print("parsed :", r.choices[0].message.parsed)
    print("usage  :", r.usage.to_dict(), "| waited_ms:", r.waited_ms)

    # Concurrency: 6 calls across 3 workers, from 6 threads.
    done: list[float] = []
    lock = threading.Lock()

    def call(i: int):
        t0 = time.monotonic()
        client.chat.completions.create(model="tox",
                                       messages=[{"role": "user", "content": f"msg {i}"}])
        with lock:
            done.append(time.monotonic() - t0)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(6)]
    t0 = time.monotonic()
    for t in threads: t.start()
    for t in threads: t.join()
    print(f"6 calls over 3 workers finished in {time.monotonic()-t0:.2f}s "
          f"(served concurrently in waves)")

    # Backpressure: occupy all workers, then a call with a tiny timeout.
    import contextlib
    pool = client.pool
    with contextlib.ExitStack() as stack:
        for _ in range(client.istanze("tox")):
            stack.enter_context(pool.lease("tox"))
        try:
            client.chat.completions.create(model="tox",
                                           messages=[{"role": "user", "content": "x"}],
                                           timeout=0.05)
        except CapacityError as e:
            print(f"(expected) CapacityError on {e.name!r} after {e.waited:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
