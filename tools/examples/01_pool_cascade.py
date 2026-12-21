#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.
"""Example 01 — the ModelPool and a cascade stage, directly.

Shows the lowest-level use: build a `ModelPool`, put N instances of a stage in it,
and lease a worker to run inference. Uses the real `tox` stage if its extra is
installed; otherwise it falls back to a tiny fake model so the example still runs
and shows the pool mechanics (lease, timeout, PoolExhausted, stats).

Run:  python tools/examples/01_pool_cascade.py
      (install the real model with:  pip install "xpool-li[tox]")
"""

from __future__ import annotations

from xaipool_li import ModelPool, PoolExhausted


def build_tox_or_fake():
    """Return (name, model_factory). Try the real tox stage; fall back to a fake."""
    try:
        from xaipool_li import ToxicityClassifier  # pulls torch/transformers
        model = ToxicityClassifier()               # downloads weights on first use
        return "tox", (lambda: model.copy())
    except Exception as e:                          # extra not installed, or no weights
        print(f"(real tox unavailable: {e!r} — using a fake model)")

        class FakeTox:
            def score(self, text: str) -> float:
                return min(1.0, len(text) / 100.0)
            def copy(self):
                return FakeTox()

        return "tox", (lambda: FakeTox())


def main() -> int:
    name, make = build_tox_or_fake()
    pool = ModelPool()
    for _ in range(2):                 # 2 instances -> up to 2 concurrent calls
        pool.add_model(name, make())

    print(f"stage {name!r}: {pool.size(name)} instances, loaded: {pool.stadi_caricati()}")

    for text in ["hello, nice to meet you", "you are an idiot"]:
        with pool.lease(name, timeout=5.0) as lease:
            score = lease.model.score(text)
            print(f"  score={score:.3f}  waited={lease.waited_ms} ms   {text!r}")

    # Saturation demo: lease both workers, then a third with a tiny timeout.
    import contextlib
    with contextlib.ExitStack() as stack:
        stack.enter_context(pool.lease(name))
        stack.enter_context(pool.lease(name))
        try:
            with pool.lease(name, timeout=0.05):
                pass
        except PoolExhausted as e:
            print(f"  (expected) PoolExhausted on {e.name!r} after {e.waited:.2f}s")

    print("stats:", pool.stats()[name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
