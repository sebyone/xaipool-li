# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2024-2026 Sebyone S.r.l. and the xpool-li contributors.

"""Replication & load-balancing across several xaipool-li instances — **design
only, not implemented**.

A single `InProcessAI` scales *within* one process: N instances per model, lent by
the `ModelPool`. When one process is not enough — more hardware, more GPUs, high
availability — you run **several xaipool-li instances** (processes or nodes) and put
a balancer in front. This module defines the **model and the interfaces** for that,
with **stable contracts** so the application code does not change when it goes from
one instance to many: it keeps calling `chat.completions.create(model=…, …)`.

**Nothing here is implemented.** Every method is a contract (`Protocol` / abstract
method) whose body raises `NotImplementedError`. The point is to pin the shapes —
what a replica is, how the balancer picks one, how health and capacity are read,
how failover behaves — so an implementation (in-process thread balancer, a sidecar,
a separate service) can be added later without reshaping callers. Importing this
module pulls nothing heavy (stdlib + typing only); the response type mirrors
`openai_api.ChatCompletion` structurally and is referred to by name to avoid a hard
import.

Design overview
---------------
- A **Replica** is one reachable xaipool-li endpoint (a local process, a remote
  node). It can serve a request, report which models it holds, and report health
  and live capacity. Transport is the Replica's concern (in-process call, HTTP, …);
  the balancer does not care.
- The **Registry** is the set of known replicas, updated as instances come and go
  (service discovery, config, a control plane). It is the balancer's source of
  truth.
- The **Balancer** is the front door. It exposes the SAME surface as `InProcessAI`
  (`chat.completions.create`), and for each call selects a healthy replica that
  holds the model and has spare capacity, using a **Strategy**. On a replica error
  or saturation it applies the **failover** policy (try another replica, or surface
  the capacity error).
- A **Strategy** decides *which* replica among the candidates — round-robin,
  least-in-flight, least-latency, weighted, sticky-by-key. It is pluggable and
  stateless-or-not at the implementation's discretion.
- **Health & capacity** are first-class: a replica advertises how many simultaneous
  calls it can still take per model (derived from its pool: instances minus
  in-flight), so the balancer can route to real spare capacity rather than guess.

See the README (§ "Scaling out") for the narrative and the deployment shapes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Value objects (shapes the interfaces exchange)
# ---------------------------------------------------------------------------
class ReplicaState(str, Enum):
    """Lifecycle/health state of a replica, as the registry/balancer sees it."""

    UP = "up"                 # healthy, accepting calls
    DRAINING = "draining"     # finishing in-flight calls, no new ones (rolling update)
    DOWN = "down"             # unreachable or failing health checks


@dataclass(frozen=True)
class ModelCapacity:
    """A replica's live capacity for one model: how many instances it has and how
    many are busy right now — so `free = instances - in_flight` is spare capacity.
    Mirrors what `ModelPool.stats()` already measures per stage."""

    model: str
    instances: int                 # N workers for this model on the replica (pool.size)
    in_flight: int = 0             # currently leased
    avg_busy_ms: float = 0.0       # recent inference time (for latency-aware strategies)

    @property
    def free(self) -> int:
        return max(0, self.instances - self.in_flight)


@dataclass(frozen=True)
class Health:
    """A replica's health snapshot, read by the balancer to route and to fail over."""

    state: ReplicaState
    models: tuple[ModelCapacity, ...] = ()     # per-model live capacity
    # monotonic-ish load signal for latency/least-loaded strategies, 0.0..1.0
    load: float = 0.0
    detail: str = ""                           # free-form (version, last error, …)

    def capacity_for(self, model: str) -> ModelCapacity | None:
        for c in self.models:
            if c.model == model:
                return c
        return None


@dataclass
class Request:
    """A balancer-level request. Carries exactly what `chat.completions.create`
    takes, kept as data so a replica can forward it unchanged (in-process or over a
    wire). `routing_key` is optional, for sticky strategies (e.g. per tenant)."""

    model: str
    messages: list[dict]
    response_format: dict | None = None
    timeout: float | None = None
    routing_key: str | None = None
    extra: dict = field(default_factory=dict)


# The response type is structurally `openai_api.ChatCompletion`. Referred to by name
# to keep this module import-light and free of a hard dependency on that one.
ChatCompletionLike = Any


# ---------------------------------------------------------------------------
# Errors (contracts; raised by an implementation, defined here for the shape)
# ---------------------------------------------------------------------------
class ScalingError(Exception):
    """Base error for the replication/balancing layer."""


class NoReplicaAvailable(ScalingError):
    """No healthy replica holds the model (or all are saturated/draining). The
    balancer raises this after the failover policy is exhausted — the cluster-level
    analogue of `openai_api.CapacityError`."""


class ReplicaUnreachable(ScalingError):
    """A selected replica could not be reached; the balancer may fail over."""


# ---------------------------------------------------------------------------
# Interfaces (Protocols / ABCs) — NOT IMPLEMENTED
# ---------------------------------------------------------------------------
@runtime_checkable
class Replica(Protocol):
    """One reachable xaipool-li instance. Transport-agnostic: an implementation may
    wrap a local `InProcessAI`, an HTTP client to a remote node, or a subprocess."""

    id: str

    def create(self, request: Request) -> ChatCompletionLike:
        """Serve one request on this replica and return an OpenAI-shaped completion.
        Mirrors `InProcessAI.chat.completions.create`. NOT IMPLEMENTED."""
        raise NotImplementedError

    def models(self) -> list[str]:
        """The models this replica can serve. NOT IMPLEMENTED."""
        raise NotImplementedError

    def health(self) -> Health:
        """A fresh health/capacity snapshot of this replica. NOT IMPLEMENTED."""
        raise NotImplementedError


@runtime_checkable
class ReplicaRegistry(Protocol):
    """The set of known replicas, kept current as instances join and leave (config,
    service discovery, a control plane). The balancer's source of truth."""

    def replicas(self) -> list[Replica]:
        """All currently known replicas. NOT IMPLEMENTED."""
        raise NotImplementedError

    def register(self, replica: Replica) -> None:
        """Add/replace a replica. NOT IMPLEMENTED."""
        raise NotImplementedError

    def deregister(self, replica_id: str) -> None:
        """Remove a replica by id. NOT IMPLEMENTED."""
        raise NotImplementedError


class BalancingStrategy(ABC):
    """Chooses one replica among the candidates that can serve a request. Pluggable:
    round-robin, least-in-flight, least-latency, weighted, sticky-by-key. NOT
    IMPLEMENTED — concrete strategies subclass and implement `pick`."""

    @abstractmethod
    def pick(self, request: Request, candidates: list[tuple[Replica, Health]]) -> Replica:
        """Return the replica to use. `candidates` are the replicas that hold the
        model with their latest Health (pre-filtered to UP with free capacity).
        Raise `NoReplicaAvailable` if none is suitable. NOT IMPLEMENTED."""
        raise NotImplementedError


@dataclass(frozen=True)
class FailoverPolicy:
    """How the balancer reacts when a chosen replica errors or is saturated."""

    max_attempts: int = 2             # how many replicas to try for one request
    retry_on_unreachable: bool = True # try another replica on ReplicaUnreachable
    retry_on_capacity: bool = True    # try another on a replica-level capacity error


@runtime_checkable
class Balancer(Protocol):
    """The front door. Exposes the SAME call surface as `InProcessAI` so callers do
    not change when scaling from one instance to many. An implementation combines a
    `ReplicaRegistry`, a `BalancingStrategy` and a `FailoverPolicy`."""

    def create(self, request: Request) -> ChatCompletionLike:
        """Select a healthy replica holding `request.model` with spare capacity
        (via the strategy), serve the request, and apply the failover policy on
        error/saturation. Raise `NoReplicaAvailable` when none can serve.
        NOT IMPLEMENTED."""
        raise NotImplementedError

    def models(self) -> list[str]:
        """The union of models served across all healthy replicas. NOT
        IMPLEMENTED."""
        raise NotImplementedError

    def health(self) -> list[tuple[str, Health]]:
        """Per-replica health across the cluster, for a `/health` endpoint. NOT
        IMPLEMENTED."""
        raise NotImplementedError


__all__ = [
    "ReplicaState", "ModelCapacity", "Health", "Request",
    "ScalingError", "NoReplicaAvailable", "ReplicaUnreachable",
    "Replica", "ReplicaRegistry", "BalancingStrategy", "FailoverPolicy", "Balancer",
]
