# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SLO-aware router for PD disaggregated serving.

Implements PolyServe's Load Gradient Routing: routes requests to the
highest-load prefill instance that can still meet the SLO requirement.
Tracks per-bin instance load for routing decisions.
"""

import time
from dataclasses import dataclass, field


@dataclass
class InstanceLoad:
    """Load metrics for a single prefill or decode instance."""

    instance_id: str
    url: str
    # Current number of active requests.
    active_requests: int = 0
    # Per-SLO-bin active request counts.
    bin_counts: dict[int, int] = field(default_factory=dict)
    # Last heartbeat timestamp.
    last_heartbeat: float = 0.0
    # Estimated per-token latency (ms) based on recent observations.
    estimated_latency_ms: float = 100.0

    @property
    def total_load(self) -> int:
        return self.active_requests

    def get_bin_load(self, slo_bin: int) -> int:
        return self.bin_counts.get(slo_bin, 0)


class SLORouter:
    """Routes requests to prefill instances using Load Gradient Routing.

    For each SLO bin, maintains a set of eligible instances and routes
    requests to the most loaded instance that can still meet the SLO.
    This creates a load gradient that facilitates auto-scaling decisions.
    """

    def __init__(
        self,
        num_bins: int = 3,
        max_requests_per_instance: int = 128,
    ) -> None:
        self.num_bins = num_bins
        self.max_requests_per_instance = max_requests_per_instance
        # instance_id -> InstanceLoad
        self._prefill_instances: dict[str, InstanceLoad] = {}
        self._decode_instances: dict[str, InstanceLoad] = {}
        self._decode_rr_idx: int = 0

    def register_prefill_instance(
        self, instance_id: str, url: str
    ) -> None:
        """Register a prefill instance."""
        self._prefill_instances[instance_id] = InstanceLoad(
            instance_id=instance_id,
            url=url,
            last_heartbeat=time.time(),
        )

    def register_decode_instance(
        self, instance_id: str, url: str
    ) -> None:
        """Register a decode instance."""
        self._decode_instances[instance_id] = InstanceLoad(
            instance_id=instance_id,
            url=url,
            last_heartbeat=time.time(),
        )

    def update_instance_load(
        self,
        instance_id: str,
        active_requests: int,
        bin_counts: dict[int, int],
        estimated_latency_ms: float | None = None,
    ) -> None:
        """Update load metrics for an instance (called via heartbeat)."""
        for instances in (self._prefill_instances, self._decode_instances):
            if instance_id in instances:
                inst = instances[instance_id]
                inst.active_requests = active_requests
                inst.bin_counts = dict(bin_counts)
                inst.last_heartbeat = time.time()
                if estimated_latency_ms is not None:
                    inst.estimated_latency_ms = estimated_latency_ms
                return

    def route_prefill(
        self,
        slo_bin: int,
        slo_per_token_latency_ms: float | None = None,
    ) -> InstanceLoad | None:
        """Select a prefill instance using Load Gradient Routing.

        Picks the highest-load instance that can still meet the SLO.
        If no instance can meet the SLO, picks the least loaded for
        best chance of meeting it.
        """
        if not self._prefill_instances:
            return None

        candidates = list(self._prefill_instances.values())
        # Filter to instances that have capacity.
        candidates = [
            c for c in candidates
            if c.active_requests < self.max_requests_per_instance
        ]
        if not candidates:
            # All full: pick least loaded anyway.
            candidates = list(self._prefill_instances.values())

        # Load Gradient Routing: pick highest-load instance that can
        # still meet SLO. Sort by load descending.
        candidates.sort(key=lambda c: c.total_load, reverse=True)

        if slo_per_token_latency_ms is not None:
            # Find highest-load instance whose estimated latency still
            # meets the SLO.
            for inst in candidates:
                if inst.estimated_latency_ms <= slo_per_token_latency_ms:
                    return inst
            # None can meet the SLO: pick least loaded for best chance.
            return candidates[-1]
        else:
            # No SLO specified: pick highest load (pack first).
            return candidates[0]

    def route_decode(
        self,
        slo_bin: int,
        strategy: str = "round_robin",
    ) -> InstanceLoad | None:
        """Select a decode instance.

        strategy='round_robin': even distribution across decode instances
        strategy='least_loaded': pick instance with fewest active requests
        """
        if not self._decode_instances:
            return None

        candidates = list(self._decode_instances.values())

        if strategy == "round_robin":
            inst = candidates[self._decode_rr_idx % len(candidates)]
            self._decode_rr_idx += 1
            return inst
        else:
            candidates.sort(key=lambda c: c.get_bin_load(slo_bin))
            return candidates[0]

    def get_prefill_instances(self) -> dict[str, InstanceLoad]:
        return dict(self._prefill_instances)

    def get_decode_instances(self) -> dict[str, InstanceLoad]:
        return dict(self._decode_instances)
