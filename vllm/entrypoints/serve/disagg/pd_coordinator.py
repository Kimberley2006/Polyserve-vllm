# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PD Coordinator for PolyServe multi-SLO disaggregated serving.

Coordinates prefill and decode instances for SLO-aware PD disaggregation.
Routes requests based on SLO bin and current instance load, manages
KV transfer tracking, and supports cross-SLO resource sharing.
"""

import asyncio
import time
from typing import Any

from vllm.entrypoints.serve.disagg.slo_router import InstanceLoad, SLORouter
from vllm.logger import init_logger
from vllm.v1.request import Request

logger = init_logger(__name__)


class PDCoordinator:
    """Coordinates prefill and decode instances with SLO awareness.

    Responsibilities:
    - Route incoming requests to appropriate prefill instances
    - Track KV transfer state between prefill and decode instances
    - Support cross-SLO resource sharing (loose-SLO borrowing tight-SLO
      decode instances when saturated)
    - Monitor instance health via heartbeats
    """

    def __init__(
        self,
        num_slo_bins: int = 3,
        max_requests_per_instance: int = 128,
        heartbeat_timeout_s: float = 30.0,
        num_decode_per_prefill: int = 3,
    ) -> None:
        self.router = SLORouter(
            num_bins=num_slo_bins,
            max_requests_per_instance=max_requests_per_instance,
        )
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.num_decode_per_prefill = num_decode_per_prefill
        # Track pending KV transfers: request_id -> {prefill_id, decode_id, slo_bin}
        self._pending_transfers: dict[str, dict[str, Any]] = {}
        self._decode_rr_counter: int = 0

    def register_prefill(self, instance_id: str, url: str) -> None:
        """Register a prefill instance."""
        self.router.register_prefill_instance(instance_id, url)
        logger.info("Registered prefill instance %s at %s", instance_id, url)

    def register_decode(self, instance_id: str, url: str) -> None:
        """Register a decode instance."""
        self.router.register_decode_instance(instance_id, url)
        logger.info("Registered decode instance %s at %s", instance_id, url)

    def update_heartbeat(
        self,
        instance_id: str,
        active_requests: int,
        bin_counts: dict[int, int],
        estimated_latency_ms: float | None = None,
    ) -> None:
        """Process a heartbeat from an instance."""
        self.router.update_instance_load(
            instance_id=instance_id,
            active_requests=active_requests,
            bin_counts=bin_counts,
            estimated_latency_ms=estimated_latency_ms,
        )

    def route_request(
        self,
        request_id: str,
        slo_per_token_latency_ms: float | None = None,
        slo_bin: int | None = None,
    ) -> dict[str, Any] | None:
        """Route a new request to a prefill instance.

        Returns routing info dict with 'prefill_url', 'slo_bin', etc.
        or None if no suitable instance is available.
        """
        # Determine SLO bin.
        if slo_bin is None:
            if slo_per_token_latency_ms is not None:
                thresholds = Request.SLO_BIN_THRESHOLDS
                slo_bin = len(thresholds)  # default: loosest bin
                for i, threshold in enumerate(thresholds):
                    if slo_per_token_latency_ms <= threshold:
                        slo_bin = i
                        break
            else:
                slo_bin = len(Request.SLO_BIN_THRESHOLDS)

        # Route to prefill.
        prefill = self.router.route_prefill(slo_bin, slo_per_token_latency_ms)
        if prefill is None:
            logger.warning(
                "No prefill instance available for request %s (bin=%d)",
                request_id,
                slo_bin,
            )
            return None

        # Route to decode using weighted round-robin.
        decode = self._route_decode_weighted(slo_bin)

        routing_info = {
            "request_id": request_id,
            "prefill_instance_id": prefill.instance_id,
            "prefill_url": prefill.url,
            "decode_instance_id": (
                decode.instance_id if decode else None
            ),
            "decode_url": decode.url if decode else None,
            "slo_bin": slo_bin,
            "slo_per_token_latency_ms": slo_per_token_latency_ms,
        }

        # Track the KV transfer.
        if decode is not None:
            self._pending_transfers[request_id] = {
                "prefill_id": prefill.instance_id,
                "decode_id": decode.instance_id,
                "slo_bin": slo_bin,
                "start_time": time.time(),
            }

        return routing_info

    def _route_decode_weighted(self, slo_bin: int) -> InstanceLoad | None:
        """Route to decode instance using weighted round-robin.

        For P:D=1:3, distributes requests evenly across 3 decode instances.
        """
        decode_instances = list(self.router.get_decode_instances().values())
        if not decode_instances:
            return None

        idx = self._decode_rr_counter % len(decode_instances)
        self._decode_rr_counter += 1
        return decode_instances[idx]

    def get_pd_stats(self) -> dict:
        """Get current PD ratio statistics."""
        n_prefill = len(self.router.get_prefill_instances())
        n_decode = len(self.router.get_decode_instances())
        return {
            "num_prefill": n_prefill,
            "num_decode": n_decode,
            "actual_ratio": (f"{n_prefill}:{n_decode}"
                             if n_prefill > 0 else "N/A"),
            "target_ratio": f"1:{self.num_decode_per_prefill}",
            "pending_transfers": len(self._pending_transfers),
        }

    def complete_transfer(self, request_id: str) -> dict[str, Any] | None:
        """Mark a KV transfer as complete."""
        transfer = self._pending_transfers.pop(request_id, None)
        if transfer is not None:
            transfer["complete_time"] = time.time()
        return transfer

    def get_pending_transfers(self) -> dict[str, dict[str, Any]]:
        """Get all pending KV transfers."""
        return dict(self._pending_transfers)

    def check_instance_health(self) -> list[str]:
        """Check for instances that have missed heartbeats.

        Returns list of unhealthy instance IDs.
        """
        now = time.time()
        unhealthy = []
        for instances in (
            self.router.get_prefill_instances().values(),
            self.router.get_decode_instances().values(),
        ):
            for inst in instances:
                if now - inst.last_heartbeat > self.heartbeat_timeout_s:
                    unhealthy.append(inst.instance_id)
        return unhealthy
