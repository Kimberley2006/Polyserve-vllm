# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SLO Profiler for PolyServe multi-SLO scheduling.

Tracks per-bin SLO attainment rates and token generation rates using
exponentially weighted moving averages (EWMA). Provides signals for
dynamic scheduling adjustments when SLO attainment drops.
"""

import time
from dataclasses import dataclass, field


@dataclass
class SLOBinStats:
    """Statistics for a single SLO bin."""

    # EWMA alpha for smoothing.
    alpha: float = 0.1

    # SLO attainment: fraction of requests meeting their deadline.
    _attainment_ewma: float = 1.0
    # Token generation rate (tokens/sec).
    _token_rate_ewma: float = 0.0
    # Number of samples since last reset.
    _total_requests: int = 0
    _met_requests: int = 0

    # Windowed tracking for recent requests.
    _window_size: int = 100
    _recent_results: list[bool] = field(default_factory=list)

    def record_request(
        self,
        met_deadline: bool,
        num_tokens: int,
        elapsed_time: float,
    ) -> None:
        """Record a completed request's outcome."""
        self._total_requests += 1
        if met_deadline:
            self._met_requests += 1

        # Windowed attainment.
        self._recent_results.append(met_deadline)
        if len(self._recent_results) > self._window_size:
            self._recent_results.pop(0)

        # EWMA update for attainment.
        window_attainment = (
            sum(self._recent_results) / len(self._recent_results)
            if self._recent_results
            else 1.0
        )
        self._attainment_ewma = (
            self.alpha * window_attainment
            + (1 - self.alpha) * self._attainment_ewma
        )

        # EWMA update for token rate.
        if elapsed_time > 0 and num_tokens > 0:
            instant_rate = num_tokens / elapsed_time
            self._token_rate_ewma = (
                self.alpha * instant_rate
                + (1 - self.alpha) * self._token_rate_ewma
            )

    @property
    def attainment(self) -> float:
        """Current SLO attainment rate (0.0 - 1.0)."""
        return self._attainment_ewma

    @property
    def token_rate(self) -> float:
        """Current average token generation rate (tokens/sec)."""
        return self._token_rate_ewma


class SLOProfiler:
    """Tracks SLO attainment per bin and provides scheduling signals.

    Used by the SLOScheduler to make dynamic adjustments when SLO
    attainment drops below configurable thresholds.
    """

    def __init__(
        self,
        num_bins: int = 3,
        attainment_threshold: float = 0.8,
        urgency_boost_factor: float = 1.5,
        chunk_reduction_factor: float = 0.5,
    ) -> None:
        self.num_bins = num_bins
        self.attainment_threshold = attainment_threshold
        self.urgency_boost_factor = urgency_boost_factor
        self.chunk_reduction_factor = chunk_reduction_factor

        self._bin_stats: list[SLOBinStats] = [
            SLOBinStats() for _ in range(num_bins + 1)
        ]
        self._avg_token_time: float = 0.01  # default: 10ms/token

    def record_request_completion(
        self,
        slo_bin: int,
        slo_deadline: float,
        num_tokens: int,
        arrival_time: float,
    ) -> None:
        """Record a completed request in the profiler."""
        now = time.time()
        met_deadline = now <= slo_deadline
        elapsed_time = now - arrival_time

        if 0 <= slo_bin < len(self._bin_stats):
            self._bin_stats[slo_bin].record_request(
                met_deadline, num_tokens, elapsed_time
            )

        # Update global average token time.
        if elapsed_time > 0 and num_tokens > 0:
            instant_token_time = elapsed_time / num_tokens
            alpha = 0.1
            self._avg_token_time = (
                alpha * instant_token_time
                + (1 - alpha) * self._avg_token_time
            )

    def get_bin_attainment(self, slo_bin: int) -> float:
        """Get current SLO attainment for a bin."""
        if 0 <= slo_bin < len(self._bin_stats):
            return self._bin_stats[slo_bin].attainment
        return 1.0

    def needs_urgency_boost(self, slo_bin: int) -> bool:
        """Check if a bin's SLO attainment is below threshold."""
        return self.get_bin_attainment(slo_bin) < self.attainment_threshold

    def get_urgency_boost_factor(self, slo_bin: int) -> float:
        """Get urgency multiplier for a bin with low attainment."""
        if self.needs_urgency_boost(slo_bin):
            return self.urgency_boost_factor
        return 1.0

    def get_chunk_reduction_factor(self, slo_bin: int) -> float:
        """Get chunk size reduction factor for a bin with low attainment."""
        if self.needs_urgency_boost(slo_bin):
            return self.chunk_reduction_factor
        return 1.0

    @property
    def avg_token_time(self) -> float:
        """Average time per token in seconds (global EWMA)."""
        return self._avg_token_time
