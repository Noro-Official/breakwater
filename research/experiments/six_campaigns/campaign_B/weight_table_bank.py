"""Reference weight-table bank for burst-aware Fusion Blossom decoding.

The module separates a circuit's fixed matching graph from event-dependent edge
weights. It is decoder-neutral until `make_syndrome_pattern`, which uses the
upstream Fusion Blossom Python API. Probabilities are supplied by Breakwater's
existing circuit-specific burst model.

This prototype estimates storage and update payloads. It does not claim FPGA timing
or logical-error performance; those require a pinned decoder and recorded shots.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np


def log_odds(probabilities: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("edge probabilities must be a finite one-dimensional array")
    if (p <= 0).any() or (p > 0.5).any():
        raise ValueError("edge probabilities must be in (0, 0.5]")
    return np.log((1.0 - p) / p)


def _even_codes(weights: np.ndarray, bits: int, max_weight: float) -> np.ndarray:
    if bits < 2 or bits > 32:
        raise ValueError("weight_bits must be between 2 and 32")
    if not math.isfinite(max_weight) or max_weight <= 0:
        raise ValueError("max_weight must be finite and positive")
    max_code = (1 << bits) - 2  # an even, non-negative range suitable for integer weights
    scale = max_code / max_weight
    codes = 2 * np.rint(np.clip(weights, 0.0, max_weight) * scale / 2.0)
    return np.minimum(codes, max_code).astype(np.uint32)


@dataclass(frozen=True)
class WeightTable:
    name: str
    features: Mapping[str, float]
    codes: np.ndarray
    continuous_weights: np.ndarray
    changed_edges: np.ndarray
    mean_abs_log_weight_error: float
    p95_abs_log_weight_error: float
    max_abs_log_weight_error: float
    mean_abs_probability_error: float


class WeightTableBank:
    """Quantized base and event tables for one fixed decoding graph."""

    def __init__(self, base_probabilities: np.ndarray, scenarios: Sequence[Mapping],
                 *, weight_bits: int = 16, max_weight: float | None = None):
        self.base_probabilities = np.asarray(base_probabilities, dtype=float)
        self.base_weights = log_odds(self.base_probabilities)
        self.weight_bits = int(weight_bits)
        self.max_weight = float(max_weight if max_weight is not None else
                                max(float(np.max(self.base_weights)), 1.0))
        scenario_weights = []
        for scenario in scenarios:
            name = str(scenario["name"])
            p = np.asarray(scenario["probabilities"], dtype=float)
            if p.shape != self.base_probabilities.shape:
                raise ValueError(f"scenario {name!r} has a different edge count")
            scenario_weights.append((name, dict(scenario.get("features", {})), log_odds(p)))
        all_weights = [self.base_weights] + [w for _, _, w in scenario_weights]
        observed_max = max(float(np.max(w)) for w in all_weights)
        if max_weight is None:
            self.max_weight = max(observed_max, 1.0)
        elif observed_max > self.max_weight:
            raise ValueError("max_weight is below a value in the supplied base or burst tables")
        self.max_code = (1 << self.weight_bits) - 2
        self.base_codes = _even_codes(self.base_weights, self.weight_bits, self.max_weight)
        self.tables: dict[str, WeightTable] = {}
        for name, features, continuous in scenario_weights:
            codes = _even_codes(continuous, self.weight_bits, self.max_weight)
            changed = np.flatnonzero(codes != self.base_codes).astype(np.uint32)
            q_weights = codes.astype(float) * self.max_weight / self.max_code
            q_probabilities = 1.0 / (1.0 + np.exp(np.clip(q_weights, 0.0, 700.0)))
            errors = np.abs(q_weights - continuous)
            p_error = np.abs(q_probabilities - self._clipped_p(continuous))
            self.tables[name] = WeightTable(
                name=name, features=features, codes=codes, continuous_weights=continuous,
                changed_edges=changed,
                mean_abs_log_weight_error=float(errors.mean()),
                p95_abs_log_weight_error=float(np.quantile(errors, 0.95)),
                max_abs_log_weight_error=float(errors.max(initial=0.0)),
                mean_abs_probability_error=float(p_error.mean()),
            )

    @staticmethod
    def _clipped_p(weights: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(np.clip(weights, 0.0, 700.0)))

    @property
    def edge_count(self) -> int:
        return int(self.base_codes.size)

    @property
    def table_count(self) -> int:
        return len(self.tables)

    def nearest_table(self, observation: Mapping[str, float], feature_scales: Mapping[str, float]) -> str:
        """Select the table nearest an event estimate after caller-specified feature scaling."""
        if not self.tables:
            raise ValueError("the bank has no burst tables")
        common = set(observation)
        for table in self.tables.values():
            common &= set(table.features)
        keys = sorted(common)
        if not keys:
            raise ValueError("no event features overlap with the precomputed tables")
        for key in keys:
            if key not in feature_scales or feature_scales[key] <= 0:
                raise ValueError(f"feature scale for {key!r} must be supplied and positive")
        def distance(table: WeightTable) -> float:
            return sum(((float(observation[k]) - float(table.features[k])) / feature_scales[k]) ** 2
                       for k in keys)
        return min(self.tables, key=lambda name: (distance(self.tables[name]), name))

    def dynamic_weights(self, table_name: str) -> list[tuple[int, int]]:
        """Sparse `(edge_index, new_integer_weight)` updates for one event table."""
        table = self.tables[table_name]
        return [(int(i), int(table.codes[i])) for i in table.changed_edges]

    def make_syndrome_pattern(self, defect_vertices: Sequence[int], table_name: str):
        """Create the native Fusion Blossom SyndromePattern with dynamic edge weights."""
        try:
            import fusion_blossom as fb
        except ImportError as exc:
            raise RuntimeError("install the pinned `fusion-blossom` Python package to decode") from exc
        return fb.SyndromePattern(
            defect_vertices=[int(v) for v in defect_vertices],
            dynamic_weights=self.dynamic_weights(table_name),
        )

    def storage_report(self) -> dict:
        edge_index_bits = max(1, math.ceil(math.log2(max(self.edge_count, 2))))
        changed_total = sum(len(t.changed_edges) for t in self.tables.values())
        fixed_bits = self.edge_count * self.weight_bits
        dense_table_bits = self.table_count * self.edge_count * self.weight_bits
        sparse_bits = changed_total * (edge_index_bits + self.weight_bits)
        return {
            "edge_count": self.edge_count,
            "table_count": self.table_count,
            "weight_bits": self.weight_bits,
            "edge_index_bits": edge_index_bits,
            "base_weight_storage_bytes": math.ceil(fixed_bits / 8),
            "dense_table_storage_bytes": math.ceil(dense_table_bits / 8),
            "sparse_delta_storage_bytes": math.ceil(sparse_bits / 8),
            "total_dense_storage_bytes": math.ceil((fixed_bits + dense_table_bits) / 8),
            "total_sparse_storage_bytes": math.ceil((fixed_bits + sparse_bits) / 8),
            "changed_edges_by_table": {name: int(len(t.changed_edges)) for name, t in self.tables.items()},
            "update_payload_bits_by_table": {
                name: int(len(t.changed_edges) * (edge_index_bits + self.weight_bits))
                for name, t in self.tables.items()
            },
            "quantization_error_by_table": {
                name: {
                    "mean_abs_log_weight": t.mean_abs_log_weight_error,
                    "p95_abs_log_weight": t.p95_abs_log_weight_error,
                    "max_abs_log_weight": t.max_abs_log_weight_error,
                    "mean_abs_probability": t.mean_abs_probability_error,
                }
                for name, t in self.tables.items()
            },
        }


def build_from_burst_model(model, bursts: Sequence, *, weight_bits: int = 16,
                           feature_fn=None, max_weight: float | None = None) -> WeightTableBank:
    """Build tables from `breakwater_qec.burst_reweight.BurstModel` and Burst instances."""
    base = model.edge_probabilities(None)
    scenarios = []
    for i, burst in enumerate(bursts):
        features = (feature_fn(burst) if feature_fn else {
            "x": float(burst.x), "y": float(burst.y), "onset": float(burst.onset),
            "p_depol": float(burst.p_depol), "p_phase": float(burst.p_phase),
            "p_meas": float(burst.p_meas),
        })
        scenarios.append({"name": f"burst_{i:04d}", "features": features,
                          "probabilities": model.edge_probabilities(burst)})
    return WeightTableBank(base, scenarios, weight_bits=weight_bits, max_weight=max_weight)
