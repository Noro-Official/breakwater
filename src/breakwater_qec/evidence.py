"""How strongly a shot points to a burst, judged from the errors that explain it.

Scoring detection events one by one ignores how they pair up: two events joined by one likely error look the
same as two unrelated ones. Here each shot is matched under the ordinary noise model, the errors found are weighed
under every candidate burst at once, and the shot is matched again under the best one:

    evidence = log P(best errors found | best burst) - log P(best errors found | ordinary noise)

The compiled core does this with union-find decoding, so no matcher has to be built per candidate, and checking
hundreds of bursts costs two or three decodes and one table lookup per error. docs/DECODERS.md has what it gains.
"""

from __future__ import annotations

import numpy as np

SCALE = 100  # integer weight units per nat; doubled where growth from both ends needs even steps

PASSES = 2  # how many times a shot is matched again under a burst


class Evidence:
    """Calling it with detection events (shots x detectors) returns each shot's best burst and its evidence."""

    def __init__(self, graph, p0, count: int, core):
        self._graph, self._core = graph, core
        self._gain = np.empty((len(p0), count), np.int16)
        self._base = np.empty(count, np.int32)
        self._logit0, self._none0 = np.log(p0 / (1 - p0)), np.log1p(-p0).sum()

    def add(self, k: int, p: np.ndarray) -> None:
        """Fill in candidate k from its edge probabilities."""
        none = np.log1p(-p)
        gain = 2 * SCALE * (np.log(p) - none - self._logit0)
        self._gain[:, k] = np.clip(np.rint(gain), -32000, 32000)
        self._base[k] = round(2 * SCALE * (none.sum() - self._none0))

    @classmethod
    def build(cls, model, count: int) -> Evidence | None:
        """A table for `count` candidates, to be filled in with `add`; None without the compiled core."""
        try:
            from . import _core
        except ImportError:
            return None
        from .windowed import edge_arrays, quantised

        nd, ne = model.num_detectors, model.n_edges
        ea, eb, start, inc = edge_arrays(model, np.arange(nd))
        p0 = model.edge_probabilities(None)
        empty_i, zeros = np.zeros(0, np.int32), np.zeros(ne + 1, np.int32)
        graph = _core.make(
            nd, ne, 0, 1, 0, 1, 1, 0, 0.0, start, inc, ea, eb, np.zeros(ne, np.uint64), quantised(p0),
            zeros, empty_i, empty_i, np.array([0, nd], np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32),
        )  # fmt: skip
        return cls(graph, p0, count, _core)

    def __call__(self, det) -> tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(np.asarray(det).astype(bool)).view(np.uint8)
        arg, top = np.zeros(len(x), np.int32), np.zeros(len(x), np.int32)
        self._core.explain(self._graph, x, self._gain, self._base, arg, top, PASSES)
        return arg.astype(int), top / (2 * SCALE)

    def every(self, det) -> np.ndarray:
        """Evidence for every candidate (shots x candidates, in nats) from the errors matched under ordinary noise."""
        x = np.ascontiguousarray(np.asarray(det).astype(bool)).view(np.uint8)
        out = np.empty((len(x), len(self._base)), np.int32)
        self._core.weigh_all(self._graph, x, self._gain, self._base, out)
        return out / np.float32(2 * SCALE)
