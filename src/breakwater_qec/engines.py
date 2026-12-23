"""Decoders behind the burst models: anything that turns a detector error model into predictions.

Matching is built directly by `BurstModel.matching`. This module adds decoders that accept errors with any
number of detectors, which color codes and qLDPC codes need:

    "bposd"      BP+OSD from the `ldpc` package          pip install "breakwater-qec[bposd]"
    "tesseract"  Google's Tesseract search decoder       pip install "breakwater-qec[tesseract]"

or your own: a sinter-style object (`compile_decoder_for_dem`), or a callable taking a
`stim.DetectorErrorModel` and returning an object with `decode_batch(detection_events)`.
"""

from __future__ import annotations

from functools import partial

import numpy as np

NAMES = ("matching", "bposd", "tesseract")


def error_matrices(dem):
    """(H, L, p) of an error model, sparse: detectors x errors, observables x errors, priors. Errors with the
    same detectors and observables are merged as independent flips."""
    import scipy.sparse as sp

    cols: dict[tuple, float] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        d: set[int] = set()
        o: set[int] = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                d ^= {t.val}
            elif t.is_logical_observable_id():
                o ^= {t.val}
        p, key = inst.args_copy()[0], (tuple(sorted(d)), tuple(sorted(o)))
        q = cols.get(key, 0.0)
        cols[key] = p + q - 2 * p * q

    def mat(i, n):
        r = [x for k in cols for x in k[i]]
        c = [j for j, k in enumerate(cols) for _ in k[i]]
        return sp.csr_matrix((np.ones(len(r), np.uint8), (r, c)), shape=(n, len(cols)))

    return mat(0, dem.num_detectors), mat(1, dem.num_observables), np.array(list(cols.values()))


class BpOsd:
    """BP+OSD on a detector error model, with PyMatching's `decode_batch` convention."""

    def __init__(self, dem, max_iter: int = 30, osd_order: int = 0, bp_method: str = "minimum_sum"):
        try:
            from ldpc import BpOsdDecoder
        except ImportError as e:
            raise ImportError('decoder="bposd" needs ldpc: pip install "breakwater-qec[bposd]"') from e
        H, L, p = error_matrices(dem)
        self.L = L.astype(np.int64)
        self.num_detectors, self.num_observables = H.shape[0], L.shape[0]
        self._d = BpOsdDecoder(
            H,
            error_channel=list(np.clip(p, 1e-15, 0.5 - 1e-9)),
            max_iter=max_iter,
            bp_method=bp_method,
            osd_method="osd_cs" if osd_order else "osd0",
            osd_order=osd_order,
        )

    def decode_batch(self, shots) -> np.ndarray:
        det = np.asarray(shots, np.uint8)
        err = np.zeros((len(det), self.L.shape[1]), np.uint8)
        for i in np.nonzero(det.any(1))[0]:
            err[i] = self._d.decode(det[i])
        return (np.asarray((self.L @ err.T).T) % 2).astype(np.uint8)


class Tesseract:
    """Tesseract on a detector error model, with PyMatching's `decode_batch` convention."""

    def __init__(self, dem, det_beam: int = 10, pqlimit: int = 100_000, **config):
        try:
            from tesseract_decoder import tesseract
        except ImportError as e:
            raise ImportError('decoder="tesseract" needs: pip install "breakwater-qec[tesseract]"') from e
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        self._d = tesseract.TesseractConfig(
            dem=dem, det_beam=det_beam, pqlimit=pqlimit, **config
        ).compile_decoder()

    def decode_batch(self, shots) -> np.ndarray:
        det = np.asarray(shots, bool)
        out = np.zeros((len(det), self.num_observables), np.uint8)
        hit = np.nonzero(det.any(1))[0]
        if len(hit):
            out[hit] = np.asarray(self._d.decode_batch(det[hit]), np.uint8).reshape(len(hit), -1)
        return out


class _SinterStyle:
    def __init__(self, decoder, dem):
        self._c = decoder.compile_decoder_for_dem(dem=dem)
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables

    def decode_batch(self, shots) -> np.ndarray:
        packed = np.packbits(np.asarray(shots, np.uint8), axis=1, bitorder="little")
        out = self._c.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        return np.unpackbits(np.asarray(out, np.uint8), axis=1, bitorder="little", count=self.num_observables)


def build(decoder, dem, **options):
    """A decoder object with `decode_batch` for `dem`, from a name, a sinter-style object or a factory."""
    if decoder == "bposd":
        return BpOsd(dem, **options)
    if decoder == "tesseract":
        return Tesseract(dem, **options)
    if hasattr(decoder, "compile_decoder_for_dem"):
        return _SinterStyle(decoder, dem)
    if callable(decoder):
        d = decoder(dem, **options)
        if not hasattr(d, "decode_batch"):
            raise TypeError("a decoder factory must return an object with decode_batch(detection_events)")
        return d
    raise ValueError(f"unknown decoder {decoder!r}: use {', '.join(NAMES)}, a sinter decoder or a factory")


def configured(name: str, **options):
    """A named engine with options, to pass as `decoder=`: configured("bposd", osd_order=10)."""
    if name not in ("bposd", "tesseract"):
        raise ValueError("only bposd and tesseract take options")
    return partial({"bposd": BpOsd, "tesseract": Tesseract}[name], **options)
