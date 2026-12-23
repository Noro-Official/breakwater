"""Decoder plug-ins: run any decoder on the same burst shots as Breakwater's own.

A decoder is given one detector error model and then decodes batches of detection events. Built-ins:

    "D0"  matching on the quiet error model (what a burst-unaware decoder does)
    "F"   matching on the true burst's error model (a reference that is told the realised burst)
    "E"   burst_decode.BurstAwareDecoder: estimates the burst from the shot's syndrome, then matches
    "C0", "CF", "CE"  the same three with correlated matching. C0 is the baseline to beat: it knows nothing
          about bursts, yet often does as well as plain matching that was told the burst
    "bposd", "tesseract"  burst-blind BP+OSD and Tesseract (see `engines`)

and three ways to bring your own:

    a sinter-style decoder: an object with compile_decoder_for_dem(dem=...) returning something with
        decode_shots_bit_packed(bit_packed_detection_event_data=...) (sinter.Decoder; used as sinter uses it)
    a factory: a callable taking a stim.DetectorErrorModel and returning an object with decode_batch(det)
        returning predicted observable flips, shots x observables (PyMatching's convention)
    an import path "package.module:attr" naming either of the above, for experiment files

Each decoder declares what it is shown: "quiet" (the quiet error model only: deployable), or "burst" (the
true burst's error model: an oracle, never deployable). Results carry this label, as InformationSet does
for the PACER decoders, so a reference decoder's number is never mistaken for a deployable one.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .matchability import matcher_for

SEES = ("quiet", "burst", "syndrome")


@dataclass
class Decoder:
    name: str
    sees: str  # quiet | burst | syndrome (estimated from the shot itself, as E is)
    build: Any  # (quiet_circuit, burst_circuit, template_burst) -> object with decode(det)
    spec: dict

    @property
    def deployable(self) -> bool:
        return self.sees != "burst"


class _Matching:
    def __init__(self, dem, correlated=False):
        self.m = matcher_for(dem, correlated=correlated)

    def decode(self, det):
        return np.asarray(self.m.decode_batch(det), bool)


class _Sinter:
    def __init__(self, decoder, dem):
        self.c = decoder.compile_decoder_for_dem(dem=dem)
        self.n_obs = dem.num_observables

    def decode(self, det):
        packed = np.packbits(np.asarray(det, np.uint8), axis=1, bitorder="little")
        out = self.c.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        return np.unpackbits(np.asarray(out, np.uint8), axis=1, bitorder="little", count=self.n_obs).astype(
            bool
        )


class _Factory:
    def __init__(self, factory, dem):
        self.d = factory(dem)
        if not hasattr(self.d, "decode_batch"):
            raise TypeError("a decoder factory must return an object with decode_batch(detection_events)")

    def decode(self, det):
        return np.asarray(self.d.decode_batch(det), bool).reshape(len(det), -1)


def _dem(circuit):
    return circuit.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)


def _wrap(obj, dem):
    if hasattr(obj, "compile_decoder_for_dem"):
        return _Sinter(obj, dem)
    if callable(obj):
        return _Factory(obj, dem)
    raise TypeError(
        "a decoder is a sinter-style object (compile_decoder_for_dem) or a factory taking a "
        "DetectorErrorModel"
    )


def _import(path: str):
    if ":" not in path:
        raise ValueError(f"decoder import path must be 'package.module:attr', got {path!r}")
    mod, attr = path.split(":", 1)
    obj: Any = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def builtin(name: str) -> Decoder:
    if name == "C0":
        return Decoder("C0", "quiet", lambda q, b, t: _Matching(_dem(q), True), {"builtin": "C0"})
    if name == "CF":
        return Decoder("CF", "burst", lambda q, b, t: _Matching(_dem(b), True), {"builtin": "CF"})
    if name in ("bposd", "tesseract"):
        from .engines import build

        return Decoder(
            name, "quiet", lambda q, b, t: _Factory(lambda dem: build(name, dem), _dem(q)), {"builtin": name}
        )
    if name == "D0":
        return Decoder("D0", "quiet", lambda q, b, t: _Matching(_dem(q)), {"builtin": "D0"})
    if name == "F":
        return Decoder("F", "burst", lambda q, b, t: _Matching(_dem(b)), {"builtin": "F"})
    if name in ("E", "CE"):

        def build_e(q, b, t):
            from .burst_decode import BurstAwareDecoder

            e = BurstAwareDecoder(q, t, correlated=name == "CE")

            class _E:
                def decode(self, det):
                    return np.asarray(e.decode_batch(det), bool)

            return _E()

        return Decoder(name, "syndrome", build_e, {"builtin": name})
    raise ValueError(f"unknown built-in decoder {name!r}: D0, F, E, C0, CF, CE, bposd or tesseract")


def resolve(name: str, spec) -> Decoder:
    """A Decoder from a built-in name, an experiment-file description ({"builtin": ...} or
    {"import": "module:attr", "sees": "quiet"}), or a Python object (sinter-style or factory)."""
    if isinstance(spec, Decoder):
        return spec
    if isinstance(spec, str):
        return builtin(spec)
    if isinstance(spec, dict):
        bad = set(spec) - {"builtin", "import", "sees"}
        if bad:
            raise ValueError(f"decoder {name}: unknown keys {sorted(bad)}; use builtin, or import and sees")
        if "builtin" in spec:
            d = builtin(spec["builtin"])
            return Decoder(name, d.sees, d.build, spec)
        if "import" in spec:
            sees = spec.get("sees", "quiet")
            if sees not in ("quiet", "burst"):
                raise ValueError(f"decoder {name}: sees must be quiet or burst")
            obj = _import(spec["import"])
            return Decoder(
                name,
                sees,
                lambda q, b, t, o=obj, s=sees: _wrap(o, _dem(q if s == "quiet" else b)),
                dict(spec),
            )
        raise ValueError(f"decoder {name}: give builtin or import")
    return Decoder(
        name,
        "quiet",
        lambda q, b, t, o=spec: _wrap(o, _dem(q)),
        {"python_object": repr(spec), "sees": "quiet"},
    )


def from_object(obj, name: str, sees: str = "quiet") -> Decoder:
    """A Python decoder object (sinter-style or factory) shown the quiet or the burst error model."""
    if sees not in ("quiet", "burst"):
        raise ValueError("sees must be quiet or burst")
    return Decoder(
        name,
        sees,
        lambda q, b, t: _wrap(obj, _dem(q if sees == "quiet" else b)),
        {"python_object": repr(obj), "sees": sees},
    )
