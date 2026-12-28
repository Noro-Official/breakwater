"""Breakwater on your own Stim circuit, in the tools you already use.

Three calls cover the usual afternoon:

    import stim
    import breakwater_qec as bw

    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=20,
                                     after_clifford_depolarization=1e-3)

    # 1. Your circuit, your noise model, with a published burst layered on top.
    noisy = bw.add_bursts(circuit, preset="sycamore_2022", onset=5)

    # 2. A trigger (a monitor, a muon detector, a flag in your control stack) told you where and when:
    #    an ordinary pymatching.Matching, reweighted for that burst.
    matcher = bw.burst_matching(circuit, preset="sycamore_2022", onset=5)

    # 3. No trigger: a drop-in decoder that estimates the burst from each shot's syndrome.
    decoder = bw.BurstAwareMatching(circuit, preset="sycamore_2022")

`matcher` is a `pymatching.Matching`, so `matcher.decode_batch(shots)` works as it always does, and
`decoder.decode_batch(shots)` has the same signature. Inside `sinter.collect`, use
`breakwater_qec.sinter_decoders` (see docs/STIM.md).

Units. Presets are in physical units (seconds, millimetres); circuits are in rounds and coordinate units.
`preset_burst` converts with a cycle time (default `DEFAULT_CYCLE_TIME_S`, 1 us) and the qubit pitch
(default: the preset's own pitch, else `DEFAULT_PITCH_MM`, 1 mm). The coordinate distance between
neighbouring qubits is read from the circuit, so Stim's generated circuits (neighbours sqrt(2) units apart
in the rotated surface code, 1 unit in the repetition code) and hand-built ones need no scale argument.
Every assumption is printed by `describe(burst)` and can be overridden.

Strength. Some presets measure what a burst does to a qubit (`sycamore_2022`: T1 collapses to 1 us;
`gap_engineered_phase_2025`: a 2 MHz frequency shift, which needs `idle_time_s`). Others report only
timing and extent: give `p_depol` (and/or `p_phase`, `p_meas`) for those. `bw.burst_presets.table()` lists
what each preset carries.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .burst_presets import PRESETS, PhysicalBurst, has_strength, resolve, to_burst
from .stim_burst import Burst, _coords, add_burst, for_search, used_qubits

DEFAULT_CYCLE_TIME_S = 1e-6
DEFAULT_PITCH_MM = 1.0
# Decoders need a rough strength for presets that carry none. Being wrong by 4 times hardly matters
# (docs/BURSTS.md); a simulation does need the right one, so `add_bursts` still asks for it.
DEFAULT_DECODER_STRENGTH = 0.05
# Share of burst-free shots allowed to use a burst model. Each such false alarm slightly raises the failure rate
# of ordinary shots, and on real devices nearly all shots are ordinary (docs/DECODERS.md#false-alarms).
DEFAULT_SWITCH_RATE = 1e-4


def load(source):
    """`source` as Stim's own class, with the qubits of a plain chain placed on a line if it has no QUBIT_COORDS.

    Takes a `stim.Circuit`, a `stim.DetectorErrorModel` or a path to a .stim or .dem file.
    Other objects that convert to a Stim circuit (`as_stim_circuit()`, as Deltakit's do) are converted."""
    out = _read(source)
    if _is_dem(out) or out.get_final_qubit_coordinates():
        return out
    xy = _coords(out)
    return with_line_coords(out) if xy else out


def _read(source):
    import os
    from pathlib import Path

    try:
        import stim
    except ImportError as e:
        raise ImportError('this needs Stim and PyMatching: pip install "breakwater-qec[open]"') from e
    if isinstance(source, (stim.Circuit, stim.DetectorErrorModel)):
        return source
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        kind = stim.DetectorErrorModel if path.suffix == ".dem" else stim.Circuit
        return kind.from_file(path)
    if hasattr(source, "as_stim_circuit"):
        source = source.as_stim_circuit()
        if isinstance(source, stim.Circuit):
            return source
    # Another build of Stim, such as the fork Deltakit uses, has its own classes for the same text format.
    kind = {"Circuit": stim.Circuit, "DetectorErrorModel": stim.DetectorErrorModel}.get(type(source).__name__)
    if kind is not None and "stim" in type(source).__module__:
        try:
            return kind(str(source))
        except ValueError as e:
            raise ValueError(f"this circuit uses instructions that Stim does not have: {e}") from e
    raise TypeError(
        "expected a stim.Circuit, a stim.DetectorErrorModel or a path to a .stim or .dem file, "
        f"got {type(source).__name__}"
    )


def _is_dem(source) -> bool:
    """Whether the source is a detector error model rather than a circuit."""
    return hasattr(source, "num_errors") and not hasattr(source, "num_qubits")


def _xy(circuit) -> np.ndarray:
    if _is_dem(circuit):
        return burst_model(circuit).positions()
    xy = _coords(circuit)
    used = used_qubits(circuit)
    pts = [xy[q] for q in sorted(xy) if q in used] or list(xy.values())
    if not pts:
        raise ValueError(
            "the circuit has no QUBIT_COORDS; bursts need qubit positions (for a chain such as Stim's "
            "repetition code, bw.with_line_coords(circuit) adds them)"
        )
    return np.asarray(pts, float)


def with_line_coords(circuit, spacing: float = 1.0):
    """A copy of a circuit without QUBIT_COORDS (Stim's generated repetition codes have none) with qubit q
    placed at (q * spacing, 0): a chain in index order, as in `stim.Circuit.generated("repetition_code:...")`.
    Check that index order is chip order before using it on a hand-built circuit."""
    import stim

    out = stim.Circuit()
    for q in sorted(used_qubits(circuit)):
        out.append("QUBIT_COORDS", [q], [q * spacing, 0.0])
    if circuit.get_final_qubit_coordinates():
        raise ValueError("the circuit already has QUBIT_COORDS")
    return out + circuit


def neighbour_spacing(circuit) -> float:
    """Median distance from each qubit to its nearest neighbour, in the circuit's coordinate units: the
    length that corresponds to one qubit pitch on the chip."""
    pts = _xy(circuit)
    if len(pts) < 2:
        return 1.0
    d = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    nn = d.min(1)
    nn = nn[np.isfinite(nn) & (nn > 0)]
    return float(np.median(nn)) if len(nn) else 1.0


def centre(circuit) -> tuple[float, float]:
    """Centre of the bounding box of the qubits the circuit uses."""
    pts = _xy(circuit)
    lo, hi = pts.min(0), pts.max(0)
    return float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)


def preset_burst(
    circuit,
    preset: str | PhysicalBurst,
    *,
    at: tuple[float, float] | None = None,
    onset: float = 0.0,
    cycle_time_s: float | None = None,
    pitch_mm: float | None = None,
    mm_per_unit: float | None = None,
    **strength,
) -> Burst:
    """A `stim_burst.Burst` for this circuit from a published preset.

    at: impact point in the circuit's coordinates (default: the centre of the qubits).
    onset: round of impact (rounds counted as `stim_burst.add_burst` counts them).
    cycle_time_s: QEC round duration (default `DEFAULT_CYCLE_TIME_S`).
    pitch_mm: distance between neighbouring qubits on the chip (default: the preset's, else 1 mm).
    mm_per_unit: millimetres per coordinate unit; default pitch_mm / `neighbour_spacing(circuit)`.
    strength: p_depol, p_phase, p_meas, idle_time_s, phase_suppression, protected, protection_factor,
        passed to `burst_presets.to_burst`.
    """
    circuit, p = load(circuit), resolve(preset)
    if pitch_mm is None:
        pitch_mm = p.pitch_mm or DEFAULT_PITCH_MM
    if mm_per_unit is None and _is_dem(circuit):
        raise ValueError(
            "a detector error model does not say how far apart the qubits are: pass mm_per_unit= "
            "(millimetres per detector-coordinate unit; pitch / sqrt(2) for Stim's rotated surface code)"
        )
    if mm_per_unit is None:
        mm_per_unit = pitch_mm / neighbour_spacing(circuit)
    x, y = at if at is not None else centre(circuit)
    try:
        return to_burst(
            p,
            cycle_time_s=cycle_time_s or DEFAULT_CYCLE_TIME_S,
            mm_per_unit=mm_per_unit,
            x=float(x),
            y=float(y),
            onset=float(onset),
            pitch_mm=pitch_mm,
            **strength,
        )
    except ValueError as e:
        if "no strength" in str(e):
            raise ValueError(
                f"{e}. Example: bw.add_bursts(circuit, preset={p.name!r}, p_depol=0.1). "
                "Presets that carry a strength: "
                + ", ".join(n for n, q in PRESETS.items() if has_strength(q))
            ) from None
        raise


def _as_bursts(circuit, preset, burst, at, onset, kw) -> list[Burst]:
    if (preset is None) == (burst is None):
        raise TypeError("give exactly one of preset= (a preset name) or burst= (a stim_burst.Burst)")
    if burst is not None:
        if kw:
            raise TypeError(f"options {sorted(kw)} apply to presets; with burst= edit the Burst instead")
        bs = [burst] if isinstance(burst, Burst) else list(burst)
        if at is not None or onset is not None:
            bs = [
                replace(
                    b,
                    **({"x": float(at[0]), "y": float(at[1])} if at is not None else {}),
                    **({"onset": float(onset)} if onset is not None else {}),
                )
                for b in bs
            ]
        return bs
    points = [None] if at is None else (list(at) if _is_point_list(at) else [at])
    onsets = (
        [0.0] if onset is None else (list(onset) if isinstance(onset, (Iterable, np.ndarray)) else [onset])
    )
    if len(points) > 1 and len(onsets) > 1 and len(points) != len(onsets):
        raise ValueError("give one onset, or one onset per impact point")
    n = max(len(points), len(onsets))
    points = points * n if len(points) == 1 else points
    onsets = onsets * n if len(onsets) == 1 else onsets
    return [preset_burst(circuit, preset, at=a, onset=t, **kw) for a, t in zip(points, onsets)]


def _is_point_list(at) -> bool:
    if isinstance(at, np.ndarray):
        return at.ndim == 2
    return isinstance(at, Sequence) and len(at) > 0 and isinstance(at[0], (Sequence, np.ndarray))


def add_bursts(
    circuit,
    preset: str | PhysicalBurst | None = None,
    *,
    burst: Burst | Iterable[Burst] | None = None,
    at=None,
    onset=None,
    ticks_per_round: int | None = None,
    allow_missing_coords: bool = False,
    **preset_options,
):
    """Your `stim.Circuit` with burst noise layered on top of its own noise model.

        add_bursts(circuit, preset="sycamore_2022")                       # one burst, centre, round 0
        add_bursts(circuit, preset="sycamore_2022", at=(3, 5), onset=4)   # where and when
        add_bursts(circuit, preset="willow_repetition_2024_fit", p_depol=0.1, at=[(2, 0), (40, 0)])
        add_bursts(circuit, burst=Burst(x=3, y=5, onset=4, length=2, tau=10, p_depol=0.05))

    `at` may be one point or a list of points, `onset` one round or one per point; overlapping bursts
    compose exactly. Other keywords go to `preset_burst` (cycle_time_s, pitch_mm, mm_per_unit, p_depol,
    p_phase, p_meas, idle_time_s, ...). The input circuit is not modified. Needs QUBIT_COORDS (Stim's
    generated surface codes have them; `with_line_coords` adds them to a chain); rounds are read from
    detector time coordinates, or pass ticks_per_round.

    Given a `stim.DetectorErrorModel` instead of a circuit, returns an error model with the burst added
    approximately (see `dem_burst`); it takes one burst."""
    circuit = load(circuit)
    if _is_dem(circuit):
        if ticks_per_round is not None or allow_missing_coords:
            raise TypeError("ticks_per_round and allow_missing_coords apply to circuits, not error models")
        (one,) = _one(_as_bursts(circuit, preset, burst, at, onset, preset_options), "an error model")
        return _dem_with_burst(circuit, one)
    bursts = _as_bursts(circuit, preset, burst, at, onset, preset_options)
    return add_burst(
        circuit, bursts, ticks_per_round=ticks_per_round, allow_missing_coords=allow_missing_coords
    )


def _one(bursts: list[Burst], what: str) -> list[Burst]:
    if len(bursts) != 1:
        raise ValueError(f"{what} takes one burst (one impact point and one onset)")
    return bursts


def _dem_with_burst(dem, burst: Burst):
    import stim

    # Drop the export's bare declaration of the last detector: it would hide that detector's coordinates.
    model = burst_model(dem).detector_error_model(burst, graphlike_only=False)
    out = stim.DetectorErrorModel()
    for inst in model:
        if inst.type != "detector":
            out.append(inst)
    for d, c in dem.get_detector_coordinates().items():
        out.append("detector", c, [stim.target_relative_detector_id(d)])
    return out


@lru_cache(maxsize=4)
def _dem_model(text: str, data_per_detector: float, on_unmatchable: str):
    import stim

    from .dem_burst import DemBurstModel

    return DemBurstModel(stim.DetectorErrorModel(text), data_per_detector, on_unmatchable)


@lru_cache(maxsize=4)
def _model(text: str, ticks_per_round: int | None, on_unmatchable: str):
    import stim

    from .burst_reweight import BurstModel

    return BurstModel(stim.Circuit(text), ticks_per_round=ticks_per_round, on_unmatchable=on_unmatchable)


def burst_model(
    source,
    ticks_per_round: int | None = None,
    on_unmatchable: str = "raise",
    data_per_detector: float = 1.0,
):
    """The reweighting model of a circuit (`burst_reweight.BurstModel`, exact) or of a detector error model
    (`dem_burst.DemBurstModel`, approximate). Cached for the last few inputs, so each further burst costs a
    few sparse products."""
    if not _is_dem(source):
        source = load(source)
    if _is_dem(source):
        return _dem_model(str(source), data_per_detector, on_unmatchable)
    return _model(str(source), ticks_per_round, on_unmatchable)


def burst_matching(
    circuit,
    preset: str | PhysicalBurst | None = None,
    *,
    burst: Burst | None = None,
    at=None,
    onset=None,
    ticks_per_round: int | None = None,
    correlated: bool = True,
    on_unmatchable: str = "raise",
    **preset_options,
):
    """A `pymatching.Matching` for `circuit`'s own error model with one known burst added: for shots where a
    trigger told you where and when a burst hit. With neither preset nor burst it is the quiet matcher.

    Edges get the burst's probability on top of the circuit's own, so the result decodes exactly like
    `pymatching.Matching.from_detector_error_model(add_bursts(circuit, ...).detector_error_model(...))`
    would, up to how Stim decomposes hyperedges, but in milliseconds once the circuit's model is built
    (`burst_model`). It needs the circuit, not only its detector error model, because a burst is placed by
    qubit position and round.

    The result uses PyMatching's correlated matching (PyMatching 2.3 or later), built from the reweighted
    detector error model with its hyperedge decompositions; its decode calls use the correlations unless
    told otherwise. `correlated=False` gives plain matching: about three times faster, but often no better
    under a burst than correlated matching that knows nothing about it.

    A circuit matching cannot represent (a color code, for example) raises `UnmatchableModelError`;
    `on_unmatchable="warn"` or `"ignore"` returns the approximate matcher instead."""
    circuit = load(circuit)
    model = burst_model(circuit, ticks_per_round, on_unmatchable)
    if preset is None and burst is None:
        return model.matching(None, correlated=correlated)
    (b,) = _one(_as_bursts(circuit, preset, burst, at, onset, preset_options), "burst_matching")
    return model.matching(b, correlated=correlated)


def choose_decoder(model, decoder="auto"):
    """Resolve "auto": matching where the code allows it, otherwise Tesseract or BP+OSD if installed."""
    if decoder != "auto":
        return decoder
    if model.on_unmatchable != "raise" or not model.unmatchable_probability(None)[0]:
        return "matching"
    from importlib.util import find_spec

    for name, module in (("tesseract", "tesseract_decoder"), ("bposd", "ldpc")):
        if find_spec(module):
            return name
    raise ImportError(
        "this code (a color or qLDPC code, for example) cannot be decoded by matching and needs another "
        'decoder: pip install "breakwater-qec[tesseract]", or "breakwater-qec[bposd]" for large qLDPC codes'
    )


def burst_decoder(
    source,
    preset: str | PhysicalBurst | None = None,
    *,
    decoder="auto",
    burst: Burst | None = None,
    at=None,
    onset=None,
    ticks_per_round: int | None = None,
    on_unmatchable: str = "raise",
    **preset_options,
):
    """`burst_matching` for any decoder: a decoder told where and when one burst hit.

        burst_decoder(color_code, decoder="tesseract", preset="sycamore_2022", at=(3, 5), onset=4)

    source: a `stim.Circuit`, or a `stim.DetectorErrorModel` (approximate, see `dem_burst`).
    decoder: "auto" (matching where possible, else Tesseract or BP+OSD), "matching" (correlated), "bposd", "tesseract", a sinter-style decoder, a factory taking an error
        model, or `engines.configured("bposd", osd_order=10)`. All but matching accept color and qLDPC codes.
    Returns an object with `decode_batch(detection_events)`."""
    source = load(source)
    model = burst_model(source, ticks_per_round, on_unmatchable)
    decoder = choose_decoder(model, decoder)
    if preset is None and burst is None:
        return model.decoder(None, decoder)
    (b,) = _one(_as_bursts(source, preset, burst, at, onset, preset_options), "burst_decoder")
    return model.decoder(b, decoder)


class BurstAwareDecoder:
    """A decoder for when nothing tells you where or when a burst hit, for any code.

    It scores every candidate burst (the template moved over the chip and through the rounds) against the
    quiet model from each shot's detection events, and decodes with the best candidate's reweighted model
    when the evidence clears a threshold calibrated so that about `quiet_switch_rate` of burst-free shots
    leave quiet decoding. `.quiet` is the burst-blind decoder and `.last_choice` / `.locate` say which burst
    was assumed.

        BurstAwareDecoder(circuit)                              # no settings: searches a range of bursts
        BurstAwareDecoder(circuit, preset="willow")             # a kind of burst you expect
        BurstAwareDecoder(color_code, decoder="tesseract", burst=template)
        BurstAwareDecoder(qldpc_circuit, decoder="bposd", burst=template)
        BurstAwareDecoder(error_model, burst=template)                                    # no circuit

    The first argument is a circuit, an error model, or a path to a .stim or .dem file. With no preset or
    burst it searches bursts of several sizes and lengths at once; naming the right kind does better.
    `decoder` takes what `burst_decoder` takes; "auto" picks matching where the code allows it. The template's position and onset do not matter: candidates
    cover every position and round.

    `quiet_switch_rate` (default 1 in 10,000) is the share of burst-free shots that may use a burst model. Raise
    it, to 0.02 say, only when a good part of your shots contain a burst, as in a simulation of bursts.

    `recheck="tesseract"` decodes the shots matching is least sure of again with a slower, more accurate decoder
    (anything `decoder` takes); `recheck_gap` sets how unsure, and `.last_rechecked` says which shots those were.
    For consecutive shots and bursts that outlast one, see `StreamDecoder`.

    Options for the search (quiet_switch_rate, calibration_shots, seed, spacing, onset_step, reach, threshold,
    candidates, cache_size, correlated) go to `burst_decode.BurstAwareDecoder`; the rest go to `preset_burst`.
    """

    _DECODER_OPTIONS = {
        "candidates",
        "threshold",
        "quiet_switch_rate",
        "calibration_shots",
        "seed",
        "cache_size",
        "spacing",
        "onset_step",
        "reach",
        "correlated",
        "confirm",
        "recheck",
        "recheck_gap",
    }

    def __init__(
        self,
        circuit,
        preset: str | PhysicalBurst | None = None,
        *,
        burst: Burst | None = None,
        ticks_per_round: int | None = None,
        on_unmatchable: str = "raise",
        decoder="auto",
        **options,
    ):
        from .burst_decode import BurstAwareDecoder as Search
        from .burst_decode import default_candidates, default_templates

        circuit = load(circuit)
        model = burst_model(circuit, ticks_per_round, on_unmatchable)
        if not model.unmatchable_probability(None)[1]:
            raise ValueError(
                "this circuit has no noise. Add your background noise first (for example with "
                "after_clifford_depolarization in stim.Circuit.generated); bursts come on top of it"
            )
        decoder = choose_decoder(model, decoder)

        dec_kw = {k: options.pop(k) for k in list(options) if k in self._DECODER_OPTIONS}
        dec_kw.setdefault("correlated", decoder == "matching")
        dec_kw.setdefault("quiet_switch_rate", DEFAULT_SWITCH_RATE)
        dec_kw.setdefault("confirm", True)
        templates: Burst | list[Burst]
        if preset is None and burst is None:
            if options:
                raise TypeError(f"options {sorted(options)} describe a burst: give preset= or burst= too")
            templates, self.looking_for = default_templates(model), "any burst (no kind named)"
            if not {"candidates", "spacing", "onset_step", "reach"} & set(dec_kw):
                dec_kw["candidates"] = default_candidates(model, templates)
        else:
            if preset is not None and not {"p_depol", "p_phase", "p_meas"} & set(options):
                p = resolve(preset)
                if not has_strength(p):
                    options["p_depol"] = DEFAULT_DECODER_STRENGTH
            (named,) = _as_bursts(circuit, preset, burst, None, None, options)
            templates = for_search(named)
            name = resolve(preset).name if preset is not None else "the burst given"
            self.looking_for = f"{name}: {describe(templates)}".replace("burst at (0, 0) from round 0: ", "")
        self.template = templates if isinstance(templates, Burst) else templates[0]
        self.engine = decoder if isinstance(decoder, str) else "custom decoder"
        self.circuit = circuit
        self.decoder = Search(
            circuit,
            templates,
            model=model,
            decoder=decoder,
            **dec_kw,
        )
        self.quiet = self.decoder.quiet
        self.num_detectors = circuit.num_detectors
        self.num_observables = circuit.num_observables

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.num_detectors} detectors, {self.num_observables} observables, "
            f"decoder={self.engine!r}, {len(self.candidates)} candidate bursts, looking for {self.looking_for})"
        )

    def _check(self, det):
        if det.ndim != 2 or det.shape[1] != self.num_detectors:
            raise ValueError(
                f"expected shots x {self.num_detectors} detection events, got an array of shape {det.shape}. "
                "For bit-packed data pass bit_packed_shots=True; for one shot use decode()"
            )
        return det

    @property
    def last_choice(self):
        return self.decoder.last_choice

    @property
    def last_rechecked(self):
        return self.decoder.last_rechecked

    @property
    def candidates(self):
        return self.decoder.candidates

    def decode_batch(self, shots, *, bit_packed_shots: bool = False, bit_packed_predictions: bool = False):
        """Predicted observable flips for each shot, as `pymatching.Matching.decode_batch` returns them."""
        det = np.asarray(shots)
        if bit_packed_shots:
            want = (self.num_detectors + 7) // 8
            if det.dtype != np.uint8 or det.ndim != 2 or det.shape[1] != want:
                raise ValueError(
                    f"bit-packed shots must be uint8 with {want} bytes per shot ({self.num_detectors} detectors), got "
                    f"{det.dtype} of shape {det.shape}. For one value per detector, leave out bit_packed_shots=True"
                )
            det = np.unpackbits(det, axis=1, bitorder="little")[:, : self.num_detectors]
        pred = np.asarray(self.decoder.decode_batch(self._check(det).astype(np.uint8)), dtype=np.uint8)
        pred = pred.reshape(len(det), self.num_observables)
        return np.packbits(pred, axis=1, bitorder="little") if bit_packed_predictions else pred

    def decode(self, syndrome) -> np.ndarray:
        """Predicted observable flips for one shot."""
        return self.decode_batch(np.asarray(syndrome, dtype=np.uint8).reshape(1, -1))[0]

    def locate(self, shots) -> list:
        """The burst each shot was decoded with (a `burst_decode.Candidate`: x, y, onset), or None."""
        return self.decoder.locate(np.asarray(shots, dtype=np.uint8))


class BurstAwareMatching(BurstAwareDecoder):
    """`BurstAwareDecoder` with matching: a drop-in for `pymatching.Matching` when no trigger exists.

        BurstAwareMatching(circuit, preset="sycamore_2022")
        BurstAwareMatching(circuit, preset="willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6)
        BurstAwareMatching(circuit, burst=template, quiet_switch_rate=0.01, correlated=False)

    Correlated matching is the default (from 0.15); `correlated=False` gives plain matching.
    """

    def __init__(self, circuit, preset: str | PhysicalBurst | None = None, **options):
        if "decoder" in options:
            raise TypeError("BurstAwareMatching always matches; use BurstAwareDecoder(..., decoder=...)")
        super().__init__(circuit, preset, decoder="matching", **options)


def describe(burst: Burst, cycle_time_s: float | None = None) -> str:
    """One line on what a Burst means in circuit units (and in time, given the cycle time)."""
    t = f" ({burst.tau * cycle_time_s * 1e6:.3g} us)" if cycle_time_s else ""
    dur = "" if math.isinf(burst.duration) else f", cut off after {burst.duration:.3g} rounds"
    return (
        f"burst at ({burst.x:g}, {burst.y:g}) from round {burst.onset:g}: decay {burst.tau:.3g} rounds{t}, "
        f"length {burst.length:.3g} units{dur}; p_depol {burst.p_depol:.3g}, p_phase {burst.p_phase:.3g}, "
        f"p_meas {burst.p_meas:.3g} at full strength"
    )
