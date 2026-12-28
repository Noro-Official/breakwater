"""Burst presets from published devices, in physical units, and their conversion to circuit units.

A `PhysicalBurst` records what a paper measured: decay time in seconds, extent in millimetres or in qubits,
the relaxation (T1) collapse, the frequency shift behind correlated phase errors, readout flips, and the
burst rate. Each value carries its source. Values a paper does not report are left as None, and
`to_burst` asks for them rather than guessing.

`to_burst(preset, cycle_time_s=..., mm_per_unit=..., ...)` turns a preset into a `stim_burst.Burst` for a
given circuit: seconds become rounds, millimetres become coordinate units, and physical strengths become
per-round error probabilities:

* relaxation: a qubit whose T1 drops from T1_base to T1_burst decays with extra probability
  gamma = exp(-t/T1_base) - exp(-t/T1_burst) per cycle of length t. Its Pauli twirl is approximately
  depolarising with p = gamma / 2 (X and Y about gamma / 4 each, Z of order gamma^2);
* phase: an unechoed frequency shift df over an idle time t_idle rotates the qubit by 2 pi df t_idle; its
  Pauli twirl is a Z error with p = sin^2(pi df t_idle). Echo sequences cancel a static shift. Pass
  `phase_suppression` (a factor at most 1) to account for them; the default 1 is the unechoed worst case;
* readout: a flip probability is used as it is.

These conversions are first-order and say so in their names. Where data exist, `burst_fit` and
`burst_fit.to_burst` calibrate a model directly, and `from_fit` turns a fit back into a PhysicalBurst.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .stim_burst import Burst


@dataclass(frozen=True)
class Source:
    citation: str
    url: str


@dataclass(frozen=True)
class PhysicalBurst:
    name: str
    description: str
    sources: tuple[Source, ...]
    decay_time_s: float | None = None
    footprint_mm: float | None = None  # spatial decay length
    footprint_qubits: float | None = None  # qubits affected (converted with the device's pitch)
    pitch_mm: float | None = None  # qubit pitch of the measured device
    duration_s: float = math.inf
    t1_base_s: float | None = None
    t1_burst_s: float | None = None
    freq_shift_hz: float | None = None
    readout_flip: float | None = None
    rate_per_s: float | None = None  # bursts per second on the measured device
    rate_per_cm2_s: float | None = None  # bursts per second per square centimetre of chip
    notes: tuple[str, ...] = field(default_factory=tuple)

    def length_mm(self) -> float | None:
        """Spatial decay length; from a qubit count, the radius of a disc holding that many qubits."""
        if self.footprint_mm is not None:
            return self.footprint_mm
        if self.footprint_qubits is not None and self.pitch_mm is not None:
            return self.pitch_mm * math.sqrt(self.footprint_qubits / math.pi)
        return None


ARXIV = "https://arxiv.org/abs/"
MCEWEN_2022 = Source("McEwen et al., Nature Physics 18, 107 (2022)", ARXIV + "2104.05219")
MCEWEN_2024 = Source("McEwen et al., PRL 133, 240601 (2024)", ARXIV + "2402.15644")
KURILOVICH_2025 = Source("Kurilovich et al., arXiv:2506.18228 (2025)", ARXIV + "2506.18228")
ACHARYA_2024 = Source("Acharya et al., arXiv:2408.13687 (2024)", ARXIV + "2408.13687")
HARRINGTON_2025 = Source("Harrington et al., Nature Communications 16 (2025)", ARXIV + "2402.03208")
LI_2025 = Source("Li et al., Nature Communications 16, 4677 (2025)", ARXIV + "2402.04245")
CARDANI_2021 = Source("Cardani et al., Nature Communications 12, 2733 (2021)", ARXIV + "2005.02286")
WILLOW_2024_DATA = Source(
    "Google Quantum AI data, Zenodo 10.5281/zenodo.13273331 (2024)",
    "https://doi.org/10.5281/zenodo.13273331",
)

PRESETS: dict[str, PhysicalBurst] = {
    p.name: p
    for p in (
        PhysicalBurst(
            "sycamore_2022",
            "Cosmic-ray bursts on Google Sycamore before gap engineering: chip-wide T1 collapse",
            (MCEWEN_2022,),
            decay_time_s=25e-3,
            footprint_qubits=26,
            pitch_mm=1.0,
            t1_base_s=15e-6,
            t1_burst_s=1e-6,
            rate_per_s=1 / 10.0,
            notes=(
                "Decay times cluster at 25-30 ms; 1 event per 10 s (Poisson).",
                "Impacts start as a hot spot of about 10 mm^2 and spread to the whole 26-qubit patch within "
                "about 180 us; the preset uses the whole patch, the extent at the time errors peak.",
                "T1 about 15 us at baseline falls below 1 us in the largest events; 1 us is used.",
            ),
        ),
        PhysicalBurst(
            "willow_repetition_2024",
            "Rare correlated bursts in Google's 2024 distance-29 repetition code, cause unknown",
            (ACHARYA_2024,),
            decay_time_s=369e-6,
            footprint_qubits=30,
            rate_per_s=6 / (5.5 * 3600),
            notes=(
                "Six large bursts in 2e10 cycles (about 5.5 h); neighbourhoods of roughly 30 qubits.",
                "Decay: 369 +/- 6 us is one example burst (Fig. 3d); the main text says around 400 us and the "
                "supplement's fits to detection fractions around 400-700 us. The preset keeps 369 us; Breakwater's "
                "fit of the whole archive gives 517 us (462-572, calibrated), inside the supplement's range; that "
                "fit is the willow_repetition_2024_fit preset.",
                "The paper also reports single noisy detectors (high for 1-2 ms, about once an hour), which are "
                "not bursts; diagnose's detector cap is there to keep them out.",
                "The paper reports no per-qubit strength or mechanism; give p_depol or fit one with burst_fit.",
                "Pitch not given here; pass pitch_mm to to_burst.",
            ),
        ),
        PhysicalBurst(
            "willow_repetition_2024_fit",
            "Google's 2024 distance-29 repetition-code bursts, refitted from the raw archive by Breakwater",
            (ACHARYA_2024, WILLOW_2024_DATA),
            decay_time_s=517e-6,
            footprint_qubits=35,
            rate_per_s=10 / (2.002e10 * 1.1e-6),
            notes=(
                "10 bursts in 2.002e10 rounds of the public archive (CC-BY-4.0; 200 experiments, 1.1 us cycle); rate 95% CI "
                "2.4 to 9.2 per 1e10 rounds, against 6 published. catalogue('willow_repetition_2024') has every "
                "event, the holdout and the caveats.",
                "Decay 517 us calibrated (462-572), 540 us pooled raw: inside the supplement's 400-700 us.",
                "Median 17 of 56 spatial detectors raised (IQR 14-23); on the d = 29 chain that spans about 35 "
                "qubits (published: roughly 30). Calibrated decay length 1.68 detector spacings.",
                "Strength: the calibrated fit reached its bound (p_depol 0.5); median peak detection probability "
                "0.36. Give p_depol, or match the peak detection probability, when you use this preset.",
                "Pitch not given here; pass pitch_mm to to_burst.",
            ),
        ),
        PhysicalBurst(
            "gap_engineered_phase_2025",
            "Correlated phase errors on strongly gap-engineered qubits (frequency shifts)",
            (KURILOVICH_2025, MCEWEN_2024),
            decay_time_s=1e-3,
            footprint_qubits=15,
            pitch_mm=1.15,
            freq_shift_hz=2e6,
            rate_per_s=1 / 71.0,
            notes=(
                "Shifts last about 1 ms (recovery fitted as 1 / (1 + t / t_rec)); the preset uses an "
                "exponential with the same 1 ms scale.",
                "Median peak shift 2 MHz, up to about 3 MHz; median 15 of 60 monitored qubits; average pitch "
                "1.15 mm; about 1 burst per 71 s, more than half the qubits about once per 22 min.",
                "Gap engineering removes the T1 component (McEwen et al. 2024); short T1 dips of about 10 us "
                "remain (35 +/- 15 us for large bursts) and are left out here.",
                "Dynamical decoupling reduced the circuit's response to a 2 MHz shift from about 35% to about "
                "5% in detection probability; pass phase_suppression for echoed circuits.",
            ),
        ),
        PhysicalBurst(
            "mit_ll_cosmic_2025",
            "Cosmic-ray-induced correlated errors, MIT Lincoln Laboratory (rate only)",
            (HARRINGTON_2025,),
            rate_per_s=1 / 592.0,
            notes=(
                "1 per (592 +48/-41) s on a 5 x 5 mm chip of 10 transmons; 17.1 +/- 1.3% of all correlated "
                "events. Shape and strength: use another preset or a fit.",
            ),
        ),
        PhysicalBurst(
            "hefei_muon_2025",
            "Muon-induced correlated errors, rate per chip area (rate only)",
            (LI_2025,),
            rate_per_cm2_s=0.40 / 60.0,
            notes=(
                "About 0.40 per minute per cm^2. Shape and strength: use another preset or a fit. The same "
                "paper's recovery time and extent are in `baqis_tantalum_2025`.",
            ),
        ),
        PhysicalBurst(
            "baqis_tantalum_2025",
            "Cosmic-ray bursts on a 31-qubit tantalum-on-sapphire array at BAQIS: fast recovery, array-wide",
            (LI_2025,),
            decay_time_s=21e-6,
            footprint_qubits=31,
            pitch_mm=1.0,
            t1_base_s=33e-6,
            rate_per_s=1 / 386.0,
            notes=(
                "Recovery 21 +/- 2 us from bit-flip monitoring and 36 +/- 3 us from charge-parity monitoring "
                "(muon-coincident bursts); 17.7 us from the Ta film's T1 fit. 5.6 us monitoring rounds.",
                "31 of 63 flipmon qubits at 1 mm spacing over about 4.2 x 7 mm on a 15 x 15 mm chip. The "
                "majority of the monitored qubits are hit within about 100 us, so the extent is set by the "
                "array: 31 qubits is a lower bound.",
                "Bit-flip bursts: 75 in 22,399 s (1 per 386 +/- 19 s), 12 coincident with the muon detectors "
                "(16%); charge-parity bursts: 41 in 598 s (1 per 12.7 s), 10 coincident (24%). Muon-induced "
                "bursts 0.40 +/- 0.02 per min per cm^2.",
                "T1 33 us at the low sweet spot (average); the paper gives no per-qubit error probability "
                "during bursts: give p_depol, or measure it from monitoring data with "
                "breakwater_qec.monitoring.",
            ),
        ),
        PhysicalBurst(
            "gran_sasso_above_ground_2021",
            "Radioactivity-induced quasiparticle bursts in superconducting resonators above ground (Gran Sasso)",
            (CARDANI_2021,),
            rate_per_s=0.076,
            notes=(
                "Burst rate ~76 mHz (1 every 10-13 s) measured above ground; "
                "drops to 2.6 mHz (~30x lower) deep underground with lead shielding.",
                "Time-correlated quasiparticle bursts observed across at least 10 mm^2 "
                "on sapphire substrates (Fig. 1). Decay time and per-qubit T1 not "
                "reported in circuit units: use another preset or a fit.",
            ),
        ),
    )
}


def relaxation_depol_first_order(t1_base_s: float, t1_burst_s: float, cycle_time_s: float) -> float:
    """Extra relaxation per cycle when T1 drops, as a depolarising probability (Pauli twirl, first order)."""
    gamma = max(0.0, math.exp(-cycle_time_s / t1_base_s) - math.exp(-cycle_time_s / t1_burst_s))
    return min(0.5, gamma / 2)


def phase_z_first_order(freq_shift_hz: float, idle_time_s: float, suppression: float = 1.0) -> float:
    """Z probability from an unechoed frequency shift over an idle time (Pauli twirl), times a suppression."""
    return min(0.5, suppression * math.sin(math.pi * freq_shift_hz * idle_time_s) ** 2)


ALIASES = {
    "willow": "willow_repetition_2024_fit",
    "sycamore": "sycamore_2022",
    "gap_engineered": "gap_engineered_phase_2025",
    "baqis": "baqis_tantalum_2025",
    "tantalum": "baqis_tantalum_2025",
    "gran_sasso": "gran_sasso_above_ground_2021",
}


def resolve(preset: str | PhysicalBurst) -> PhysicalBurst:
    """A preset by name or short name ("willow", "sycamore", ...), with a suggestion for a misspelt one."""
    if isinstance(preset, PhysicalBurst):
        return preset
    from difflib import get_close_matches

    key = str(preset).strip().lower().replace("-", "_").replace(" ", "_")
    name = ALIASES.get(key, key)
    if name in PRESETS:
        return PRESETS[name]
    near = get_close_matches(key, [*ALIASES, *PRESETS], 1, 0.6)
    raise KeyError(
        f"unknown preset {preset!r}."
        + (f" Did you mean {near[0]!r}?" if near else "")
        + f" Short names: {', '.join(ALIASES)}. All: {', '.join(sorted(PRESETS))}"
    )


def has_strength(p: PhysicalBurst) -> bool:
    """Whether a preset says how strong its burst is, not only how long and how wide."""
    return bool((p.t1_base_s and p.t1_burst_s) or p.freq_shift_hz)


def to_burst(
    preset: PhysicalBurst | str,
    *,
    cycle_time_s: float,
    mm_per_unit: float,
    x: float = 0.0,
    y: float = 0.0,
    onset: float = 0.0,
    pitch_mm: float | None = None,
    idle_time_s: float | None = None,
    phase_suppression: float = 1.0,
    p_depol: float | None = None,
    p_phase: float | None = None,
    p_meas: float | None = None,
    protected: frozenset = frozenset(),
    protection_factor: float = 0.1,
    through_round: float | None = None,
) -> Burst:
    """A Burst in circuit units (rounds, coordinate units) from a preset in physical units.

    Strengths the preset does not determine must be given (p_depol, p_phase, p_meas); ones it does can be
    overridden. A phase strength from a frequency shift needs `idle_time_s`.
    """
    p = PRESETS[preset] if isinstance(preset, str) else preset
    decay = p.decay_time_s
    if decay is None:
        raise ValueError(f"{p.name} has no decay time (a rate-only preset); combine it with a shape")
    if pitch_mm is not None:
        p = replace(p, pitch_mm=pitch_mm)
    L = p.length_mm()
    if L is None:
        raise ValueError(f"{p.name}: extent is given in qubits; pass pitch_mm to convert it")
    if p_depol is None:
        p_depol = (
            relaxation_depol_first_order(p.t1_base_s, p.t1_burst_s, cycle_time_s)
            if p.t1_base_s is not None and p.t1_burst_s is not None
            else 0.0
        )
    if p_phase is None:
        if p.freq_shift_hz:
            if idle_time_s is None:
                raise ValueError(f"{p.name}: a phase strength from a frequency shift needs idle_time_s")
            p_phase = phase_z_first_order(p.freq_shift_hz, idle_time_s, phase_suppression)
        else:
            p_phase = 0.0
    if p_meas is None:
        p_meas = p.readout_flip or 0.0
    if not (p_depol or p_phase or p_meas):
        raise ValueError(f"{p.name} reports no strength; give p_depol, p_phase or p_meas (or fit one)")
    return Burst(
        x=x,
        y=y,
        onset=onset,
        length=L / mm_per_unit,
        tau=decay / cycle_time_s,
        duration=p.duration_s / cycle_time_s if math.isfinite(p.duration_s) else math.inf,
        p_depol=p_depol,
        p_phase=p_phase,
        p_meas=p_meas,
        protected=protected,
        protection_factor=protection_factor,
        through_round=through_round,
    )


def bursts_per_round(
    preset: PhysicalBurst | str, cycle_time_s: float, chip_area_cm2: float | None = None
) -> float:
    """Expected bursts per QEC round, from the preset's rate (per device, or per area if chip_area_cm2)."""
    p = PRESETS[preset] if isinstance(preset, str) else preset
    if p.rate_per_cm2_s is not None:
        if chip_area_cm2 is None:
            raise ValueError(f"{p.name} gives a rate per area; pass chip_area_cm2")
        return p.rate_per_cm2_s * chip_area_cm2 * cycle_time_s
    if p.rate_per_s is None:
        raise ValueError(f"{p.name} has no rate")
    return p.rate_per_s * cycle_time_s


def from_fit(
    summary: dict,
    *,
    name: str,
    cycle_time_s: float,
    mm_per_unit: float | None = None,
    source: Source | None = None,
) -> PhysicalBurst:
    """A PhysicalBurst from a burst_fit summary (pooled decay time, median decay length, event rate)."""
    tau = summary.get("tau_pooled_rounds") or (summary.get("tau_rounds") or {}).get("median")
    if tau is None:
        raise ValueError("the fit found no bursts")
    L = (summary.get("length_units") or {}).get("median")
    rate = summary["events"] / (summary["rounds"] * cycle_time_s) if summary.get("rounds") else None
    return PhysicalBurst(
        name,
        "fitted with breakwater burst_fit",
        (source,) if source else (),
        decay_time_s=tau * cycle_time_s,
        footprint_mm=None if (L is None or mm_per_unit is None) else L * mm_per_unit,
        footprint_qubits=(summary.get("affected_detectors") or {}).get("median"),
        rate_per_s=rate,
        notes=(f"{summary['events']} bursts in {summary.get('rounds')} rounds",),
    )


CATALOGUES = {"willow_repetition_2024": "willow_repetition_2024_bursts.json"}


def catalogue(name: str) -> dict:
    """A burst catalogue that ships with Breakwater: every burst found in a public hardware archive, with
    the method, the summary, a holdout check and caveats. Available: `CATALOGUES`.

    `catalogue("willow_repetition_2024")` is the fit of Google's 2024 distance-29 repetition-code archive
    (Zenodo 10.5281/zenodo.13273331), the source of the `willow_repetition_2024_fit` preset."""
    import json
    from importlib.resources import files

    if name not in CATALOGUES:
        raise KeyError(f"unknown catalogue {name!r}; choose from {', '.join(sorted(CATALOGUES))}")
    return json.loads(files("breakwater_qec").joinpath("data", CATALOGUES[name]).read_text())


def table() -> str:
    lines = ["| preset | decay time | extent | strength | rate | sources |", "|---|---|---|---|---|---|"]
    for p in PRESETS.values():
        ext = (
            f"{p.footprint_mm:g} mm"
            if p.footprint_mm
            else f"{p.footprint_qubits:g} qubits"
            if p.footprint_qubits
            else "–"
        )
        st = (
            "; ".join(
                s
                for s in (
                    f"T1 {p.t1_base_s * 1e6:g} → {p.t1_burst_s * 1e6:g} µs"
                    if p.t1_base_s and p.t1_burst_s
                    else "",
                    f"{p.freq_shift_hz / 1e6:g} MHz shift" if p.freq_shift_hz else "",
                    f"readout flip {p.readout_flip:g}" if p.readout_flip else "",
                )
                if s
            )
            or "not reported"
        )
        rate = (
            f"1 per {1 / p.rate_per_s:.0f} s"
            if p.rate_per_s
            else f"{p.rate_per_cm2_s * 60:.2f} per min per cm²"
            if p.rate_per_cm2_s
            else "–"
        )
        dec = (
            "–"
            if p.decay_time_s is None
            else (
                f"{p.decay_time_s * 1e3:g} ms" if p.decay_time_s >= 1e-3 else f"{p.decay_time_s * 1e6:g} µs"
            )
        )
        src = ", ".join(
            f"[{s.citation.split(',')[0]} {s.citation.split('(')[-1].rstrip(')')}]({s.url})"
            for s in p.sources
        )
        lines.append(f"| `{p.name}` | {dec} | {ext} | {st} | {rate} | {src} |")
    return "\n".join(lines)
