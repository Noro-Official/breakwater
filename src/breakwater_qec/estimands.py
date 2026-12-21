"""Estimands: conditional excess risk, layout contrasts and matched-risk protection counts.

Excess risk follows Eq. (1) of the PACER manuscript: the population mean of per-event logical failure
probability, minus the burst-free (quiet) baseline, for the worse of the two logical input modes. Within
each bootstrap replicate the worse mode is chosen again, as in the archived analyses.

Every result states the uncertainty it covers. Today that is always `monte_carlo_under_frozen_model`:
sampling uncertainty under one burst model. Robustness across physically admissible models is a separate
output and is never inferred from a narrow Monte Carlo interval.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from breakwater_qec.bootstrap import StratifiedEventBootstrap, interval
from breakwater_qec.information import DecoderSpec, decoder
from breakwater_qec.records import IntegrityError, TaskTable

MODES = ("Z", "X")
MC_UNDER_FROZEN_MODEL = "monte_carlo_under_frozen_model"


@dataclass
class QuietBaseline:
    """Burst-free failure rates per (decoder, mode): a point value and, optionally, bootstrap draws."""

    point: dict[tuple[str, str], float]
    draws: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_pacer_json(
        cls,
        path: str | Path,
        tm: int,
        decoders: tuple[str, ...],
        *,
        jeffreys_seed: int | None = None,
        n_boot: int = 4000,
    ) -> QuietBaseline:
        """Reads a PACER quiet-baseline file (`quiet_d*.json`, keys `tm|mode|decoder`) for merge duration `tm`.

        Oracle decoders share their background decoder's counts: with no burst there is no event to inform
        them (F uses D0's, FC uses D0C's). With `jeffreys_seed`, draws come from Jeffreys Beta posteriors,
        drawn per decoder in the given order, Z then X, as in the archived analyses.
        """
        counts: dict[tuple[str, str], tuple[int, int]] = {}
        for key, v in json.loads(Path(path).read_text()).items():
            parts = key.split("|")
            if len(parts) != 3 or int(parts[0]) != tm:
                continue
            _, mode, dec = parts
            for d in (dec, {"D0": "F", "D0C": "FC"}.get(dec, dec)):
                counts[(d, mode)] = (int(v["fail"]), int(v["shots"]))
        point = {(d, m): counts[(d, m)][0] / counts[(d, m)][1] for d in decoders for m in MODES}
        draws = {}
        if jeffreys_seed is not None:
            rng = np.random.default_rng(jeffreys_seed)
            for d in decoders:
                for m in MODES:
                    fail, shots = counts[(d, m)]
                    draws[(d, m)] = rng.beta(fail + 0.5, shots - fail + 0.5, size=n_boot)
        return cls(point=point, draws=draws)

    @classmethod
    def shared(
        cls,
        counts: dict[str, tuple[int, int]],
        decoders: tuple[str, ...],
        *,
        jeffreys_seed: int | None = None,
        n_boot: int = 4000,
    ) -> QuietBaseline:
        """One baseline per mode, shared by every listed decoder (the same draws, not independent ones).

        Used when the burst-free circuit and background decoder are identical for all decoders compared, as
        in the d = 13 population study. Draws are made Z then X.
        """
        point = {(d, m): counts[m][0] / counts[m][1] for d in decoders for m in MODES}
        draws = {}
        if jeffreys_seed is not None:
            rng = np.random.default_rng(jeffreys_seed)
            per_mode = {
                m: rng.beta(counts[m][0] + 0.5, counts[m][1] - counts[m][0] + 0.5, size=n_boot) for m in MODES
            }
            draws = {(d, m): per_mode[m] for d in decoders for m in MODES}
        return cls(point=point, draws=draws)


WITHIN_EVENT = ("none", "binomial")


def excess_risk(
    table: TaskTable,
    boot: StratifiedEventBootstrap,
    arm: str,
    dec: str,
    baseline: QuietBaseline,
    *,
    replicates: bool = False,
    baseline_draws: bool = True,
    endpoint: str = "any",
    within_event: str = "none",
):
    """Excess risk of `arm` under decoder `dec`, worse input mode; a float, or replicates if requested.

    within_event: "none" treats each event's failure fraction as exact (the archived method); "binomial"
    also resamples finite shots inside each event (see `bootstrap.py`). Point estimates are identical.
    """
    if within_event not in WITHIN_EVENT:
        raise ValueError(f"within_event must be one of {WITHIN_EVENT}")
    per_mode = []
    for m in MODES:
        values = table.risk(arm, dec, m, endpoint)
        if replicates:
            q = baseline.draws[(dec, m)] if (baseline_draws and baseline.draws) else baseline.point[(dec, m)]
            if within_event == "binomial":
                reps = boot.replicates_binomial(
                    values, table.shots[(arm, dec, m)], f"{arm}|{dec}|{m}|{endpoint}"
                )
            else:
                reps = boot.replicates(values)
            per_mode.append(reps - q)
        else:
            per_mode.append(boot.point(values) - baseline.point[(dec, m)])
    return np.max(per_mode, axis=0) if replicates else max(per_mode)


class Status(enum.Enum):
    """Outcome of a contrast under one frozen model."""

    B_LOWER = "b has lower risk"
    A_LOWER = "a has lower risk"
    EQUIVALENT = "equivalent within margin"
    UNRESOLVED = "unresolved"


@dataclass
class Contrast:
    """Risk of arm `a` against arm `b` on the same events: diff = a - b, ratio = a / b."""

    a: str
    b: str
    decoder: DecoderSpec
    a_value: float
    b_value: float
    diff: float
    diff_ci: list[float]
    ratio: float | None
    ratio_ci: list[float]
    status: Status
    margin: float | None = None
    uncertainty: str = MC_UNDER_FROZEN_MODEL
    within_event: str = "none"
    diff_replicates: np.ndarray | None = field(default=None, repr=False)

    @property
    def deployable(self) -> bool:
        return self.decoder.deployable


def contrast(
    table: TaskTable,
    boot: StratifiedEventBootstrap,
    a: str,
    b: str,
    dec: str,
    baseline: QuietBaseline,
    *,
    margin: float | None = None,
    baseline_draws: bool = True,
    within_event: str = "none",
) -> Contrast:
    """Event-paired contrast of excess risk between arms `a` and `b` under decoder `dec`.

    Raises:
        IntegrityError: If either arm lacks any event, so the comparison would not be paired.
    """
    spec = decoder(dec)
    table.require_paired([(arm, dec, m) for arm in (a, b) for m in MODES])
    ra = excess_risk(table, boot, a, dec, baseline)
    rb = excess_risk(table, boot, b, dec, baseline)
    ba = excess_risk(
        table,
        boot,
        a,
        dec,
        baseline,
        replicates=True,
        baseline_draws=baseline_draws,
        within_event=within_event,
    )
    bb = excess_risk(
        table,
        boot,
        b,
        dec,
        baseline,
        replicates=True,
        baseline_draws=baseline_draws,
        within_event=within_event,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_reps = ba / bb
    diff_ci, ratio_ci = interval(ba - bb), interval(ratio_reps)
    if diff_ci[0] > 0:
        status = Status.B_LOWER
    elif diff_ci[1] < 0:
        status = Status.A_LOWER
    elif margin is not None and 1 / margin <= ratio_ci[0] and ratio_ci[1] <= margin:
        status = Status.EQUIVALENT
    else:
        status = Status.UNRESOLVED
    return Contrast(
        a=a,
        b=b,
        decoder=spec,
        a_value=ra,
        b_value=rb,
        diff=ra - rb,
        diff_ci=diff_ci,
        ratio=(ra / rb if rb > 0 else None),
        ratio_ci=ratio_ci,
        status=status,
        margin=margin,
        within_event=within_event,
        diff_replicates=ba - bb,
    )


# --------------------------------------------------------------------------- matched-risk protection count
def _crossing(risk_by_count: np.ndarray, target: float, counts: np.ndarray) -> float:
    """Smallest count at which risk falls to `target`, interpolating linearly in log risk between counts.

    Returns the lowest swept count if risk is already at or below the target there (a lower edge, i.e. the
    true crossing may be lower), and the highest swept count if it never reaches the target (an upper edge).
    """
    log_risk = np.log(np.maximum(risk_by_count, 1e-7))
    log_target = np.log(max(target, 1e-7))
    if log_risk[0] <= log_target:
        return float(counts[0])
    for k in range(1, len(counts)):
        if log_risk[k] <= log_target:
            frac = (log_risk[k - 1] - log_target) / (log_risk[k - 1] - log_risk[k])
            return float(counts[k - 1] + (counts[k] - counts[k - 1]) * frac)
    return float(counts[-1])


@dataclass
class MatchedCount:
    """Protected-ancilla count at which a layout family matches a reference arm's excess risk."""

    decoder: DecoderSpec
    counts: list[int]
    family_excess: list[float]
    reference_count: int
    reference_excess: float
    n_star: float
    n_star_ci: list[float]
    saving: float
    saving_ci: list[float]
    lower_edge_fraction: float
    upper_edge_fraction: float
    uncertainty: str = MC_UNDER_FROZEN_MODEL


def matched_count(
    table: TaskTable,
    boot: StratifiedEventBootstrap,
    family: dict[int, str],
    reference: str,
    reference_count: int,
    dec: str,
    baseline: QuietBaseline,
) -> MatchedCount:
    """How many protected ancillas a layout family needs to match a reference layout's excess risk.

    Args:
        family: {protected count: arm} for the swept layouts, e.g. {117: 'n117|typed', ...}.
        reference: The reference arm, e.g. 'n168|shallow'.
        reference_count: Protected count of the reference arm; `saving` is reference_count - n_star.

    The fractions of bootstrap replicates that land on the lowest or highest swept count are reported,
    because there the interval is truncated by the sweep, not by the data.
    """
    spec = decoder(dec)
    counts = np.array(sorted(family))
    arms = [family[c] for c in counts]
    table.require_paired([(arm, dec, m) for arm in arms + [reference] for m in MODES])
    point = np.array([excess_risk(table, boot, arm, dec, baseline) for arm in arms])
    reps = np.array([excess_risk(table, boot, arm, dec, baseline, replicates=True) for arm in arms])
    target = excess_risk(table, boot, reference, dec, baseline)
    target_reps = excess_risk(table, boot, reference, dec, baseline, replicates=True)
    n_star = _crossing(point, target, counts)
    n_reps = np.array([_crossing(reps[:, j], target_reps[j], counts) for j in range(reps.shape[1])])
    return MatchedCount(
        decoder=spec,
        counts=counts.tolist(),
        family_excess=point.tolist(),
        reference_count=reference_count,
        reference_excess=float(target),
        n_star=n_star,
        n_star_ci=interval(n_reps),
        saving=reference_count - n_star,
        saving_ci=interval(reference_count - n_reps),
        lower_edge_fraction=float(np.mean(n_reps == counts[0])),
        upper_edge_fraction=float(np.mean(n_reps == counts[-1])),
    )


# ------------------------------------------------------------------------------- general paired effects
@dataclass
class Effect:
    """A paired effect (a difference or an interaction) with its bootstrap summary.

    `decoders` lists every decoder the effect draws on; the effect is deployable only if all of them are.
    An effect that subtracts a background decoder from an oracle one is an *observed decoder improvement*
    for these particular decoders, not a bound on what any decoder could achieve with that information.
    """

    label: str
    point: float
    ci95: list[float]
    se: float
    decoders: tuple[DecoderSpec, ...]
    replicates: np.ndarray = field(repr=False)
    uncertainty: str = MC_UNDER_FROZEN_MODEL

    @property
    def deployable(self) -> bool:
        return all(d.deployable for d in self.decoders)

    def ci(self, alpha: float) -> list[float]:
        """Percentile interval at level 1 - alpha (e.g. alpha = 0.05 / 8 for a Bonferroni family of 8)."""
        return interval(self.replicates, 1.0 - alpha)


def make_effect(label: str, point: float, replicates: np.ndarray, decoders: tuple[str, ...]) -> Effect:
    return Effect(
        label=label,
        point=float(point),
        ci95=interval(replicates),
        se=float(np.std(replicates)),
        decoders=tuple(decoder(d) for d in decoders),
        replicates=replicates,
    )


def mean_effect(
    table: TaskTable,
    boot: StratifiedEventBootstrap,
    label: str,
    terms: list[tuple[float, str, str, str]],
    endpoint: str = "any",
) -> Effect:
    """Population mean of a per-event linear combination: sum of coef * risk(arm, decoder, mode).

    The combination is formed event by event before averaging, so every term is evaluated on the same
    resampled events in every replicate.
    """
    table.require_paired([(arm, dec, mode) for _, arm, dec, mode in terms])
    values = np.sum([coef * table.risk(arm, dec, mode, endpoint) for coef, arm, dec, mode in terms], axis=0)
    return make_effect(
        label, boot.point(values), boot.replicates(values), tuple(dict.fromkeys(t[2] for t in terms))
    )


def excess_effect(
    table: TaskTable,
    boot: StratifiedEventBootstrap,
    baseline: QuietBaseline,
    label: str,
    terms: list[tuple[float, str, str]],
    endpoint: str = "any",
    within_event: str = "none",
) -> Effect:
    """Linear combination of worse-mode excess risks: sum of coef * R_ex(arm, decoder).

    For example, the layout x information interaction is
    [(+1, typed, FC), (-1, deep, FC), (-1, typed, D0C), (+1, deep, D0C)].
    """
    table.require_paired([(arm, dec, m) for _, arm, dec in terms for m in MODES])
    point = sum(c * excess_risk(table, boot, arm, dec, baseline, endpoint=endpoint) for c, arm, dec in terms)
    reps = np.asarray(
        sum(
            c
            * excess_risk(
                table, boot, arm, dec, baseline, replicates=True, endpoint=endpoint, within_event=within_event
            )
            for c, arm, dec in terms
        )
    )
    return make_effect(label, point, reps, tuple(dict.fromkeys(t[2] for t in terms)))


# --------------------------------------------------------------------------- decoder against decoder
@dataclass
class DecoderContrast:
    """Excess risk of decoder a minus decoder b on one layout, both decoding the same shots."""

    arm: str
    a: DecoderSpec
    b: DecoderSpec
    a_value: float
    b_value: float
    diff: float
    diff_ci: list[float]
    ratio: float | None
    ratio_ci: list[float]
    within_event: str
    diff_replicates: np.ndarray = field(repr=False)

    @property
    def deployable(self) -> bool:
        return self.a.deployable and self.b.deployable


def decoder_contrast(
    table: TaskTable,
    boot: StratifiedEventBootstrap,
    arm: str,
    dec_a: str,
    dec_b: str,
    baseline: QuietBaseline,
    *,
    within_event: str = "paired",
    baseline_draws: bool = True,
) -> DecoderContrast:
    """Event-paired contrast between two decoders on one layout.

    within_event "paired" redraws each event's shots once for both decoders (needs `table.joint`), so the
    interval reflects that they decoded the same shots. "binomial" and "none" resample the two decoders
    independently, as `contrast` does for layouts; they are kept to show what pairing changes.
    """
    sa, sb = decoder(dec_a), decoder(dec_b)
    table.require_paired([(arm, d, m) for d in (dec_a, dec_b) for m in MODES])
    va = excess_risk(table, boot, arm, dec_a, baseline)
    vb = excess_risk(table, boot, arm, dec_b, baseline)
    if within_event == "paired":
        ea, eb = [], []
        for m in MODES:
            key = (arm, dec_a, dec_b, m)
            if key not in table.joint:
                raise IntegrityError(f"no joint outcome table for {key}; paired resampling needs one")
            ra, rb = boot.replicates_paired(table.joint[key], f"{arm}|{dec_a}|{dec_b}|{m}")
            qa = (
                baseline.draws[(dec_a, m)]
                if (baseline_draws and baseline.draws)
                else baseline.point[(dec_a, m)]
            )
            qb = (
                baseline.draws[(dec_b, m)]
                if (baseline_draws and baseline.draws)
                else baseline.point[(dec_b, m)]
            )
            ea.append(ra - qa)
            eb.append(rb - qb)
        ba, bb = np.max(ea, axis=0), np.max(eb, axis=0)
    else:
        ba = excess_risk(
            table,
            boot,
            arm,
            dec_a,
            baseline,
            replicates=True,
            baseline_draws=baseline_draws,
            within_event=within_event,
        )
        bb = excess_risk(
            table,
            boot,
            arm,
            dec_b,
            baseline,
            replicates=True,
            baseline_draws=baseline_draws,
            within_event=within_event,
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_reps = ba / bb
    return DecoderContrast(
        arm,
        sa,
        sb,
        va,
        vb,
        va - vb,
        interval(ba - bb),
        (va / vb if vb > 0 else None),
        interval(ratio_reps),
        within_event,
        ba - bb,
    )
