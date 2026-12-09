"""Headroom check: can a planned decoder-information campaign resolve anything at all?

For a fixed model with a finite set of event hypotheses, the Bayes-optimal logical failure risk given an
information set is computable exactly for each record (syndrome). The *perfect-information headroom* is the
drop in Bayes risk from knowing only the syndrome to knowing the full event:

    H = E_s [ min_L P(L | s) - sum_h min_L P(L, h | s) ]

Coarser information (presence only, presence and location, a noisy witness) gives smaller drops, and the
ordering is checked record by record. These are model-based quantities: exact for the stated model, not a
hardware bound. Averaging over simulated records adds Monte Carlo error, so H carries a standard error.

The check then compares the headroom with what a paired campaign of N records can resolve. Even an ideal
decoder that captured all the headroom, and never lost a record that the baseline decoder got right,
produces discordant records at rate at most H. A paired test then has z of about sqrt(N * H), so

    N_min = (z_{1 - alpha/2} + z_{power})^2 / H_upper

records are needed at best. The verdict is:

* ``block`` when N < N_min with H_upper (a one-sided 97.5% upper bound on H): no decoder could resolve the
  effect at that size, under this model;
* ``warn`` when the best case passes but a measured or assumed discordance rate makes the realistic test
  underpowered;
* ``go`` otherwise;
* ``unknown`` when no model likelihoods are available: the check never blocks on a guess.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

Z = {0.025: 1.959963984540054, 0.2: 0.8416212335729143}


def _logsumexp(a: np.ndarray, axis) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def joint_posterior(
    logical_ll: np.ndarray, prior: np.ndarray, witness_ll: np.ndarray | None = None
) -> np.ndarray:
    """P(h, L | record) from per-record log-likelihoods ll[r, h, L], a prior over h and optional witness ll[r, h]."""
    logs = logical_ll + np.log(prior)[None, :, None]
    if witness_ll is not None:
        logs = logs + witness_ll[..., None]
    norm = _logsumexp(logs.reshape(logs.shape[0], -1), axis=1)
    return np.exp(logs - norm[:, None, None])


def grouped_risk(joint: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per-record Bayes risk when an oracle reveals which group the event belongs to."""
    groups = np.asarray(groups)
    return np.sum([joint[:, groups == g, :].sum(axis=1).min(axis=-1) for g in np.unique(groups)], axis=0)


def risks(
    logical_ll: np.ndarray,
    prior: np.ndarray,
    partitions: dict[str, np.ndarray] | None = None,
    witnesses: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Per-record Bayes risks for syndrome only, each event partition, the full event and each witness.

    Raises:
        AssertionError: If a finer partition ever has higher risk than a coarser one it refines.
    """
    joint = joint_posterior(logical_ll, prior)
    out = {"syndrome_only": joint.sum(axis=1).min(-1)}
    for name, groups in (partitions or {}).items():
        out[name] = grouped_risk(joint, groups)
    out["full_event"] = joint.min(-1).sum(-1)
    for name, wll in (witnesses or {}).items():
        out[name] = joint_posterior(logical_ll, prior, wll).sum(axis=1).min(-1)
    for name in list(partitions or {}) + ["full_event"]:
        if np.max(out[name] - out["syndrome_only"]) > 2e-14 or np.max(out["full_event"] - out[name]) > 2e-14:
            raise AssertionError(f"information ordering violated for {name}")
    return out


@dataclass
class Headroom:
    information: str
    mean: float
    standard_error: float
    upper_97_5: float
    records: int
    fraction_records_positive: float


def headroom(risk_by_info: dict[str, np.ndarray], information: str = "full_event") -> Headroom:
    """Expected drop in Bayes risk from syndrome only to `information`, with a Monte Carlo upper bound."""
    gap = risk_by_info["syndrome_only"] - risk_by_info[information]
    n = len(gap)
    se = float(gap.std(ddof=1) / math.sqrt(n))
    mean = float(gap.mean())
    return Headroom(information, mean, se, mean + Z[0.025] * se, n, float((gap > 1e-10).mean()))


@dataclass
class CampaignCheck:
    verdict: str  # block | warn | go | unknown
    planned_records: int
    headroom_upper: float | None
    records_needed_best_case: float | None
    z_best_case: float | None
    discordance: float | None
    z_realistic: float | None
    power_realistic: float | None
    reason: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def check_campaign(
    h: Headroom | None,
    planned_records: int,
    *,
    discordance: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
) -> CampaignCheck:
    """Verdict for a paired campaign of `planned_records` records (see module docstring)."""
    if h is None:
        return CampaignCheck(
            "unknown",
            planned_records,
            None,
            None,
            None,
            discordance,
            None,
            None,
            "no model likelihoods for this campaign: headroom unknown, so it is not blocked",
        )
    za, zb = Z[0.025] if alpha == 0.05 else _z(alpha / 2), Z[0.2] if power == 0.8 else _z(1 - power)
    ub = max(h.upper_97_5, 0.0)
    if ub <= 0:
        return CampaignCheck(
            "block",
            planned_records,
            ub,
            math.inf,
            0.0,
            discordance,
            None,
            None,
            "the model's perfect-information headroom is zero within Monte Carlo error",
        )
    n_min = (za + zb) ** 2 / ub
    z_best = math.sqrt(planned_records * ub)
    if planned_records < n_min:
        return CampaignCheck(
            "block",
            planned_records,
            ub,
            n_min,
            z_best,
            discordance,
            None,
            None,
            f"even an ideal decoder capturing all headroom would need about {n_min:,.0f} records",
        )
    if discordance is None:
        return CampaignCheck(
            "go",
            planned_records,
            ub,
            n_min,
            z_best,
            None,
            None,
            None,
            "the best case is resolvable; give a discordance rate for a realistic power estimate",
        )
    z_real = ub / math.sqrt(max(discordance, ub) / planned_records)
    pw = _phi(z_real - za)
    verdict = "go" if z_real >= za + zb else "warn"
    reason = (
        f"realistic power about {100 * pw:.0f}% at discordance {discordance:.4f}, using the upper bound "
        "on headroom; the point estimate gives less"
    )
    return CampaignCheck(verdict, planned_records, ub, n_min, z_best, discordance, z_real, pw, reason)


def _z(p_upper: float) -> float:
    """Standard normal quantile for an upper-tail probability, by bisection on erf."""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - _phi(mid) > p_upper:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ------------------------------------------------------------------------- the d = 3 witness study (stage 13)
def load_stage13(results_dir: str | Path) -> dict:
    """Reads the stage-13 information diagnostic (d = 3 memory, 8,192 records, 19 event hypotheses)."""
    d = Path(results_dir)
    cache = np.load(d / "likelihood_cache.npz")
    rec = np.load(d / "paired_records.npz")
    return {
        "logical_ll": cache["logical_log_likelihood"],
        "two_witness_ll": cache["two_witness_log_likelihood"],
        "prior": rec["prior"],
        "bank": rec["hypothesis_bank"],
        "stored_risks": {k[len("risk_") :]: cache[k] for k in cache.files if k.startswith("risk_")},
        "stored_summary": json.loads((d / "model_risk_diagnostics.json").read_text()),
        "result": json.loads((d / "result.json").read_text()),
        "predictions": {k: rec[k] for k in rec.files if k.startswith("prediction_")},
        "true_logical": rec["true_logical"],
    }


def stage13_risks(s: dict) -> dict[str, np.ndarray]:
    """The stage-13 information sets: presence, presence and location, full event, two witnesses."""
    bank = s["bank"]
    null = bank[:, 1] == 0
    return risks(
        s["logical_ll"],
        s["prior"],
        partitions={
            "perfect_presence": (~null).astype(int),
            "perfect_presence_and_location": np.where(null, -1, bank[:, 2]),
        },
        witnesses={"two_witnesses": s["two_witness_ll"]},
    )


def observed_discordance(
    s: dict, a: str = "prediction_syndrome_only", b: str = "prediction_witness_2_latency_0us"
) -> float:
    """Fraction of records on which two recorded decoders disagree about the logical outcome."""
    return float((s["predictions"][a] != s["predictions"][b]).mean())
