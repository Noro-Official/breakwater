"""Recompute the flagship hold-the-merge result from its published per-impact counts.

The data are the pre-registered dose-matched distance study MB of Kim (2026), "Holding a lattice-surgery
merge restores error suppression under radiation bursts": 64 impacts per distance, d = 9, 11, 13, 15, each
run under the standard schedule and with a 50-round hold, background p = 1e-3, tau = 30 rounds,
q_phi = 0.02, a decoder told nothing about the burst. The files ship with Breakwater byte for byte as
published (Noro-Official/lattice-surgery-burst-protection, folder pacer_timing_2026-12/results) and are
checked against the published SHA-256 sums on every load.

Two kinds of numbers come out. The frozen ones (per-distance ratio intervals and the trend label) use the
frozen analysis code path, seeds and replicate counts, and must agree with the published files exactly.
The suppression factors Lambda are a post-hoc summary chosen after the run (the paper says so); their
intervals are Monte Carlo bootstrap intervals and agree with the paper to its printed precision.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

import numpy as np

from breakwater_qec.hold.schedule import DetectionCountTrigger

DISTANCES = (9, 11, 13, 15)

#: SHA-256 of each bundled file as published (P4_SHA256SUMS.txt and P4_RESULTS_SHA256SUMS.txt).
PUBLISHED_SHA256 = {
    "P4_MB_FREEZE.json": "84d5ade4f186b4346e7fe0e1b2c393a069dbfbb0955847cf35ad476817910f68",
    "p4_mb_d9.json": "d0965195dd396d56aa7145fa744629e3611f824880591f9a7f6f22cd21197652",
    "p4_mb_d11.json": "1bfb808569f85a268d96ddeaf130c2a3fcbf45f1111df10d709e98b1911885c8",
    "p4_mb_d13.json": "d858e6d66da931db3c4d239c6689ba0d4ef856ec4c422dfe8786c9396492ec9b",
    "p4_mb_d15.json": "d8719b6aa326cad497a7a3783528e6a8e65bf7c0639b3e2ccbe828d3152c7108",
    "p4_mb_selection.json": "2455c551dfe75a4b6899fb7a2e0e501eb4034a2dd5c0c12fcc9beab3181eaaff",
    "p4_mb_trend.json": "e300914c4340e5872089ee26a2f35777f095490d111a0de9a00134976f6f6a0d",
    "p4_qc.json": "24bf33afd5ab321513ff5269911ccbd26c3872bdcaba309a86b9f474b0b4c3cd",
    "p4_ti9_calibration.json": "71d0cd7a1a5dce9ff19c10bdc4978afc6bf00085b85a2b1cababea6424a973f9",
}

#: Values printed in the paper (abstract, Sec. "The hold restores distance scaling", Fig. 2a).
PAPER: dict[str, Any] = {
    "lambda_hold": (6.3, 5.1, 8.2),
    "lambda_normal": (1.5, 1.0, 3.1),
    "lambda_normal_d11_15": 1.0,
    "fold_d15": 230,
}

#: Post-hoc bootstrap settings for Lambda (not frozen; the paper's figure script used the same method).
LAMBDA_REPLICATES = 20000
LAMBDA_SEED = 0


class DataIntegrityError(RuntimeError):
    pass


def data_bytes(name: str) -> bytes:
    """A bundled published file, checked against its published SHA-256."""
    raw = resources.files("breakwater_qec.hold").joinpath("data", name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != PUBLISHED_SHA256[name]:
        raise DataIntegrityError(
            f"{name}: sha256 {got[:12]} differs from published {PUBLISHED_SHA256[name][:12]}"
        )
    return raw


def load(name: str) -> Any:
    return json.loads(data_bytes(name))


@dataclass(frozen=True)
class Arm:
    """Per-impact failures of one distance (Z and X bases summed) and the shots behind each impact."""

    distance: int
    normal: np.ndarray
    held: np.ndarray
    shots_per_impact: int  # both bases

    @property
    def impacts(self) -> int:
        return len(self.normal)

    @property
    def normal_rate(self) -> float:
        return float(self.normal.sum() / (self.impacts * self.shots_per_impact))

    @property
    def held_rate(self) -> float:
        return float(self.held.sum() / (self.impacts * self.shots_per_impact))


def mb_arms() -> dict[int, Arm]:
    out = {}
    for d in DISTANCES:
        j = load(f"p4_mb_d{d}.json")
        ev = j["event_records"]
        out[d] = Arm(
            d,
            np.asarray([e["Z_base"] + e["X_base"] for e in ev], float),
            np.asarray([e["Z_hold50"] + e["X_hold50"] for e in ev], float),
            2 * int(j["shots_per_event_basis_action"]),
        )
    return out


def paired_ratio_interval(normal: np.ndarray, held: np.ndarray, draws: np.ndarray) -> list[float]:
    """95% impact-bootstrap interval of held/normal failures (paired: the same impacts in both arms)."""
    den = normal[draws].sum(axis=1)
    ratios = np.divide(held[draws].sum(axis=1), den, out=np.full(len(den), np.inf), where=den > 0)
    finite = ratios[np.isfinite(ratios)]
    return [float(v) for v in np.quantile(finite, [0.025, 0.975])]


def label(ci: list[float]) -> str:
    return "BENEFIT" if ci[1] < 1 else ("HARM" if ci[0] > 1 else "UNRESOLVED")


def trend(arms: dict[int, Arm], replicates: int, seed: int) -> dict:
    """Least-squares slope of log(held/normal) on d with an independent impact bootstrap per distance;
    GROWS if the slope interval lies wholly below 0 (the frozen MB/DSC trend rule)."""
    rng = np.random.default_rng(seed)
    ds = np.asarray(sorted(arms), float)
    L = np.full((replicates, len(ds)), np.nan)
    for j, d in enumerate(sorted(arms)):
        a = arms[d]
        dr = rng.integers(0, a.impacts, size=(replicates, a.impacts))
        bs, hs = a.normal[dr].sum(1), a.held[dr].sum(1)
        ok = (bs > 0) & (hs > 0)
        L[ok, j] = np.log(hs[ok] / bs[ok])
    valid = np.all(np.isfinite(L), axis=1)
    x = ds - ds.mean()
    slopes = (L[valid] - L[valid].mean(1, keepdims=True)) @ x / (x @ x)
    pt = np.log([arms[int(d)].held.sum() / arms[int(d)].normal.sum() for d in ds])
    lo, hi = (float(v) for v in np.quantile(slopes, [0.025, 0.975]))
    return {
        "slope": float((pt - pt.mean()) @ x / (x @ x)),
        "slope_95pct": [lo, hi],
        "label": "GROWS" if hi < 0 else ("SHRINKS" if lo > 0 else "UNRESOLVED"),
        "replicates_used": int(valid.sum()),
    }


def suppression_factor(distances, rates) -> float:
    """Lambda: the factor by which a rate falls per distance step of two, from a log-linear fit."""
    slope = np.polyfit(np.asarray(distances, float), np.log(np.asarray(rates, float)), 1)[0]
    return float(np.exp(-2 * slope))


def suppression_bootstrap(
    arms: dict[int, Arm], replicates: int = LAMBDA_REPLICATES, seed: int = LAMBDA_SEED, floor: float = 0.5
) -> dict:
    """Lambda for both schedules with a 95% impact-bootstrap interval, and per-distance rate intervals.

    Each replicate resamples the impacts of every distance independently (the same draw for both
    schedules); a replicate with no failures at a distance counts ``floor`` failures there."""
    rng = np.random.default_rng(seed)
    ds = sorted(arms)
    rates = {k: np.empty((replicates, len(ds))) for k in ("normal", "held")}
    for r in range(replicates):
        for j, d in enumerate(ds):
            a = arms[d]
            i = rng.integers(0, a.impacts, a.impacts)
            n = a.impacts * a.shots_per_impact
            rates["normal"][r, j] = max(a.normal[i].sum(), floor) / n
            rates["held"][r, j] = max(a.held[i].sum(), floor) / n
    x = np.asarray(ds, float)
    out: dict[str, Any] = {"replicates": replicates, "seed": seed}
    for k in ("normal", "held"):
        slopes = np.polyfit(x, np.log(rates[k]).T, 1)[0]
        lam = np.exp(-2 * slopes)
        point = suppression_factor(ds, [getattr(arms[d], f"{k}_rate") for d in ds])
        out[k] = {
            "lambda": point,
            "lambda_95pct": [float(v) for v in np.percentile(lam, [2.5, 97.5])],
            "rate_95pct": {
                d: [float(v) for v in np.percentile(rates[k][:, j], [2.5, 97.5])] for j, d in enumerate(ds)
            },
        }
    return out


@dataclass
class Check:
    name: str
    published: Any
    recomputed: Any
    passed: bool
    kind: str  # "exact" (frozen analysis) or "printed" (paper text, to its precision)


@dataclass
class FlagshipResult:
    """The flagship hold-the-merge result recomputed from the published counts."""

    rows: list[dict]
    trend: dict
    suppression: dict
    lambda_normal_d11_15: float
    fold_d15: float
    quiet_cost: dict
    trigger_threshold: dict
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        return {
            "study": "PACER-P4-MB-01 (dose-matched distance study), Kim 2026",
            "per_distance": self.rows,
            "trend": self.trend,
            "suppression_post_hoc": self.suppression,
            "lambda_normal_d11_15": self.lambda_normal_d11_15,
            "fold_reduction_d15": self.fold_d15,
            "quiet_cost": self.quiet_cost,
            "trigger_threshold": self.trigger_threshold,
            "checks": [c.__dict__ for c in self.checks],
            "all_checks_passed": self.passed,
        }

    def report(self) -> str:
        s, t = self.suppression, self.trend
        L = lambda k: "{:.1f} [{:.1f}, {:.1f}]".format(s[k]["lambda"], *s[k]["lambda_95pct"])  # noqa: E731
        lines = [
            "Hold the merge: burst-hit lattice-surgery CNOT, dose-matched impacts (study MB, Kim 2026)",
            "p = 1e-3, tau = 30 rounds, q_phi = 0.02, 64 impacts per distance, hold = 50 rounds, burst-unaware decoder",
            "",
            "| d | normal failures / gate | held failures / gate | held / normal [95%] | label |",
            "|---|---|---|---|---|",
        ]
        for r in self.rows:
            lo, hi = r["ratio_95pct"]
            lines.append(
                f"| {r['distance']} | {r['normal_rate']:.2g} | {r['held_rate']:.2g} | "
                f"{r['ratio']:.3g} [{lo:.3g}, {hi:.3g}] | {r['label']} |"
            )
        lines += [
            "",
            f"Suppression per distance step (post hoc): normal {L('normal')}, held {L('held')}; "
            f"normal over d = 11-15: {self.lambda_normal_d11_15:.1f}",
            f"At d = 15 the hold has {self.fold_d15:.0f} times fewer failures than the standard schedule.",
            f"Frozen trend rule: slope {t['slope']:.3f} [{t['slope_95pct'][0]:.3f}, {t['slope_95pct'][1]:.3f}] "
            f"per unit d -> {t['label']}",
            "Quiet cost (burst-free gates, study QC): "
            + "; ".join(f"d = {d}: {v['label']}" for d, v in self.quiet_cost.items()),
            "",
            "Checks against the published files and the paper:",
        ]
        for c in self.checks:
            lines.append(f"  {'PASS' if c.passed else 'FAIL'}  {c.name} ({c.kind})")
        lines.append("ALL CHECKS PASS" if self.passed else "SOME CHECKS FAILED")
        return "\n".join(lines)

    def plot(self, path: str | None = None):
        """Fig. 2a of the paper: failures per burst-hit CNOT against distance, both schedules."""
        import matplotlib

        if path:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        ds = [r["distance"] for r in self.rows]
        for k, col, mk, lab in (
            ("normal", "#d9822b", "o", "standard schedule"),
            ("held", "#2b6cb0", "s", "hold"),
        ):
            y = np.asarray([r[f"{k}_rate"] for r in self.rows])
            ci = self.suppression[k]["rate_95pct"]
            lo = y - np.asarray([ci[d][0] for d in ds])
            hi = np.asarray([ci[d][1] for d in ds]) - y
            lam = self.suppression[k]
            ax.errorbar(
                ds,
                y,
                yerr=[lo, hi],
                fmt=mk + "-",
                color=col,
                capsize=2,
                ms=5,
                label=f"{lab}: Λ = {lam['lambda']:.1f} [{lam['lambda_95pct'][0]:.1f}, {lam['lambda_95pct'][1]:.1f}]",
            )
        ax.set_yscale("log")
        ax.set_xticks(ds)
        ax.set_xlabel("code distance d")
        ax.set_ylabel("failures per burst-hit CNOT")
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("hold the merge (study MB)", fontsize=9)
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=200)
            plt.close(fig)
        return fig


def _close(a: float, b: float, rel: float = 1e-12) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def flagship(replicates: int = LAMBDA_REPLICATES, seed: int = LAMBDA_SEED) -> FlagshipResult:
    """Recompute the flagship result from the bundled published counts and check it against them.

    replicates, seed: the post-hoc Lambda bootstrap (the frozen analyses always use the frozen settings)."""
    freeze = load("P4_MB_FREEZE.json")
    an = freeze["analysis"]
    reps_frozen, seed_frozen = int(an["bootstrap_replicates"]), int(an["bootstrap_seed"])
    arms = mb_arms()
    checks: list[Check] = []
    rows = []
    for d, a in arms.items():
        pub = load(f"p4_mb_d{d}.json")
        if pub["freeze_sha256"] != PUBLISHED_SHA256["P4_MB_FREEZE.json"]:
            raise DataIntegrityError(f"p4_mb_d{d}.json was not produced under the bundled freeze")
        draws = np.random.default_rng(seed_frozen).integers(0, a.impacts, size=(reps_frozen, a.impacts))
        ratio = float(a.held.sum() / a.normal.sum())
        ci = paired_ratio_interval(a.normal, a.held, draws)
        rows.append(
            {
                "distance": d,
                "impacts": a.impacts,
                "shots_per_impact": a.shots_per_impact,
                "normal_failures": int(a.normal.sum()),
                "held_failures": int(a.held.sum()),
                "normal_rate": a.normal_rate,
                "held_rate": a.held_rate,
                "ratio": ratio,
                "ratio_95pct": ci,
                "label": label(ci),
            }
        )
        p = pub["hold_over_normal"]
        checks.append(
            Check(
                f"d = {d} held/normal ratio and paired interval",
                [p["ratio"], *p["ratio_95pct"], p["label"]],
                [ratio, *ci, label(ci)],
                _close(ratio, p["ratio"])
                and all(_close(x, y) for x, y in zip(ci, p["ratio_95pct"]))
                and label(ci) == p["label"],
                "exact",
            )
        )
        checks.append(
            Check(
                f"d = {d} normal failure rate",
                pub["base_failure_rate"],
                a.normal_rate,
                _close(a.normal_rate, pub["base_failure_rate"]),
                "exact",
            )
        )
    tr = trend(arms, reps_frozen, seed_frozen + 1)
    pt = load("p4_mb_trend.json")
    checks.append(
        Check(
            "distance trend (frozen rule)",
            [pt["log_ratio_slope_per_unit_distance"], *pt["slope_95pct"], pt["label"]],
            [tr["slope"], *tr["slope_95pct"], tr["label"]],
            _close(tr["slope"], pt["log_ratio_slope_per_unit_distance"])
            and all(_close(x, y) for x, y in zip(tr["slope_95pct"], pt["slope_95pct"]))
            and tr["label"] == pt["label"],
            "exact",
        )
    )
    sup = suppression_bootstrap(arms, replicates, seed)
    # The interval is Monte Carlo: it is checked to the paper's precision only with the default settings.
    default = replicates == LAMBDA_REPLICATES and seed == LAMBDA_SEED
    for k, key in (("held", "lambda_hold"), ("normal", "lambda_normal")):
        got = [sup[k]["lambda"], *sup[k]["lambda_95pct"]]
        want = PAPER[key]
        n = 3 if default else 1
        checks.append(
            Check(
                f"Lambda {k} (paper: {want[0]} [{want[1]}, {want[2]}])"
                + ("" if default else "; point only, non-default bootstrap"),
                list(want[:n]),
                got[:n],
                all(round(g, 1) == w for g, w in zip(got[:n], want[:n])),
                "printed",
            )
        )
    lam_1115 = suppression_factor(DISTANCES[1:], [arms[d].normal_rate for d in DISTANCES[1:]])
    checks.append(
        Check(
            "Lambda normal over d = 11-15",
            PAPER["lambda_normal_d11_15"],
            lam_1115,
            round(lam_1115, 1) == PAPER["lambda_normal_d11_15"],
            "printed",
        )
    )
    fold = float(arms[15].normal.sum() / arms[15].held.sum())
    checks.append(
        Check(
            "d = 15 fold reduction (paper: 230)", PAPER["fold_d15"], fold, round(fold, -1) == 230, "printed"
        )
    )
    qc = load("p4_qc.json")["distances"]
    quiet = {
        int(d): {
            "label": v["label"],
            "excess_from_hold": v["excess_from_hold"],
            "break_even_false_triggers_per_burst": v["break_even_false_alarms_per_burst"],
        }
        for d, v in qc.items()
    }
    cal = load("p4_ti9_calibration.json")["per_basis"]
    thr = {}
    for b, v in cal.items():
        t, rate = DetectionCountTrigger.threshold_from_histogram(np.asarray(v["wmax_histogram"]), 0.01)
        thr[b] = {"threshold": t, "quiet_false_trigger_per_gate": rate}
        checks.append(
            Check(
                f"d = 9 trigger threshold, {b} basis (1% quiet false triggers)",
                [v["threshold"], v["quiet_false_trigger_per_gate"]],
                [t, rate],
                t == v["threshold"] and _close(rate, v["quiet_false_trigger_per_gate"]),
                "exact",
            )
        )
    return FlagshipResult(rows, tr, sup, lam_1115, fold, quiet, thr, checks)
