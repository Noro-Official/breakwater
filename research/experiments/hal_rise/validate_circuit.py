"""Paired circuit-level memory experiment on two routed CSS layouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
import stim
from ldpc import BpOsdDecoder

from breakwater_qec.hal_rise.exposure import erasure_logicals
from breakwater_qec.hal_rise.gf2 import rank
from breakwater_qec.hal_rise.layout import PlacedCode


def logicals(same: np.ndarray, opposite: np.ndarray) -> list[np.ndarray]:
    """Basis of the commuting quotient ker(opposite) / row(same)."""
    reduced = opposite.copy()
    pivots = []
    for column in range(opposite.shape[1]):
        candidates = np.flatnonzero(reduced[len(pivots):, column])
        if not len(candidates):
            continue
        row = len(pivots)
        other = row + candidates[0]
        reduced[[row, other]] = reduced[[other, row]]
        eliminate = np.flatnonzero(reduced[:, column])
        reduced[eliminate[eliminate != row]] ^= reduced[row]
        pivots.append(column)

    span = same.copy()
    size = rank(span)
    basis = []
    for column in sorted(set(range(opposite.shape[1])) - set(pivots)):
        vector = np.zeros(opposite.shape[1], dtype=np.uint8)
        vector[column] = 1
        vector[pivots] = reduced[:len(pivots), column]
        added = np.vstack([span, vector])
        if rank(added) > size:
            basis.append(vector)
            span, size = added, size + 1
    return basis


def layers(h: np.ndarray, ancillas: np.ndarray, kind: str) -> list[list[int]]:
    """Deterministic conflict-free CNOT layers for one CSS check type."""
    result: list[list[int]] = []
    busy: list[set[int]] = []
    for row, data in zip(*np.nonzero(h)):
        anc = int(ancillas[row])
        for pairs, occupied in zip(result, busy):
            if anc not in occupied and data not in occupied:
                break
        else:
            pairs, occupied = [], set()
            result.append(pairs)
            busy.append(occupied)
        pairs.extend((anc, int(data)) if kind == "X" else (int(data), anc))
        occupied.update((anc, int(data)))
    return result


def build(layout: PlacedCode, basis: str, rounds: int, p: float):
    """Return equal index-space circuits with explicit burst insertion slots."""
    n = layout.n
    data = list(range(n))
    hx, hz = layout.hx, layout.hz
    indices = {"X": np.arange(n, n + len(hx)), "Z": np.arange(n + len(hx), n + len(hx) + len(hz))}
    checks = {"X": hx, "Z": hz}
    groups = {kind: layers(checks[kind], indices[kind], kind) for kind in checks}
    circuit = stim.Circuit()
    slots, seen = {}, {}

    def noise(gate, qubits):
        if p and len(qubits):
            circuit.append(gate, qubits, p)

    def records(measurements, count):
        return [stim.target_rec(int(index - count)) for index in measurements]

    circuit.append("RX" if basis == "X" else "R", data)
    noise("Z_ERROR" if basis == "X" else "X_ERROR", data)
    count = 0
    for t in range(rounds):
        for kind, h in checks.items():
            ancillas = indices[kind].tolist()
            circuit.append("RX" if kind == "X" else "R", ancillas)
            noise("Z_ERROR" if kind == "X" else "X_ERROR", ancillas)
            noise("DEPOLARIZE1", data)
            circuit.append("TICK")
            slots[(t, kind)] = (len(circuit), data + ancillas)
            for pairs in groups[kind]:
                circuit.append("CX", pairs)
                noise("DEPOLARIZE2", pairs)
                noise("DEPOLARIZE1", sorted(set(data + ancillas).difference(pairs)))
                circuit.append("TICK")
            noise("Z_ERROR" if kind == "X" else "X_ERROR", ancillas)
            circuit.append("MX" if kind == "X" else "M", ancillas)
            current = np.arange(count, count + len(h))
            count += len(h)
            for i, rec in enumerate(current):
                if kind in seen:
                    circuit.append("DETECTOR", records([rec, seen[kind][i]], count))
                elif kind == basis:
                    circuit.append("DETECTOR", records([rec], count))
            seen[kind] = current
            noise("DEPOLARIZE1", data)
            circuit.append("TICK")
    noise("Z_ERROR" if basis == "X" else "X_ERROR", data)
    circuit.append("MX" if basis == "X" else "M", data)
    final_data = np.arange(count, count + n)
    count += n
    for check, previous in zip(checks[basis], seen[basis]):
        circuit.append("DETECTOR", records([previous, *final_data[check.astype(bool)]], count))
    opposite = "X" if basis == "Z" else "Z"
    for i, vector in enumerate(logicals(checks[basis], checks[opposite])):
        circuit.append("OBSERVABLE_INCLUDE", records(final_data[vector.astype(bool)], count), i)
    return circuit, slots, {kind: len(groups[kind]) for kind in checks}


def fault_signature(circuit: stim.Circuit, index: int, gate: str, qubit: int) -> np.ndarray:
    fault = stim.Circuit()
    fault.append(gate, [qubit], 1.0)
    return (circuit[:index] + fault + circuit[index:]).compile_detector_sampler(seed=0).sample(
        1, append_observables=True
    )[0].astype(np.uint8)


def quiet_model(circuit: stim.Circuit):
    """Keep full hyperedge signatures, including distinctions in logical masks."""
    dem = circuit.detector_error_model().flattened()
    terms = {}
    length = dem.num_detectors + dem.num_observables
    for inst in dem:
        if inst.type != "error":
            continue
        mask = np.zeros(length, dtype=np.uint8)
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                mask[target.val] ^= 1
            elif target.is_logical_observable_id():
                mask[dem.num_detectors + target.val] ^= 1
            else:
                raise ValueError(f"unexpected target in undecomposed DEM: {target}")
        merge_term(terms, mask, inst.args_copy()[0])
    return terms


def merge_term(terms, mask, p):
    if p and mask.any():
        key = mask.tobytes()
        old = terms.get(key, 0.0)
        terms[key] = old + p - 2 * old * p


class Decoder:
    def __init__(self, terms, detectors):
        self.detectors = detectors
        self.cache = {}
        informative = [(signature, probability) for signature, probability in terms.items()
                       if any(signature[:detectors])]
        self.matrix = np.vstack([np.frombuffer(key, dtype=np.uint8) for key, _ in informative]).T.copy()
        self.decoder = BpOsdDecoder(csc_matrix(self.matrix[:detectors]),
                                    error_channel=[p for _, p in informative], max_iter=20,
                                    bp_method="minimum_sum", osd_method="OSD_0")

    def fail(self, samples):
        outcomes = []
        for row in samples:
            syndrome = row[:self.detectors]
            key = syndrome.tobytes()
            if key not in self.cache:
                correction = self.decoder.decode(syndrome)
                prediction = np.bitwise_xor.reduce(self.matrix[:, np.flatnonzero(correction)], axis=1, initial=0)
                if np.any(prediction[:self.detectors] != syndrome):
                    raise RuntimeError("BP+OSD produced a correction inconsistent with the syndrome")
                self.cache[key] = prediction[self.detectors:]
            outcomes.append(np.any(self.cache[key] != row[self.detectors:]))
        return np.asarray(outcomes, dtype=bool)


def probabilities(xy, center, radius, model, elapsed, spec):
    squared = np.sum((xy - center) ** 2, axis=1)
    if model == "disk":
        return 0.75 * (squared <= radius**2)
    return (spec["soft_peak_depolarization"] * spec["soft_decay"]**elapsed
            * np.exp(-squared / (2 * (radius / 2)**2)))


def burst_terms(xy, event, model, signatures, layout, spec):
    center = np.asarray(event["center_mm"])
    kind, onset = event["kind"], event["onset"]
    time_steps = 1 if model == "disk" else spec["soft_rounds"]
    radius = spec["burst_radius_pitches"] * spec["pitch_mm"]
    matrices, priors = [], []
    for elapsed in range(time_steps):
        qubits, masks = signatures[(onset + elapsed, kind)]
        end = layout.n if model == "disk" else len(qubits)
        intensity = probabilities(xy[qubits[:end]], center, radius, model, elapsed, spec)
        depol = intensity * spec["phase_depolarizing_fraction"] if model == "phase" else intensity
        # Three independent Bernoulli X/Y/Z generators give exact depolarization.
        q = (1 - np.sqrt(np.maximum(0, 1 - 4 * depol / 3))) / 2
        pauli = np.repeat(q[:, None], 3, axis=1)
        if model == "phase":
            pauli[:, 2] = q + intensity - 2 * q * intensity
        matrices.append(masks[:end * 3])
        priors.append(pauli.ravel())
    return np.vstack(matrices), np.concatenate(priors)


def run_task(args):
    root, spec, events, basis, model = args
    names = [spec["baseline"], spec["refined"]]
    layouts = [PlacedCode.from_json((root / f"{name}.json").read_text()) for name in names]
    if any(not np.array_equal(getattr(layouts[0], h), getattr(layouts[1], h)) for h in ("hx", "hz")):
        raise ValueError("layout comparison requires the same indexed CSS checks")
    noisy, _, schedule = build(layouts[0], basis, spec["rounds"], spec["gate_reset_measurement_idle_error_probability"])
    ideal, slots, _ = build(layouts[0], basis, spec["rounds"], 0)
    if noisy != build(layouts[1], basis, spec["rounds"], spec["gate_reset_measurement_idle_error_probability"])[0]:
        raise ValueError("non-geometric circuit differs across layouts")
    if ideal.num_observables != layouts[0].k or ideal.num_observables != 4:
        raise ValueError("expected four complete logical observables")
    ideal.detector_error_model()
    if ideal.compile_detector_sampler(seed=0).sample(64, append_observables=True).any():
        raise ValueError("noiseless memory has detector or logical flips")
    needed = {(event["onset"] + elapsed, event["kind"]) for event in events
              for elapsed in range(1 if model == "disk" else spec["soft_rounds"])}
    signatures = {}
    for slot in sorted(needed):
        index, qubits = slots[slot]
        masks = [fault_signature(ideal, index, gate, qubit)
                 for qubit in qubits for gate in ("X_ERROR", "Y_ERROR", "Z_ERROR")]
        signatures[slot] = (qubits, np.vstack(masks))
    quiet = quiet_model(noisy)
    ordinary = Decoder(quiet, noisy.num_detectors)
    sampler = noisy.compile_detector_sampler(seed=spec["background_seeds"][basis])
    points = [np.vstack(layout.positions_mm(spec["pitch_mm"])) for layout in layouts]
    rows = []
    for i, event in enumerate(events):
        burst = [burst_terms(xy, event, model, signatures, layout, spec) for xy, layout in zip(points, layouts)]
        base = sampler.sample(spec["shots_per_event_per_basis"], append_observables=True).astype(np.uint8)
        draws = np.random.default_rng([spec["burst_rng_seed"], i]).random((len(base), len(burst[0][1])))
        outcomes = []
        for masks, priors in burst:
            samples = base ^ (((draws < priors).astype(np.uint8) @ masks) % 2)
            informed = quiet.copy()
            for mask, p in zip(masks, priors):
                merge_term(informed, mask, p)
            ordinary_failures = ordinary.fail(samples)
            informed_failures = (ordinary_failures if informed == quiet
                                 else Decoder(informed, noisy.num_detectors).fail(samples))
            outcomes.append([ordinary_failures, informed_failures])
        row = {"event": i, **event}
        if model == "disk":
            ambiguity = []
            for (masks, priors), layout in zip(burst, layouts):
                available = masks[priors > 0].T
                d = noisy.num_detectors
                circuit_ambiguous = rank(available) > rank(available[:d])
                erased = np.flatnonzero(priors[::3] > 0)
                css_ambiguous = erasure_logicals(layout, erased)[int(basis == "X")] > 0
                if circuit_ambiguous != css_ambiguous:
                    raise ValueError(f"noiseless disk erasure consistency failed in event {i}, basis {basis}")
                ambiguity.append(circuit_ambiguous)
            row["noiseless_disk_ambiguity"] = ambiguity
        for j, kind in enumerate(("ordinary", "informed")):
            b, r = outcomes[0][j], outcomes[1][j]
            row[kind] = {"baseline": int(b.sum()), "refined": int(r.sum()), "both": int((b & r).sum())}
        quiet_failure = int(ordinary.fail(base).sum())
        rows.append({**row, "quiet_failures": quiet_failure})
        if (i + 1) % 32 == 0:
            print(f"{model} {basis}: {i + 1}/{len(events)} events", flush=True)
    return {"basis": basis, "model": model, "detectors": noisy.num_detectors, "observables": noisy.num_observables,
            "cnot_layers": schedule, "quiet_hyperedges": len(quiet), "events": rows}


def summarize(records, spec):
    result = {}
    n = spec["shots_per_event_per_basis"]
    rng = np.random.default_rng(spec["bootstrap_seed"])
    resample = rng.integers(spec["events"], size=(spec["bootstrap_replicates"], spec["events"]))
    for model in spec["models"]:
        tasks = [task for task in records if task["model"] == model]
        result[model] = {}
        for decoder in ("ordinary", "informed"):
            result[model][decoder] = {}
            for stratum, subset in [(task["basis"], [task]) for task in tasks] + [("pooled", tasks)]:
                pairs = np.array([[[e[decoder]["baseline"], e[decoder]["refined"]] for e in task["events"]]
                                  for task in subset]).sum(axis=0)
                rates = pairs.mean(axis=0) / (n * len(subset))
                paired = (pairs[:, 1] - pairs[:, 0]) / (n * len(subset))
                result[model][decoder][stratum] = {
                    "baseline_rate": rates[0], "refined_rate": rates[1], "paired_difference": paired.mean(),
                    "ci95": np.quantile(paired[resample].mean(axis=1), [0.025, 0.975]).tolist(),
                    "paired_trials": n * len(subset) * spec["events"],
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    spec = json.loads((args.input / "protocol.json").read_text())
    domain = json.loads((args.input / "domain.json").read_text())
    rng = np.random.default_rng(spec["event_seed"])
    centers = rng.uniform(domain["minimum_mm"], domain["maximum_mm"], size=(spec["events"], 2))
    onsets = rng.choice(spec["onset_rounds_zero_based"], size=spec["events"])
    kinds = rng.choice(["X", "Z"], size=spec["events"])
    events = [dict(center_mm=xy.tolist(), onset=int(cycle), kind=str(kind))
              for xy, cycle, kind in zip(centers, onsets, kinds)]
    tasks = [(args.input, spec, events, basis, model) for model in spec["models"] for basis in ("X", "Z")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_task, tasks))
    report = {"protocol": spec, "domain": domain, "summary": summarize(records, spec), "runs": records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
