"""Breakwater's task-level interface: a device, a noise model, a question, and one result.

    import breakwater_qec as bw
    device = bw.Device.surface_code(5)
    noise = bw.NoiseModel.preset("sycamore_2022")
    result = bw.exposure(device, noise, radius_mm=[1.0, 2.0, 4.0])
    print(result.report())
    result.save("my_first_run")          # experiment.json, results.csv, report.md, provenance, certificate

Every task can also be described by an experiment file and run with `bw.run("experiment.json")` or
`breakwater run experiment.json --out DIR`. Both call the same task function, and every Result carries
the experiment description that reproduces it (`result.spec`, `result.python()`).

Tasks, named by the question they answer:

    exposure        which burst footprints a code layout cannot correct (erasure test; no Stim needed)
    reliability     the chance a computation survives bursts and background errors
    plan            how many shots or bursts an experiment needs
    burst_failure   how often one burst makes a circuit fail, with and without knowing it (needs Stim)
    diagnose        find and measure bursts in recorded detection events (needs Stim)
    optimize        rearrange a layout and choose qubits to harden, to reduce burst exposure
    decide          which design to choose when the burst physics is uncertain (expected, worst case, EVPI)
    sensitivity     how strong a burst must be to be found in this device's own data (needs Stim)
    compare_decoders  your decoders against D0, F and E on the same burst shots (needs Stim)
    stress_test     how much leakage, drift, crosstalk or a burst multiplies the failure rate (needs Stim)
    diagnose_archive  diagnose across a whole archive of experiments, in parallel, resumable (needs Stim)
    streaming_benchmark  the live detector's time per round, detection delay and false alarms (needs Stim)

Each Result states the assumptions its task rests on (`result.notes`), so a number is never shown without
the conditions it holds under.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import io
import json
import math
import platform
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FORMAT = "breakwater.experiment/1"


class SpecError(ValueError):
    """An experiment description that cannot be run, with what is missing and why."""


# ----------------------------------------------------------------------------------------------------------
# Device
# ----------------------------------------------------------------------------------------------------------
@dataclass
class Device:
    """What is being analysed: a Stim circuit, a placed code layout, or both."""

    name: str
    spec: dict
    circuit: Any = None  # stim.Circuit
    layout: Any = None  # hal_rise.PlacedCode
    base: Path | None = None  # folder that relative paths in `spec` are taken from
    circuit_info: dict = field(default_factory=dict)  # for generated circuits: schedule, depth, distance

    @classmethod
    def from_stim(cls, circuit, name: str | None = None) -> Device:
        """From a Stim circuit object, or a path to a .stim file. Qubit and detector coordinates are needed
        for burst tasks; a circuit without them is refused by those tasks with a message saying so."""
        import stim

        if isinstance(circuit, (str, Path)):
            p = Path(circuit)
            return cls(name or p.stem, {"stim": str(p)}, circuit=stim.Circuit.from_file(str(p)))
        return cls(name or "circuit", {"stim_text": str(circuit)}, circuit=circuit)

    @classmethod
    def from_layout(cls, layout, name: str | None = None) -> Device:
        """From a placed code (hal_rise.PlacedCode) or a breakwater.placed_code/1 JSON file."""
        from .hal_rise.layout import PlacedCode

        if isinstance(layout, (str, Path)):
            p = Path(layout)
            code = PlacedCode.from_json(p.read_text())
            return cls(name or code.name, {"layout": str(p)}, layout=code)
        return cls(name or layout.name, {"layout_json": json.loads(layout.to_json())}, layout=layout)

    @classmethod
    def surface_code(cls, d: int) -> Device:
        """A rotated surface code of distance d on its square lattice (a layout; no Stim needed)."""
        from .hal_rise.layout import surface_code

        if not (isinstance(d, int) and d >= 2):
            raise SpecError("surface_code needs an integer distance of at least 2")
        return cls(f"surface_code_d{d}", {"surface_code": d}, layout=surface_code(d))

    CIRCUIT_KEYS = ("stim", "stim_text", "memory_circuit")
    LAYOUT_KEYS = ("layout", "layout_json", "surface_code")

    def with_memory_circuit(
        self, rounds: int, basis: str = "Z", p: float = 1e-3, schedule: str = "auto", seed: int = 0
    ) -> Device:
        """This layout with a generated Stim memory circuit (hal_rise.circuits.memory_circuit): data and
        check qubits at their layout positions, circuit noise p. schedule "auto" (the default) tries
        interleaved and sequential CNOT schedules and keeps the one with the largest circuit distance;
        "sequential" is the always-valid Z-checks-then-X-checks schedule. `circuit_info` records the
        schedule, its depth and its circuit distance. Lets layout-only devices (surface_code, optimize's
        output) go through the circuit tasks."""
        if self.layout is None:
            raise SpecError("with_memory_circuit needs a layout")
        from .hal_rise.circuits import memory_circuit

        spec = {k: v for k, v in self.spec.items() if k not in self.CIRCUIT_KEYS}
        spec["memory_circuit"] = {
            "rounds": rounds,
            "basis": basis,
            "p": p,
            "schedule": schedule,
            "seed": seed,
        }
        info: dict = {}
        try:
            c = memory_circuit(self.layout, rounds, basis, p, schedule=schedule, seed=seed, info=info)
        except ValueError as e:
            raise SpecError(f"memory_circuit: {e}") from e
        return Device(self.name, spec, circuit=c, layout=self.layout, base=self.base, circuit_info=info)

    def with_layout(self, layout) -> Device:
        """This device's circuit together with a code layout (a path, a PlacedCode, or another Device), so one
        device serves both circuit tasks and layout tasks. Breakwater does not check that the two describe the
        same chip; they are taken as given."""
        other = layout if isinstance(layout, Device) else Device.from_layout(layout)
        if other.layout is None:
            raise SpecError("with_layout needs a layout")
        spec = {k: v for k, v in self.spec.items() if k not in self.LAYOUT_KEYS}
        spec.update({k: v for k, v in other.spec.items() if k in self.LAYOUT_KEYS})
        return Device(self.name, spec, circuit=self.circuit, layout=other.layout, base=self.base)

    @classmethod
    def from_spec(cls, spec: dict, base: Path | None = None) -> Device:
        allowed = {*cls.CIRCUIT_KEYS, *cls.LAYOUT_KEYS, "name"}
        _keys(spec, allowed, "device")
        ck = [k for k in cls.CIRCUIT_KEYS if k in spec]
        lk = [k for k in cls.LAYOUT_KEYS if k in spec]
        if len(ck) > 1 or len(lk) > 1 or not (ck or lk):
            raise SpecError(
                "device: give a circuit (stim: a .stim path, or stim_text), a layout (layout: a "
                "placed-code JSON path, layout_json, or surface_code: a distance), or one of each"
            )
        name = spec.get("name")
        circuit = layout = None
        if ck and ck[0] == "memory_circuit":
            if not lk:
                raise SpecError("device.memory_circuit is generated from a layout: give the layout too")
            mc = spec["memory_circuit"]
            _keys(mc, {"rounds", "basis", "p", "schedule", "seed"}, "device.memory_circuit")
            ck = []
        if ck:
            k = ck[0]
            src = _path(spec[k], base, "device.stim") if k == "stim" else None
            try:
                import stim
            except ImportError as e:
                raise SpecError("a circuit device needs Stim: pip install 'breakwater-qec[open]'") from e
            circuit = stim.Circuit.from_file(str(src)) if src is not None else stim.Circuit(spec[k])
        if lk:
            from .hal_rise.layout import PlacedCode, surface_code

            k = lk[0]
            if k == "surface_code":
                if not (isinstance(spec[k], int) and spec[k] >= 2):
                    raise SpecError("surface_code needs an integer distance of at least 2")
                layout = surface_code(spec[k])
            elif k == "layout":
                layout = PlacedCode.from_json(_path(spec[k], base, "device.layout").read_text())
            else:
                layout = PlacedCode.from_json(json.dumps(spec[k]))
        if "memory_circuit" in spec:
            from .hal_rise.circuits import memory_circuit

            mc = spec["memory_circuit"]
            assert layout is not None
            cinfo: dict = {}
            try:
                circuit = memory_circuit(
                    layout,
                    int(mc.get("rounds", 0)),
                    mc.get("basis", "Z"),
                    float(mc.get("p", 1e-3)),
                    schedule=mc.get("schedule", "sequential"),
                    seed=int(mc.get("seed", 0)),
                    info=cinfo,
                )
            except ValueError as e:
                raise SpecError(f"device.memory_circuit: {e}") from e
        if name is None:
            if "stim" in spec:
                name = Path(spec["stim"]).stem
            elif layout is not None:
                name = f"surface_code_d{spec['surface_code']}" if "surface_code" in spec else layout.name
            else:
                name = "circuit"
        dev = cls(name, dict(spec), circuit=circuit, layout=layout, base=base)
        if "memory_circuit" in spec:
            dev.circuit_info = cinfo
        return dev

    def code(self) -> str:
        s = self.spec
        lay = (
            f"bw.Device.surface_code({s['surface_code']})"
            if "surface_code" in s
            else f"bw.Device.from_layout({s['layout']!r})"
            if "layout" in s
            else None
        )
        circ = f"bw.Device.from_stim({s['stim']!r})" if "stim" in s else None
        if "stim_text" in s or "layout_json" in s:
            return f"bw.Device.from_spec({s!r})"
        if "memory_circuit" in s and lay:
            mc = s["memory_circuit"]
            return (
                f"{lay}.with_memory_circuit({mc.get('rounds')!r}, {mc.get('basis', 'Z')!r}, {mc.get('p', 1e-3)!r}, "
                f"schedule={mc.get('schedule', 'sequential')!r}, seed={mc.get('seed', 0)!r})"
            )
        if circ and lay:
            return f"{circ}.with_layout({lay})"
        return circ or lay or f"bw.Device.from_spec({s!r})"

    def describe(self) -> dict:
        out: dict = {"name": self.name}
        if self.circuit is not None:
            out.update(
                qubits=self.circuit.num_qubits,
                detectors=self.circuit.num_detectors,
                observables=self.circuit.num_observables,
            )
        if self.layout is not None:
            out.update(
                data_qubits=self.layout.n,
                logical_qubits=self.layout.k,
                checks=int(self.layout.hx.shape[0] + self.layout.hz.shape[0]),
            )
        if self.circuit_info:
            out.update({f"circuit_{k}": v for k, v in self.circuit_info.items() if k != "tried"})
        return out

    def mm_per_unit(self, pitch_mm: float) -> float:
        """mm per circuit coordinate unit, taking the median nearest-neighbour qubit spacing as pitch_mm."""
        import numpy as np

        xy = np.array(
            [c[:2] for c in self.circuit.get_final_qubit_coordinates().values() if len(c) >= 2], float
        )
        if len(xy) < 2:
            raise SpecError(
                f"{self.name}: the circuit has no QUBIT_COORDS, so physical sizes cannot be placed on it"
            )
        d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        return pitch_mm / float(np.median(d.min(1)))


# ----------------------------------------------------------------------------------------------------------
# Noise model
# ----------------------------------------------------------------------------------------------------------
@dataclass
class NoiseModel:
    """A burst model in physical units, from a published preset, a fit, or explicit values."""

    name: str
    spec: dict
    physical: Any  # burst_presets.PhysicalBurst
    strengths: dict = field(default_factory=dict)  # p_depol, p_phase, p_meas, idle_time_s
    validation: dict = field(default_factory=dict)  # how far this model has been checked against data

    STRENGTHS = ("p_depol", "p_phase", "p_meas", "idle_time_s", "phase_suppression")

    @classmethod
    def preset(
        cls, name: str, *, pitch_mm: float | None = None, rate_per_s: float | None = None, **strengths
    ) -> NoiseModel:
        """A published preset (see `breakwater presets`). Strengths the paper does not report (p_depol,
        p_phase, p_meas) can be given here; tasks that need one say so if it is missing."""
        from dataclasses import replace

        from .burst_presets import PRESETS

        if name not in PRESETS:
            raise SpecError(
                f"noise.preset: unknown preset {name!r}; choose from {', '.join(sorted(PRESETS))}"
            )
        bad = set(strengths) - set(cls.STRENGTHS)
        if bad:
            raise SpecError(f"noise: unknown setting {sorted(bad)}; strengths are {', '.join(cls.STRENGTHS)}")
        p = PRESETS[name]
        if pitch_mm is not None:
            p = replace(p, pitch_mm=pitch_mm)
        if rate_per_s is not None:
            p = replace(p, rate_per_s=rate_per_s, rate_per_cm2_s=None)
        spec = {
            "preset": name,
            **({"pitch_mm": pitch_mm} if pitch_mm is not None else {}),
            **({"rate_per_s": rate_per_s} if rate_per_s is not None else {}),
            **strengths,
        }
        return cls(
            name,
            spec,
            p,
            dict(strengths),
            {"status": "published measurement", "sources": [x.citation for x in p.sources]},
        )

    @classmethod
    def from_fit(
        cls,
        summary,
        *,
        cycle_time_us: float,
        mm_per_unit: float | None = None,
        name: str = "fit",
        **strengths,
    ) -> NoiseModel:
        """From a burst fit's summary.json (as written by `diagnose` or research/experiments/burst_fit)."""
        from .burst_presets import from_fit

        path = None
        if isinstance(summary, (str, Path)):
            path = str(summary)
            summary = json.loads(Path(summary).read_text())
        p = from_fit(summary, name=name, cycle_time_s=cycle_time_us * 1e-6, mm_per_unit=mm_per_unit)
        spec = {
            "fit": path if path else summary,
            "cycle_time_us": cycle_time_us,
            **({"mm_per_unit": mm_per_unit} if mm_per_unit else {}),
            **strengths,
        }
        v = summary.get("validation") or {}
        return cls(
            name,
            spec,
            p,
            dict(strengths),
            {
                "status": v.get("status", "fitted, not validated"),
                "events": summary.get("events"),
                "calibrated": v.get("calibrated", False),
                "holdout": v.get("holdout"),
                "injection": v.get("injection"),
            },
        )

    @classmethod
    def custom(
        cls,
        name: str = "custom",
        *,
        decay_time_s: float | None = None,
        footprint_mm: float | None = None,
        rate_per_s: float | None = None,
        **strengths,
    ) -> NoiseModel:
        """Explicit physical values: decay time, spatial decay length, rate per second."""
        from .burst_presets import PhysicalBurst

        for k, v in (
            ("decay_time_s", decay_time_s),
            ("footprint_mm", footprint_mm),
            ("rate_per_s", rate_per_s),
        ):
            if v is not None and not (isinstance(v, (int, float)) and v > 0):
                raise SpecError(f"noise.custom: {k} must be a positive number")
        p = PhysicalBurst(
            name,
            "user-supplied values",
            (),
            decay_time_s=decay_time_s,
            footprint_mm=footprint_mm,
            rate_per_s=rate_per_s,
        )
        spec = {
            "custom": {
                k: v
                for k, v in (
                    ("name", name),
                    ("decay_time_s", decay_time_s),
                    ("footprint_mm", footprint_mm),
                    ("rate_per_s", rate_per_s),
                )
                if v is not None
            },
            **strengths,
        }
        return cls(name, spec, p, dict(strengths), {"status": "user-supplied values"})

    @classmethod
    def from_spec(cls, spec: dict, base: Path | None = None) -> NoiseModel:
        kinds = [k for k in ("preset", "fit", "custom") if k in spec]
        if len(kinds) != 1:
            raise SpecError("noise: give exactly one of preset (a name), fit (a summary.json path) or custom")
        rest = {k: v for k, v in spec.items() if k != kinds[0]}
        if kinds[0] == "preset":
            _keys(rest, {"pitch_mm", "rate_per_s", *cls.STRENGTHS}, "noise")
            return cls.preset(spec["preset"], **rest)
        if kinds[0] == "fit":
            _keys(rest, {"cycle_time_us", "mm_per_unit", "name", *cls.STRENGTHS}, "noise")
            if "cycle_time_us" not in rest:
                raise SpecError("noise.fit needs cycle_time_us: the fit measures time in rounds")
            src = spec["fit"]
            src = _path(src, base, "noise.fit") if isinstance(src, str) else src
            m = cls.from_fit(src, **rest)
            m.spec["fit"] = spec["fit"]
            return m
        c = dict(spec["custom"])
        _keys(c, {"name", "decay_time_s", "footprint_mm", "rate_per_s"}, "noise.custom")
        _keys(rest, set(cls.STRENGTHS), "noise")
        return cls.custom(c.pop("name", "custom"), **c, **rest)

    def code(self) -> str:
        s = dict(self.spec)
        if "preset" in s:
            name = s.pop("preset")
            return f"bw.NoiseModel.preset({name!r}" + "".join(f", {k}={v!r}" for k, v in s.items()) + ")"
        if "fit" in s and isinstance(s["fit"], str):
            path = s.pop("fit")
            return f"bw.NoiseModel.from_fit({path!r}" + "".join(f", {k}={v!r}" for k, v in s.items()) + ")"
        return f"bw.NoiseModel.from_spec({self.spec!r})"

    def length_mm(self, pitch_mm: float | None = None) -> float | None:
        from dataclasses import replace

        p = (
            self.physical
            if pitch_mm is None or self.physical.pitch_mm
            else replace(self.physical, pitch_mm=pitch_mm)
        )
        return p.length_mm()

    def describe(self) -> dict:
        p = self.physical
        return {
            "name": self.name,
            "decay_time_s": p.decay_time_s,
            "footprint_mm": p.length_mm(),
            "footprint_qubits": p.footprint_qubits,
            "rate_per_s": p.rate_per_s,
            "rate_per_cm2_s": p.rate_per_cm2_s,
            "sources": [s.citation for s in p.sources],
            **self.strengths,
            "validation": self.validation,
        }

    def note(self) -> str | None:
        """A caution for reports when the model has not been checked against data."""
        st = self.validation.get("status", "")
        if st.startswith("fitted"):
            return (
                f"Noise model {self.name} was fitted to {self.validation.get('events')} events and is "
                f"{st.split(', ', 1)[-1]}: calibrated {self.validation.get('calibrated')}, holdout "
                f"{self.validation.get('holdout') or 'not run'}, injection test "
                f"{self.validation.get('injection') or 'not run'}."
            )
        return None


# ----------------------------------------------------------------------------------------------------------
# Result
# ----------------------------------------------------------------------------------------------------------
@dataclass
class Result:
    task: str
    spec: dict  # the experiment description that reproduces this result
    rows: list[dict]  # the main table
    summary: dict  # headline values
    notes: list[str]  # assumptions and limits of this task
    title: str = ""
    sections: list[str] = field(default_factory=list)  # extra markdown for the report
    seconds: float = 0.0
    base: Path | None = None  # folder that relative input paths in `spec` are taken from
    files: dict = field(default_factory=dict)  # extra bundle files, name -> text (e.g. an optimized layout)
    artifacts: dict = field(default_factory=dict)  # objects a later task can use (fit summary, layout)

    def noise_model(self, **strengths) -> NoiseModel:
        """The burst model this result measured (diagnose), ready for reliability or burst_failure. It
        carries its validation status, which reports built on it repeat."""
        if "fit" not in self.artifacts:
            raise SpecError(f"a {self.task} result holds no fitted noise model (diagnose does)")
        a = self.artifacts
        return NoiseModel.from_fit(
            a["fit"],
            cycle_time_us=a["cycle_time_us"],
            mm_per_unit=a.get("mm_per_unit"),
            name=a.get("name", "fit"),
            **strengths,
        )

    def designs(self) -> dict:
        """optimize with objective "logical": each budget's chosen design, as a Device with its circuit."""
        if "designs" not in self.artifacts:
            raise SpecError(f"a {self.task} result holds no designs (optimize with objective logical does)")
        return dict(self.artifacts["designs"])

    def device(self) -> Device:
        """The device this result produced (optimize: the optimized layout)."""
        if "layout" not in self.artifacts:
            raise SpecError(f"a {self.task} result holds no device (optimize does)")
        return Device.from_layout(self.artifacts["layout"])

    def payload(self) -> dict:
        """The scientific content, as plain JSON types (what a certificate fixes)."""
        files = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sorted(self.files.items())}
        return json.loads(
            json.dumps(
                {
                    "task": self.task,
                    "summary": self.summary,
                    "rows": self.rows,
                    **({"files": files} if files else {}),
                },
                default=_jsonable,
            )
        )

    def to_frame(self):
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError(
                "to_frame needs pandas (pip install pandas); results.csv holds the same table"
            ) from e
        return pd.DataFrame(self.rows)

    def to_csv(self, path: str | Path | None = None) -> str:
        cols: list[str] = []
        for r in self.rows:
            cols += [k for k in r if k not in cols]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for r in self.rows:
            w.writerow(
                {
                    k: (json.dumps(v, default=_jsonable) if isinstance(v, (dict, list, tuple)) else v)
                    for k, v in r.items()
                }
            )
        if path is not None:
            Path(path).write_text(buf.getvalue())
        return buf.getvalue()

    def to_sinter_csv(self, path: str | Path | None = None) -> str:
        """Failure counts in sinter's CSV format (shots, errors, discards, seconds, decoder, strong_id,
        json_metadata), for burst_failure, compare_decoders and stress_test results, so sinter's plotting
        and merging tools read them."""
        lines = ["     shots,    errors,  discards, seconds,decoder,strong_id,json_metadata,custom_counts"]

        def row(n, k, dec, meta):
            sid = hashlib.sha256(
                json.dumps(
                    {"spec": self.spec, "meta": meta, "dec": dec}, sort_keys=True, default=_jsonable
                ).encode()
            ).hexdigest()
            m = json.dumps(meta, sort_keys=True).replace('"', '""')
            lines.append(f'{n:>10},{k:>10},{0:>10},{self.seconds:8.3f},{dec},{sid},"{m}",')

        if self.task == "burst_failure":
            n = int(self.summary["shots_per_position"])
            for r in self.rows:
                meta = {"task": "burst_failure", "x": r["x"], "y": r["y"], "burst": True}
                row(n, round(r["D0"] * n), "D0", meta)
                row(n, round(r["F"] * n), "F", meta)
            row(n, round(self.summary["quiet"] * n), "D0", {"task": "burst_failure", "burst": False})
        elif self.task == "compare_decoders":
            n = int(self.summary["shots_per_position"]) * int(self.summary["positions"])
            for r in self.rows:
                row(
                    n,
                    round(r["failure"] * n),
                    r["decoder"],
                    {"task": "compare_decoders", "burst": True, "sees": r["sees"]},
                )
        elif self.task == "stress_test":
            n = int(self.summary["shots"])
            row(
                n,
                round(self.summary["baseline_failure"] * n),
                "D0",
                {"task": "stress_test", "scenario": "baseline"},
            )
            for r in self.rows:
                row(n, round(r["failure"] * n), "D0", {"task": "stress_test", "scenario": r["scenario"]})
        else:
            raise SpecError(f"a {self.task} result has no failure counts for sinter")
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text)
        return text

    def report(self) -> str:
        lines = [f"# {self.title or self.task}", ""]
        if self.summary:
            lines += (
                ["| | |", "|---|---|"] + [f"| {k} | {_cell(v)} |" for k, v in self.summary.items()] + [""]
            )
        if self.rows:
            cols: list[str] = []
            for r in self.rows:
                cols += [k for k in r if k not in cols]
            lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            lines += ["| " + " | ".join(_cell(r.get(c)) for c in cols) + " |" for r in self.rows] + [""]
        lines += self.sections
        if self.notes:
            lines += ["## Assumptions and limits", ""] + [f"- {n}" for n in self.notes] + [""]
        lines += [
            "## Reproduce",
            "",
            "```python",
            self.python(),
            "```",
            "",
            "or save `experiment.json` from this run and use `breakwater run experiment.json --out DIR`.",
            "",
        ]
        return "\n".join(lines)

    def python(self) -> str:
        """Python that reproduces this result."""
        s = self.spec
        out = ["import breakwater_qec as bw", ""]
        args = []
        if "device" in s:
            out.append(f"device = {_device_code(s['device'])}")
            args.append("device")
        if "noise" in s:
            out.append(f"noise = {_noise_code(s['noise'])}")
            args.append("noise")
        opts = dict(s.get("options", {}))
        if "seed" in s:
            opts["seed"] = s["seed"]
        args += [f"{k}={v!r}" for k, v in opts.items()]
        out.append(f"result = bw.{self.task}({', '.join(args)})")
        out.append("print(result.report())")
        return "\n".join(out)

    def plot(self, path: str | Path | None = None):
        """A figure for the task's main table (needs matplotlib). Saved to `path` if given."""
        try:
            import matplotlib

            if path is not None:
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError("plot needs matplotlib (pip install matplotlib)") from e
        fig, ax = plt.subplots(figsize=(6, 3.6))
        PLOTS.get(self.task, _no_plot)(self, ax)
        fig.tight_layout()
        if path is not None:
            fig.savefig(path)
            plt.close(fig)
        return fig

    def save(
        self, folder: str | Path, copy_inputs: bool = True, certify: bool = True, figures: bool = True
    ) -> Path:
        """Write the result bundle:

        experiment.json   the description that reproduces it (input files copied to inputs/)
        result.json       task, summary and rows (what the certificate fixes)
        results.csv       the main table
        report.md         readable report with assumptions and reproduction code
        reproduce.py      the same code as a script
        provenance.json   versions, platform, time, seed and input file hashes
        figure.png        if matplotlib is installed and the task has a plot
        certificate.json  hashes of every file, checked by `breakwater check DIR`
        """
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        spec = json.loads(json.dumps(self.spec, default=_jsonable))
        inputs: list[dict] = []
        if copy_inputs:
            spec, inputs = _bundle_inputs(spec, out, self.base)
        (out / "experiment.json").write_text(json.dumps(spec, indent=1))
        (out / "result.json").write_text(json.dumps(self.payload(), indent=1))
        self.to_csv(out / "results.csv")
        (out / "report.md").write_text(self.report())
        (out / "reproduce.py").write_text(Result(self.task, spec, [], {}, []).python() + "\n")
        (out / "provenance.json").write_text(json.dumps(_provenance(self, inputs), indent=1))
        for name, text in self.files.items():
            (out / name).write_text(text)
        if figures and self.task in PLOTS:
            try:
                self.plot(out / "figure.png")
            except ImportError:
                pass
        if certify:
            from . import certify as cert

            cert.certify(out, "experiment", recompute=False)
        return out


def _cell(v) -> str:
    if isinstance(v, float):
        return "–" if not math.isfinite(v) else f"{v:.4g}"
    if v is None:
        return "–"
    if isinstance(v, (list, tuple)):
        return ", ".join(_cell(x) for x in v)
    return str(v).replace("|", "/")


def _jsonable(x):
    try:
        import numpy as np

        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    if isinstance(x, Path):
        return str(x)
    if hasattr(x, "__dataclass_fields__"):
        return asdict(x)
    raise TypeError(f"not JSON serialisable: {type(x).__name__}")


def _device_code(spec: dict) -> str:
    return Device(spec.get("name", ""), spec).code()


def _noise_code(spec: dict) -> str:
    return NoiseModel("", spec, None).code()


# ----------------------------------------------------------------------------------------------------------
# Tasks
# ----------------------------------------------------------------------------------------------------------
def _spec(
    task: str, device: Device | None, noise: NoiseModel | None, options: dict, seed: int | None
) -> dict:
    s: dict = {"format": FORMAT, "task": task}
    if device is not None:
        s["device"] = dict(device.spec)
    if noise is not None:
        s["noise"] = dict(noise.spec)
    s["options"] = {k: v for k, v in options.items() if v is not None}
    if seed is not None:
        s["seed"] = seed
    return s


def exposure(
    device: Device,
    noise: NoiseModel | None = None,
    *,
    radius_mm: float | list | None = None,
    pitch_mm: float = 1.15,
    protect: int = 0,
    protection_factor: float | None = None,
) -> Result:
    """Which burst footprints the layout cannot correct, treating a burst as erasing every qubit within
    radius_mm of its impact (HAL-RISE). The radius comes from the noise model's footprint unless given;
    several radii give one row each. With protect = k, also the k data qubits whose hardening most reduces
    the uncorrectable area, in the order chosen, at the largest radius."""
    from .hal_rise.exposure import BurstModel, exposure_profile
    from .hal_rise.protection import greedy_protection_multi

    t0 = time.time()
    if device.layout is None:
        raise SpecError(
            "exposure needs a code layout (Device.surface_code, Device.from_layout); a Stim circuit "
            "alone does not say which qubits are data and which are checks"
        )
    radii = list(radius_mm) if isinstance(radius_mm, (list, tuple)) else [radius_mm]
    from_noise = radii == [None]
    if from_noise:
        L = noise.length_mm(pitch_mm) if noise is not None else None
        if L is None:
            raise SpecError("exposure needs radius_mm, or a noise model with a footprint")
        radii = [L]
    rows = []
    for r in radii:
        if not (isinstance(r, (int, float)) and r > 0):
            raise SpecError(f"radius_mm must be positive, got {r!r}")
        prof = exposure_profile(
            device.layout,
            BurstModel(
                radius_mm=float(r),
                pitch_mm=pitch_mm,
                protection_factor=_protection(device.layout, protection_factor),
            ),
            _hardened(device.layout),
        ).as_dict()
        rows.append(
            {
                k: prof[k]
                for k in (
                    "radius_mm",
                    "radius_in_pitches",
                    "impact_area_mm2",
                    "uncorrectable_area_mm2",
                    "x_uncorrectable_area_mm2",
                    "z_uncorrectable_area_mm2",
                    "mean_data_hit",
                    "max_k",
                )
            }
        )
        rows[-1]["uncorrectable_share"] = prof["uncorrectable_area_mm2"] / prof["impact_area_mm2"]
    sections = []
    summary = {
        "device": device.name,
        "data_qubits": device.layout.n,
        "logical_qubits": device.layout.k,
        "pitch_mm": pitch_mm,
        "hardened": sorted(_hardened(device.layout), key=lambda q: int(q[1:])),
    }
    rp = max(float(x) for x in radii if x is not None)
    if protect and max(row["uncorrectable_area_mm2"] for row in rows) == 0:
        sections += [
            "## Protection order",
            "",
            "Not computed: no radius here leaves any impact uncorrectable, "
            "so hardening cannot reduce anything.",
            "",
        ]
    elif protect:
        order = greedy_protection_multi(
            device.layout,
            [
                BurstModel(
                    radius_mm=rp,
                    pitch_mm=pitch_mm,
                    protection_factor=_protection(device.layout, protection_factor),
                )
            ],
            protect,
            already=_hardened(device.layout),
        )
        summary["protect_order"] = [q for q, _ in order]
        summary["protect_radius_mm"] = rp
        sections += [
            "## Protection order",
            "",
            f"At radius {rp:.3g} mm, hardening these data qubits in this order:",
            "",
            "| step | qubit | uncorrectable area after (mm²) |",
            "|---|---|---|",
        ]
        sections += [f"| {i + 1} | {q} | {a:.4g} |" for i, (q, a) in enumerate(order)] + [""]
    notes = [
        "A burst is modelled as erasing every qubit within the radius (a hard disc). Real bursts decay "
        "smoothly; this ranks layouts by geometry, not by logical error rate.",
        "An erasure is correctable when it supports no logical operator (exact GF(2) test).",
        "A hardened qubit keeps protection_factor of the burst's strength (from the option or the layout; "
        "0, never erased, is the upper bound). In the disc model it is erased within radius + "
        "(radius / 2) ln(protection_factor).",
    ]
    if from_noise and noise is not None:
        notes.append(
            f"Radius {radii[0]:.3g} mm: {noise.name}'s spatial decay length, used as the disc radius."
        )
        if (nn := noise.note()) is not None:
            notes.append(nn)
    r = Result(
        "exposure",
        _spec(
            "exposure",
            device,
            noise,
            {
                "radius_mm": radius_mm,
                "pitch_mm": pitch_mm,
                "protect": protect or None,
                "protection_factor": protection_factor,
            },
            None,
        ),
        rows,
        summary,
        notes,
        f"Burst exposure of {device.name}",
        sections,
    )
    r.seconds = time.time() - t0
    return r


def reliability(
    noise: NoiseModel | None = None,
    *,
    cycle_time_us: float,
    duration: str | float,
    designs: dict,
    rate: str | float | None = None,
    background: str | float = 0.0,
    flagged: float = 0.0,
    target: float = 0.99,
    area_cm2: float | None = None,
    restart_overhead: str | float = 0.0,
    seed: int = 0,
) -> Result:
    """Chance that a computation of `duration` survives bursts and background errors, per design.

    designs: {name: P(logical failure | one burst)}, each a number or "failures/trials" as measured
    (burst_failure's `net_failure` is that number). The burst rate comes from the noise model, or `rate`
    (a number per second, or "events/seconds"). With flagged > 0, a detected burst failure restarts the
    computation (losing restart_overhead each time, e.g. "2s"): the table adds expected attempts, wall-clock
    time to one completed run, and correct results per hour."""
    from . import burst_reliability as rl
    from .burst_reliability import parse_duration as _duration
    from .burst_reliability import parse_quantity as _quantity

    t0 = time.time()
    if not designs:
        raise SpecError("reliability needs designs: {name: P(failure | burst)}")
    designs = {
        k: (v.summary["net_failure_measured"] if isinstance(v, Result) else v) for k, v in designs.items()
    }
    cycle = cycle_time_us * 1e-6
    if rate is not None:
        lam = _quantity(str(rate), "rate")
    elif noise is not None:
        p = noise.physical
        if p.rate_per_cm2_s is not None:
            if area_cm2 is None:
                raise SpecError(f"{noise.name} gives a rate per chip area; set area_cm2")
            lam = p.rate_per_cm2_s * area_cm2
        elif p.rate_per_s is not None:
            lam = p.rate_per_s
        else:
            raise SpecError(f"{noise.name} has no burst rate; set rate")
    else:
        raise SpecError("reliability needs a burst rate: a noise model with one, or rate")
    T = _duration(str(duration))
    over = _duration(str(restart_overhead))
    chips = {
        k: rl.Chip(cycle, lam, _quantity(str(v), "prob"), _quantity(str(background), "prob"), flagged, over)
        for k, v in designs.items()
    }
    res = rl.compare(chips, T, seed=seed)
    rows = []
    for k, r in res.items():
        rows.append(
            {
                "design": k,
                "p_success": r["p_success"]["point"],
                "p_success_lo": r["p_success"]["lo"],
                "p_success_hi": r["p_success"]["hi"],
                "silent_burst_failures": r["expected_silent_burst_failures"]["point"],
                "background_failures": r["expected_background_failures"]["point"],
                "mean_time_to_failure_s": r["mean_time_to_silent_failure_s"]["median"],
                "longest_run_at_target_s": rl.max_duration(chips[k], target),
                "expected_attempts": r["expected_attempts"]["point"],
                "wall_time_s": r["expected_wall_time_s"]["point"],
                "correct_per_hour": r["correct_results_per_hour"]["point"],
                "correct_per_hour_lo": r["correct_results_per_hour"]["lo"],
                "correct_per_hour_hi": r["correct_results_per_hour"]["hi"],
            }
        )
    summary = {
        "duration_s": T,
        "rounds": T / cycle,
        "burst_rate_per_s": rl._point(lam),
        "expected_bursts": rl._point(lam) * T,
        "target": target,
    }
    notes = [
        "Bursts arrive independently (Poisson); each fails the computation with its design's probability, "
        "whenever it lands.",
        "Background errors are independent between rounds.",
        "Intervals come from measured inputs (k/n, k/n-j/m or events/seconds) only; exact numbers carry none.",
    ]
    if noise is not None and (nn := noise.note()) is not None:
        notes.append(nn)
    if flagged:
        notes.append(
            "A detected failure restarts the run; attempts are geometric and the wall time is "
            "(exp(g T) - 1)(1/g + overhead) for detected failures at rate g."
        )
    opts = {
        "cycle_time_us": cycle_time_us,
        "duration": duration,
        "designs": designs,
        "rate": rate,
        "background": background,
        "flagged": flagged or None,
        "target": target,
        "area_cm2": area_cm2,
        "restart_overhead": restart_overhead or None,
    }
    out = Result(
        "reliability",
        _spec("reliability", None, noise, opts, seed),
        rows,
        summary,
        notes,
        "Reliability under bursts",
        [rl.to_markdown(res, target, chips)],
    )
    out.seconds = time.time() - t0
    return out


def plan(
    *,
    question: str,
    p_a: float | None = None,
    p_b: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    rate: float | None = None,
    unit: str = "round",
    rel_width: float = 0.25,
    tau_ratio: float = 1.5,
    sims: int = 60,
    seed: int = 0,
) -> Result:
    """How much data an experiment needs. question: "ratio" (shots per arm to resolve p_a / p_b), "rate"
    (bursts for a rate to ±rel_width) or "holdout" (bursts for a holdout test to catch a decay time off by
    tau_ratio)."""
    from . import power as pw

    t0 = time.time()
    opts = {"question": question, "alpha": alpha, "power": power}
    if question == "ratio":
        if p_a is None or p_b is None:
            raise SpecError("plan ratio needs p_a and p_b, the two failure probabilities per shot")
        n = pw.shots_for_ratio(p_a, p_b, alpha, power)
        r = pw.ratio_power(p_a, p_b, n, alpha)
        rows = [
            {
                "shots_per_arm": n,
                "ratio": r["ratio"],
                "power": r["power"],
                "expected_interval_lo": r["expected_interval"][0],
                "expected_interval_hi": r["expected_interval"][1],
            }
        ]
        notes = [
            "Independent arms (Wald test on the log ratio). Decoding both arms on the same shots needs fewer."
        ]
        opts.update(p_a=p_a, p_b=p_b)
    elif question == "rate":
        if rate is None:
            raise SpecError("plan rate needs rate, the expected bursts per unit")
        r = pw.exposure_for_rate(rate, rel_width)
        rows = [{"bursts": r["events"], f"exposure_{unit}s": r["exposure"], "rel_half_width": rel_width}]
        notes = ["Exact (Garwood) Poisson interval at 95%."]
        opts.update(rate=rate, unit=unit, rel_width=rel_width)
    elif question == "holdout":
        r = pw.events_for_holdout(tau_ratio, power, sims=sims, seed=seed)
        rows = [{"per_half": t["per_half"], "power": t["power"]} for t in r["tried"]]
        notes = ["Synthetic events with 15% scatter in decay time; a planning figure, not a guarantee."]
        opts.update(tau_ratio=tau_ratio, sims=sims)
    else:
        raise SpecError("plan question must be ratio, rate or holdout")
    out = Result(
        "plan",
        _spec("plan", None, None, opts, seed if question == "holdout" else None),
        rows,
        {"question": question},
        notes,
        f"Experiment plan: {question}",
    )
    out.seconds = time.time() - t0
    return out


def _sens_strength(job) -> tuple[dict, list[int]]:
    """One strength of sensitivity: inject the bursts into the first shots and search. Returns the injection
    statistics and the start rounds of every event found."""
    import stim

    from .burst_fit import BurstFinder, DetectorGrid, inject_stream
    from .datasets import read_events

    ctext, events, itext, cfg, bursts, shots, chunk_shots, s_ = job
    c, ci = stim.Circuit(ctext), stim.Circuit(itext)

    def limited():
        seen = 0
        for ch in read_events(events, c.num_detectors, chunk_shots):
            if seen >= shots:
                return
            ch = ch[: shots - seen]
            seen += len(ch)
            yield ch

    f = BurstFinder(DetectorGrid.from_circuit(c), cfg)
    stats: dict = {}
    for ch in inject_stream(limited(), ci, bursts, seed=s_, stats=stats):
        f.feed(ch)
    return stats, [int(e.start) for e in f.finish()]


def _bf_position(job, decode0=None) -> tuple[int, int, int, int]:
    """One impact position of burst_failure: (D0 failures, F failures, D0-only, F-only). Runs in a worker
    process (circuits as text, the decoder as a description) or in this one (decode0 given)."""
    import pymatching
    import stim

    from .stim_burst import add_burst

    c, truth, b, shots, s, decoder, tmpl = job
    c = stim.Circuit(c) if isinstance(c, str) else c
    truth = stim.Circuit(truth) if isinstance(truth, str) else truth
    if decode0 is None:
        if decoder is None:
            m0 = pymatching.Matching.from_detector_error_model(
                c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
            )
            decode0 = m0.decode_batch
        else:
            from .decoders import resolve

            decode0 = resolve("decoder", decoder).build(c, None, tmpl).decode
    noisy = add_burst(truth, b)
    det, obs = noisy.compile_detector_sampler(seed=s).sample(shots, separate_observables=True)
    mF = pymatching.Matching.from_detector_error_model(
        noisy.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    )
    f0 = (decode0(det) != obs).any(1)
    fF = (mF.decode_batch(det) != obs).any(1)
    return int(f0.sum()), int(fF.sum()), int((f0 & ~fF).sum()), int((~f0 & fF).sum())


def _pack_device(d: Device) -> dict:
    return {
        "name": d.name,
        "spec": d.spec,
        "circuit": str(d.circuit) if d.circuit is not None else None,
        "layout": d.layout.to_json() if d.layout is not None else None,
        "circuit_info": d.circuit_info,
        "base": str(d.base) if d.base else None,
    }


def _unpack_device(p: dict) -> Device:
    import stim

    from .hal_rise.layout import PlacedCode

    return Device(
        p["name"],
        p["spec"],
        circuit=stim.Circuit(p["circuit"]) if p["circuit"] else None,
        layout=PlacedCode.from_json(p["layout"]) if p["layout"] else None,
        base=Path(p["base"]) if p["base"] else None,
        circuit_info=p["circuit_info"],
    )


def _bf_call(job) -> Result:
    """burst_failure in a worker process: (packed device, noise model, keyword options)."""
    dev, noise, kw = job
    return burst_failure(_unpack_device(dev), noise, **kw)


def _beta_ci(k: int, n: int) -> tuple[float, float]:
    from scipy.stats import beta

    return float(beta.ppf(0.025, k + 0.5, n - k + 0.5)), float(beta.ppf(0.975, k + 0.5, n - k + 0.5))


def burst_failure(
    device: Device,
    noise: NoiseModel,
    *,
    cycle_time_us: float,
    pitch_mm: float,
    shots: int = 4000,
    positions: str | list = "centre",
    onset: float = 0.0,
    seed: int = 0,
    decoder: str | dict | None = None,
    extra_noise: list | None = None,
    workers: int = 1,
    progress: bool = False,
) -> Result:
    """How often one burst makes the circuit fail, with 95% intervals. With `decoder` (a built-in name or a
    description, as compare_decoders takes), that decoder takes D0's place, so net_failure is the extra
    failure one burst causes for it. extra_noise: noise plug-ins (breakwater_qec.noise_plugins) added to the
    true circuit for both the burst and the quiet shots; D0 and `decoder` still decode with the circuit's own
    error model, so this measures how they cope with physics they were not told about. Each shot holding the burst is
    decoded twice: as if quiet (D0), and with the true burst's error model (F, a reference decoder that is
    given the realised burst; a correlated or more accurate decoder can do better than F, so F is not a
    bound). A separate sample without the burst gives the quiet rate. net_failure = D0 - quiet is the extra
    failure one burst causes; summary["net_failure_measured"] carries its raw counts, and passing this
    Result as a design to `reliability` uses them with their uncertainty. Needs Stim and PyMatching.

    positions: "centre", "grid" (a 3 x 3 grid over the qubits) or a list of [x, y] in circuit units. With
    several positions the summary averages them with equal weights (impacts equally likely at each, as on a
    uniform grid over the chip), each position keeping its own uncertainty (stratified, not pooled)."""
    import numpy as np
    import pymatching
    from scipy.stats import binomtest

    from .burst_presets import to_burst

    t0 = time.time()
    if device.circuit is None:
        raise SpecError("burst_failure needs a Stim circuit (Device.from_stim)")
    c = device.circuit
    from .noise_plugins import apply_all, describe

    try:
        truth = apply_all(c, extra_noise)
    except ValueError as e:
        raise SpecError(f"extra_noise: {e}") from e
    mmu = device.mm_per_unit(pitch_mm)
    xy = np.array([q[:2] for q in c.get_final_qubit_coordinates().values()], float)
    if positions == "centre":
        pts = [xy.mean(0).tolist()]
    elif positions == "grid":
        lo, hi = xy.min(0), xy.max(0)
        pts = [
            [float(a), float(b)] for a in np.linspace(lo[0], hi[0], 3) for b in np.linspace(lo[1], hi[1], 3)
        ]
    else:
        pts = [list(map(float, p)) for p in positions]
    m0 = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    )
    dec0 = None
    if decoder is not None:
        from .decoders import resolve

        try:
            dobj = resolve("decoder", decoder)
        except (ValueError, ImportError, AttributeError) as e:
            raise SpecError(f"decoder: {e}") from e
        if dobj.sees == "burst":
            raise SpecError("decoder: a decoder shown the burst cannot take D0's place")
        tmpl = to_burst(
            noise.physical,
            cycle_time_s=cycle_time_us * 1e-6,
            mm_per_unit=mmu,
            x=float(xy.mean(0)[0]),
            y=float(xy.mean(0)[1]),
            onset=onset,
            **dict(noise.strengths),
        )
        dec0 = dobj.build(c, None, tmpl)

    def decode0(det):
        return dec0.decode(det) if dec0 is not None else m0.decode_batch(det)

    qd, qo = truth.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    kq = int((decode0(qd) != qo).any(1).sum())
    rows, K0, KF = [], 0, 0
    strata: list[str] = []
    prot_notes: list[str] = []
    if workers > 1 and decoder is not None and not isinstance(decoder, (str, dict)):
        raise SpecError(
            "with workers > 1 the decoder must be a built-in name or an import description, which "
            "worker processes can rebuild"
        )
    bursts = []
    for x, y in pts:
        b = to_burst(
            noise.physical,
            cycle_time_s=cycle_time_us * 1e-6,
            mm_per_unit=mmu,
            x=x,
            y=y,
            onset=onset,
            **dict(noise.strengths),
        )
        bursts.append(_protect_burst(b, device, prot_notes))
    tmpl0 = to_burst(
        noise.physical,
        cycle_time_s=cycle_time_us * 1e-6,
        mm_per_unit=mmu,
        x=float(xy.mean(0)[0]),
        y=float(xy.mean(0)[1]),
        onset=onset,
        **dict(noise.strengths),
    )
    if workers > 1 and len(pts) > 1:
        from .datasets import pmap

        jobs = [(str(c), str(truth), b, shots, seed + 1 + i, decoder, tmpl0) for i, b in enumerate(bursts)]
        counts = pmap(_bf_position, jobs, workers, progress, "burst_failure")
    else:
        counts = []
        for i, b in enumerate(bursts):
            counts.append(_bf_position((c, truth, b, shots, seed + 1 + i, None, None), decode0))
            if progress:
                import sys

                print(f"[burst_failure] {i + 1}/{len(bursts)} positions", file=sys.stderr, flush=True)
    for i, ((x, y), (k0, kF, nb, nc)) in enumerate(zip(pts, counts)):
        d = (nc - nb) / shots
        se = math.sqrt(max(nb + nc - (nb - nc) ** 2 / shots, 0.0)) / shots
        rng = np.random.default_rng(seed + 1000 + i)
        net = np.clip(
            rng.beta(k0 + 0.5, shots - k0 + 0.5, 20000) - rng.beta(kq + 0.5, shots - kq + 0.5, 20000), 0, 1
        )
        lo0, hi0 = _beta_ci(k0, shots)
        loF, hiF = _beta_ci(kF, shots)
        rows.append(
            {
                "x": x,
                "y": y,
                "D0": k0 / shots,
                "D0_lo": lo0,
                "D0_hi": hi0,
                "F": kF / shots,
                "F_lo": loF,
                "F_hi": hiF,
                "net_failure": max(0.0, (k0 - kq) / shots),
                "net_lo": float(np.quantile(net, 0.025)),
                "net_hi": float(np.quantile(net, 0.975)),
                "F_minus_D0": d,
                "F_minus_D0_lo": d - 1.96 * se,
                "F_minus_D0_hi": d + 1.96 * se,
                "F_vs_D0_p": float(binomtest(nb, nb + nc).pvalue) if nb + nc else 1.0,
                "measured": f"{k0}/{shots}-{kq}/{shots}",
            }
        )
        K0, KF = K0 + k0, KF + kF
        strata.append(f"{k0}/{shots}")
    n = shots * len(pts)
    qlo, qhi = _beta_ci(kq, shots)
    from .burst_reliability import parse_quantity

    measured = ";".join(strata) + f"-{kq}/{shots}" if len(pts) > 1 else rows[0]["measured"]
    q = parse_quantity(measured, "prob")
    assert not isinstance(q, float)
    draws = q.draw(np.random.default_rng(seed + 2000), 20000)
    summary = {
        "device": device.name,
        "noise": noise.name,
        "shots_per_position": shots,
        "positions": len(pts),
        "quiet": kq / shots,
        "quiet_ci95": [qlo, qhi],
        "mean_net_failure": q.value,
        "mean_net_failure_ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "net_failure_measured": measured,
        "mean_F": KF / n,
        **(
            {"circuit": {k: v for k, v in device.circuit_info.items() if k != "tried"}}
            if device.circuit_info
            else {}
        ),
        "mm_per_unit": mmu,
        "decay_rounds": noise.physical.decay_time_s / (cycle_time_us * 1e-6),
    }
    notes = [
        "F is given the realised burst and decodes with matching: a reference for what burst knowledge "
        "can recover, not a bound (a correlated or better-calibrated decoder can do better).",
        "F and D0 decode the same shots, so F_minus_D0 and its p-value (exact McNemar) are paired.",
        "D0 and quiet use independent samples; net_failure's interval is from their two posteriors.",
        "The mean over positions weights them equally and keeps each position's uncertainty (stratified).",
        "One shot holds one burst at the given onset; a burst longer than the shot is cut off at its end.",
        f"Burst strengths {noise.strengths or 'from the preset'}, placed at a {pitch_mm} mm pitch.",
    ]
    notes += prot_notes + [n_ for n_ in [noise.note()] if n_]
    if extra_noise:
        notes.append(
            f"Extra noise in the true circuit, not in D0's model: {[describe(x) for x in extra_noise]}. "
            "F decodes with the full true model."
        )
    out = Result(
        "burst_failure",
        _spec(
            "burst_failure",
            device,
            noise,
            {
                "cycle_time_us": cycle_time_us,
                "pitch_mm": pitch_mm,
                "shots": shots,
                "positions": positions,
                "onset": onset or None,
                "decoder": decoder if not callable(decoder) else None,
                "extra_noise": ([describe(x) for x in extra_noise] if extra_noise else None),
                "workers": workers if workers > 1 else None,
            },
            seed,
        ),
        rows,
        summary,
        notes,
        f"Failure from one burst on {device.name}",
    )
    out.seconds = time.time() - t0
    return out


def diagnose(
    device: Device,
    *,
    events: str,
    cycle_time_us: float,
    threshold: str | float = "auto",
    false_alarms: float = 0.05,
    detector_cap: float | None = 3.0,
    neighbourhood: float = 5.0,
    window: int = 10,
    threshold_rounds: float = 2e7,
    null_shots: int = 4000,
    pitch_mm: float | None = None,
    max_events: int = 1000,
    threshold_events: str | None = None,
    calibrate: bool = False,
    calibration_reps: int = 6,
    score: str = "window",
    matched_taus: list | None = None,
) -> Result:
    """Find and measure bursts in recorded detection events (shots in acquisition order; Stim b8 or 01).

    The defaults are the settings that held up on hardware data: each detector's contribution to a
    neighbourhood score is capped (detector_cap), so one or two hot detectors (leakage, TLS) cannot pass as
    a burst, and with threshold "auto" the threshold is the larger of one taken from this data's own score
    tail and one from simulated quiet data, set for `false_alarms` expected false events in the whole
    file. `result.noise_model()` returns the fitted model for other tasks, marked as not yet validated.

    threshold_events: take the data threshold from this file (same circuit) instead of the one searched, so
    the threshold is not set on the data it is applied to. max_events: the search stops as soon as it has
    found more, since that many means it is finding something other than bursts. calibrate: correct the
    decay time and footprint by simulation (burst_fit.calibrate), so result.noise_model() is the corrected
    model; slow on long circuits. score "matched" with matched_taus (decay times in rounds) uses the matched
    filter for exponentially decaying bursts: more sensitive when the decay time is roughly known, and best
    with one decay time (each extra one raises the threshold)."""
    from .burst_fit import (
        BurstFinder,
        DetectorGrid,
        FitConfig,
        calibrated_summary,
        data_threshold,
        iter_01,
        iter_b8,
        null_threshold,
        summarize,
    )
    from .burst_fit import calibrate as _calibrate

    t0 = time.time()
    if device.circuit is None:
        raise SpecError("diagnose needs the Stim circuit that produced the events (Device.from_stim)")
    c = device.circuit
    p = _path(events, device.base, "options.events")
    g = DetectorGrid.from_circuit(c)

    def chunks(path=p):
        return iter_b8(path, c.num_detectors) if str(path).endswith(".b8") else iter_01(path)

    if str(p).endswith(".b8"):
        shots = p.stat().st_size // ((c.num_detectors + 7) // 8)
    else:
        with open(p) as fh:
            shots = sum(1 for _ in fh)
    total = shots * g.rounds
    cfg = FitConfig(
        window=window,
        neighbourhood=neighbourhood,
        detector_cap=detector_cap,
        score=score,
        matched_taus=tuple(float(t) for t in (matched_taus or ())),
    )
    thr: dict = {"target_rounds": total, "false_alarms": false_alarms}
    if threshold == "auto":
        tp = _path(threshold_events, device.base, "options.threshold_events") if threshold_events else p
        thr["data_from"] = "the searched file" if tp == p else tp.name
        thr["data"] = data_threshold(g, chunks(tp), total, false_alarms, cfg, max_rounds=threshold_rounds)[
            "threshold"
        ]
        thr["simulated"] = null_threshold(c, total, false_alarms, null_shots, cfg)["threshold"]
        cfg.z_threshold = max(thr["data"], thr["simulated"])
    elif isinstance(threshold, (int, float)):
        cfg.z_threshold = float(threshold)
    else:
        raise SpecError('diagnose threshold must be "auto" or a number')
    thr["used"] = cfg.z_threshold
    f = BurstFinder(g, cfg)
    n_shots, stopped = 0, False
    for ch in chunks():
        f.feed(ch)
        n_shots += len(ch)
        if len(f.events) > max_events:
            stopped = True
            break
    evs = [e for e in f.finish() if e.tau_rounds is not None]
    s = summarize(evs, f.total_rounds, n_shots, g, f.p0, cycle_time_us * 1e-6)
    rows = [{k: v for k, v in e.items() if k not in ("curve", "excess_share")} for e in s["event_list"]]
    summary = {
        "events": s["events"],
        "rounds": s["rounds"],
        "stopped_early": stopped,
        "rate_per_round": s["events_per_round"],
        "rate_ci95": s["events_per_round_ci95"],
        "tau_pooled_us": s.get("tau_pooled_us"),
        "affected_median": (s.get("affected_detectors") or {}).get("median"),
        "threshold": thr,
    }
    notes = [
        "Raw decay times and footprints are biased by the circuit; burst_fit.calibrate corrects them. "
        "This result is not calibrated.",
        "The fitted noise model (result.noise_model()) is marked 'fitted, not validated' until a holdout "
        "and an injection test (research/experiments/burst_fit) have passed.",
        "Events with a footprint of a few detectors are likelier to be leakage or TLS than bursts.",
    ]
    if stopped:
        notes.insert(
            0,
            f"Stopped after {f.total_rounds:.3g} of {total:.3g} rounds: more than max_events "
            f"{max_events} events, so the search is probably finding something other than bursts. "
            "Check the footprints before using the fit; the rate covers the rounds searched only.",
        )
    if threshold == "auto" and not threshold_events:
        notes.append(
            "The data threshold came from the file it was applied to. For an independent threshold, "
            "pass threshold_events (another acquisition on the same circuit)."
        )
    fit_summary = {k: v for k, v in s.items() if k != "event_list"}
    fit_summary["validation"] = {"status": "fitted, not validated", "calibrated": False}
    files: dict = {}
    if calibrate and s["events"] >= 2 and not stopped:
        cal = _calibrate(s, c, reps=calibration_reps, max_events=50)
        fit_summary = {k: v for k, v in calibrated_summary(s, cal).items() if k != "event_list"}
        files["calibration.json"] = json.dumps(cal, indent=1, default=_jsonable)
        summary["calibrated_tau_rounds"] = (cal.get("tau_rounds") or {}).get("corrected")
    elif calibrate:
        notes.append(
            "Not calibrated: calibration needs at least two events and a search that ran to the end."
        )
    artifacts = {"fit": fit_summary, "cycle_time_us": cycle_time_us, "name": f"fit_{p.stem}"}
    if pitch_mm:
        artifacts["mm_per_unit"] = device.mm_per_unit(pitch_mm)
    out = Result(
        "diagnose",
        _spec(
            "diagnose",
            device,
            None,
            {
                "events": events,
                "cycle_time_us": cycle_time_us,
                "threshold": threshold,
                "false_alarms": false_alarms,
                "detector_cap": detector_cap,
                "neighbourhood": neighbourhood,
                "window": window,
                "threshold_rounds": threshold_rounds,
                "null_shots": null_shots,
                "pitch_mm": pitch_mm,
                "max_events": max_events,
                "threshold_events": threshold_events,
                "calibrate": calibrate or None,
                "calibration_reps": calibration_reps,
                "score": score,
                "matched_taus": matched_taus,
            },
            None,
        ),
        rows,
        summary,
        notes,
        f"Bursts in {p.name}",
        files={"fit.json": json.dumps(fit_summary, indent=1, default=_jsonable), **files},
        artifacts=artifacts,
    )
    out.seconds = time.time() - t0
    return out


def _optimize_logical(
    device,
    noise,
    radii,
    w,
    pitch_mm,
    budget,
    budgets,
    refine_iters,
    max_wire_ratio,
    f,
    finalists,
    cycle_time_us,
    memory_rounds,
    memory_p,
    shots,
    positions,
    seed,
    radius_mm,
    radius_weights,
    t0,
    workers=1,
    progress=False,
) -> Result:
    from dataclasses import replace

    import numpy as np

    from .hal_rise.circuits import memory_circuit
    from .hal_rise.exposure import BurstModel, exposure_profile
    from .hal_rise.protection import greedy_protection_multi
    from .hal_rise.refine import refine

    if noise is None or not (noise.strengths.get("p_depol") or noise.strengths.get("p_phase")):
        raise SpecError("objective logical needs a noise model with burst strengths (p_depol or p_phase)")
    if cycle_time_us is None or not memory_rounds:
        raise SpecError("objective logical needs cycle_time_us and memory_rounds")
    code = device.layout
    already = _hardened(code)
    if refine_iters:
        mid = BurstModel(radius_mm=sorted(radii)[len(radii) // 2], pitch_mm=pitch_mm, protection_factor=f)
        code, _ = refine(code, mid, iters=refine_iters, seed=seed, max_wire_ratio=max_wire_ratio)
    budgets = sorted({int(b) for b in (budgets if budgets is not None else [0, budget])})
    if budgets[0] < 0 or budgets[-1] > code.n - len(already):
        raise SpecError(f"budgets must lie between 0 and {code.n - len(already)}")
    models = [BurstModel(radius_mm=r, pitch_mm=pitch_mm, protection_factor=f) for r in radii]

    def geo(hard):
        return sum(
            wi * exposure_profile(code, m, frozenset(hard)).uncorrectable_area_mm2 for wi, m in zip(w, models)
        )

    rng = np.random.default_rng(seed)
    info: dict = {}
    try:
        circuit = memory_circuit(code, memory_rounds, "Z", memory_p, schedule="auto", seed=seed, info=info)
    except ValueError as e:
        raise SpecError(f"memory circuit: {e}") from e
    mc = {"rounds": memory_rounds, "basis": "Z", "p": memory_p, "schedule": "auto", "seed": seed}

    def design(hard):
        lay = replace(
            code,
            hardware={
                **code.hardware,
                "hardened": sorted(hard, key=lambda q: int(q[1:])),
                "protection_factor": f,
            },
        )
        return Device(
            device.name,
            {"layout_json": json.loads(lay.to_json()), "memory_circuit": mc},
            circuit=circuit,
            layout=lay,
            base=device.base,
            circuit_info=info,
        )

    def logical(hard, s_):
        return burst_failure(
            design(hard),
            noise,
            cycle_time_us=cycle_time_us,
            pitch_mm=pitch_mm,
            shots=shots,
            positions=positions,
            seed=s_,
        )

    rows: list[dict[str, Any]] = []
    designs: dict = {}
    frontier_in = []
    for b in budgets:
        cands: list[frozenset] = []
        if b == 0:
            cands = [frozenset(already)]
        else:
            groups = (
                [models]
                + [[m] for m in models]
                + [[replace(m, radius_mm=m.radius_mm * k)] for m in models for k in (0.75, 1.5)]
            )
            for ms in groups:
                g = greedy_protection_multi(
                    code, ms, b, w if len(ms) == len(models) and ms is models else None, already=already
                )
                cands.append(frozenset(already | {q for q, _ in g}))
            base = sorted(cands[0] - already)
            outside = [f"d{i}" for i in range(code.n) if f"d{i}" not in cands[0]]
            for _ in range(3):
                if base and outside:
                    a = base[int(rng.integers(len(base)))]
                    q = outside[int(rng.integers(len(outside)))]
                    cands.append(frozenset((cands[0] - {a}) | {q}))
        uniq = sorted(set(cands), key=lambda h: (geo(h), sorted(h)))
        screened = uniq[: max(1, finalists)]
        from .datasets import pmap

        kw = lambda s_: dict(
            cycle_time_us=cycle_time_us,
            pitch_mm=pitch_mm,
            shots=shots,  # noqa: E731
            positions=positions,
            seed=s_,
        )
        res = pmap(
            _bf_call,
            [(_pack_device(design(h)), noise, kw(seed + 101 + 7 * k)) for k, h in enumerate(screened)],
            workers,
            progress,
            f"optimize budget {b}",
        )
        scored = [(r.summary["mean_net_failure"], sorted(h), h) for r, h in zip(res, screened)]
        scored.sort(key=lambda t: (t[0], t[1]))
        best_h = scored[0][2]
        conf = logical(best_h, seed + 9001 + b)
        lo, hi = conf.summary["mean_net_failure_ci95"]
        designs[b] = design(best_h)
        rows.append(
            {
                "budget": b,
                "hardened": sorted(best_h - already, key=lambda q: int(q[1:])),
                "geometric_mm2": geo(best_h),
                "candidates": len(uniq),
                "simulated": len(screened),
                "screen_net_failure": scored[0][0],
                "net_failure": conf.summary["mean_net_failure"],
                "net_lo": lo,
                "net_hi": hi,
                "measured": conf.summary["net_failure_measured"],
            }
        )
        frontier_in.append((b, conf.summary["mean_net_failure"]))
    for row in rows:
        row["on_frontier"] = not any(
            (b <= row["budget"] and v < row["net_failure"]) or (b < row["budget"] and v <= row["net_failure"])
            for b, v in frontier_in
        )
    best = min(rows, key=lambda r: (r["net_failure"], r["budget"]))
    summary = {
        "device": device.name,
        "objective": "logical",
        "radii_mm": radii,
        "radius_weights": w,
        "protection_factor": f,
        "budgets": budgets,
        "best_budget": best["budget"],
        "best_hardened": best["hardened"],
        "best_net_failure": best["net_failure"],
        "frontier": [r["budget"] for r in rows if r["on_frontier"]],
        "circuit": {k: v for k, v in info.items() if k != "tried"},
    }
    notes = [
        "Stage 1 ranks hardening sets by the geometric score; only the best `finalists` per budget are "
        "simulated, so a set the screen ranks low is never tried.",
        "Stage 2 picks each budget's winner by simulated net failure; stage 3 re-measures it on fresh "
        "shots, and those are the values reported (net_failure, with a stratified 95% interval).",
        f"Hardened qubits keep {f:g} of the burst's depolarising strength in the circuit.",
        f"Circuit: {memory_rounds}-round Z memory, schedule {info.get('schedule')}, circuit distance "
        f"{info.get('distance')}; bursts at {positions} positions, {shots} shots each.",
        "A budget is on the frontier if no other budget is at least as cheap and strictly better, or cheaper "
        "and as good. Overlapping intervals mean neighbours on it are not resolved from each other.",
    ]
    if (nn := noise.note()) is not None:
        notes.append(nn)
    out = Result(
        "optimize",
        _spec(
            "optimize",
            device,
            noise,
            {
                "objective": "logical",
                "radius_mm": radius_mm,
                "radius_weights": radius_weights,
                "pitch_mm": pitch_mm,
                "budget": budget or None,
                "budgets": budgets,
                "finalists": finalists,
                "refine_iters": refine_iters or None,
                "max_wire_ratio": max_wire_ratio,
                "protection_factor": f,
                "cycle_time_us": cycle_time_us,
                "memory_rounds": memory_rounds,
                "memory_p": memory_p,
                "shots": shots,
                "positions": positions,
            },
            seed,
        ),
        rows,
        summary,
        notes,
        f"Logical-error optimization of {device.name}",
        files={f"design_budget_{b}.json": d.layout.to_json() for b, d in designs.items()},
        artifacts={"layout": designs[best["budget"]].layout, "designs": designs},
    )
    out.seconds = time.time() - t0
    return out


def _hardened(layout) -> frozenset:
    return frozenset(layout.hardware.get("hardened", [])) if layout is not None else frozenset()


def _protection(layout, override: float | None) -> float:
    """Fraction of a burst's strength a hardened qubit keeps: the option if given, else the layout's record,
    else 0 (never erased: the upper bound)."""
    if override is not None:
        return float(override)
    return float(layout.hardware.get("protection_factor", 0.0)) if layout is not None else 0.0


def _protect_burst(b, device: Device, notes: list):
    """Apply the device's hardening to a circuit burst. Only on circuits generated from the layout
    (memory_circuit), where data qubit d<i> is circuit qubit i; elsewhere the mapping is unknown."""
    from dataclasses import replace

    hard = _hardened(device.layout)
    if not hard:
        return b
    if "memory_circuit" not in device.spec:
        msg = (
            "The layout's hardened qubits were not applied to the circuit: it was not generated from the "
            "layout, so which circuit qubit is which data qubit is unknown."
        )
        if msg not in notes:
            notes.append(msg)
        return b
    f = float(device.layout.hardware.get("protection_factor", 0.1))
    msg = f"Hardened data qubits {sorted(hard, key=lambda q: int(q[1:]))} keep {f:g} of the burst's depolarising strength."
    if msg not in notes:
        notes.append(msg)
    return replace(b, protected=frozenset(int(q[1:]) for q in hard), protection_factor=f)


def optimize(
    device: Device,
    noise: NoiseModel | None = None,
    *,
    radius_mm: float | list | None = None,
    radius_weights: list | None = None,
    pitch_mm: float = 1.15,
    budget: int = 0,
    refine_iters: int = 0,
    max_wire_ratio: float = 1.0,
    protection_factor: float = 0.1,
    objective: str = "exposure",
    budgets: list | None = None,
    finalists: int = 4,
    cycle_time_us: float | None = None,
    memory_rounds: int | None = None,
    memory_p: float = 1e-3,
    shots: int = 2000,
    positions: str | list = "grid",
    workers: int = 1,
    progress: bool = False,
    seed: int = 0,
) -> Result:
    """Improve a layout's burst exposure: optionally rearrange qubit positions (refine_iters swaps, keeping
    total wiring within max_wire_ratio of the original), then choose `budget` data qubits to harden. The
    objective is the uncorrectable area of `exposure`, averaged over one or more burst radii (radius_weights
    gives their relative likelihood; equal by default; the noise model's footprint if no radius is given).
    `result.device()` is the optimized layout with its hardened qubits recorded in it, so `exposure` and
    later tasks see them; the bundle holds it as optimized_layout.json.

    objective "exposure" (default) optimizes that geometric score only: check the result with burst_failure
    before relying on it. objective "logical" optimizes the extra logical failure one burst causes, in three
    stages: (1) screen several hardening sets per budget (greedy at each radius and at wider and narrower
    ones, and single-qubit swaps of the greedy choice) by the geometric score; (2) run the best `finalists`
    through burst_failure on the layout's own memory circuit (memory_rounds rounds, schedule "auto", bursts
    at `positions`); (3) re-measure each budget's winner on fresh shots, so the reported value is not the
    luckiest draw. `budgets` (default [0, budget]) gives a frontier of hardware cost against confirmed
    logical failure; result.designs() holds each budget's design and result.device() the best. Needs Stim,
    a noise model with burst strengths (p_depol ...), cycle_time_us and memory_rounds."""
    from dataclasses import replace

    from .hal_rise.exposure import BurstModel, exposure_profile
    from .hal_rise.protection import greedy_protection_multi
    from .hal_rise.refine import refine, wiring

    t0 = time.time()
    if device.layout is None:
        raise SpecError("optimize needs a code layout (Device.surface_code, Device.from_layout)")
    radii = list(radius_mm) if isinstance(radius_mm, (list, tuple)) else [radius_mm]
    if radii == [None]:
        L = noise.length_mm(pitch_mm) if noise is not None else None
        if L is None:
            raise SpecError("optimize needs radius_mm, or a noise model with a footprint")
        radii = [L]
    if any(not (isinstance(r, (int, float)) and r > 0) for r in radii) or budget < 0 or refine_iters < 0:
        raise SpecError("radii must be positive, budget and refine_iters non-negative")
    radii_f = [float(r) for r in radii]  # type: ignore[arg-type]
    w = [1.0] * len(radii) if radius_weights is None else [float(x) for x in radius_weights]
    if len(w) != len(radii) or min(w) < 0 or sum(w) <= 0:
        raise SpecError("radius_weights: one non-negative weight per radius, not all zero")
    w = [x / sum(w) for x in w]
    if not 0 <= protection_factor <= 1:
        raise SpecError("protection_factor must be in [0, 1]")
    if objective not in ("exposure", "logical"):
        raise SpecError('optimize objective must be "exposure" or "logical"')
    if objective == "logical":
        return _optimize_logical(
            device,
            noise,
            radii_f,
            w,
            pitch_mm,
            budget,
            budgets,
            refine_iters,
            max_wire_ratio,
            protection_factor,
            finalists,
            cycle_time_us,
            memory_rounds,
            memory_p,
            shots,
            positions,
            seed,
            radius_mm,
            radius_weights,
            t0,
            workers,
            progress,
        )
    models = [
        BurstModel(radius_mm=r, pitch_mm=pitch_mm, protection_factor=protection_factor) for r in radii_f
    ]
    code = device.layout
    already = _hardened(code)
    w0 = wiring(code)[0]

    def row(stage, c, protected):
        out = {"stage": stage}
        mean = 0.0
        for r, wi, m in zip(radii, w, models):
            prof = exposure_profile(c, m, protected)
            out[f"uncorrectable_mm2_r{r:g}"] = prof.uncorrectable_area_mm2
            mean += wi * prof.uncorrectable_area_mm2
        out["mean_uncorrectable_mm2"] = mean
        out["wire_ratio"] = wiring(c)[0] / w0
        out["hardened"] = len(protected)
        return out

    rows = [row("given", code, already)]
    log = None
    if refine_iters:
        mid = models[sorted(range(len(radii_f)), key=lambda k: radii_f[k])[len(radii_f) // 2]]
        code, log = refine(code, mid, iters=refine_iters, seed=seed, max_wire_ratio=max_wire_ratio)
        code = replace(code, hardware={**code.hardware, **({"hardened": sorted(already)} if already else {})})
        rows.append(row("rearranged", code, already))
    order: list = []
    if budget:
        order = greedy_protection_multi(code, models, budget, w, already=already)
        hard = sorted(already | {q for q, _ in order}, key=lambda q: int(q[1:]))
        code = replace(
            code,
            hardware={
                **code.hardware,
                "hardened": hard,
                "protection_factor": protection_factor,
                "hardening_model": "a hardened qubit keeps protection_factor of a burst's "
                "strength (0: never erased)",
            },
        )
        rows.append(row(f"hardened {len(hard)}", code, frozenset(hard)))
    text = code.to_json()
    a0, a1 = rows[0]["mean_uncorrectable_mm2"], rows[-1]["mean_uncorrectable_mm2"]
    summary = {
        "device": device.name,
        "radii_mm": radii_f,
        "radius_weights": w,
        "area_before_mm2": a0,
        "area_after_mm2": a1,
        "reduction": (1 - a1 / a0) if a0 > 0 else None,
        "harden": [q for q, _ in order],
        "hardened_total": sorted(_hardened(code), key=lambda q: int(q[1:])),
        "optimized_layout_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    if log:
        summary["moves_kept"] = log["moves_kept"]
    notes = [
        "Objective: uncorrectable area under hard-disc erasure, averaged over the burst radii with their "
        "weights. This is a geometric score, not a logical error rate.",
        "Rearranging permutes which positions hold which qubits; it keeps total wiring within "
        f"{max_wire_ratio}x and the longest edge within 1.25x of the original, and is scored at the median "
        "radius.",
        f"Hardening is greedy (one qubit at a time); a hardened qubit keeps {protection_factor:g} of the burst's "
        "strength (PACER's default is 0.1; 0 is the never-erased upper bound). The hardened qubits and this "
        "factor are stored in the layout, and the circuit tasks apply them to generated circuits.",
        "Validate with burst_failure on a circuit built for the optimized layout before fabricating.",
    ]
    if already:
        notes.append(f"The given layout already had {len(already)} hardened qubits; they were kept.")
    if noise is not None and (nn := noise.note()) is not None:
        notes.append(nn)
    out = Result(
        "optimize",
        _spec(
            "optimize",
            device,
            noise,
            {
                "radius_mm": radius_mm,
                "radius_weights": radius_weights,
                "pitch_mm": pitch_mm,
                "budget": budget or None,
                "refine_iters": refine_iters or None,
                "max_wire_ratio": max_wire_ratio,
                "protection_factor": protection_factor,
            },
            seed,
        ),
        rows,
        summary,
        notes,
        f"Optimized burst exposure of {device.name}",
        files={"optimized_layout.json": text},
        artifacts={"layout": code},
    )
    out.seconds = time.time() - t0
    return out


def _as_device(v, base) -> Device:
    if isinstance(v, Device):
        return v
    if isinstance(v, dict):
        return Device.from_spec(v, base)
    raise SpecError("each candidate is a Device or a device description")


def _as_noise(v, base) -> NoiseModel:
    if isinstance(v, NoiseModel):
        return v
    if isinstance(v, dict):
        return NoiseModel.from_spec(v, base)
    raise SpecError("each noise model is a NoiseModel or a noise description")


def evidence_weights(models: dict, evidence, cycle_time_us: float, mm_per_unit: float | None = None) -> dict:
    """Weights for noise models from a held-out burst fit (a diagnose or diagnose_archive Result, or a saved
    bundle folder of one). Each model's log-likelihood adds: the Poisson probability of the event count at
    its burst rate (when it has one), and, per event, log-normal densities of the decay time and (with
    mm_per_unit and model footprints) the decay length around the model's value, with the scatter of the
    data's own log values, shared by every model. If the fit was calibrated, event values are rescaled by
    the calibration's correction. Weights are the normalised likelihoods (equal priors).

    Approximations: events independent, log-normal scatter, raw per-event estimates. Use data the models
    were not fitted to."""
    import numpy as np
    from scipy.stats import norm, poisson

    if isinstance(evidence, (str, Path)):
        d = Path(evidence)
        res = json.loads((d / "result.json").read_text())
        rows, summ = res["rows"], res["summary"]
        fitf = d / "fit.json"
        fit = json.loads(fitf.read_text()) if fitf.exists() else {}
    elif isinstance(evidence, Result):
        rows, summ, fit = evidence.rows, evidence.summary, evidence.artifacts.get("fit", {})
    else:
        raise SpecError("evidence: a diagnose Result or the folder of a saved one")
    k, R = int(summ["events"]), float(summ["rounds"])
    taus = np.array([r["tau_rounds"] for r in rows if r.get("tau_rounds")], float)
    lens = np.array([r["length"] for r in rows if r.get("length")], float)
    raw = fit.get("raw") or {}
    if raw.get("tau_pooled_rounds") and fit.get("tau_pooled_rounds"):
        taus = taus * fit["tau_pooled_rounds"] / raw["tau_pooled_rounds"]
    if (raw.get("length_units") or {}).get("median") and (fit.get("length_units") or {}).get("median"):
        lens = lens * fit["length_units"]["median"] / raw["length_units"]["median"]
    cyc = cycle_time_us * 1e-6
    s_tau = float(np.std(np.log(taus), ddof=1)) if len(taus) > 2 else 0.5
    s_len = float(np.std(np.log(lens), ddof=1)) if len(lens) > 2 else 0.5
    table, ll = [], {}
    for name, m in models.items():
        ph = m.physical
        terms: dict = {}
        if ph.rate_per_s:
            terms["count"] = float(poisson.logpmf(k, ph.rate_per_s * cyc * R))
        if ph.decay_time_s and len(taus):
            terms["decay"] = float(norm.logpdf(np.log(taus), np.log(ph.decay_time_s / cyc), s_tau).sum())
        L = m.length_mm()
        if L and mm_per_unit and len(lens):
            terms["footprint"] = float(norm.logpdf(np.log(lens * mm_per_unit), np.log(L), s_len).sum())
        ll[name] = sum(terms.values())
        table.append({"model": name, **{f"loglik_{t}": v for t, v in terms.items()}, "loglik": ll[name]})
    used = [set(k_ for k_ in row if k_.startswith("loglik_")) for row in table]
    if any(u != used[0] for u in used):
        raise SpecError(
            "evidence: the models do not all have the same quantities (rate, decay time, footprint), "
            "so their likelihoods are not comparable"
        )
    if not used[0]:
        raise SpecError("evidence: no model has a rate, decay time or footprint to compare with the data")
    mx = max(ll.values())
    w = {n: math.exp(v - mx) for n, v in ll.items()}
    tot = sum(w.values())
    w = {n: v / tot for n, v in w.items()}
    for row in table:
        row["weight"] = w[row["model"]]
    return {
        "weights": w,
        "table": table,
        "events": k,
        "rounds": R,
        "scatter": {"log_tau": s_tau, "log_length": s_len},
    }


def decide(
    *,
    candidates: dict,
    noise_models: dict,
    metric: str = "exposure",
    weights: dict | str | None = None,
    pitch_mm: float = 1.15,
    duration: str | float | None = None,
    cycle_time_us: float | None = None,
    shots: int = 2000,
    positions: str | list = "centre",
    memory_rounds: int | None = None,
    memory_p: float = 1e-3,
    workers: int = 1,
    progress: bool = False,
    evidence=None,
    seed: int = 0,
    _base: Path | None = None,
) -> Result:
    """Which design to choose when the burst physics is uncertain. Every candidate is scored under every
    noise model, and the result reports the design with the lowest expected loss (models weighted by
    `weights`, equal by default), the one with the lowest worst case, the one with the smallest worst-case
    regret, whether the choice is the same under every model, and the expected value of knowing which model
    is right (EVPI): how much loss a perfect measurement would save, on average, before it is made.

    metric "exposure": the share of impacts a layout cannot correct, at each model's footprint (no Stim).
    metric "burst_failure": the extra failure one burst causes on each candidate's circuit (Stim), with
    sampling uncertainty carried into how often the expected-best design really is best. With duration and
    cycle_time_us, burst_failure losses become the chance a computation of that length fails, using each
    model's burst rate. With memory_rounds, a candidate that has a layout but no circuit gets a generated
    memory circuit (Device.with_memory_circuit, noise memory_p), so optimized layouts can be compared by
    circuit failure."""
    import numpy as np

    t0 = time.time()
    if not candidates or not noise_models:
        raise SpecError("decide needs at least one candidate and one noise model")
    if metric not in ("exposure", "burst_failure"):
        raise SpecError('decide metric must be "exposure" or "burst_failure"')
    devs = {k: _as_device(v, _base) for k, v in candidates.items()}
    if metric == "burst_failure" and memory_rounds:
        devs = {
            k: (
                d.with_memory_circuit(memory_rounds, "Z", memory_p, schedule="auto")
                if d.circuit is None and d.layout is not None
                else d
            )
            for k, d in devs.items()
        }
    models = {k: _as_noise(v, _base) for k, v in noise_models.items()}
    ev = None
    if weights == "evidence":
        if evidence is None or cycle_time_us is None:
            raise SpecError(
                'weights "evidence" needs evidence (a held-out diagnose result) and cycle_time_us'
            )
        ev = evidence_weights(
            models,
            evidence
            if not isinstance(evidence, str)
            else (Path(evidence) if Path(evidence).is_absolute() or _base is None else _base / evidence),
            cycle_time_us,
        )
        weights = ev["weights"]
    if isinstance(weights, str):
        raise SpecError('weights must be a {model: weight} mapping or "evidence"')
    w = {k: 1.0 for k in models} if weights is None else {k: float(weights.get(k, 0.0)) for k in models}
    if any(x < 0 for x in w.values()) or sum(w.values()) <= 0:
        raise SpecError("weights: non-negative, one per noise model, not all zero")
    tot = sum(w.values())
    w = {k: x / tot for k, x in w.items()}
    names_c, names_m = list(devs), list(models)
    loss = np.zeros((len(names_c), len(names_m)))
    draws = None
    if metric == "exposure":
        from .hal_rise.exposure import BurstModel, exposure_profile

        for i, c in enumerate(names_c):
            if devs[c].layout is None:
                raise SpecError(f"candidate {c} has no layout; metric exposure needs one")
            for j, m in enumerate(names_m):
                L = models[m].length_mm(pitch_mm)
                if L is None:
                    raise SpecError(f"noise model {m} has no footprint; metric exposure needs one")
                prof = exposure_profile(
                    devs[c].layout, BurstModel(radius_mm=L, pitch_mm=pitch_mm), _hardened(devs[c].layout)
                )
                loss[i, j] = prof.uncorrectable_area_mm2 / prof.impact_area_mm2
        unit = "share of impacts uncorrectable"
    else:
        from .burst_reliability import parse_duration, parse_quantity

        if (duration is None) != (cycle_time_us is None):
            raise SpecError("give both duration and cycle_time_us, or neither")
        cyc = cycle_time_us if cycle_time_us is not None else 1.0
        T = parse_duration(str(duration)) if duration is not None else None
        rng = np.random.default_rng(seed + 99)
        draws = np.zeros((2000, len(names_c), len(names_m)))
        from .datasets import pmap

        pairs = [(i, j) for i in range(len(names_c)) for j in range(len(names_m))]
        kw = dict(cycle_time_us=cyc, pitch_mm=pitch_mm, shots=shots, positions=positions, seed=seed)
        bfs = pmap(
            _bf_call,
            [(_pack_device(devs[names_c[i]]), models[names_m[j]], kw) for i, j in pairs],
            workers,
            progress,
            "decide",
        )
        for (i, j), bf in zip(pairs, bfs):
            c, m = names_c[i], names_m[j]
            q = parse_quantity(bf.summary["net_failure_measured"], "prob")
            assert not isinstance(q, float)
            qd = q.draw(rng, 2000)
            if T is not None:
                lam = models[m].physical.rate_per_s
                if lam is None:
                    raise SpecError(f"noise model {m} has no burst rate; needed with duration")
                loss[i, j] = 1 - math.exp(-lam * T * q.value)
                draws[:, i, j] = 1 - np.exp(-lam * T * qd)
            else:
                loss[i, j] = q.value
                draws[:, i, j] = qd
        unit = "P(computation fails)" if T is not None else "extra failure per burst"
    wv = np.array([w[m] for m in names_m])
    expected = loss @ wv
    worst = loss.max(1)
    regret = loss - loss.min(0, keepdims=True)
    max_regret = regret.max(1)
    tol = 1e-12 + 1e-9 * float(np.abs(loss).max())
    best_sets = {
        m: [names_c[i] for i in np.nonzero(loss[:, j] <= loss[:, j].min() + tol)[0]]
        for j, m in enumerate(names_m)
    }
    best_by_model = {m: v[0] if len(v) == 1 else v for m, v in best_sets.items()}
    i_exp = int(expected.argmin())
    evpi = float(expected[i_exp] - (loss.min(0) @ wv))
    common = [c for c in names_c if all(c in v for v in best_sets.values())]
    robust = bool(common)
    rows = []
    for i, c in enumerate(names_c):
        r = {
            "candidate": c,
            **{f"loss[{m}]": float(loss[i, j]) for j, m in enumerate(names_m)},
            "expected": float(expected[i]),
            "worst": float(worst[i]),
            "max_regret": float(max_regret[i]),
        }
        rows.append(r)
    summary: dict = {
        "metric": metric,
        "unit": unit,
        "weights": w,
        "best_expected": names_c[i_exp],
        "best_worst_case": names_c[int(worst.argmin())],
        "best_minimax_regret": names_c[int(max_regret.argmin())],
        "best_by_model": best_by_model,
        "same_choice_under_every_model": robust,
        "best_under_every_model": common,
        "evpi": evpi,
    }
    if draws is not None:
        exp_d = draws @ wv
        summary["p_expected_best_is_best"] = float((exp_d.argmin(1) == i_exp).mean())
    sections = []
    if ev is not None:
        sections += [
            "## Model weights from held-out data",
            "",
            f"{ev['events']} events in {ev['rounds']:.3g} rounds.",
            "",
            "| model | log-likelihood | weight |",
            "|---|---|---|",
        ]
        sections += [f"| {r['model']} | {r['loglik']:.4g} | {r['weight']:.3g} |" for r in ev["table"]] + [""]
        summary["evidence"] = ev["table"]
    sections += ["## Reading this", ""]
    if robust:
        sections.append(
            f"{' and '.join(common)} {'is' if len(common) == 1 else 'are'} best (or tied for best) under "
            "every noise model, so the choice does not depend on which model is right, and knowing it "
            "would change nothing (EVPI 0)."
        )
    else:
        flips = sorted(
            {(a, b) for a in names_m for b in names_m if a < b and not set(best_sets[a]) & set(best_sets[b])}
        )
        diffs = []
        for a, b in flips:
            da, db = models[a].describe(), models[b].describe()
            keys = [k for k in ("decay_time_s", "footprint_mm", "rate_per_s") if da.get(k) != db.get(k)]
            diffs.append(f"{a} vs {b}: they differ in {', '.join(keys) or 'strength'}")
        picks = ", ".join(f"{m} picks {' or '.join(v)}" for m, v in best_sets.items())
        sections += [
            f"The best design depends on the model: {picks}.",
            "",
            f"Knowing which model is right would save {evpi:.3g} ({unit}) on average (EVPI); a "
            "measurement is worth making when it can tell apart the models that disagree:",
            "",
        ]
        sections += [f"- {d}" for d in diffs]
    sections.append("")
    notes = [
        (
            "Weights are each model's likelihood on the held-out burst data (equal priors; independent events, "
            "log-normal scatter)."
            if ev is not None
            else "Weights are prior beliefs about the models, not fitted to data; with held-out burst data, use "
            'weights="evidence".'
        ),
        "EVPI assumes a perfect measurement; a real one is worth less. It bounds what any experiment that "
        "separates these models could save.",
        "This compares the listed candidates under the listed models only.",
    ]
    if metric == "exposure":
        notes.append("Exposure is a geometric score (hard-disc erasure), not a logical error rate.")
    else:
        notes.append(
            "Sampling uncertainty enters p_expected_best_is_best; the loss table shows point values."
        )
    for m in models.values():
        if (nn := m.note()) is not None:
            notes.append(nn)
    spec = {
        "format": FORMAT,
        "task": "decide",
        "options": {
            "candidates": {k: d.spec for k, d in devs.items()},
            "noise_models": {k: m.spec for k, m in models.items()},
            "metric": metric,
            **(
                {"weights": "evidence", "evidence": evidence}
                if ev is not None and isinstance(evidence, str)
                else {"weights": weights}
                if weights is not None
                else {}
            ),
            "pitch_mm": pitch_mm,
            **({"duration": duration, "cycle_time_us": cycle_time_us} if duration is not None else {}),
            **({"shots": shots, "positions": positions} if metric == "burst_failure" else {}),
            **({"memory_rounds": memory_rounds, "memory_p": memory_p} if memory_rounds else {}),
        },
        "seed": seed,
    }
    out = Result(
        "decide", spec, rows, summary, notes, "Design choice under uncertain burst physics", sections
    )
    out.seconds = time.time() - t0
    return out


def sensitivity(
    device: Device,
    noise: NoiseModel | None = None,
    *,
    events: str,
    ideal: str,
    cycle_time_us: float,
    strengths: list | None = None,
    injections: int = 10,
    shots: int = 20000,
    footprint_qubits: int = 30,
    decay_time_s: float | None = None,
    window: int = 50,
    persist: int = 3,
    neighbourhood: float = 5.0,
    detector_cap: float | None = 3.0,
    threshold: str | float = "auto",
    false_alarms: float = 0.05,
    target_rounds: float | None = None,
    threshold_rounds: float = 2e7,
    null_shots: int = 4000,
    chunk_shots: int = 500,
    score: str = "window",
    matched_taus: list | None = None,
    workers: int = 1,
    progress: bool = False,
    seed: int = 7,
) -> Result:
    """How strong a burst must be for the search to find it in this device's own data. `injections` bursts
    per strength are added to the first `shots` recorded shots: their detection flips are sampled from the
    noiseless circuit `ideal` with the burst added, and XORed onto the real shots. The search (the same
    settings diagnose uses) is then run, and the result reports, per strength, how many were recovered
    (with a 95% interval) and how many other events appeared (false alarms in the injected stretch).

    Bursts have the noise model's decay time (or decay_time_s), and a footprint of about footprint_qubits:
    the decay length is the distance from each impact to its footprint_qubits-th nearest qubit. The
    threshold targets false_alarms over target_rounds (default: all rounds in the events file). score
    "matched" uses the matched filter, at matched_taus or, by default, the injected decay time. Needs Stim."""
    import numpy as np
    import stim

    from .burst_fit import (
        BurstFinder,
        DetectorGrid,
        FitConfig,
        data_threshold,
        iter_01,
        iter_b8,
        null_threshold,
    )
    from .stim_burst import Burst

    t0 = time.time()
    if device.circuit is None:
        raise SpecError("sensitivity needs the Stim circuit that produced the events (Device.from_stim)")
    tau_s = (
        decay_time_s
        if decay_time_s is not None
        else (noise.physical.decay_time_s if noise is not None else None)
    )
    if not tau_s:
        raise SpecError("sensitivity needs a decay time: decay_time_s, or a noise model with one")
    strengths = [0.1, 0.15, 0.2] if strengths is None else [float(x) for x in strengths]
    c = device.circuit
    p = _path(events, device.base, "options.events")
    ci = stim.Circuit.from_file(str(_path(ideal, device.base, "options.ideal")))
    if ci.num_detectors != c.num_detectors:
        raise SpecError("the ideal circuit has a different number of detectors than the device circuit")
    g = DetectorGrid.from_circuit(c)
    R = g.rounds
    b8 = str(p).endswith(".b8")
    n_file = p.stat().st_size // ((c.num_detectors + 7) // 8) if b8 else sum(1 for _ in open(p))
    shots = min(shots, n_file)

    def chunks(limit=None):
        it = iter_b8(p, c.num_detectors, chunk_shots) if b8 else iter_01(p, chunk_shots)
        seen = 0
        for ch in it:
            if limit is not None and seen >= limit:
                return
            ch = ch if limit is None else ch[: limit - seen]
            seen += len(ch)
            yield ch

    tau_r = tau_s / (cycle_time_us * 1e-6)
    taus = tuple(float(t) for t in (matched_taus or ([tau_r] if score == "matched" else [])))
    cfg = FitConfig(
        window=window,
        persist=persist,
        neighbourhood=neighbourhood,
        detector_cap=detector_cap,
        score=score,
        matched_taus=taus,
    )
    target = target_rounds or n_file * R
    thr: dict = {"target_rounds": target, "false_alarms": false_alarms}
    if threshold == "auto":
        thr["data"] = data_threshold(g, chunks(), target, false_alarms, cfg, max_rounds=threshold_rounds)[
            "threshold"
        ]
        thr["simulated"] = null_threshold(c, target, false_alarms, null_shots, cfg)["threshold"]
        cfg.z_threshold = max(thr["data"], thr["simulated"])
    else:
        cfg.z_threshold = float(threshold)
    thr["used"] = cfg.z_threshold
    xy = g.xy
    qxy = np.array([q[:2] for q in ci.get_final_qubit_coordinates().values()], float)
    if len(qxy) == 0:
        raise SpecError("the ideal circuit has no QUBIT_COORDS")
    tau = tau_s / (cycle_time_us * 1e-6)
    rng = np.random.default_rng(seed)
    gap = shots // (injections + 1)
    if gap * R < 2 * tau:
        raise SpecError(
            f"{injections} injections in {shots} shots leaves {gap * R} rounds between bursts, under two "
            f"decay times ({2 * tau:.0f} rounds): use more shots or fewer injections"
        )
    onsets = [int(gap * (k + 1) * R + rng.integers(R)) for k in range(injections)]
    lead = (
        BurstFinder(g, cfg).W * BurstFinder(g, cfg).P
    )  # a qualifying score may start this long before onset
    rows = []
    from scipy.stats import beta as _beta

    jobs = []
    for st in strengths:
        bursts = []
        for o in onsets:
            cx, cy = xy[int(rng.integers(len(xy)))]
            dist = np.sort(np.hypot(qxy[:, 0] - cx, qxy[:, 1] - cy))
            L = float(dist[min(footprint_qubits, len(dist)) - 1])
            bursts.append(
                Burst(x=float(cx), y=float(cy), onset=float(o), length=max(L, 1e-6), tau=tau, p_depol=st)
            )
        jobs.append((str(c), str(p), str(ci), cfg, bursts, shots, chunk_shots, int(rng.integers(1 << 30))))
    from .datasets import pmap

    outs = pmap(_sens_strength, jobs, workers, progress, "sensitivity")
    for st, (stats, starts) in zip(strengths, outs):
        evs = [type("E", (), {"start": s_})() for s_ in starts]
        if not stats.get("flips"):
            raise SpecError(
                f"injection at p_depol {st} added no detection flips; the bursts never reached the data"
            )
        hit = sum(any(o - lead <= e.start <= o + tau for e in evs) for o in onsets)
        other = sum(not any(o - lead <= e.start <= o + tau for o in onsets) for e in evs)
        lo = 0.0 if hit == 0 else float(_beta.ppf(0.025, hit + 0.5, injections - hit + 0.5))
        hi = 1.0 if hit == injections else float(_beta.ppf(0.975, hit + 0.5, injections - hit + 0.5))
        rows.append(
            {
                "p_depol": st,
                "injected": injections,
                "recovered": hit,
                "rate": hit / injections,
                "rate_lo": lo,
                "rate_hi": hi,
                "other_events": other,
                "flips_added": stats["flips"],
                "shots_touched": stats["shots"],
            }
        )
    p50 = None
    for a, b in zip(rows, rows[1:]):
        if a["rate"] < 0.5 <= b["rate"]:
            p50 = a["p_depol"] + (0.5 - a["rate"]) * (b["p_depol"] - a["p_depol"]) / (b["rate"] - a["rate"])
            break
    if p50 is None and rows and rows[0]["rate"] >= 0.5:
        p50 = f"<= {rows[0]['p_depol']}"
    summary = {
        "device": device.name,
        "threshold": thr,
        "decay_rounds": tau,
        "footprint_qubits": footprint_qubits,
        "score": score,
        "matched_taus": list(taus),
        "window": window,
        "persist": persist,
        "shots_searched": shots,
        "strength_50pct": p50,
        "false_alarms_total": sum(r["other_events"] for r in rows),
    }
    notes = [
        "Injected bursts are first-order: their flips are sampled without the device's own noise and XORed "
        "on, which treats the two as independent.",
        "Every strength uses the same onsets and the same real shots, so strengths are compared on equal "
        "footing; a different stretch of data could differ.",
        "Recovery rates have 95% Jeffreys intervals; with 10 injections each is wide.",
        "Tune search settings on one acquisition and confirm them on another: a setting chosen to maximise "
        "recovery here is optimistic on this data.",
    ]
    out = Result(
        "sensitivity",
        _spec(
            "sensitivity",
            device,
            noise,
            {
                "events": events,
                "ideal": ideal,
                "cycle_time_us": cycle_time_us,
                "strengths": strengths,
                "injections": injections,
                "shots": shots,
                "footprint_qubits": footprint_qubits,
                "decay_time_s": decay_time_s,
                "window": window,
                "persist": persist,
                "neighbourhood": neighbourhood,
                "detector_cap": detector_cap,
                "threshold": threshold,
                "false_alarms": false_alarms,
                "target_rounds": target_rounds,
                "threshold_rounds": threshold_rounds,
                "null_shots": null_shots,
                "chunk_shots": chunk_shots,
                "score": score,
                "matched_taus": matched_taus,
            },
            seed,
        ),
        rows,
        summary,
        notes,
        f"Burst detection sensitivity on {p.name}",
    )
    out.seconds = time.time() - t0
    return out


def compare_decoders(
    device: Device,
    noise: NoiseModel,
    *,
    decoders: list | dict,
    cycle_time_us: float,
    pitch_mm: float,
    shots: int = 4000,
    positions: str | list = "centre",
    onset: float = 0.0,
    seed: int = 0,
    extra_noise: list | None = None,
) -> Result:
    """Several decoders on the same burst shots and the same quiet shots. `decoders`: built-in names ("D0",
    "F", "E"), or {name: description} where a description is {"builtin": ...}, {"import": "module:attr",
    "sees": "quiet" | "burst"}, or (from Python) a sinter-style decoder or a factory taking a
    DetectorErrorModel (see breakwater_qec.decoders). D0 and F are always included as references.

    Per decoder: failures with a burst (95% interval), failures without one, the paired difference from D0
    on the same shots (exact McNemar p), the share of the D0-to-F gap it closes, and decoding time per shot.
    Each row says what the decoder was shown; a decoder shown the burst is a reference, not deployable.
    extra_noise: noise plug-ins in the true circuit that decoders shown the quiet model are not told about."""
    import numpy as np
    from scipy.stats import binomtest

    from .burst_presets import to_burst
    from .decoders import builtin, resolve
    from .stim_burst import add_burst

    t0 = time.time()
    if device.circuit is None:
        raise SpecError("compare_decoders needs a Stim circuit (Device.from_stim or with_memory_circuit)")
    named = {d: d for d in decoders} if isinstance(decoders, (list, tuple)) else dict(decoders)
    try:
        decs = {"D0": builtin("D0"), "F": builtin("F")}
        decs.update({k: resolve(k, v) for k, v in named.items() if k not in ("D0", "F")})
    except (ValueError, ImportError, AttributeError) as e:
        raise SpecError(f"decoders: {e}") from e
    c = device.circuit
    from .noise_plugins import apply_all, describe

    try:
        truth = apply_all(c, extra_noise)
    except ValueError as e:
        raise SpecError(f"extra_noise: {e}") from e
    mmu = device.mm_per_unit(pitch_mm)
    xy = np.array([q[:2] for q in c.get_final_qubit_coordinates().values()], float)
    if positions == "centre":
        pts = [xy.mean(0).tolist()]
    elif positions == "grid":
        lo, hi = xy.min(0), xy.max(0)
        pts = [
            [float(a), float(b)] for a in np.linspace(lo[0], hi[0], 3) for b in np.linspace(lo[1], hi[1], 3)
        ]
    else:
        pts = [list(map(float, p)) for p in positions]

    prot_notes: list[str] = []

    def burst_at(x, y):
        b = to_burst(
            noise.physical,
            cycle_time_s=cycle_time_us * 1e-6,
            mm_per_unit=mmu,
            x=x,
            y=y,
            onset=onset,
            **dict(noise.strengths),
        )
        return _protect_burst(b, device, prot_notes)

    template = burst_at(*xy.mean(0).tolist())
    fixed = {k: d.build(c, None, template) for k, d in decs.items() if d.sees != "burst"}
    qd, qo = truth.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    fails: dict[str, list] = {k: [] for k in decs}
    secs = {k: 0.0 for k in decs}
    quiet = {}
    for k, dd in fixed.items():
        quiet[k] = int((dd.decode(qd) != qo).any(1).sum())
    for i, (x, y) in enumerate(pts):
        noisy = add_burst(truth, burst_at(x, y))
        det, obs = noisy.compile_detector_sampler(seed=seed + 1 + i).sample(shots, separate_observables=True)
        for k, d in decs.items():
            dd = fixed[k] if k in fixed else d.build(c, noisy, template)
            ts = time.perf_counter()
            pred = dd.decode(det)
            secs[k] += time.perf_counter() - ts
            fails[k].append((pred != obs).any(1))
    n = shots * len(pts)
    f = {k: np.concatenate(v) for k, v in fails.items()}
    k0, kF = int(f["D0"].sum()), int(f["F"].sum())
    rows: list[dict[str, Any]] = []
    for k, d in decs.items():
        kk = int(f[k].sum())
        flo, fhi = _beta_ci(kk, n)
        nb, nc = int((f["D0"] & ~f[k]).sum()), int((~f["D0"] & f[k]).sum())
        gap = (k0 - kk) / (k0 - kF) if k0 - kF > 0 else None
        rows.append(
            {
                "decoder": k,
                "sees": d.sees,
                "deployable": d.deployable,
                "failure": kk / n,
                "failure_lo": flo,
                "failure_hi": fhi,
                "quiet_failure": (quiet[k] / shots) if k in quiet else None,
                "minus_D0": (kk - k0) / n,
                "vs_D0_p": float(binomtest(nb, nb + nc).pvalue) if nb + nc else 1.0,
                "gap_closed": gap,
                "us_per_shot": 1e6 * secs[k] / n,
            }
        )
    summary = {
        "device": device.name,
        "noise": noise.name,
        "shots_per_position": shots,
        "positions": len(pts),
        "D0": k0 / n,
        "F": kF / n,
        "gap_resolved": k0 - kF > 0,
        "best_deployable": min((r for r in rows if r["deployable"]), key=lambda r: r["failure"])["decoder"],
    }
    notes = [
        "Every decoder decodes the same burst shots and the same quiet shots, so differences are paired.",
        "F is told the realised burst: a reference, not a bound and not deployable. gap_closed is the share of "
        "D0's excess over F a decoder removes; above 1 means it beats F.",
        "A decoder shown the quiet model must also do well on quiet shots: quiet_failure shows what it costs "
        "when there is no burst.",
        "Decoding times are wall-clock in this process, including any Python overhead of the plug-in.",
    ]
    notes += prot_notes
    if extra_noise:
        notes.append(
            f"Extra noise in the true circuit, not in the quiet model: {[describe(x) for x in extra_noise]}."
        )
    if (nn := noise.note()) is not None:
        notes.append(nn)
    spec_decs = {k: d.spec for k, d in decs.items() if k not in ("D0", "F")}
    if any("python_object" in v for v in spec_decs.values()):
        notes.append(
            "A decoder given as a Python object cannot be re-run from the experiment file; give it as "
            "{'import': 'module:attr'} to make the result reproducible."
        )
    out = Result(
        "compare_decoders",
        _spec(
            "compare_decoders",
            device,
            noise,
            {
                "decoders": spec_decs,
                "cycle_time_us": cycle_time_us,
                "pitch_mm": pitch_mm,
                "shots": shots,
                "positions": positions,
                "onset": onset or None,
                "extra_noise": [describe(x) for x in extra_noise] if extra_noise else None,
            },
            seed,
        ),
        rows,
        summary,
        notes,
        f"Decoders on {device.name} under {noise.name}",
    )
    out.seconds = time.time() - t0
    return out


def stress_test(
    device: Device,
    noise: NoiseModel | None = None,
    *,
    scenarios: dict,
    cycle_time_us: float = 1.0,
    pitch_mm: float = 1.15,
    shots: int = 4000,
    decoder: str | dict | None = None,
    max_multiplier: float | None = None,
    seed: int = 0,
) -> Result:
    """How much each scenario multiplies the logical failure rate of a decoder that was not told about it.
    scenarios: {name: [noise plug-in, ...]} or {name: {"plugins": [...], "burst": true}}, where "burst" adds
    the noise model's burst at the centre of the chip. The baseline is the circuit as given. Each row reports
    the failure rate (95% interval) and its multiple of the baseline (95% interval from both posteriors).
    With max_multiplier, a scenario passes when its multiple's upper bound is below it, fails when the lower
    bound is above it, and is unresolved otherwise. Needs Stim and PyMatching."""
    import numpy as np
    import pymatching

    from .burst_presets import to_burst
    from .noise_plugins import apply_all, describe
    from .stim_burst import add_burst

    t0 = time.time()
    if device.circuit is None:
        raise SpecError("stress_test needs a Stim circuit (Device.from_stim or with_memory_circuit)")
    if not scenarios:
        raise SpecError("stress_test needs at least one scenario")
    c = device.circuit
    if decoder is not None:
        from .decoders import resolve

        try:
            dobj = resolve("decoder", decoder)
        except (ValueError, ImportError, AttributeError) as e:
            raise SpecError(f"decoder: {e}") from e
        if dobj.sees == "burst":
            raise SpecError("decoder: a decoder shown the burst is not a fair subject for a stress test")
        dec = dobj.build(c, None, None)
        decode = dec.decode
    else:
        m = pymatching.Matching.from_detector_error_model(
            c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
        )

        def decode(det):
            return m.decode_batch(det)

    rng = np.random.default_rng(seed + 7)

    def run_circuit(circ, k):
        det, obs = circ.compile_detector_sampler(seed=seed + k).sample(shots, separate_observables=True)
        return int((decode(det) != obs).any(1).sum())

    base = run_circuit(c, 0)
    bdraw = rng.beta(base + 0.5, shots - base + 0.5, 20000)
    notes = [
        f"Decoder: {'D0 (matching on the circuit as given)' if decoder is None else decoder}, built from the "
        "circuit as given: it is not told about any scenario.",
        "Multiples compare independent samples; their intervals come from both Jeffreys posteriors.",
        "Leakage is modelled by its effect on detectors (heavy depolarisation of one qubit), since Stim has "
        "no leakage state.",
    ]
    rows = []
    spec_sc: dict = {}
    for k, (name, sc) in enumerate(scenarios.items(), start=1):
        plugins, burst = (
            (sc, False) if isinstance(sc, list) else (sc.get("plugins", []), bool(sc.get("burst")))
        )
        spec_sc[name] = {"plugins": [describe(x) for x in plugins], "burst": burst}
        try:
            circ = apply_all(c, plugins)
        except ValueError as e:
            raise SpecError(f"scenario {name}: {e}") from e
        if burst:
            if noise is None:
                raise SpecError(f"scenario {name} asks for a burst but no noise model was given")
            xy = np.array([q[:2] for q in c.get_final_qubit_coordinates().values()], float)
            b = to_burst(
                noise.physical,
                cycle_time_s=cycle_time_us * 1e-6,
                mm_per_unit=device.mm_per_unit(pitch_mm),
                x=float(xy.mean(0)[0]),
                y=float(xy.mean(0)[1]),
                onset=0.0,
                **dict(noise.strengths),
            )
            pn: list[str] = []
            circ = add_burst(circ, _protect_burst(b, device, pn))
            notes += [x for x in pn if x not in notes]
        kk = run_circuit(circ, k)
        lo, hi = _beta_ci(kk, shots)
        mult = rng.beta(kk + 0.5, shots - kk + 0.5, 20000) / bdraw
        mlo, mhi = float(np.quantile(mult, 0.025)), float(np.quantile(mult, 0.975))
        row = {
            "scenario": name,
            "failure": kk / shots,
            "failure_lo": lo,
            "failure_hi": hi,
            "multiplier": (kk / base) if base else None,
            "multiplier_lo": mlo,
            "multiplier_hi": mhi,
        }
        if max_multiplier is not None:
            row["verdict"] = (
                "pass" if mhi < max_multiplier else ("fail" if mlo > max_multiplier else "unresolved")
            )
        rows.append(row)
    blo, bhi = _beta_ci(base, shots)
    summary = {
        "device": device.name,
        "baseline_failure": base / shots,
        "baseline_ci95": [blo, bhi],
        "shots": shots,
        "worst": max(rows, key=lambda r: r["multiplier_lo"])["scenario"],
    }
    if max_multiplier is not None:
        summary["failed"] = [r["scenario"] for r in rows if r["verdict"] == "fail"]
        summary["unresolved"] = [r["scenario"] for r in rows if r["verdict"] == "unresolved"]
    if base == 0:
        notes.append(
            "No baseline failures: multiples are bounded by the baseline's interval; use more shots."
        )
    out = Result(
        "stress_test",
        _spec(
            "stress_test",
            device,
            noise,
            {
                "scenarios": spec_sc,
                "cycle_time_us": cycle_time_us,
                "pitch_mm": pitch_mm,
                "shots": shots,
                "decoder": decoder if not callable(decoder) else None,
                "max_multiplier": max_multiplier,
            },
            seed,
        ),
        rows,
        summary,
        notes,
        f"Stress test of {device.name}",
    )
    out.seconds = time.time() - t0
    return out


def diagnose_archive(
    *,
    root: str,
    cycle_time_us: float,
    include: list | None = None,
    limit: int | None = None,
    threshold: str | float = "auto",
    false_alarms: float = 0.05,
    detector_cap: float | None = 3.0,
    neighbourhood: float = 5.0,
    window: int = 50,
    persist: int = 3,
    score: str = "window",
    matched_taus: list | None = None,
    threshold_rounds: float = 2e7,
    threshold_events: str | None = None,
    null_shots: int = 4000,
    max_events: int = 1000,
    chunk_shots: int = 500,
    workers: int = 1,
    checkpoint: str | None = None,
    progress: bool = False,
    holdout: bool = False,
    calibrate: bool = False,
    calibration_reps: int = 6,
    seed: int = 0,
    _base: Path | None = None,
) -> Result:
    """Find and measure bursts across every experiment in an archive (datasets.archive: folders holding a
    circuit and its detection events, as in Google's Zenodo releases), pooled into one fit.

    The threshold is set once, for false_alarms expected false events over all the archive's rounds: the
    larger of a data threshold (from threshold_events, or the first experiment) and a simulated one (the
    first experiment's circuit). Experiments are searched in `workers` processes; with `checkpoint` (a
    folder), each finished experiment is saved there and a rerun with the same settings skips it. holdout
    splits experiments in two (by basis) and tests the fit of one half on the other; calibrate corrects the
    pooled decay time and footprint by simulation. result.noise_model() is the pooled (or calibrated) fit.
    Defaults are the settings that held up on Google's 2024 distance-29 data (window 50, cap 3)."""
    import numpy as np
    import stim

    from .burst_fit import (
        BurstEvent,
        DetectorGrid,
        FitConfig,
        calibrated_summary,
        data_threshold,
        null_threshold,
        summarize,
    )
    from .burst_fit import calibrate as _calibrate
    from .datasets import archive, cfg_key, count_shots, pmap, read_events, scan

    t0 = time.time()
    rp = Path(root) if Path(root).is_absolute() or _base is None else _base / root
    try:
        exps = archive(rp)
    except FileNotFoundError as err:
        raise SpecError(str(err)) from err
    if include:
        exps = [e for e in exps if any(str(k) in e.name for k in include)]
    if limit:
        exps = exps[:limit]
    if not exps:
        raise SpecError("no experiments left after include / limit")
    c0 = stim.Circuit.from_file(str(exps[0].circuit))
    g0 = DetectorGrid.from_circuit(c0)
    total = sum(count_shots(e.events, c0.num_detectors) for e in exps) * g0.rounds
    taus = tuple(float(t) for t in (matched_taus or ()))
    cfg = FitConfig(
        window=window,
        persist=persist,
        neighbourhood=neighbourhood,
        detector_cap=detector_cap,
        score=score,
        matched_taus=taus,
        context_after=3000,
    )
    thr: dict = {"target_rounds": total, "false_alarms": false_alarms}
    if threshold == "auto":
        tp = Path(threshold_events) if threshold_events else exps[0].events
        thr["data_from"] = str(tp if threshold_events else exps[0].name)
        thr["data"] = data_threshold(
            g0,
            read_events(tp, c0.num_detectors, chunk_shots),
            total,
            false_alarms,
            cfg,
            max_rounds=threshold_rounds,
        )["threshold"]
        thr["simulated"] = null_threshold(c0, total, false_alarms, null_shots, cfg)["threshold"]
        cfg.z_threshold = max(thr["data"], thr["simulated"])
    else:
        cfg.z_threshold = float(threshold)
    thr["used"] = cfg.z_threshold
    key = cfg_key(cfg)
    ck = Path(checkpoint) if checkpoint else None
    if ck:
        ck.mkdir(parents=True, exist_ok=True)

    def ck_path(e):
        return ck / (hashlib.sha256(e.name.encode()).hexdigest()[:16] + ".json") if ck else None

    results: dict = {}
    todo = []
    for e in exps:
        cp = ck_path(e)
        if cp is not None and cp.exists():
            d = json.loads(cp.read_text())
            if d.get("cfg") == key:
                results[e.name] = d["result"]
                continue
        todo.append(e)
    jobs = [(str(e.circuit), str(e.events), cfg, cycle_time_us * 1e-6, chunk_shots, max_events) for e in todo]
    for e, r in zip(todo, pmap(scan, jobs, workers, progress, "diagnose_archive")):
        results[e.name] = r
        cp = ck_path(e)
        if cp is not None:
            cp.write_text(json.dumps({"cfg": key, "name": e.name, "result": r}, default=_jsonable))
    all_ev, per = [], []
    for e in exps:
        r = results[e.name]
        for ev, cv in zip(r["events"], r["curves"]):
            all_ev.append((e.name, BurstEvent(**ev, curve=cv)))
        per.append(
            {
                "experiment": e.name,
                "basis": e.basis,
                "events": len(r["events"]),
                "rounds": r["rounds"],
                "shots": r["shots"],
                "stopped_early": r["stopped"],
                "seconds": r["seconds"],
            }
        )
    rounds = sum(r["rounds"] for r in results.values())
    shots = sum(r["shots"] for r in results.values())
    p0 = np.array(results[exps[0].name]["p0"]) if results[exps[0].name]["p0"] is not None else None
    pooled = summarize([ev for _, ev in all_ev], rounds, shots, g0, p0, cycle_time_us * 1e-6)
    rows = [
        {"experiment": name, **{k: v for k, v in asdict(ev).items() if k not in ("curve", "excess_share")}}
        for name, ev in all_ev
    ]
    by_basis: dict = {}
    for name, _ in all_ev:
        b = next((x.basis for x in exps if x.name == name), None) or "?"
        by_basis[b] = by_basis.get(b, 0) + 1
    summary = {
        "experiments": len(exps),
        "events": pooled["events"],
        "rounds": rounds,
        "rate_per_round": pooled["events_per_round"],
        "rate_ci95": pooled["events_per_round_ci95"],
        "tau_pooled_us": pooled.get("tau_pooled_us"),
        "affected_median": (pooled.get("affected_detectors") or {}).get("median"),
        "by_basis": by_basis,
        "stopped_early": [p_["experiment"] for p_ in per if p_["stopped_early"]],
        "threshold": thr,
        "resumed": len(exps) - len(todo),
    }
    sections: list[str] = []
    notes = [
        "Raw decay times and footprints are biased by the circuit; set calibrate to correct them.",
        "The fitted noise model (result.noise_model()) is marked 'fitted, not validated' until a holdout "
        "and an injection test (sensitivity) have passed.",
        "Events with a footprint of a few detectors are likelier to be leakage or TLS than bursts.",
    ]
    if threshold == "auto" and not threshold_events:
        notes.append(
            f"The data threshold came from {exps[0].name}, which is also searched; pass threshold_events "
            "(another acquisition on the same circuit) for an independent one."
        )
    if summary["stopped_early"]:
        notes.insert(
            0,
            f"{len(summary['stopped_early'])} experiments passed max_events and were stopped early: "
            "the search is probably finding something other than bursts there.",
        )
    fit_summary = {k: v for k, v in pooled.items() if k != "event_list"}
    fit_summary["validation"] = {"status": "fitted, not validated", "calibrated": False}
    if holdout:
        from . import burst_holdout as bh

        names = [e.name for e in exps]
        fit_i, test_i = bh.split(names, [e.basis or "" for e in exps], seed=seed)

        def half(ix):
            want = {names[i] for i in ix}
            return [ev for n_, ev in all_ev if n_ in want], sum(results[names[i]]["rounds"] for i in ix)

        fe, fr = half(fit_i)
        te, tr = half(test_i)
        if test_i:
            pred = bh.predict(fe, fr, seed=seed)
            res = bh.evaluate(pred, te, tr, fe, seed=seed + 1)
            summary["holdout"] = res["verdict"]
            fit_summary["validation"]["holdout"] = res["verdict"]
            sections += bh.to_markdown(pred, res, cycle_time_us=cycle_time_us).split("\n")
    files = {"fit.json": "", "per_experiment.json": json.dumps(per, indent=1, default=_jsonable)}
    if calibrate and pooled["events"] >= 2:
        cal = _calibrate(pooled, c0, reps=calibration_reps, max_events=50)
        cs = calibrated_summary(pooled, cal)
        fit_summary = {
            **{k: v for k, v in cs.items() if k != "event_list"},
            "validation": {**cs.get("validation", {}), "holdout": fit_summary["validation"].get("holdout")},
        }
        files["calibration.json"] = json.dumps(cal, indent=1, default=_jsonable)
        summary["calibrated_tau_rounds"] = (cal.get("tau_rounds") or {}).get("corrected")
    elif calibrate:
        notes.append("Not calibrated: calibration needs at least two events.")
    files["fit.json"] = json.dumps(fit_summary, indent=1, default=_jsonable)
    out = Result(
        "diagnose_archive",
        _spec(
            "diagnose_archive",
            None,
            None,
            {
                "root": root,
                "cycle_time_us": cycle_time_us,
                "include": include,
                "limit": limit,
                "threshold": threshold,
                "false_alarms": false_alarms,
                "detector_cap": detector_cap,
                "neighbourhood": neighbourhood,
                "window": window,
                "persist": persist,
                "score": score,
                "matched_taus": matched_taus,
                "threshold_rounds": threshold_rounds,
                "threshold_events": threshold_events,
                "null_shots": null_shots,
                "max_events": max_events,
                "chunk_shots": chunk_shots,
                "holdout": holdout or None,
                "calibrate": calibrate or None,
                "calibration_reps": calibration_reps,
            },
            seed,
        ),
        rows,
        summary,
        notes,
        f"Bursts across {rp.name}",
        sections,
        files=files,
        artifacts={"fit": fit_summary, "cycle_time_us": cycle_time_us, "name": f"fit_{rp.name}"},
    )
    out.seconds = time.time() - t0
    return out


def streaming_benchmark(
    device: Device,
    noise: NoiseModel | None = None,
    *,
    events: str,
    ideal: str,
    cycle_time_us: float,
    shots: int = 500,
    injections: int = 4,
    strength: float = 0.2,
    footprint_qubits: int = 30,
    decay_time_s: float | None = None,
    window: int = 50,
    persist: int = 3,
    neighbourhood: float = 5.0,
    detector_cap: float | None = 3.0,
    score: str = "window",
    matched_taus: list | None = None,
    threshold: str | float = "auto",
    false_alarms: float = 0.05,
    target_rounds: float | None = None,
    threshold_rounds: float = 2e7,
    null_shots: int = 4000,
    chunk_shots: int = 500,
    seed: int = 3,
) -> Result:
    """The live burst detector (burst_fit.StreamingBurstDetector) on recorded shots with injected bursts,
    one round at a time: time per round (median, 99th percentile, worst), how many rounds after each burst's
    onset it first fires (or a miss), and how many separate false-alarm episodes it raises away from the
    bursts. Times are for Breakwater's Python reference detector on this machine; a compiled detector does
    the same per-round arithmetic (a few additions per detector) much faster, so read them as an upper bound
    on cost and the delays as the algorithm's. Needs Stim."""
    import numpy as np
    import stim

    from .burst_fit import (
        BurstFinder,
        DetectorGrid,
        FitConfig,
        StreamingBurstDetector,
        data_threshold,
        inject_stream,
        null_threshold,
    )
    from .datasets import count_shots, read_events
    from .stim_burst import Burst

    t0 = time.time()
    if device.circuit is None:
        raise SpecError("streaming_benchmark needs the Stim circuit that produced the events")
    tau_s = (
        decay_time_s
        if decay_time_s is not None
        else (noise.physical.decay_time_s if noise is not None else None)
    )
    if not tau_s:
        raise SpecError("streaming_benchmark needs a decay time: decay_time_s, or a noise model with one")
    c = device.circuit
    p = _path(events, device.base, "options.events")
    ci = stim.Circuit.from_file(str(_path(ideal, device.base, "options.ideal")))
    g = DetectorGrid.from_circuit(c)
    R = g.rounds
    n_file = count_shots(p, c.num_detectors)
    tau = tau_s / (cycle_time_us * 1e-6)
    taus = tuple(float(t) for t in (matched_taus or ([tau] if score == "matched" else [])))
    cfg = FitConfig(
        window=window,
        persist=persist,
        neighbourhood=neighbourhood,
        detector_cap=detector_cap,
        score=score,
        matched_taus=taus,
    )
    target = target_rounds or n_file * R
    thr: dict = {"target_rounds": target, "false_alarms": false_alarms}
    if threshold == "auto":
        thr["data"] = data_threshold(
            g,
            read_events(p, c.num_detectors, chunk_shots),
            target,
            false_alarms,
            cfg,
            max_rounds=threshold_rounds,
        )["threshold"]
        thr["simulated"] = null_threshold(c, target, false_alarms, null_shots, cfg)["threshold"]
        cfg.z_threshold = max(thr["data"], thr["simulated"])
    else:
        cfg.z_threshold = float(threshold)
    thr["used"] = cfg.z_threshold
    # calibrate on shots after the benchmark stretch where possible, so the stretch is not its own calibration
    f = BurstFinder(g, cfg)
    cal = []
    seen = 0
    for ch in read_events(p, c.num_detectors, chunk_shots):
        if seen + len(ch) > shots:
            cal.append(ch[max(0, shots - seen) :])
        seen += len(ch)
        if sum(len(x) for x in cal) >= cfg.calibration_shots:
            break
    calib = np.vstack(cal) if cal and sum(len(x) for x in cal) >= 50 else None
    if calib is None:
        calib = np.vstack(list(read_events(p, c.num_detectors, chunk_shots)))[: cfg.calibration_shots]
        thr["calibration"] = "the benchmark's own shots (the file has no others)"
    f.calibrate(calib)
    rng = np.random.default_rng(seed)
    gap = shots // (injections + 1)
    if gap * R < 3 * tau:
        raise SpecError(
            f"{injections} injections in {shots} shots leaves {gap * R} rounds between bursts, under three "
            f"decay times: use more shots or fewer injections"
        )
    onsets = [int(gap * (k + 1) * R + rng.integers(R)) for k in range(injections)]
    qxy = np.array([q[:2] for q in ci.get_final_qubit_coordinates().values()], float)
    bursts = []
    for o in onsets:
        cx, cy = g.xy[int(rng.integers(len(g.xy)))]
        dist = np.sort(np.hypot(qxy[:, 0] - cx, qxy[:, 1] - cy))
        bursts.append(
            Burst(
                x=float(cx),
                y=float(cy),
                onset=float(o),
                length=float(dist[min(footprint_qubits, len(dist)) - 1]),
                tau=tau,
                p_depol=strength,
            )
        )

    def stretch():
        seen = 0
        for ch in read_events(p, c.num_detectors, chunk_shots):
            if seen >= shots:
                return
            ch = ch[: shots - seen]
            seen += len(ch)
            yield ch

    det = StreamingBurstDetector(f)
    times: list[float] = []
    fires: list[int] = []
    t_round = 0
    for ch in inject_stream(stretch(), ci, bursts, seed=int(rng.integers(1 << 30))):
        x = f._grid(ch).reshape(-1, len(g.xy))
        for row in x:
            ts = time.perf_counter_ns()
            fired = det.push(row)
            times.append((time.perf_counter_ns() - ts) / 1e3)
            if fired:
                fires.append(t_round)
            t_round += 1
    fa = np.array(fires, int)
    rows = []
    for o in onsets:
        hit = fa[(fa >= o) & (fa <= o + 3 * tau)]
        rows.append(
            {
                "onset": o,
                "detected": bool(len(hit)),
                "delay_rounds": int(hit[0] - o) if len(hit) else None,
                "delay_us": (hit[0] - o) * cycle_time_us if len(hit) else None,
            }
        )
    away = [t for t in fires if not any(o - window * persist <= t <= o + 3 * tau for o in onsets)]
    episodes = sum(1 for k, t in enumerate(away) if k == 0 or t - away[k - 1] > window)
    tt = np.array(times)
    delays = [r["delay_rounds"] for r in rows if r["delay_rounds"] is not None]
    summary = {
        "rounds": t_round,
        "us_per_round_median": float(np.median(tt)),
        "us_per_round_p99": float(np.percentile(tt, 99)),
        "us_per_round_max": float(tt.max()),
        "cycle_time_us": cycle_time_us,
        "keeps_up": bool(np.percentile(tt, 99) < cycle_time_us),
        "detected": sum(1 for r in rows if r["detected"]),
        "injected": injections,
        "median_delay_rounds": float(np.median(delays)) if delays else None,
        "false_alarm_episodes": episodes,
        "threshold": thr,
        "score": score,
        "strength": strength,
    }
    notes = [
        "Times are for the Python reference detector, one call per round, including Python overhead; a compiled "
        "detector runs the same per-round arithmetic far faster. keeps_up compares the 99th percentile with one "
        "cycle.",
        "Delay is from the injected onset to the first round the detector fires; a window score needs about "
        "persist x window rounds of evidence, a matched score about one decay time at the threshold.",
        "False-alarm episodes are runs of firing away from the injected bursts, separated by more than a window.",
        "Calibration uses shots after the benchmark stretch when the file has them.",
    ]
    out = Result(
        "streaming_benchmark",
        _spec(
            "streaming_benchmark",
            device,
            noise,
            {
                "events": events,
                "ideal": ideal,
                "cycle_time_us": cycle_time_us,
                "shots": shots,
                "injections": injections,
                "strength": strength,
                "footprint_qubits": footprint_qubits,
                "decay_time_s": decay_time_s,
                "window": window,
                "persist": persist,
                "neighbourhood": neighbourhood,
                "detector_cap": detector_cap,
                "score": score,
                "matched_taus": matched_taus,
                "threshold": threshold,
                "false_alarms": false_alarms,
                "target_rounds": target_rounds,
                "threshold_rounds": threshold_rounds,
                "null_shots": null_shots,
                "chunk_shots": chunk_shots,
            },
            seed,
        ),
        rows,
        summary,
        notes,
        f"Live detection on {p.name}",
    )
    out.seconds = time.time() - t0
    return out


TASKS: dict[str, tuple[Callable, str, str]] = {
    # name: (function, device: required/none, noise: required/optional/none)
    "exposure": (exposure, "required", "optional"),
    "reliability": (reliability, "none", "optional"),
    "plan": (plan, "none", "none"),
    "burst_failure": (burst_failure, "required", "required"),
    "diagnose": (diagnose, "required", "none"),
    "optimize": (optimize, "required", "optional"),
    "decide": (decide, "none", "none"),
    "compare_decoders": (compare_decoders, "required", "required"),
    "stress_test": (stress_test, "required", "optional"),
    "diagnose_archive": (diagnose_archive, "none", "none"),
    "streaming_benchmark": (streaming_benchmark, "required", "optional"),
    "sensitivity": (sensitivity, "required", "optional"),
}


# ----------------------------------------------------------------------------------------------------------
# Experiment files
# ----------------------------------------------------------------------------------------------------------
def load(spec: str | Path | dict) -> tuple[dict, Path | None]:
    """Read an experiment description (JSON, or YAML if PyYAML is installed) and check its shape."""
    base = None
    if isinstance(spec, (str, Path)):
        p = Path(spec)
        text = p.read_text()
        base = p.resolve().parent
        if p.suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:
                raise SpecError(
                    "YAML experiment files need PyYAML (pip install pyyaml); JSON needs nothing"
                ) from e
            spec = yaml.safe_load(text)
        else:
            spec = json.loads(text)
    if not isinstance(spec, dict):
        raise SpecError("an experiment description is a JSON object")
    _keys(
        spec,
        {"format", "task", "device", "noise", "options", "seed", "name", "description", "external"},
        "experiment",
    )
    if spec.get("format", FORMAT) != FORMAT:
        raise SpecError(f"unknown format {spec.get('format')!r}; this version reads {FORMAT}")
    task = spec.get("task")
    if task not in TASKS:
        raise SpecError(f"task must be one of {', '.join(TASKS)}; got {task!r}")
    fn, dev, noi = TASKS[task]
    if dev == "required" and "device" not in spec:
        hint = (
            "a code layout: surface_code, layout or layout_json"
            if task in ("exposure", "optimize")
            else "a Stim circuit with qubit and detector coordinates: stim or stim_text"
        )
        raise SpecError(f"{task} needs a device, {hint}")
    if dev == "none" and "device" in spec:
        raise SpecError(f"{task} takes no device")
    if noi == "required" and "noise" not in spec:
        raise SpecError(f"{task} needs a noise model (preset, fit or custom)")
    if noi == "none" and "noise" in spec:
        raise SpecError(f"{task} takes no noise model")
    params = _options(fn)
    opts = dict(spec.get("options", {}))
    if "seed" in spec:
        if "seed" not in params:
            raise SpecError(f"{task} takes no seed")
        opts["seed"] = spec["seed"]
    bad = set(opts) - set(params)
    if bad:
        raise SpecError(f"{task}: unknown options {sorted(bad)}; it takes {', '.join(params)}")
    unfilled = [k for k, v in opts.items() if v == "REQUIRED"]
    if unfilled:
        raise SpecError(f"{task}: fill in {unfilled} (the template marks them REQUIRED)")
    missing = [k for k, v in params.items() if v is inspect.Parameter.empty and k not in opts]
    if missing:
        raise SpecError(f"{task}: missing options {missing}. {_first_line(fn)}")
    return spec, base


def resolve_external(name: str, ref: dict, base: Path | None) -> Path:
    """Find an external data file by name: in each folder of BREAKWATER_DATA (os.pathsep-separated), then
    the bundle folder and its data/ subfolder, then the recorded original path. The size and SHA-256 must
    match the record, so a different file with the same name is refused."""
    import os

    dirs = [Path(d) for d in os.environ.get("BREAKWATER_DATA", "").split(os.pathsep) if d]
    if base is not None:
        dirs += [base, base / "data"]
    cands = [d / name for d in dirs]
    if ref.get("hint"):
        cands.append(Path(ref["hint"]))
    for c in cands:
        if c.is_file() and c.stat().st_size == ref["bytes"]:
            if _sha(c) != ref["sha256"]:
                raise SpecError(f"external file {c} has the right name and size but a different SHA-256")
            return c
    raise SpecError(
        f"external file {name} ({ref['bytes']} bytes) not found; put it in a folder listed in "
        f"BREAKWATER_DATA or beside the bundle. Looked in: {', '.join(str(c) for c in cands)}"
    )


def run(spec: str | Path | dict, base: str | Path | None = None) -> Result:
    """Run an experiment description; the same code path as calling the task function directly."""
    spec, b = load(spec)
    base = Path(base) if base is not None else b
    externals = spec.get("external", {})
    original = json.loads(json.dumps(spec))
    if externals:
        for sect in ("device", "noise", "options"):
            for k, v in list(spec.get(sect, {}).items()):
                if isinstance(v, str) and v.startswith("external:"):
                    name = v.split(":", 1)[1]
                    if name not in externals:
                        raise SpecError(
                            f"{sect}.{k} refers to {v} but the experiment has no external record of it"
                        )
                    spec[sect][k] = str(resolve_external(name, externals[name], base))
    fn, dev, noi = TASKS[spec["task"]]
    args: list[Any] = []
    if dev == "required":
        args.append(Device.from_spec(spec["device"], base))
    if noi != "none":
        args.append(NoiseModel.from_spec(spec["noise"], base) if "noise" in spec else None)
    opts = dict(spec.get("options", {}))
    if "seed" in spec:
        opts["seed"] = spec["seed"]
    if "_base" in inspect.signature(fn).parameters:
        opts["_base"] = base
    r = fn(*args, **opts)
    r.base = base
    if externals:
        for sect in ("device", "noise", "options"):
            for k, v in original.get(sect, {}).items():
                if isinstance(v, str) and v.startswith("external:") and sect in r.spec:
                    r.spec[sect][k] = v
        r.spec["external"] = externals
    for k in ("name", "description"):
        if k in spec:
            r.spec[k] = spec[k]
    return r


def template(task: str) -> dict:
    """A starting experiment description for `task`, with every option at its default."""
    if task not in TASKS:
        raise SpecError(f"task must be one of {', '.join(TASKS)}")
    fn, dev, noi = TASKS[task]
    s: dict = {"format": FORMAT, "task": task, "description": _first_line(fn)}
    if dev == "required":
        s["device"] = {"surface_code": 5} if task in ("exposure", "optimize") else {"stim": "circuit.stim"}
    if noi != "none":
        s["noise"] = {"preset": "sycamore_2022"}
    s["options"] = {
        k: ("REQUIRED" if v is inspect.Parameter.empty else v) for k, v in _options(fn).items() if k != "seed"
    }
    if "seed" in _options(fn):
        s["seed"] = 0
    return s


def _options(fn) -> dict:
    return {
        n: p.default
        for n, p in inspect.signature(fn).parameters.items()
        if p.kind is p.KEYWORD_ONLY and not n.startswith("_")
    }


def _first_line(fn) -> str:
    return (fn.__doc__ or "").strip().split("\n\n")[0].replace("\n", " ")


def _keys(d: dict, allowed: set, where: str) -> None:
    bad = set(d) - set(allowed)
    if bad:
        raise SpecError(f"{where}: unknown keys {sorted(bad)}; allowed: {', '.join(sorted(allowed))}")


def _path(p, base: Path | None, where: str) -> Path:
    q = Path(p)
    if not q.is_absolute() and base is not None:
        q = base / q
    if not q.exists():
        raise SpecError(f"{where}: file not found: {q}")
    return q


# ----------------------------------------------------------------------------------------------------------
# Bundles
# ----------------------------------------------------------------------------------------------------------
COPY_LIMIT = 200 * 2**20  # input files larger than this are referenced by path and hash, not copied


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _bundle_inputs(spec: dict, out: Path, base: Path | None) -> tuple[dict, list[dict]]:
    """Copy input files into out/inputs/ and point the description at the copies. Large files (event
    records) stay where they are and are recorded by absolute path, size and hash."""
    refs = []
    targets = [("device", "stim"), ("device", "layout"), ("noise", "fit"), ("options", "events")]
    base = base or Path.cwd()
    for sect, key in targets:
        v = spec.get(sect, {}).get(key)
        if not isinstance(v, str) or v.startswith("external:"):
            continue
        src = Path(v) if Path(v).is_absolute() else base / v
        if not src.exists():
            continue
        entry = {
            "field": f"{sect}.{key}",
            "source": str(src.resolve()),
            "bytes": src.stat().st_size,
            "sha256": _sha(src),
        }
        if src.stat().st_size <= COPY_LIMIT:
            (out / "inputs").mkdir(exist_ok=True)
            dst = out / "inputs" / src.name
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            spec[sect][key] = f"inputs/{src.name}"
            entry["copied_to"] = spec[sect][key]
        else:
            spec[sect][key] = f"external:{src.name}"
            spec.setdefault("external", {})[src.name] = {
                "bytes": entry["bytes"],
                "sha256": entry["sha256"],
                "hint": entry["source"],
            }
            entry["note"] = (
                "not copied (large): referenced by name and hash; found again through "
                "BREAKWATER_DATA, the bundle folder or its original path"
            )
        refs.append(entry)
    return spec, refs


def _provenance(r: Result, inputs: list[dict]) -> dict:
    from . import __version__
    from .certify import _commit

    versions: dict[str, str | None] = {"breakwater_qec": __version__, "python": platform.python_version()}
    for mod in ("numpy", "scipy", "stim", "pymatching"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None
    return {
        "task": r.task,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": r.seconds,
        "seed": r.spec.get("seed"),
        "versions": versions,
        "commit": _commit(),
        "platform": platform.platform(),
        "inputs": inputs,
    }


def rerun_bundle(folder: Path) -> dict:
    """Re-run a bundle's experiment.json; used by `breakwater check DIR --recompute`."""
    return run(folder / "experiment.json", base=folder).payload()


# ----------------------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------------------
def _no_plot(r: Result, ax) -> None:
    ax.text(0.5, 0.5, f"no figure for {r.task}", ha="center", va="center")
    ax.set_axis_off()


def _plot_exposure(r: Result, ax) -> None:
    x = [row["radius_mm"] for row in r.rows]
    ax.plot(x, [row["uncorrectable_share"] for row in r.rows], "o-")
    ax.set_xlabel("burst radius (mm)")
    ax.set_ylabel("share of impacts uncorrectable")
    ax.set_title(r.summary.get("device", ""))


def _plot_reliability(r: Result, ax) -> None:
    names = [row["design"] for row in r.rows]
    p = [row["p_success"] for row in r.rows]
    err = [
        [pi - row["p_success_lo"] for pi, row in zip(p, r.rows)],
        [row["p_success_hi"] - pi for pi, row in zip(p, r.rows)],
    ]
    ax.bar(names, p, yerr=err, capsize=4)
    ax.set_ylabel("P(success)")
    ax.set_ylim(0, 1)


def _plot_burst_failure(r: Result, ax) -> None:
    i = range(len(r.rows))
    ax.bar([k - 0.2 for k in i], [row["D0"] for row in r.rows], 0.4, label="decoded as quiet (D0)")
    ax.bar([k + 0.2 for k in i], [row["F"] for row in r.rows], 0.4, label="knowing the burst (F)")
    ax.axhline(r.rows[0]["quiet"], color="k", lw=0.8, ls="--", label="no burst")
    ax.set_xlabel("burst position")
    ax.set_ylabel("logical failure per shot")
    ax.legend(fontsize=8)


def _plot_plan(r: Result, ax) -> None:
    if r.summary.get("question") != "holdout":
        return _no_plot(r, ax)
    ax.plot([row["per_half"] for row in r.rows], [row["power"] for row in r.rows], "o-")
    ax.set_xlabel("bursts per half")
    ax.set_ylabel("power")


def _plot_decide(r: Result, ax) -> None:
    names = [row["candidate"] for row in r.rows]
    x = range(len(names))
    ax.bar([k - 0.2 for k in x], [row["expected"] for row in r.rows], 0.4, label="expected")
    ax.bar([k + 0.2 for k in x], [row["worst"] for row in r.rows], 0.4, label="worst case")
    ax.set_xticks(list(x), names)
    ax.set_ylabel(r.summary.get("unit", "loss"))
    ax.legend(fontsize=8)


def _plot_sensitivity(r: Result, ax) -> None:
    p = [row["p_depol"] for row in r.rows]
    y = [row["rate"] for row in r.rows]
    ax.errorbar(
        p,
        y,
        yerr=[
            [yi - row["rate_lo"] for yi, row in zip(y, r.rows)],
            [row["rate_hi"] - yi for yi, row in zip(y, r.rows)],
        ],
        fmt="o-",
        capsize=3,
    )
    ax.set_xlabel("burst strength (peak p_depol)")
    ax.set_ylabel("share of injected bursts found")
    ax.set_ylim(0, 1.05)


PLOTS: dict[str, Callable] = {
    "exposure": _plot_exposure,
    "reliability": _plot_reliability,
    "burst_failure": _plot_burst_failure,
    "plan": _plot_plan,
    "decide": _plot_decide,
    "sensitivity": _plot_sensitivity,
}
