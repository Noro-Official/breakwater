"""Evidence certificates: a hash-linked record of a result and everything it was computed from.

A certificate lists every file under a result folder with its SHA-256, links them in a hash chain (each link
hashes the previous link, the file's path and the file's hash, in path order), and records the frozen protocol
the result was analysed under, the software version and commit, and a digest of the analysis output. Anyone
holding the folder can then check, with one command, that

1. no input or output file was added, removed or changed since certification (file hashes and chain root);
2. the protocol is byte-identical to the one frozen in this package (protocol hash);
3. re-running the analysis on the inputs gives the recorded result (result digest; `--recompute`). Bootstrap
   intervals depend on numpy's random samplers, which numpy does not keep identical across versions. When the
   digest differs, the check passes only if every point estimate is identical and every interval bound has
   moved by at most 5% of its interval's width; it then reports the reproduction as not exact, with the numpy versions and the
   largest difference.

Floating-point output is rounded to 10 significant digits before hashing, so the check survives platform
differences in the last bits. The certificate does not prove the simulations were run honestly; it proves the
published result follows from the published inputs under the published protocol.

    breakwater certify FOLDER --kind open_model            # writes FOLDER/certificate.json
    breakwater check FOLDER [--recompute]
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

CERT_NAME = "certificate.json"
INTERVAL_TOLERANCE = 0.05  # share of the interval's width a bound may move when numpy's samplers change
FORMAT = "breakwater-certificate/1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _round(x: Any) -> Any:
    if hasattr(x, "tolist") and not isinstance(x, (list, tuple, dict)):
        x = x.tolist()
    if isinstance(x, (int, float)) and not isinstance(x, bool):  # 3 and 3.0 hash alike (JSON writers differ)
        return float(f"{x:.10g}")
    if isinstance(x, dict):
        return {str(k): _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def digest(obj: Any) -> str:
    """SHA-256 of canonical JSON (sorted keys, floats to 10 significant digits)."""
    text = json.dumps(_round(obj), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _numpy_version() -> str | None:
    try:
        import numpy

        return numpy.__version__
    except ImportError:
        return None


def compare_results(a: Any, b: Any, path: str = "") -> dict:
    """Numbers that differ between two analysis outputs (after the digest's rounding), split into interval
    bounds (any key containing 'ci') and everything else. An interval bound's difference is measured as a
    share of the interval's width (bootstrap bounds wobble on that scale); other numbers relative to their
    size."""
    diffs: list[tuple[str, float]] = []
    other: list[str] = []

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in set(x) | set(y):
                if k not in x or k not in y:
                    other.append(f"{p}/{k}")
                else:
                    walk(x[k], y[k], f"{p}/{k}")
        elif (
            isinstance(x, list)
            and isinstance(y, list)
            and "ci" in p.lower()
            and len(x) == len(y) == 2
            and all(isinstance(t, (int, float)) for t in x + y)
        ):
            # an interval: each bound's shift as a share of the interval's width
            w = max(abs(x[1] - x[0]), abs(y[1] - y[0]), 1e-300)
            for i in (0, 1):
                if _round(float(x[i])) != _round(float(y[i])):
                    diffs.append((f"{p}[{i}]", abs(x[i] - y[i]) / w))
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                other.append(p)
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{p}[{i}]")
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if _round(float(x)) != _round(float(y)):
                diffs.append((p, abs(x - y) / max(abs(x), abs(y), 1e-300)))
        elif _round(x) != _round(y):
            other.append(p)

    walk(_round(a), _round(b), path)
    ci = [d for d in diffs if "ci" in d[0].lower()]
    pt = [d for d in diffs if "ci" not in d[0].lower()]
    return {
        "interval_bounds_differing": len(ci),
        "max_rel_interval": max((d[1] for d in ci), default=0.0),
        "point_values_differing": len(pt),
        "max_rel_point": max((d[1] for d in pt), default=0.0),
        "other_differences": other[:20],
        "examples": [d[0] for d in sorted(ci + pt, key=lambda d: -d[1])[:5]],
    }


def _files(folder: Path, exclude: tuple[str, ...]) -> list[Path]:
    return sorted(
        (p for p in folder.rglob("*") if p.is_file() and p.relative_to(folder).as_posix() not in exclude),
        key=lambda p: p.relative_to(folder).as_posix(),
    )


def chain(entries: list[dict]) -> str:
    link = hashlib.sha256(FORMAT.encode()).hexdigest()
    for e in entries:
        link = hashlib.sha256(f"{link}\n{e['path']}\n{e['sha256']}".encode()).hexdigest()
    return link


def _protocol_hash(name: str) -> str:
    """Hash of a frozen protocol. They ship with breakwater-pacer, which the "m3" kind needs."""
    return hashlib.sha256(
        resources.files("breakwater_pacer.protocols").joinpath(name).read_bytes()
    ).hexdigest()


def _commit() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=Path(__file__).parent,
            ).stdout.strip()
            or None
        )
    except Exception:
        return None


# --- analyses a certificate can re-run ---------------------------------------------------------------------


def _open_model(folder: Path) -> dict:
    """A run folder of the open-model workflow: one sub-folder per configuration."""
    from .open_model import study

    return {
        p.name: study.analyze(p)
        for p in sorted(folder.iterdir())
        if p.is_dir() and (p / "config.json").exists()
    }


def _m3(folder: Path) -> dict:
    """The campaign state folder (campaigns/state/m3 on the results branch)."""
    from breakwater_pacer import campaigns, m3_analysis

    d = campaigns.folder(folder, "m3", "m3", False)
    return m3_analysis.analyze(
        campaigns.M3, campaigns.events_path(folder, "m3", False), d / "quiet.json", d / "blocks"
    )


def _m3_scope(folder: Path) -> tuple[str, ...]:
    from breakwater_pacer import campaigns

    ev = campaigns.events_path(folder, "m3", False).relative_to(folder).as_posix()
    return (ev, "m3/m3/")


def _experiment(folder: Path) -> dict:
    from .api import rerun_bundle

    return rerun_bundle(folder)


KINDS: dict[str, tuple[Callable[[Path], dict], str | None, str, Callable[[Path], tuple[str, ...]] | None]] = {
    # kind: (analysis, frozen protocol file, result file, which files the certificate covers (None: all))
    "open_model": (_open_model, None, "summary.json", None),
    "m3": (_m3, "m3_chain3_d9.json", "m3/m3/result.json", _m3_scope),
    "experiment": (_experiment, None, "result.json", None),
}


def _scoped(folder: Path, kind: str) -> list[Path]:
    scope = KINDS[kind][3]
    files = _files(folder, (CERT_NAME,))
    if scope is None:
        return files
    pre = scope(folder)
    return [
        p
        for p in files
        if any(
            p.relative_to(folder).as_posix() == s
            or (s.endswith("/") and p.relative_to(folder).as_posix().startswith(s))
            for s in pre
        )
    ]


def certify(folder: str | Path, kind: str, recompute: bool = True) -> dict:
    folder = Path(folder)
    analysis, protocol, result_file, _ = KINDS[kind]
    rf = folder / result_file
    result = analysis(folder) if recompute or not rf.exists() else json.loads(rf.read_text())
    if not rf.exists():
        rf.write_text(json.dumps(result, indent=1, default=float))
    entries = [
        {"path": p.relative_to(folder).as_posix(), "sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in _scoped(folder, kind)
    ]
    from . import __version__

    cert = {
        "format": FORMAT,
        "kind": kind,
        "software": {"breakwater_qec": __version__, "commit": _commit(), "numpy": _numpy_version()},
        "protocol": None if protocol is None else {"file": protocol, "sha256": _protocol_hash(protocol)},
        "files": entries,
        "chain_root": chain(entries),
        "result_file": result_file,
        "result_digest": digest(result),
    }
    cert["certificate_digest"] = digest({k: v for k, v in cert.items() if k != "certificate_digest"})
    (folder / CERT_NAME).write_text(json.dumps(cert, indent=1))
    return cert


def verify(folder: str | Path, recompute: bool = False) -> dict:
    """Return {'valid': bool, 'checks': [...], 'problems': [...]}."""
    folder = Path(folder)
    cert = json.loads((folder / CERT_NAME).read_text())
    problems: list[str] = []
    checks: list[str] = []
    if cert.get("format") != FORMAT:
        problems.append(f"unknown format {cert.get('format')!r}")
    if digest({k: v for k, v in cert.items() if k != "certificate_digest"}) != cert.get("certificate_digest"):
        problems.append("certificate was edited after it was written (certificate digest mismatch)")
    recorded = {e["path"]: e["sha256"] for e in cert["files"]}
    present = {p.relative_to(folder).as_posix(): p for p in _scoped(folder, cert["kind"])}
    for path in sorted(set(recorded) - set(present)):
        problems.append(f"missing file: {path}")
    for path in sorted(set(present) - set(recorded)):
        problems.append(f"file not in certificate: {path}")
    for path in sorted(set(recorded) & set(present)):
        if sha256_file(present[path]) != recorded[path]:
            problems.append(f"changed file: {path}")
    if chain(cert["files"]) != cert["chain_root"]:
        problems.append("hash chain does not match the file list")
    checks.append(f"{len(recorded)} files hashed and chained")
    if cert["protocol"]:
        if _protocol_hash(cert["protocol"]["file"]) != cert["protocol"]["sha256"]:
            problems.append(
                f"protocol {cert['protocol']['file']} differs from the frozen copy in this package"
            )
        checks.append(f"protocol {cert['protocol']['file']} matches the frozen copy")
    rf = folder / cert["result_file"]
    if rf.exists() and digest(json.loads(rf.read_text())) != cert["result_digest"]:
        problems.append(f"{cert['result_file']} does not match the certified result")
    reproduction: dict | None = None
    if recompute:
        new = KINDS[cert["kind"]][0](folder)
        if digest(new) == cert["result_digest"]:
            reproduction = {"exact": True}
            checks.append("analysis re-run from the inputs: identical")
        elif rf.exists() and digest(json.loads(rf.read_text())) == cert["result_digest"]:
            # Resampling streams (numpy's binomial and multinomial samplers) may change between numpy versions,
            # moving bootstrap interval bounds slightly. Point estimates must still agree exactly.
            c = compare_results(json.loads(rf.read_text()), json.loads(json.dumps(new, default=float)))
            then, now = cert["software"].get("numpy"), _numpy_version()
            reproduction = {"exact": False, "numpy_certified": then, "numpy_now": now, **c}
            ok = (
                c["point_values_differing"] == 0
                and not c["other_differences"]
                and c["max_rel_interval"] <= INTERVAL_TOLERANCE
            )
            if ok:
                checks.append(
                    f"analysis re-run from the inputs: point estimates identical, interval bounds within "
                    f"{c['max_rel_interval']:.1%} of their widths (numpy {then or 'unrecorded'} at "
                    f"certification, {now} now)"
                )
            else:
                problems.append(
                    "re-running the analysis gives a different result"
                    + (
                        f" ({c['point_values_differing']} point values differ, largest by {c['max_rel_point']:.2%})"
                        if c["point_values_differing"]
                        else ""
                    )
                )
        else:
            problems.append("re-running the analysis gives a different result")
    return {
        "valid": not problems,
        "kind": cert["kind"],
        "checks": checks,
        "problems": problems,
        "chain_root": cert["chain_root"],
        "reproduction": reproduction,
    }
