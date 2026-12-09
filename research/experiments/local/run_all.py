r"""Run every pending Breakwater simulation on this computer, resumably.

    python run_all.py            # uses all cores but one
    python run_all.py --workers 6

Order: M3 (decides M4's form), the open-model study, the full benchmark tier, then M4.
Every stage skips work already on disk, so stopping and re-running it is safe.
Results land in .\runs\ ; the log is .\runs\run_all.log
"""
import argparse, hashlib, json, os, subprocess, sys, tarfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = HERE / "transfer"
RUNS = HERE / "runs"
SIM_SHA = "5af59035d62dd21c63e4181c7fbc1d4635e590350f68b5ce88b80989496f6aad"
OPEN_CONFIGS = ["cnot_d5_central", "cnot_d5_short_footprint", "cnot_d5_long_footprint", "cnot_d5_report_only",
                "cnot_d5_no_reports", "cnot_d5_long_burst", "cnot_d5_phase_errors", "cnot_d5_phase_only",
                "cnot_d5_short_burst", "parity3_d5_central", "cnot_d7_central"]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(RUNS / "run_all.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def unpack():
    bw, sim = HERE / "bw", HERE / "sim"
    if not (bw / "src" / "breakwater_qec").exists():
        bw.mkdir(exist_ok=True)
        for name in ("bw_src.tgz", "bw_tables.tgz"):
            with tarfile.open(T / name) as t:
                t.extractall(bw, filter="data")
    if not (sim / "pacer-research").exists():
        data = (T / "simtree.tar.gz").read_bytes()
        if hashlib.sha256(data).hexdigest() != SIM_SHA:
            sys.exit("simtree.tar.gz does not match its recorded hash")
        sim.mkdir(exist_ok=True)
        with tarfile.open(T / "simtree.tar.gz") as t:
            t.extractall(sim, filter="data")
    return bw, sim


def env(bw):
    e = dict(os.environ, PYTHONPATH=str(bw / "src"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUTF8="1")
    return e


def bw_cli(e, *args, check=True):
    cmd = [sys.executable, "-m", "breakwater_qec.cli", *map(str, args)]
    log("$ breakwater " + " ".join(map(str, args)))
    r = subprocess.run(cmd, env=e)
    if check and r.returncode != 0:
        log(f"command failed with exit code {r.returncode}; fix and re-run run_all.py (finished work is kept)")
        sys.exit(r.returncode)
    return r.returncode


def py(e, code):
    r = subprocess.run([sys.executable, "-c", code], env=e)
    if r.returncode:
        sys.exit(r.returncode)


def out_text(e, *args):
    return subprocess.run([sys.executable, "-m", "breakwater_qec.cli", *map(str, args)], env=e,
                          capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--skip", nargs="*", default=[], choices=["m3", "open", "bench", "m4"])
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    for mod in ("numpy", "scipy", "stim", "pymatching", "yaml", "networkx"):
        try:
            __import__(mod)
        except ImportError:
            sys.exit(f"missing package {mod}: pip install numpy scipy stim pymatching pyyaml networkx matplotlib")
    bw, sim = unpack()
    e = env(bw)
    w = a.workers
    m3 = RUNS / "m3"
    log(f"start: {w} workers, python {sys.version.split()[0]}, {sys.platform}")

    if "m3" not in a.skip:
        bw_cli(e, "m3", "check", "--bundle", sim, "--out", m3)
        bw_cli(e, "m3", "events", "--bundle", sim, "--out", m3)
        bw_cli(e, "m3", "quiet", "--bundle", sim, "--out", m3)
        bw_cli(e, "m3", "blocks", "--bundle", sim, "--out", m3, "--workers", w)
        bw_cli(e, "m3", "analyze", "--out", m3)
        bw_cli(e, "certify", m3, "--kind", "m3", "--no-recompute", check=False)
        (m3 / "status.txt").write_text(out_text(e, "status", "--out", m3), encoding="utf-8")
        log("M3 done:\n" + (m3 / "status.txt").read_text(encoding="utf-8"))

    if "open" not in a.skip:
        om = RUNS / "open_model"
        om.mkdir(exist_ok=True)
        from concurrent.futures import ProcessPoolExecutor
        cmds = [[sys.executable, "-c", f"from breakwater_qec.open_model import study; study.run({c!r}, {str(om)!r})"]
                for c in OPEN_CONFIGS]
        log(f"open model: {len(cmds)} configurations on {w} processes")
        with ProcessPoolExecutor(max_workers=w) as pool:
            codes = list(pool.map(_run_cmd, [(c, e) for c in cmds]))
        if any(codes):
            log(f"open model: a configuration failed ({codes}); re-run to resume")
            sys.exit(1)
        py(e, f"""
import json, pathlib
from breakwater_qec.open_model import study
res = {{p.name: study.analyze(p) for p in sorted(pathlib.Path({str(om)!r}).iterdir()) if p.is_dir()}}
pathlib.Path({str(om / 'summary.json')!r}).write_text(json.dumps(res, indent=1, default=float))""")
        bw_cli(e, "certify", om, "--kind", "open_model", "--no-recompute", check=False)
        log("open model done: runs/open_model/summary.json")

    if "bench" not in a.skip:
        b = RUNS / "bench_full_test"
        if not (b / "bench.json").exists() or "headline" not in json.loads((b / "bench.json").read_text()):
            bw_cli(e, "bench", "run", "--policy", "builtin:typed", "--tier", "full", "--split", "test", "--out", b)
        log("benchmark done: runs/bench_full_test/bench.json")

    if "m4" not in a.skip:
        st = json.loads(out_text(e, "status", "--out", m3, "--json") or "{}")
        form = st.get("m4_form_unlocked")
        log(f"M4 form unlocked by M3: {form}")
        if form == "fabricate":
            bw_cli(e, "m4", "events", "--form", "fabricate", "--bundle", sim, "--out", m3)
            for p in ("m3", "reversed", "back_to_back", "long_merges"):
                bw_cli(e, "m4", "quiet", "--form", "fabricate", "--program", p, "--bundle", sim, "--out", m3)
                bw_cli(e, "m4", "blocks", "--form", "fabricate", "--program", p, "--bundle", sim, "--out", m3,
                       "--workers", w)
            bw_cli(e, "m4", "analyze", "--form", "fabricate", "--out", m3)
        elif form == "sensing":
            bw_cli(e, "m4", "blocks", "--form", "sensing", "--bundle", sim, "--out", m3, "--workers", w)
            bw_cli(e, "m4", "analyze", "--form", "sensing", "--out", m3)
        bw_cli(e, "report", "--runs", m3, "--out", m3 / "decision_report.md", check=False)
    log("ALL DONE. Send me the runs folder (or just tell me it finished) and I'll analyse and publish.")


def _run_cmd(args):
    cmd, e = args
    return subprocess.run(cmd, env=e).returncode


if __name__ == "__main__":
    main()
