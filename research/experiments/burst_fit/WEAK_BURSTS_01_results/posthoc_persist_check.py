import sys, glob, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "research/experiments/burst_fit")
import weak_bursts as w

NEW = ["X/sample_53","Z/sample_74","Z/sample_38","Z/sample_24","X/sample_76","X/sample_57","Z/sample_56","Z/sample_53","X/sample_83","X/sample_81","X/sample_39"]

def one(ex):
    p = w.protocol()
    p["search"]["z_low"] = 6.06   # require persistence at the reporting level, as in November
    r = w.search_pass((ex, "data", p))
    return ex["name"], [(round(e["peak_z"], 2), e["affected"]) for e in r["events"]]

if __name__ == "__main__":
    exs = [e for e in w.experiments(Path(sys.argv[1])) if e["name"] in NEW]
    with ProcessPoolExecutor(11) as pool:
        for n, ev in pool.map(one, exs):
            print(n, ev)
