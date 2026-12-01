"""Build the labeled dataset: python -m theater_data.build"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from testtheater.prompt import messages, target  # noqa: E402

from .label import label_problem  # noqa: E402
from .sources import load_problems  # noqa: E402
from .testgen import generate_tests  # noqa: E402

DATA = ROOT / "data"
MIN_BEHAVIORAL = 3


def split_of(task_id: str) -> str:
    h = int(hashlib.sha256(task_id.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 80 else "test")


def _work(prob):
    try:
        return _work_inner(prob)
    except Exception as e:  # never let one function kill the whole build
        return prob.task_id, split_of(prob.task_id), {"error": repr(e)[:200]}


def _work_inner(prob):
    split = split_of(prob.task_id)
    seed = int(hashlib.md5(prob.task_id.encode()).hexdigest()[:8], 16)
    tests = generate_tests(prob, seed, split)
    if not tests:
        return prob.task_id, split, None
    return prob.task_id, split, label_problem(prob, tests)


def write_splits(rows):
    for split in ["train", "val", "test"]:
        with open(DATA / f"{split}.jsonl", "w") as f:
            for r in rows:
                if r["split"] != split:
                    continue
                f.write(json.dumps({
                    "messages": messages(r["func_code"], r["test_code"], r["target"]),
                    "label": r["label"], "family": r["family"], "family_kind": r["family_kind"],
                    "task_id": r["task_id"], "entry_point": r["entry_point"],
                    "mutation_score": r["mutation_score"],
                    "behavioral_score": r["behavioral_score"],
                    "survivor_lines": sorted({_line(d) for d in r["survivors"]}),
                    "killed_lines": sorted({_line(d) for d in r["killed"]})}) + "\n")


def _line(desc: str) -> int:
    return int(desc.split(":", 1)[0].split()[1])


def main():
    t0 = time.time()
    probs = load_problems()
    print(f"{len(probs)} problems with reference outputs ({time.time() - t0:.0f}s)", flush=True)
    by_id = {p.task_id: p for p in probs}
    rows = []
    ctx = mp.get_context("fork")
    with ctx.Pool(2, maxtasksperchild=20) as pool:
        for n, (tid, split, res) in enumerate(pool.imap_unordered(_work, probs), 1):
            if n % 50 == 0:
                print(f"  {n}/{len(probs)} labeled ({time.time() - t0:.0f}s)", flush=True)
            if not res or "error" in res or res["n_valid"] == 0:
                continue
            p = by_id[tid]
            for t in res["tests"]:
                if t["n_behavioral"] < MIN_BEHAVIORAL:
                    continue
                rows.append({"task_id": tid, "origin": p.origin, "split": split,
                             "entry_point": p.entry, "func_code": p.code, **t})
    rows.sort(key=lambda r: (r["task_id"], r["family"], r["test_code"]))
    for r in rows:
        r["label"] = "hollow" if r["n_behavioral_killed"] == 0 else "meaningful"
        cite = (r["survivors"][0] if r["label"] == "hollow" and r["survivors"]
                else (r["killed"][0] if r["killed"] else None))
        r["target"] = target(r["label"], cite)
    DATA.mkdir(exist_ok=True)
    with open(DATA / "labeled.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_splits(rows)
    c = Counter((r["split"], r["label"]) for r in rows)
    print(json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(c.items())}, indent=1))
    print(f"done in {time.time() - t0:.0f}s, {len(rows)} examples, "
          f"{len({r['task_id'] for r in rows})} functions")


if __name__ == "__main__":
    if sys.argv[1:] == ["--splits-only"]:
        write_splits([json.loads(l) for l in open(DATA / "labeled.jsonl")])
    else:
        main()
