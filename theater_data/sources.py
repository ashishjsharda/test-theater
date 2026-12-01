"""Load functions + reference solutions + inputs from HumanEval+ and MBPP+,
and compute expected outputs by running the reference solution."""
from __future__ import annotations

import copy
import gzip
import json
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

from .sandbox import call_with_soft_timeout, run_in_fork

RAW = Path(__file__).resolve().parent.parent / "raw"
MAX_STRONG = 80


@dataclass
class Problem:
    task_id: str
    origin: str
    code: str
    entry: str
    atol: float
    cases: list = field(default_factory=list)  # [(args, expected)] for the strong suite


def _load(name):
    return [json.loads(l) for l in gzip.open(RAW / name, "rt")]


def load_raw():
    out = []
    for r in _load("HumanEvalPlus.jsonl.gz"):
        code = (r["prompt"] + r["canonical_solution"]).strip("\n") + "\n"
        out.append((r["task_id"], "humaneval", code, r["entry_point"], r["atol"],
                    list(r["base_input"]) + (r["plus_input"] if isinstance(r["plus_input"], list) else [])))
    for r in _load("MbppPlus.jsonl.gz"):
        code = r["canonical_solution"].strip("\n") + "\n"
        out.append((r["task_id"], "mbpp", code, r["entry_point"], r["atol"],
                    list(r["base_input"]) + (r["plus_input"] if isinstance(r["plus_input"], list) else [])))
    return out


def outputs_equal(a, b, atol=0.0):
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            if math.isnan(a) and math.isnan(b):
                return True
            return math.isclose(a, b, rel_tol=1e-6, abs_tol=max(atol, 1e-6))
        return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(
            outputs_equal(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(outputs_equal(a[k], b[k], atol) for k in a)
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:
        return False


def _compute_expected(code, entry, inputs):
    def work():
        ns: dict = {"__name__": "solution"}
        exec(compile(code, "<solution>", "exec"), ns)
        fn = ns[entry]
        res = []
        for args in inputs[:MAX_STRONG]:
            try:
                out = call_with_soft_timeout(lambda: fn(*copy.deepcopy(args)), 1.0)
                pickle.dumps(out)  # must survive the trip back to the parent
                res.append((args, out))
            except BaseException:
                continue
        return res
    return run_in_fork(work, timeout=60)


def load_problems(limit=None) -> list[Problem]:
    probs = []
    for task_id, origin, code, entry, atol, inputs in load_raw()[:limit]:
        ok, cases = _compute_expected(code, entry, inputs)
        if not ok or len(cases) < 4:
            continue
        probs.append(Problem(task_id, origin, code, entry, float(atol or 0), cases))
    return probs
