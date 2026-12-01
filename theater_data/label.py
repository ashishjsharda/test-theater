"""Label tests by mutation testing.

For each function:
  1. generate single-site mutants of the reference solution;
  2. keep only mutants the strong reference suite (EvalPlus inputs) kills -
     a mutant that survives ~80 diverse inputs is treated as equivalent and
     dropped, so it can't make a good test look hollow;
  3. run every generated test against the original (must pass) and against
     each valid mutant; a test "kills" a mutant if it fails, errors or hangs.

mutation_score = killed valid mutants / valid mutants.
"""
from __future__ import annotations

import copy
import re

from .mutate import generate_mutants
from .sandbox import SoftTimeout, call_with_soft_timeout, run_in_fork
from .sources import Problem, outputs_equal

TEST_SOFT_TIMEOUT = 0.5
# mutants any value check catches (function returns None instead of a value);
# killing only these means the test notices crashes, not behaviour
CRASH_LIKE = {"return_none"}
MUTANT_HARD_TIMEOUT = 8


def _test_name(src: str) -> str:
    return re.search(r"^def (\w+)\(", src, re.M).group(1)


def _run_tests(ns_code: str, tests: list[str]) -> list[str]:
    """Per-test outcome for code ns_code: "pass", "assert" (an assertion failed)
    or "error" (crash / timeout). Call only inside a fork."""
    results = []
    for t in tests:
        ns: dict = {"__name__": "solution"}
        try:
            exec(compile(ns_code, "<code>", "exec"), ns)
            exec(compile(t, "<test>", "exec"), ns)
            fn = ns[_test_name(t)]
            call_with_soft_timeout(fn, TEST_SOFT_TIMEOUT)
            results.append("pass")
        except AssertionError:
            results.append("assert")
        except BaseException:
            results.append("error")
    return results


def _strong_kills(code: str, prob: Problem) -> bool:
    ns: dict = {"__name__": "solution"}
    try:
        exec(compile(code, "<mutant>", "exec"), ns)
        fn = ns[prob.entry]
    except BaseException:
        return True
    for args, exp in prob.cases:
        try:
            out = call_with_soft_timeout(lambda: fn(*copy.deepcopy(args)), 0.25)
        except BaseException:
            return True
        if not outputs_equal(out, exp, prob.atol):
            return True
    return False


_PRIORITY = {"cmp": 0, "binop": 1, "boolop": 1, "negate_cond": 2, "augassign": 2,
             "return_none": 3, "unary_drop": 3, "break_continue": 3, "const": 4}


def label_problem(prob: Problem, tests: list[dict]) -> dict:
    srcs = [t["test_code"] for t in tests]
    ok, base = run_in_fork(lambda: _run_tests(prob.code, srcs), timeout=60)
    if not ok:
        return {"error": f"original: {base}"}
    keep = [i for i, outcome in enumerate(base) if outcome == "pass"]
    srcs = [srcs[i] for i in keep]
    tests = [tests[i] for i in keep]
    mutants = generate_mutants(prob.code)
    valid, kills = [], []  # kills[j][i] -> test i kills valid mutant j
    for m in mutants:
        def work(m=m):
            if not _strong_kills(m.source, prob):
                return None  # equivalent (or not caught by the strong suite)
            return _run_tests(m.source, srcs)
        ok, res = run_in_fork(work, timeout=MUTANT_HARD_TIMEOUT)
        if not ok or res is None:
            continue
        valid.append(m)
        kills.append(res)
    out = []
    sem = [m for m in valid if m.op not in CRASH_LIKE]
    for i, t in enumerate(tests):
        # any failure counts toward the classic mutation score ...
        killed = [m for j, m in enumerate(valid) if kills[j][i] != "pass"]
        # ... but only an assertion catching a non-crash-like mutant counts as
        # checking behaviour
        sem_killed = [m for j, m in enumerate(valid)
                      if kills[j][i] == "assert" and m.op not in CRASH_LIKE]
        sem_ids = {id(m) for m in sem_killed}
        survived = [m for m in valid if id(m) not in sem_ids]
        key = lambda m: (_PRIORITY.get(m.op, 5), m.line)
        out.append({
            **t,
            "n_valid": len(valid),
            "n_killed": len(killed),
            "mutation_score": round(len(killed) / len(valid), 4) if valid else None,
            "n_behavioral": len(sem),
            "n_behavioral_killed": len(sem_killed),
            "behavioral_score": round(len(sem_killed) / len(sem), 4) if sem else None,
            "survivors": [m.desc for m in sorted(survived, key=key)
                          if m.op not in CRASH_LIKE],
            "killed": [m.desc for m in sorted(sem_killed, key=key)],
        })
    return {"n_mutants": len(mutants), "n_valid": len(valid),
            "n_dropped_tests": len(base) - len(keep), "tests": out}
