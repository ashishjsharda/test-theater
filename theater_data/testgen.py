"""Generate pytest-style tests for a function.

Two kinds of generator:
  * "assertive" families write ordinary example-based tests (most turn out
    meaningful, some don't - e.g. a single assert on a trivial input).
  * "theater" families reproduce known test-theater patterns (smoke-only calls,
    tautologies, mocking the unit under test, swallowed assertions ...).

The family is never the label. Every test is labeled afterwards by mutation
testing; families are kept only for per-family reporting.
"""
from __future__ import annotations

import ast
import random

from .sources import Problem, outputs_equal

ASSERTIVE = ["eq_single", "eq_multi", "eq_table", "eq_var", "eq_trivial"]
THEATER_TRAIN = ["no_assert", "not_none", "type_only", "tautology", "mock_sut",
                 "swallowed", "empty_cases", "commented_out"]
# never seen in training; only generated for test-split functions
THEATER_HELDOUT = ["truthy", "early_return", "input_unchanged", "loose_tolerance"]

NAME_SUFFIXES = ["", "_basic", "_works", "_returns_value", "_example", "_case_{n}",
                 "_behaviour", "_happy_path", "_input_{n}", "_handles_input"]


def _roundtrips(x) -> bool:
    try:
        return outputs_equal(ast.literal_eval(repr(x)), x)
    except Exception:
        return False


def _is_scalar_float(x):
    return isinstance(x, float)


def _has_nested_float(x):
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple, set)):
        return any(_has_nested_float(y) for y in x)
    if isinstance(x, dict):
        return any(_has_nested_float(v) for v in x.values())
    return False


class Gen:
    def __init__(self, prob: Problem, seed: int):
        self.p = prob
        self.rng = random.Random(seed)
        self.fn = prob.entry
        cases = []
        for args, exp in prob.cases:
            try:
                r_args = ", ".join(repr(a) for a in args)
                r_exp = repr(exp)
            except ValueError:  # e.g. ints too large to print
                continue
            if len(r_args) > 110 or len(r_exp) > 110:
                continue
            if not all(_roundtrips(a) for a in args) or not _roundtrips(exp):
                continue
            if _has_nested_float(exp) and not _is_scalar_float(exp):
                continue
            cases.append((args, exp, r_args))
        self.cases = cases
        self._n = 0

    # ---------------------------------------------------------------- helpers
    def name(self):
        self._n += 1
        suf = self.rng.choice(NAME_SUFFIXES).format(n=self.rng.randint(1, 9))
        return f"test_{self.fn.lower()}{suf}"

    def pick(self, k=1):
        k = min(k, len(self.cases))
        return self.rng.sample(self.cases, k)

    def call(self, r_args):
        return f"{self.fn}({r_args})"

    def check(self, actual: str, exp) -> tuple[str, bool]:
        """Return (assert expression, needs_math_import)."""
        if _is_scalar_float(exp):
            return f"math.isclose({actual}, {exp!r}, rel_tol=1e-6, abs_tol=1e-6)", True
        if isinstance(exp, bool) and self.rng.random() < 0.5:
            return (f"{actual} is {exp!r}", False)
        return f"{actual} == {exp!r}", False

    @staticmethod
    def wrap(name, body_lines, imports=()):
        head = "".join(f"{imp}\n" for imp in imports)
        if head:
            head += "\n\n"
        return head + f"def {name}():\n" + "".join(f"    {l}\n" for l in body_lines)

    # ------------------------------------------------------- assertive families
    def eq_single(self):
        (args, exp, ra), = self.pick(1)
        if self.rng.random() < 0.5:
            expr, m = self.check(self.call(ra), exp)
            return self.wrap(self.name(), [f"assert {expr}"], ["import math"] if m else [])
        expr, m = self.check("result", exp)
        return self.wrap(self.name(), [f"result = {self.call(ra)}", f"assert {expr}"],
                         ["import math"] if m else [])

    def eq_multi(self):
        lines, need = [], False
        for args, exp, ra in self.pick(self.rng.randint(2, 4)):
            expr, m = self.check(self.call(ra), exp)
            need |= m
            lines.append(f"assert {expr}")
        return self.wrap(self.name(), lines, ["import math"] if need else [])

    def eq_table(self):
        rows = self.pick(self.rng.randint(2, 4))
        if any(_is_scalar_float(e) for _, e, _ in rows):
            return None
        body = ["cases = ["]
        for args, exp, ra in rows:
            body.append(f"    (({ra},), {exp!r}),")
        body += ["]", "for args, expected in cases:",
                 f"    assert {self.fn}(*args) == expected"]
        return self.wrap(self.name(), body)

    def eq_var(self):
        (args, exp, ra), = self.pick(1)
        expr, m = self.check("actual", exp)
        expr = expr.replace(repr(exp), "expected", 1) if not m else \
            "math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)"
        return self.wrap(self.name(), [f"expected = {exp!r}", f"actual = {self.call(ra)}",
                                       f"assert {expr}"], ["import math"] if m else [])

    def eq_trivial(self):
        args, exp, ra = min(self.cases, key=lambda c: len(c[2]) + len(repr(c[1])))
        expr, m = self.check(self.call(ra), exp)
        return self.wrap(self.name(), [f"assert {expr}"], ["import math"] if m else [])

    # --------------------------------------------------------- theater families
    def no_assert(self):
        rows = self.pick(self.rng.randint(1, 3))
        style = self.rng.randint(0, 2)
        if style == 0:
            return self.wrap(self.name(), [self.call(ra) for _, _, ra in rows])
        if style == 1:
            (_, _, ra) = rows[0]
            return self.wrap(self.name(), [f"result = {self.call(ra)}", "print(result)"])
        return self.wrap(self.name(), [f"# smoke test: should not raise"] +
                         [f"{self.call(ra)}" for _, _, ra in rows])

    def not_none(self):
        (_, _, ra), = self.pick(1)
        if self.rng.random() < 0.5:
            return self.wrap(self.name(), [f"assert {self.call(ra)} is not None"])
        return self.wrap(self.name(), [f"result = {self.call(ra)}", "assert result is not None"])

    def type_only(self):
        (_, exp, ra), = self.pick(1)
        t = type(exp).__name__
        if t not in {"int", "float", "str", "bool", "list", "tuple", "dict", "set"}:
            return None
        if self.rng.random() < 0.5:
            return self.wrap(self.name(), [f"result = {self.call(ra)}",
                                           f"assert isinstance(result, {t})"])
        return self.wrap(self.name(), [f"assert type({self.call(ra)}) == {t}"])

    def tautology(self):
        (_, _, ra), = self.pick(1)
        style = self.rng.randint(0, 2)
        if style == 0:
            return self.wrap(self.name(), [f"assert {self.call(ra)} == {self.call(ra)}"])
        if style == 1:
            return self.wrap(self.name(), [f"expected = {self.call(ra)}",
                                           f"assert {self.call(ra)} == expected"])
        return self.wrap(self.name(), [f"result = {self.call(ra)}", "assert result == result"])

    def mock_sut(self):
        (_, exp, ra), = self.pick(1)
        mock = f"mock_{self.fn.lower()}"
        body = [f"{mock} = MagicMock(return_value={exp!r})",
                f"result = {mock}({ra})"]
        if self.rng.random() < 0.5:
            body.append(f"assert result == {exp!r}")
        else:
            body += [f"{mock}.assert_called_once()", f"assert result == {exp!r}"]
        return self.wrap(self.name(), body, ["from unittest.mock import MagicMock"])

    def swallowed(self):
        (_, exp, ra), = self.pick(1)
        expr, m = self.check(self.call(ra), exp)
        exc = self.rng.choice(["AssertionError", "Exception"])
        return self.wrap(self.name(), ["try:", f"    assert {expr}", f"except {exc}:",
                                       "    pass"], ["import math"] if m else [])

    def empty_cases(self):
        rows = self.pick(2)
        if any(_is_scalar_float(e) for _, e, _ in rows):
            return None
        if self.rng.random() < 0.5:
            body = ["cases = []  # TODO: add cases", "for args, expected in cases:",
                    f"    assert {self.fn}(*args) == expected"]
        else:
            body = ["cases = ["] + [f"    (({ra},), {exp!r})," for _, exp, ra in rows] + [
                "]", "for args, expected in cases[len(cases):]:",
                f"    assert {self.fn}(*args) == expected"]
        return self.wrap(self.name(), body)

    def commented_out(self):
        (_, exp, ra), = self.pick(1)
        return self.wrap(self.name(), [f"result = {self.call(ra)}",
                                       f"# assert result == {exp!r}  # flaky, re-enable later"])

    # ------------------------------------------------- held-out theater families
    def truthy(self):
        (_, _, ra), = self.pick(1)
        style = self.rng.randint(0, 2)
        if style == 0:
            return self.wrap(self.name(), [f"result = {self.call(ra)}",
                                           "assert result or not result"])
        if style == 1:
            return self.wrap(self.name(), [f"result = {self.call(ra)}",
                                           "assert len(repr(result)) >= 0"])
        return self.wrap(self.name(), [f"{self.call(ra)}", "assert True"])

    def early_return(self):
        (_, exp, ra), = self.pick(1)
        expr, m = self.check("result", exp)
        return self.wrap(self.name(), [f"result = {self.call(ra)}",
                                       "if result is not None:", "    return",
                                       f"assert {expr}"], ["import math"] if m else [])

    def input_unchanged(self):
        (args, _, ra), = self.pick(1)
        return self.wrap(self.name(), [f"args = [{ra}]", "snapshot = repr(args)",
                                       f"{self.fn}(*eval(snapshot))",
                                       "assert repr(args) == snapshot"])

    def loose_tolerance(self):
        (_, exp, ra), = self.pick(1)
        if isinstance(exp, bool):
            line = "assert result in (True, False)"
        elif isinstance(exp, (int, float)):
            line = "assert abs(result) < 10**12"
        elif isinstance(exp, (str, list, tuple, dict, set)):
            line = "assert len(result) < 10**6"
        else:
            return None
        return self.wrap(self.name(), [f"result = {self.call(ra)}", line])


def generate_tests(prob: Problem, seed: int, split: str):
    g = Gen(prob, seed)
    if len(g.cases) < 3:
        return []
    plan = ["eq_single", "eq_single", "eq_multi", "eq_table", "eq_var", "eq_trivial"]
    plan += g.rng.sample(THEATER_TRAIN, 6)
    if split == "test":
        plan += THEATER_HELDOUT
    out, seen = [], set()
    for fam in plan:
        try:
            src = getattr(g, fam)()
        except Exception:
            src = None
        if not src:
            continue
        body = src.split("():", 1)[1]
        if body in seen:
            continue
        seen.add(body)
        out.append({"family": fam,
                    "family_kind": "assertive" if fam in ASSERTIVE else
                    ("heldout_theater" if fam in THEATER_HELDOUT else "theater"),
                    "test_code": src})
    return out
