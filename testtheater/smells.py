"""A static test-smell linter, used as the strongest non-ML baseline.

Rules follow published test-smell catalogues (e.g. tsDetect: Unknown Test,
Empty Test, Redundant Assertion, Exception Handling) plus two common
"weak assertion" checks. A test is flagged hollow if any rule fires.
"""
from __future__ import annotations

import ast

WEAK_CALLS = {"isinstance"}


def _sut_names(test: ast.FunctionDef, sut: str) -> set[str]:
    """Names bound (directly) from a call to the SUT."""
    names = set()
    for node in ast.walk(test):
        if isinstance(node, ast.Assign) and _calls_sut(node.value, sut):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
    return names


def _calls_sut(node, sut: str) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == sut
               for n in ast.walk(node))


def _refs(node, names) -> bool:
    return any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(node))


def _is_weak(expr: ast.AST) -> bool:
    # x is not None / isinstance(x, T) / type(x) == T
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
        if isinstance(expr.ops[0], ast.IsNot) and isinstance(expr.comparators[0], ast.Constant) \
                and expr.comparators[0].value is None:
            return True
        left = expr.left
        if isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == "type":
            return True
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in WEAK_CALLS:
        return True
    return False


def _is_redundant(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
        return ast.dump(expr.left) == ast.dump(expr.comparators[0])
    return False


def smells(test_code: str, sut: str) -> list[str]:
    try:
        mod = ast.parse(test_code)
    except SyntaxError:
        return ["unparseable"]
    fns = [n for n in mod.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return ["no_test_function"]
    fn = fns[0]
    found = []
    asserts = [n for n in ast.walk(fn) if isinstance(n, ast.Assert)]
    mock_asserts = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr.startswith("assert_")]
    if not asserts and not mock_asserts:
        found.append("unknown_test")  # no assertion at all
    if not _calls_sut(fn, sut):
        found.append("sut_never_called")
    if any(isinstance(n, ast.Try) for n in ast.walk(fn)):
        found.append("exception_handling")
    if asserts:
        names = _sut_names(fn, sut)
        on_sut = [a for a in asserts if _calls_sut(a.test, sut) or _refs(a.test, names)]
        if not on_sut and _calls_sut(fn, sut):
            found.append("sut_result_not_asserted")
        if all(_is_redundant(a.test) for a in asserts):
            found.append("redundant_assertion")
        if on_sut and all(_is_weak(a.test) or _is_redundant(a.test) for a in on_sut):
            found.append("weak_assertion")
    return found


def is_hollow(test_code: str, sut: str) -> bool:
    return bool(smells(test_code, sut))
