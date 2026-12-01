"""A small AST mutation engine (mutmut-style operators, in-process, fast).

Each mutant changes exactly one site. Mutants carry a human-readable
description such as  line 4: `account < 0` -> `account <= 0`  which becomes the
ground-truth "reason" text for the classifier.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass

BINOP_SWAPS = {
    ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.FloorDiv, ast.Add],
    ast.Div: [ast.Mult], ast.FloorDiv: [ast.Div, ast.Mult], ast.Mod: [ast.FloorDiv],
    ast.Pow: [ast.Mult], ast.BitAnd: [ast.BitOr], ast.BitOr: [ast.BitAnd],
    ast.BitXor: [ast.BitOr], ast.LShift: [ast.RShift], ast.RShift: [ast.LShift],
}
CMP_SWAPS = {
    ast.Lt: [ast.LtE, ast.GtE], ast.LtE: [ast.Lt, ast.Gt], ast.Gt: [ast.GtE, ast.LtE],
    ast.GtE: [ast.Gt, ast.Lt], ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq],
    ast.Is: [ast.IsNot], ast.IsNot: [ast.Is], ast.In: [ast.NotIn], ast.NotIn: [ast.In],
}
BOOL_SWAPS = {ast.And: ast.Or, ast.Or: ast.And}
AUG_SWAPS = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
             ast.Div: ast.Mult}


@dataclass
class Mutant:
    idx: int
    op: str
    line: int
    before: str
    after: str
    source: str

    @property
    def desc(self) -> str:
        return f"line {self.line}: `{self.before}` -> `{self.after}`"


def _sites(tree: ast.AST):
    """Yield (node_path, kind, variant) for every mutable site, in source order."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and type(node.op) in BINOP_SWAPS:
            for v in BINOP_SWAPS[type(node.op)]:
                out.append((node, "binop", v))
        elif isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                for v in CMP_SWAPS.get(type(op), []):
                    out.append((node, "cmp", (i, v)))
        elif isinstance(node, ast.BoolOp):
            out.append((node, "boolop", BOOL_SWAPS[type(node.op)]))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
            out.append((node, "unary_drop", None))
        elif isinstance(node, ast.Constant) and not isinstance(getattr(node, "_parent", None), ast.Expr):
            v = node.value
            if isinstance(v, bool):
                out.append((node, "const", not v))
            elif isinstance(v, int):
                out.append((node, "const", v + 1))
                if v != 0:
                    out.append((node, "const", 0))
            elif isinstance(v, float):
                out.append((node, "const", v + 1.0))
            elif isinstance(v, str) and getattr(node, "_in_docstring", False) is False:
                out.append((node, "const", "" if v else "XX"))
        elif isinstance(node, ast.Return) and node.value is not None and not (
            isinstance(node.value, ast.Constant) and node.value.value is None
        ):
            out.append((node, "return_none", None))
        elif isinstance(node, ast.AugAssign) and type(node.op) in AUG_SWAPS:
            out.append((node, "augassign", AUG_SWAPS[type(node.op)]))
        elif isinstance(node, (ast.If, ast.While)) and not isinstance(node.test, ast.Constant):
            out.append((node, "negate_cond", None))
        elif isinstance(node, ast.Break):
            out.append((node, "break_continue", ast.Continue))
        elif isinstance(node, ast.Continue):
            out.append((node, "break_continue", ast.Break))
    out.sort(key=lambda s: (getattr(s[0], "lineno", 0), getattr(s[0], "col_offset", 0)))
    return out


def _mark_docstrings(tree: ast.AST):
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child._parent = node  # type: ignore[attr-defined]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body[0].value._in_docstring = True  # type: ignore[attr-defined]


def _snippet(node: ast.AST) -> str:
    if isinstance(node, (ast.If, ast.While)):
        return ast.unparse(node.test)
    if isinstance(node, ast.Return):
        return ast.unparse(node).strip()
    if isinstance(node, (ast.Break, ast.Continue)):
        return ast.unparse(node)
    if isinstance(node, ast.AugAssign):
        return ast.unparse(node)
    return ast.unparse(node)


def generate_mutants(source: str, max_mutants: int = 60) -> list[Mutant]:
    base = ast.parse(source)
    _mark_docstrings(base)
    # only mutate inside function bodies (skip module-level constants / imports)
    in_func: set[int] = set()
    for fn in ast.walk(base):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                if n is not fn:
                    in_func.add(id(n))
    sites = [s for s in _sites(base) if id(s[0]) in in_func
             and not getattr(s[0], "_in_docstring", False)]
    # skip annotation / default-arg constants: only mutate nodes inside statements of the body
    mutants: list[Mutant] = []
    seen = {ast.unparse(base)}
    for i, (node, kind, variant) in enumerate(sites):
        tree = copy.deepcopy(base)
        _mark_docstrings(tree)
        # locate the same node in the copy by walking in identical order
        target = _find_same(base, tree, node)
        if target is None:
            continue
        before = _snippet(target)
        ok = _apply(tree, target, kind, variant)
        if not ok:
            continue
        ast.fix_missing_locations(tree)
        after_node = getattr(target, "_replacement", target)
        after = _snippet(after_node)
        try:
            src = ast.unparse(tree)
            compile(src, "<mutant>", "exec")
        except Exception:
            continue
        if src in seen:
            continue
        seen.add(src)
        mutants.append(Mutant(len(mutants), kind, getattr(node, "lineno", 0), before, after, src))
    if len(mutants) > max_mutants:  # deterministic spread over the function
        step = len(mutants) / max_mutants
        mutants = [mutants[int(k * step)] for k in range(max_mutants)]
        for k, m in enumerate(mutants):
            m.idx = k
    return mutants


def _find_same(a_root, b_root, a_node):
    for a, b in zip(ast.walk(a_root), ast.walk(b_root)):
        if a is a_node:
            return b
    return None


class _Replacer(ast.NodeTransformer):
    def __init__(self, target, replacement):
        self.target, self.replacement = target, replacement

    def generic_visit(self, node):
        for field, old in ast.iter_fields(node):
            if isinstance(old, list):
                for i, item in enumerate(old):
                    if item is self.target:
                        old[i] = self.replacement
                    elif isinstance(item, ast.AST):
                        self.generic_visit(item)
            elif old is self.target:
                setattr(node, field, self.replacement)
            elif isinstance(old, ast.AST):
                self.generic_visit(old)
        return node


def _replace(tree, target, replacement):
    ast.copy_location(replacement, target)
    target._replacement = replacement  # type: ignore[attr-defined]
    _Replacer(target, replacement).generic_visit(tree)


def _apply(tree, node, kind, variant) -> bool:
    if kind == "binop":
        node.op = variant()
    elif kind == "cmp":
        i, v = variant
        node.ops[i] = v()
    elif kind == "boolop":
        node.op = variant()
    elif kind == "unary_drop":
        _replace(tree, node, node.operand)
    elif kind == "const":
        node.value = variant
    elif kind == "return_none":
        node.value = ast.Constant(None)
    elif kind == "augassign":
        node.op = variant()
    elif kind == "negate_cond":
        node.test = ast.UnaryOp(ast.Not(), node.test)
    elif kind == "break_continue":
        _replace(tree, node, variant())
    else:
        return False
    return True
