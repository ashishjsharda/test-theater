"""test-theater: flag hollow unit tests (tests that would pass even if the code were broken).

    test-theater tests/test_pricing.py                 # model (downloads GGUF once)
    test-theater tests/ --src src/                     # whole directory
    test-theater tests/test_pricing.py --linter-only   # static test-smell rules, no model
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .prompt import SYSTEM, VERDICT_PREFIX, parse, user_message
from .smells import smells

DEFAULT_REPO = "ashishjsharda/test-theater-qwen3-0.6b-GGUF"
DEFAULT_FILE = "*Q8_0.gguf"


def chatml_prompt(func_code: str, test_code: str) -> str:
    """Identical to Qwen3's chat template with enable_thinking=False, plus the verdict prefix."""
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user_message(func_code, test_code)}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{VERDICT_PREFIX}")


# --------------------------------------------------------------------------- source discovery
@dataclass
class Func:
    name: str
    path: Path
    start: int  # 1-based line in file
    source: str
    calls: set = field(default_factory=set)


def _functions(path: Path) -> dict[str, Func]:
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    lines = text.splitlines()
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            src = "\n".join(lines[start - 1:node.end_lineno])
            calls = {n.func.id for n in ast.walk(node)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            out[node.name] = Func(node.name, path, start, src, calls)
    return out


def _module_candidates(test_file: Path, roots: list[Path]) -> list[Path]:
    tree = ast.parse(test_file.read_text(encoding="utf-8", errors="replace"))
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
        elif isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
    found = []
    search = roots + [test_file.parent, test_file.parent.parent, Path.cwd(), Path.cwd() / "src"]
    for m in mods:
        rel = Path(*m.split("."))
        for base in search:
            for cand in (base / f"{rel}.py", base / rel / "__init__.py"):
                if cand.is_file() and cand.resolve() not in {f.resolve() for f in found}:
                    found.append(cand)
    return found


@dataclass
class Case:
    test_name: str
    test_file: Path
    test_line: int
    test_code: str
    func: Func | None
    func_code: str = ""
    line_map: list = field(default_factory=list)  # snippet line -> (path, file line)


def _imports_used(tree: ast.Module, fn: ast.FunctionDef, lines: list[str]) -> list[str]:
    used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = {(a.asname or a.name).split(".")[0] for a in node.names}
            if names & used:
                keep.append("\n".join(lines[node.lineno - 1:node.end_lineno]))
    return keep


def collect(test_file: Path, roots: list[Path]) -> list[Case]:
    text = test_file.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text)
    lines = text.splitlines()
    funcs: dict[str, Func] = {}
    for mod in _module_candidates(test_file, roots):
        funcs.update(_functions(mod))
    local = _functions(test_file)
    cases = []
    for node in ast.walk(tree):
        if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.startswith("test")):
            continue
        start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
        body = "\n".join(lines[node.lineno - 1:node.end_lineno])
        indent = len(body) - len(body.lstrip())
        body = "\n".join(l[indent:] if len(l) >= indent else l.lstrip() for l in body.split("\n"))
        imports = _imports_used(tree, node, lines)
        test_code = ("\n".join(imports) + "\n\n\n" if imports else "") + body
        called = [n.func.id for n in ast.walk(node)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        target = next((funcs[c] for c in called if c in funcs), None) or \
            next((local[c] for c in called if c in local and not c.startswith("test")), None)
        case = Case(node.name, test_file, start, test_code, target)
        if target:
            snippet, lmap = [], []
            pool = {**local, **funcs}
            parts = [target] + [pool[c] for c in sorted(target.calls) if c in pool and c != target.name]
            for f in parts:
                if snippet:
                    snippet += ["", ""]
                    lmap += [None, None]
                for k, l in enumerate(f.source.split("\n")):
                    snippet.append(l)
                    lmap.append((f.path, f.start + k))
            case.func_code, case.line_map = "\n".join(snippet), lmap
        cases.append(case)
    return cases


# --------------------------------------------------------------------------- model
class Model:
    def __init__(self, repo: str, filename: str, gguf: str | None, n_ctx: int = 4096):
        try:
            from llama_cpp import Llama
        except ImportError:
            sys.exit("The model needs llama-cpp-python:  pip install 'test-theater[model]'\n"
                     "(or run with --linter-only)")
        kw = dict(n_ctx=n_ctx, logits_all=True, verbose=False)
        self.llm = Llama(model_path=gguf, **kw) if gguf else \
            Llama.from_pretrained(repo_id=repo, filename=filename, **kw)

    def classify(self, func_code: str, test_code: str) -> dict:
        out = self.llm.create_completion(chatml_prompt(func_code, test_code), max_tokens=64,
                                         temperature=0.0, logprobs=20, stop=["<|im_end|>"])
        ch = out["choices"][0]
        top = (ch.get("logprobs") or {}).get("top_logprobs") or [{}]
        lh = lm = -math.inf
        for tok, lp in top[0].items():
            if tok.strip() and " hollow".startswith(tok):
                lh = max(lh, lp)
            elif tok.strip() and " meaningful".startswith(tok):
                lm = max(lm, lp)
        if lh == lm == -math.inf:
            p = None
        else:
            p = 1.0 / (1.0 + math.exp(lm - lh)) if lm > -math.inf else 1.0
        verdict, reason = parse(VERDICT_PREFIX + ch["text"])
        if p is not None:
            verdict = "hollow" if p >= 0.5 else "meaningful"
        return {"verdict": verdict, "p_hollow": p, "reason": reason}


def _localize(reason: str, case: Case) -> str:
    def sub(m):
        n = int(m.group(1))
        if 1 <= n <= len(case.line_map) and case.line_map[n - 1]:
            path, line = case.line_map[n - 1]
            return f"{path.name}:{line}"
        return m.group(0)
    return re.sub(r"line (\d+)", sub, reason)


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="test-theater", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="test files or directories")
    ap.add_argument("--src", action="append", default=[], help="source root(s) to resolve imports")
    ap.add_argument("--linter-only", action="store_true", help="static smell rules, no model")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--gguf", help="path to a local .gguf instead of downloading")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-fail", action="store_true", help="exit 0 even if hollow tests are found")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    a = ap.parse_args(argv)

    files = []
    for p in map(Path, a.paths):
        files += sorted(p.rglob("test_*.py")) + sorted(p.rglob("*_test.py")) if p.is_dir() else [p]
    roots = [Path(s) for s in a.src]
    model = None if a.linter_only else Model(a.repo, a.file, a.gguf)

    results, hollow = [], 0
    for f in files:
        for c in collect(f, roots):
            sm = smells(c.test_code, c.func.name if c.func else "")
            r = {"file": str(c.test_file), "line": c.test_line, "test": c.test_name,
                 "target": c.func.name if c.func else None, "smells": sm}
            if model and c.func:
                m = model.classify(c.func_code, c.test_code)
                is_h = m["p_hollow"] >= a.threshold if m["p_hollow"] is not None \
                    else m["verdict"] == "hollow"
                r.update(verdict="hollow" if is_h else "meaningful", p_hollow=m["p_hollow"],
                         reason=_localize(m["reason"], c))
            else:
                r.update(verdict="hollow" if sm else "meaningful", p_hollow=None,
                         reason=", ".join(sm) if sm else
                         ("no function under test found" if model and not c.func else ""))
                if sm and not c.func:
                    r["reason"] = "never calls code from the module under test (" + ", ".join(sm) + ")"
                if model and not c.func and not sm:
                    r["verdict"] = "skipped"
            hollow += r["verdict"] == "hollow"
            results.append(r)

    if a.json:
        print(json.dumps(results, indent=1))
    else:
        for r in results:
            tag = {"hollow": "HOLLOW    ", "meaningful": "ok        ", "skipped": "skipped   "}[r["verdict"]]
            p = f"{r['p_hollow']:.2f}" if r["p_hollow"] is not None else "  - "
            print(f"{tag}{p}  {r['file']}:{r['line']}  {r['test']}"
                  + (f"\n              {r['reason']}" if r["reason"] else ""))
        print(f"\n{hollow} hollow / {len(results)} tests")
    return 1 if hollow and not a.no_fail else 0


if __name__ == "__main__":
    sys.exit(main())
