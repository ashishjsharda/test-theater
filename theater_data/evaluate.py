"""Metrics + baselines.

  python -m theater_data.evaluate baselines           # heuristics + TF-IDF LR
  python -m theater_data.evaluate report preds/*.jsonl  # merge model predictions

A prediction file has one JSON line per test-split example, in test.jsonl order:
  {"verdict": "hollow"|"meaningful"|null, "p_hollow": float|null, "reason": str}
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from testtheater.smells import is_hollow  # noqa: E402

DATA, RES = ROOT / "data", ROOT / "results"
SLICES = {
    "all": lambda r: True,
    "assertive (example-based tests)": lambda r: r["family_kind"] == "assertive",
    "seen theater families": lambda r: r["family_kind"] == "theater",
    "held-out theater families": lambda r: r["family_kind"] == "heldout_theater",
}


def load(split):
    return [json.loads(l) for l in open(DATA / f"{split}.jsonl")]


def test_code(r):
    return re.search(r"Test:\n```python\n(.*)\n```", r["messages"][1]["content"], re.S).group(1)


def func_code(r):
    body = re.search(r"\(line-numbered\):\n```python\n(.*?)\n```", r["messages"][1]["content"],
                     re.S).group(1)
    return "\n".join(l.split("| ", 1)[1] if "| " in l else "" for l in body.split("\n"))


def auroc(y, s):
    pos = [v for v, t in zip(s, y) if t]
    neg = [v for v, t in zip(s, y) if not t]
    if len(pos) < 10 or len(neg) < 10:  # too few of one class to mean anything
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def spearman(a, b):
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else None


def metrics(rows, preds):
    out = {}
    for name, f in SLICES.items():
        idx = [i for i, r in enumerate(rows) if f(r)]
        if not idx:
            continue
        y = [rows[i]["label"] == "hollow" for i in idx]
        p = [preds[i].get("verdict") == "hollow" for i in idx]
        tp = sum(a and b for a, b in zip(y, p))
        fp = sum((not a) and b for a, b in zip(y, p))
        fn = sum(a and (not b) for a, b in zip(y, p))
        acc = sum(a == b for a, b in zip(y, p)) / len(idx)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None or rec is not None else None)
        m = {"n": len(idx), "hollow": sum(y), "accuracy": acc, "precision": prec,
             "recall": rec, "f1": f1}
        scores = [preds[i].get("p_hollow") for i in idx]
        if all(s is not None for s in scores):
            m["auroc"] = auroc(y, scores)
            if name == "all":
                m["spearman_vs_behavioral_score"] = spearman(
                    scores, [rows[i]["behavioral_score"] for i in idx])
        out[name] = m
    # reason grounding: when the verdict is right and the reason cites "line N",
    # is N a line where a behavioural mutant actually survived (hollow) / was
    # caught (meaningful)?
    cited = ok = 0
    for r, p in zip(rows, preds):
        m = re.search(r"line (\d+)", p.get("reason") or "")
        if not m or p.get("verdict") != r["label"]:
            continue
        cited += 1
        ok += int(m.group(1)) in (r["survivor_lines"] if r["label"] == "hollow"
                                   else r["killed_lines"])
    if cited:
        out["reason_line_grounded"] = {"cited": cited, "grounded": ok, "rate": ok / cited}
    unparsed = sum(1 for p in preds if p.get("verdict") is None)
    if unparsed:
        out["unparsed_outputs"] = unparsed
    return out


def per_family(rows, preds):
    fams = {}
    for r, p in zip(rows, preds):
        d = fams.setdefault(r["family"], {"n": 0, "hollow": 0, "correct": 0})
        d["n"] += 1
        d["hollow"] += r["label"] == "hollow"
        d["correct"] += (p.get("verdict") == "hollow") == (r["label"] == "hollow")
    return {k: {**v, "accuracy": v["correct"] / v["n"]} for k, v in sorted(fams.items())}


def run_baselines():
    train, test = load("train"), load("test")
    res = {}
    # majority class
    maj = max(["hollow", "meaningful"], key=lambda c: sum(r["label"] == c for r in train))
    res["majority_class"] = [{"verdict": maj, "p_hollow": float(maj == "hollow")} for _ in test]
    # no assertion statement
    res["no_assert_rule"] = [{"verdict": "hollow" if "assert" not in test_code(r) else "meaningful"}
                             for r in test]
    # test-smell linter
    res["smell_linter"] = [{"verdict": "hollow" if is_hollow(test_code(r), _entry(r)) else "meaningful"}
                           for r in test]
    # TF-IDF + logistic regression over the test code
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform([test_code(r) for r in train])
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
    clf.fit(Xtr, [r["label"] == "hollow" for r in train])
    ph = clf.predict_proba(vec.transform([test_code(r) for r in test]))[:, 1]
    res["tfidf_logreg"] = [{"verdict": "hollow" if s >= 0.5 else "meaningful", "p_hollow": float(s)}
                           for s in ph]
    RES.mkdir(exist_ok=True)
    (RES / "preds").mkdir(exist_ok=True)
    for name, preds in res.items():
        with open(RES / "preds" / f"{name}.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
    return report(sorted((RES / "preds").glob("*.jsonl")))


def _entry(r):
    return r["entry_point"]


def report(paths):
    test = load("test")
    all_m, fams = {}, {}
    for p in paths:
        p = Path(p)
        preds = [json.loads(l) for l in open(p)]
        assert len(preds) == len(test), f"{p.name}: {len(preds)} preds vs {len(test)} rows"
        all_m[p.stem] = metrics(test, preds)
        fams[p.stem] = per_family(test, preds)
    (RES / "metrics.json").write_text(json.dumps({"metrics": all_m, "per_family": fams}, indent=1))
    md = render_md(all_m, fams)
    (RES / "RESULTS.md").write_text(md)
    print(md)
    return all_m


def _f(x):
    return "–" if x is None else f"{x:.3f}"


def render_md(all_m, fams):
    lines = []
    for sl in SLICES:
        lines += [f"\n### {sl}\n", "| model | n | hollow | acc | precision | recall | F1 | AUROC |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, m in all_m.items():
            s = m.get(sl)
            if not s:
                continue
            lines.append(f"| {name} | {s['n']} | {s['hollow']} | {_f(s['accuracy'])} | "
                         f"{_f(s['precision'])} | {_f(s['recall'])} | {_f(s['f1'])} | "
                         f"{_f(s.get('auroc'))} |")
    lines += ["\n### accuracy by test family (test split)\n"]
    names = list(fams)
    fam_keys = sorted({k for v in fams.values() for k in v})
    lines += ["| family | n | % hollow | " + " | ".join(names) + " |",
              "|---|---|---|" + "---|" * len(names)]
    for k in fam_keys:
        any_m = next(v[k] for v in fams.values() if k in v)
        lines.append(f"| {k} | {any_m['n']} | {100 * any_m['hollow'] / any_m['n']:.0f}% | " +
                     " | ".join(_f(fams[n][k]["accuracy"]) if k in fams[n] else "–" for n in names) + " |")
    rg = {n: m["reason_line_grounded"] for n, m in all_m.items() if "reason_line_grounded" in m}
    if rg:
        lines += ["\nReason grounding (correct verdicts whose reason cites a line where a mutant "
                  "really survived / was caught): " +
                  ", ".join(f"{k} {v['rate']:.1%} of {v['cited']}" for k, v in rg.items())]
    sp = {n: m["all"].get("spearman_vs_behavioral_score") for n, m in all_m.items()
          if m["all"].get("spearman_vs_behavioral_score") is not None}
    if sp:
        lines += ["\nSpearman correlation between p(hollow) and behavioural mutation score "
                  "(more negative = better calibrated to how much the test actually checks): " +
                  ", ".join(f"{k} {v:.3f}" for k, v in sp.items())]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if sys.argv[1] == "baselines":
        run_baselines()
    else:
        report(sys.argv[2:])
