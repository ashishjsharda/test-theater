"""Prompt format shared by dataset building, training, evaluation and the CLI."""
from __future__ import annotations

SYSTEM = (
    "You review unit tests. You are given a function and one test for it. "
    "Decide whether the test is MEANINGFUL (it would fail if the function's behaviour "
    "were broken) or HOLLOW (it would keep passing even if the function's behaviour "
    "were broken: test theater). Answer in exactly two lines:\n"
    "verdict: meaningful|hollow\n"
    "reason: <one line, citing a line of the function>"
)

VERDICT_PREFIX = "verdict:"


def number_lines(code: str) -> str:
    lines = code.rstrip("\n").split("\n")
    w = len(str(len(lines)))
    return "\n".join(f"{i + 1:>{w}}| {l}" for i, l in enumerate(lines))


def user_message(func_code: str, test_code: str) -> str:
    return (
        "Function under test (line-numbered):\n```python\n"
        f"{number_lines(func_code)}\n```\n\n"
        f"Test:\n```python\n{test_code.rstrip()}\n```"
    )


def target(verdict: str, mutant_desc: str | None) -> str:
    if verdict == "hollow":
        reason = (f"still passes if {mutant_desc}" if mutant_desc
                  else "checks no behaviour of the function")
    else:
        reason = f"fails if {mutant_desc}" if mutant_desc else "checks the function's output"
    return f"verdict: {verdict}\nreason: {reason}"


def messages(func_code: str, test_code: str, answer: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(func_code, test_code)}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def parse(text: str) -> tuple[str | None, str]:
    verdict, reason = None, ""
    for line in text.strip().splitlines():
        low = line.strip().lower()
        if low.startswith("verdict:"):
            v = low.split(":", 1)[1].strip()
            verdict = "hollow" if v.startswith("hollow") else (
                "meaningful" if v.startswith("meaningful") else None)
        elif low.startswith("reason:"):
            reason = line.split(":", 1)[1].strip()
    return verdict, reason
