# test-theater

**Flag hollow unit tests: tests that keep passing even when the code is broken.**

Coding agents write a lot of tests. Many of them are *test theater*: they call the function and assert nothing, assert `is not None`, mock the very thing they're testing, compare a result to itself, or swallow the assertion in a `try`. CI goes green and nothing is protected.

`test-theater` is a small local model (Qwen3-0.6B, GGUF, runs on CPU) plus a CLI. Give it a test file and it tells you, per test, whether the test is **meaningful** or **hollow**, and cites the line of your code where a bug would slip through. Output format (illustrative):

```
HOLLOW    tests/test_pricing.py:29  test_discount_rounding
          still passes if pricing.py:5: `price * (1 - percent / 100)` -> `price * (1 + percent / 100)`
```

## Why the labels are trustworthy: mutation testing

No human or LLM judged any test. Every label is measured:

1. **Mutate** the function, one site at a time (`<` → `<=`, `+` → `-`, `and` → `or`, negated conditions, changed constants, swapped `break`/`continue`, …).
2. **Drop equivalent mutants.** A mutant is kept only if a strong reference suite (EvalPlus extended inputs, up to 80 per function) detects it. This keeps no-op mutants from making good tests look hollow.
3. **Run each test** against the original (must pass) and every kept mutant.
4. A test is **meaningful** if at least one of its **assertions** fails on a behaviour-changing mutant. Crashes and timeouts don't count, because a smoke test that only notices exceptions checks no behaviour. Mutants that just return `None` don't count either, since any value check catches them.
5. The **reason** is ground truth too: a mutant that survived (hollow) or one an assertion caught (meaningful).

## Dataset (v0.1)

- 339 functions from HumanEval+ and MBPP+, with 4,304 tests (2,724 train / 365 val / 1,215 test), about 56% hollow.
- Tests come from **example-based generators** (single and multiple asserts, table-driven, trivial-input) and **theater generators** (no assertion, `is not None`, type-only, tautology, mocking the unit under test, swallowed assertion, empty case table, commented-out assert).
- The generator family is only for reporting. **The label always comes from mutation testing**, and labels cross families both ways: 24% of trivial-input example tests are hollow, and some type-only checks are meaningful.
- The split is **by function**. The test split also has **four theater patterns never seen in training** (`truthy`, `early_return`, `input_unchanged`, `loose_tolerance`) to measure generalization beyond templates.

## Results

Test split: 1,215 tests on 77 unseen functions. "Hollow" is the positive class.

| model | accuracy | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|
| majority class | 0.638 | 0.638 | 1.000 | 0.779 | 0.500 |
| "no `assert`" rule | 0.412 | 1.000 | 0.077 | 0.144 | – |
| test-smell linter (tsDetect-style rules) | 0.750 | 0.982 | 0.619 | 0.759 | – |
| TF-IDF + logistic regression | 0.829 | 0.966 | 0.759 | 0.850 | 0.941 |
| Qwen3-0.6B zero-shot | 0.362 | – | 0.000 | 0.000 | 0.651 |
| **Qwen3-0.6B fine-tuned (this model)** | **0.882** | **0.989** | **0.825** | **0.899** | **0.980** |

By slice (recall on hollow tests):

| slice | fine-tuned | TF-IDF | linter | zero-shot |
|---|---|---|---|---|
| seen theater patterns (449) | **0.996** | 0.889 | 0.851 | 0.000 |
| subtle hollow tests: real asserts that check nothing (23) | **0.435** | 0.348 | 0.000 | 0.000 |
| theater patterns never seen in training (303) | **0.601** | 0.597 | 0.323 | 0.000 |

- **Precision 0.989:** it almost never flags a good test, which is what matters for a CI gate.
- **Reasons are grounded:** in 95.0% of 1,072 correct verdicts, the line the model cites really does hold a mutant that survived (hollow) or was caught (meaningful).
- **Calibrated:** `p_hollow` has a Spearman correlation of −0.80 with the measured behavioural mutation score (TF-IDF −0.72).
- **Where it's weak:** the unseen `loose_tolerance` pattern (`assert abs(result) < 10**12`), at 21% vs TF-IDF's 56%. It treats any numeric comparison as a real check. On unseen patterns overall it only ties TF-IDF. Fixing that is the v0.2 target.
- The untuned base model calls every test meaningful, so all of the skill comes from the mutation-labeled fine-tune.

Per-family breakdowns, the reason-grounding rate (how often a cited line really holds a surviving mutant) and the correlation between `p_hollow` and the measured mutation score are in [`results/RESULTS.md`](results/RESULTS.md).

## Use it

```bash
pip install "test-theater[model]"          # CLI + llama.cpp runtime
test-theater tests/                        # downloads the GGUF once (Q8_0, under 1 GB)
test-theater tests/test_pricing.py --src src/
test-theater tests/ --linter-only          # no model, static smell rules only
test-theater tests/ --json                 # machine-readable
```

Exit code 1 if any test is hollow, so it drops into CI. As a pre-commit hook:

```yaml
- repo: https://github.com/ashishjsharda/test-theater
  rev: v0.1.0
  hooks:
    - id: test-theater        # or test-theater-lint for the model-free rules
```

## Reproduce

```bash
scripts/fetch_raw.sh                         # EvalPlus HumanEval+ / MBPP+ releases
python -m theater_data.build                 # mutation-label everything (~8 min on 2 CPUs)
python -m theater_data.evaluate baselines    # heuristics + TF-IDF
# then run notebooks/train_colab.ipynb on a free Colab T4: zero-shot baseline, LoRA fine-tune,
# evaluation, GGUF export, push to the Hugging Face Hub
```

| path | what |
|---|---|
| `theater_data/mutate.py` | AST mutation engine |
| `theater_data/label.py` | equivalent-mutant filter + per-test labeling |
| `theater_data/testgen.py` | example-based and theater test generators |
| `theater_data/evaluate.py` | metrics, baselines, results tables |
| `testtheater/` | the pip package: prompt format, smell linter, CLI |
| `notebooks/train_colab.ipynb` | fine-tune + evaluate + publish |

## Limitations

- v0.1 functions are benchmark-sized: short, pure, single-file Python. Accuracy on real codebases with fixtures, I/O and classes is untested.
- Theater tests are generated from author-written patterns. The held-out families test generalization to new patterns, but those are author-written too.
- "Meaningful" is a low bar: one assertion catching one behavioural mutant. Use `p_hollow` as a graded signal.

## Roadmap

- **Agent-written slice:** have coding agents write tests for real functions, label them with the same pipeline, and measure how much test theater they actually produce.
- Real-repo functions (pytest suites from permissively licensed projects).
- A change-receipt integration: flag hollow tests in an agent's diff before merge.

## Credits and licenses

Code MIT. Data from HumanEval (MIT), EvalPlus HumanEval+ / MBPP+ (Apache-2.0) and MBPP (CC-BY-4.0). Base model Qwen3 (Apache-2.0).

Built by [Ashish Sharda](https://www.linkedin.com/in/ashishjsharda).
