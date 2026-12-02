---
license: apache-2.0
base_model: Qwen/Qwen3-0.6b
datasets:
  - ashishjsharda/test-theater-mutation-labeled
language:
  - en
library_name: transformers
pipeline_tag: text-generation
tags:
  - code
  - testing
  - mutation-testing
  - test-smells
  - coding-agents
  - gguf
---

# Test-Theater Detector (Qwen3-0.6b)

Coding agents are good at writing tests that pass and bad at writing tests that check anything. Engineers call this **test theater**: green CI, no protection.

Give this model a function and one unit test. It says whether the test is **meaningful** (it would fail if the function's behaviour broke) or **hollow** (it would keep passing), with a one-line reason that cites a specific line of the function.

```
verdict: hollow
reason: still passes if line 17: `account < 0` -> `account <= 0`
```

It is small enough to run on a laptop CPU through llama.cpp, so it fits in a pre-commit hook or CI step.

## Labels come from mutation testing, not opinion

Each training label is measured:

1. Generate single-site mutants of the function (`<` → `<=`, `+` → `-`, `and` → `or`, negated conditions, changed constants, …).
2. Drop **equivalent mutants**: a mutant is kept only if a strong reference suite (EvalPlus's extended inputs, up to 80 per function) detects it. Mutants nothing can detect would otherwise make good tests look hollow.
3. Run each test against the original (it must pass) and every surviving mutant.
4. A test is **meaningful** if at least one of its *assertions* fails on a behaviour-changing mutant. Crashes and timeouts don't count, because a smoke test that only notices exceptions checks no behaviour. Mutants that return `None` don't count either, since any value check catches them.
5. The reason in the training target is ground truth: for a hollow test, a mutant that survived; for a meaningful test, one its assertions caught.

## Evaluation

The test split uses **functions never seen in training** (split by function, not by test) and adds four **theater patterns never seen in training** (`truthy`, `early_return`, `input_unchanged`, `loose_tolerance`) to measure generalization beyond the training templates.

Baselines:
- **smell_linter**: a static rule set from published test-smell catalogues (Unknown Test, Redundant Assertion, Exception Handling, unasserted SUT result, weak assertions).
- **tfidf_logreg**: character n-gram logistic regression trained on the same data.
- **zeroshot**: the same Qwen3 base model, prompted, no fine-tuning.
- **no_assert_rule** and **majority_class**.


### all

| model | n | hollow | acc | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|---|---|
| finetuned_qwen3-0.6b | 1215 | 775 | 0.882 | 0.989 | 0.825 | 0.899 | 0.980 |
| majority_class | 1215 | 775 | 0.638 | 0.638 | 1.000 | 0.779 | 0.500 |
| no_assert_rule | 1215 | 775 | 0.412 | 1.000 | 0.077 | 0.144 | – |
| smell_linter | 1215 | 775 | 0.750 | 0.982 | 0.619 | 0.759 | – |
| tfidf_logreg | 1215 | 775 | 0.829 | 0.966 | 0.759 | 0.850 | 0.941 |
| zeroshot_qwen3-0.6b | 1215 | 775 | 0.362 | – | 0.000 | 0.000 | 0.651 |

### assertive (example-based tests)

| model | n | hollow | acc | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|---|---|
| finetuned_qwen3-0.6b | 451 | 23 | 0.965 | 0.769 | 0.435 | 0.556 | 0.856 |
| majority_class | 451 | 23 | 0.051 | 0.051 | 1.000 | 0.097 | 0.500 |
| no_assert_rule | 451 | 23 | 0.949 | – | 0.000 | 0.000 | – |
| smell_linter | 451 | 23 | 0.949 | – | 0.000 | 0.000 | – |
| tfidf_logreg | 451 | 23 | 0.947 | 0.471 | 0.348 | 0.400 | 0.734 |
| zeroshot_qwen3-0.6b | 451 | 23 | 0.949 | – | 0.000 | 0.000 | 0.749 |

### seen theater families

| model | n | hollow | acc | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|---|---|
| finetuned_qwen3-0.6b | 458 | 449 | 0.987 | 0.991 | 0.996 | 0.993 | – |
| majority_class | 458 | 449 | 0.980 | 0.980 | 1.000 | 0.990 | – |
| no_assert_rule | 458 | 449 | 0.151 | 1.000 | 0.134 | 0.236 | – |
| smell_linter | 458 | 449 | 0.834 | 0.977 | 0.851 | 0.910 | – |
| tfidf_logreg | 458 | 449 | 0.871 | 0.978 | 0.889 | 0.931 | – |
| zeroshot_qwen3-0.6b | 458 | 449 | 0.020 | – | 0.000 | 0.000 | – |

### held-out theater families

| model | n | hollow | acc | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|---|---|
| finetuned_qwen3-0.6b | 306 | 303 | 0.605 | 1.000 | 0.601 | 0.751 | – |
| majority_class | 306 | 303 | 0.990 | 0.990 | 1.000 | 0.995 | – |
| no_assert_rule | 306 | 303 | 0.010 | – | 0.000 | 0.000 | – |
| smell_linter | 306 | 303 | 0.330 | 1.000 | 0.323 | 0.489 | – |
| tfidf_logreg | 306 | 303 | 0.592 | 0.984 | 0.597 | 0.743 | – |
| zeroshot_qwen3-0.6b | 306 | 303 | 0.010 | – | 0.000 | 0.000 | – |

### accuracy by test family (test split)

| family | n | % hollow | finetuned_qwen3-0.6b | majority_class | no_assert_rule | smell_linter | tfidf_logreg | zeroshot_qwen3-0.6b |
|---|---|---|---|---|---|---|---|---|
| commented_out | 63 | 100% | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 |
| early_return | 77 | 97% | 0.429 | 0.974 | 0.026 | 0.026 | 0.831 | 0.026 |
| empty_cases | 51 | 100% | 1.000 | 1.000 | 0.000 | 0.000 | 0.980 | 0.000 |
| eq_multi | 77 | 0% | 0.987 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| eq_single | 154 | 4% | 0.968 | 0.039 | 0.961 | 0.961 | 0.929 | 0.961 |
| eq_table | 69 | 1% | 0.986 | 0.014 | 0.986 | 0.986 | 0.986 | 0.986 |
| eq_trivial | 74 | 18% | 0.932 | 0.176 | 0.824 | 0.824 | 0.878 | 0.824 |
| eq_var | 77 | 4% | 0.948 | 0.039 | 0.961 | 0.961 | 0.961 | 0.961 |
| input_unchanged | 77 | 100% | 1.000 | 1.000 | 0.000 | 1.000 | 0.312 | 0.000 |
| loose_tolerance | 75 | 99% | 0.213 | 0.987 | 0.013 | 0.013 | 0.560 | 0.013 |
| mock_sut | 60 | 100% | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 |
| no_assert | 60 | 100% | 1.000 | 1.000 | 1.000 | 1.000 | 0.733 | 0.000 |
| not_none | 55 | 100% | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 |
| swallowed | 58 | 100% | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 0.000 |
| tautology | 54 | 100% | 1.000 | 1.000 | 0.000 | 0.704 | 0.389 | 0.000 |
| truthy | 77 | 100% | 0.766 | 1.000 | 0.000 | 0.273 | 0.662 | 0.000 |
| type_only | 57 | 84% | 0.895 | 0.842 | 0.158 | 0.842 | 0.842 | 0.158 |

Reason grounding (correct verdicts whose reason cites a line where a mutant really survived / was caught): finetuned_qwen3-0.6b 95.0% of 1072, zeroshot_qwen3-0.6b 100.0% of 4

Spearman correlation between p(hollow) and behavioural mutation score (more negative = better calibrated to how much the test actually checks): finetuned_qwen3-0.6b -0.802, tfidf_logreg -0.721, zeroshot_qwen3-0.6b -0.303


## Use

```bash
pip install "test-theater[model]"
test-theater tests/test_pricing.py
```

Output format: one line per test with the verdict, `p_hollow` and location, plus the reason, with line numbers mapped back to your source file. The exit code is 1 if any test is hollow.

Or with llama.cpp directly. The prompt format is in [`testtheater/prompt.py`](https://github.com/ashishjsharda/test-theater/blob/main/testtheater/prompt.py): Qwen3 chat template, thinking disabled, function shown with line numbers.

## Limitations (read before citing numbers)

- **v0.1 data is benchmark-sized functions** (HumanEval+ and MBPP+): short, pure, single-file Python. Real codebases have fixtures, I/O, classes and mocks of collaborators, and accuracy there is untested.
- **Theater tests are generated from patterns I wrote.** The held-out families measure generalization to *unseen* patterns, but they're still author-designed. A slice of tests written by real coding agents is the next step.
- "Meaningful" is a low bar: one assertion catching one behavioural mutant. A meaningful test can still be weak. Use `p_hollow` as a graded signal.
- Python only.
- Reasons are usually grounded (see the reason-grounding rate above) but can cite the wrong line. Treat them as a pointer, not proof.

## Data and licenses

Functions and reference inputs come from HumanEval (MIT), HumanEval+ / MBPP+ from EvalPlus (Apache-2.0), and MBPP (CC-BY-4.0). The base model is Qwen3 (Apache-2.0). Code: MIT, at [github.com/ashishjsharda/test-theater](https://github.com/ashishjsharda/test-theater).

Built by [Ashish Sharda](https://www.linkedin.com/in/ashishjsharda).
