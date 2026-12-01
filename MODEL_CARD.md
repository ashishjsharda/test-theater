---
license: apache-2.0
base_model: Qwen/Qwen3-{{SIZE}}
datasets:
  - {{HF_USER}}/test-theater-mutation-labeled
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

# Test-Theater Detector (Qwen3-{{SIZE}})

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

{{RESULTS}}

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
