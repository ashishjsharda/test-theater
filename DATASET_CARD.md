---
license: cc-by-4.0
task_categories:
  - text-classification
language:
  - en
tags:
  - code
  - testing
  - mutation-testing
  - test-smells
pretty_name: Test Theater (mutation-labeled unit tests)
---

# Test Theater: mutation-labeled unit tests

Python unit tests paired with the function they test, each labeled **meaningful** or **hollow** by running mutation testing, not by human or LLM judgement.

A test is **meaningful** if at least one of its assertions fails on a behaviour-changing mutant of the function. Crashes and timeouts don't count, and neither do mutants that only return `None`. Mutants that a strong reference suite (EvalPlus extended inputs) can't detect are treated as equivalent and dropped.

## Splits

Splits are by **function**, so no function appears in more than one split. The test split also contains four theater families never present in train/val (`truthy`, `early_return`, `input_unchanged`, `loose_tolerance`).

## Fields

`train/val/test` (chat format, ready for SFT):
- `messages`: system / user (line-numbered function + test) / assistant (`verdict: ...\nreason: ...`)
- `label`: `hollow` | `meaningful`
- `family`, `family_kind` (`assertive` | `theater` | `heldout_theater`): how the test was generated (reporting only, never the label)
- `mutation_score`: classic score (any failure counts)
- `behavioral_score`: share of behavioural mutants caught by an assertion
- `survivor_lines`, `killed_lines`: function lines with surviving / caught mutants (used to grade reasons)

`raw/labeled.jsonl` adds full survivor and killed mutant descriptions per test.

## Sources

HumanEval (MIT), HumanEval+ and MBPP+ (EvalPlus, Apache-2.0), MBPP (CC-BY-4.0). Generation and labeling code: [github.com/ashishjsharda/test-theater](https://github.com/ashishjsharda/test-theater).
