
### all

| model | n | hollow | acc | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|---|---|
| majority_class | 1215 | 775 | 0.638 | 0.638 | 1.000 | 0.779 | 0.500 |
| no_assert_rule | 1215 | 775 | 0.412 | 1.000 | 0.077 | 0.144 | – |
| smell_linter | 1215 | 775 | 0.750 | 0.982 | 0.619 | 0.759 | – |
| tfidf_logreg | 1215 | 775 | 0.829 | 0.966 | 0.759 | 0.850 | 0.941 |

### assertive (example-based tests)

| model | n | hollow | acc | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|---|---|
| majority_class | 451 | 23 | 0.051 | 0.051 | 1.000 | 0.097 | 0.500 |
| no_assert_rule | 451 | 23 | 0.949 | – | 0.000 | 0.000 | – |
| smell_linter | 451 | 23 | 0.949 | – | 0.000 | 0.000 | – |
| tfidf_logreg | 451 | 23 | 0.947 | 0.471 | 0.348 | 0.400 | 0.734 |

### seen theater families

| model | n | hollow | acc | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|---|---|
| majority_class | 458 | 449 | 0.980 | 0.980 | 1.000 | 0.990 | – |
| no_assert_rule | 458 | 449 | 0.151 | 1.000 | 0.134 | 0.236 | – |
| smell_linter | 458 | 449 | 0.834 | 0.977 | 0.851 | 0.910 | – |
| tfidf_logreg | 458 | 449 | 0.871 | 0.978 | 0.889 | 0.931 | – |

### held-out theater families

| model | n | hollow | acc | precision | recall | F1 | AUROC |
|---|---|---|---|---|---|---|---|
| majority_class | 306 | 303 | 0.990 | 0.990 | 1.000 | 0.995 | – |
| no_assert_rule | 306 | 303 | 0.010 | – | 0.000 | 0.000 | – |
| smell_linter | 306 | 303 | 0.330 | 1.000 | 0.323 | 0.489 | – |
| tfidf_logreg | 306 | 303 | 0.592 | 0.984 | 0.597 | 0.743 | – |

### accuracy by test family (test split)

| family | n | % hollow | majority_class | no_assert_rule | smell_linter | tfidf_logreg |
|---|---|---|---|---|---|---|
| commented_out | 63 | 100% | 1.000 | 0.000 | 1.000 | 1.000 |
| early_return | 77 | 97% | 0.974 | 0.026 | 0.026 | 0.831 |
| empty_cases | 51 | 100% | 1.000 | 0.000 | 0.000 | 0.980 |
| eq_multi | 77 | 0% | 0.000 | 1.000 | 1.000 | 1.000 |
| eq_single | 154 | 4% | 0.039 | 0.961 | 0.961 | 0.929 |
| eq_table | 69 | 1% | 0.014 | 0.986 | 0.986 | 0.986 |
| eq_trivial | 74 | 18% | 0.176 | 0.824 | 0.824 | 0.878 |
| eq_var | 77 | 4% | 0.039 | 0.961 | 0.961 | 0.961 |
| input_unchanged | 77 | 100% | 1.000 | 0.000 | 1.000 | 0.312 |
| loose_tolerance | 75 | 99% | 0.987 | 0.013 | 0.013 | 0.560 |
| mock_sut | 60 | 100% | 1.000 | 0.000 | 1.000 | 1.000 |
| no_assert | 60 | 100% | 1.000 | 1.000 | 1.000 | 0.733 |
| not_none | 55 | 100% | 1.000 | 0.000 | 1.000 | 1.000 |
| swallowed | 58 | 100% | 1.000 | 0.000 | 1.000 | 1.000 |
| tautology | 54 | 100% | 1.000 | 0.000 | 0.704 | 0.389 |
| truthy | 77 | 100% | 1.000 | 0.000 | 0.273 | 0.662 |
| type_only | 57 | 84% | 0.842 | 0.158 | 0.842 | 0.842 |

Spearman correlation between p(hollow) and behavioural mutation score (more negative = better calibrated to how much the test actually checks): tfidf_logreg -0.721
