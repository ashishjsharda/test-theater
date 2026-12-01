from theater_data.label import label_problem
from theater_data.mutate import generate_mutants
from theater_data.sources import Problem
from testtheater.prompt import parse, user_message
from testtheater.smells import smells

BELOW_ZERO = '''def below_zero(ops):
    total = 0
    for op in ops:
        total += op
        if total < 0:
            return True
    return False
'''


def _problem():
    cases = [([[]], False), ([[1, -2]], True), ([[1, 2, -3]], False), ([[5, -6, 1]], True),
             ([[-1]], True), ([[0, 0]], False)]
    return Problem("demo/1", "demo", BELOW_ZERO, "below_zero", 0.0, cases)


def test_mutants_are_single_site_and_described():
    ms = generate_mutants(BELOW_ZERO)
    descs = [m.desc for m in ms]
    assert "line 5: `total < 0` -> `total <= 0`" in descs
    assert all(m.source != BELOW_ZERO for m in ms)


def test_labels_separate_real_and_hollow_tests():
    tests = [
        {"family": "real", "family_kind": "assertive",
         "test_code": "def test_a():\n    assert below_zero([1, -2]) is True\n    assert below_zero([1, -1]) is False\n"},
        {"family": "smoke", "family_kind": "theater",
         "test_code": "def test_b():\n    below_zero([1, -2])\n"},
        {"family": "swallowed", "family_kind": "theater",
         "test_code": "def test_c():\n    try:\n        assert below_zero([1, -2]) is True\n    except AssertionError:\n        pass\n"},
    ]
    out = {t["family"]: t for t in label_problem(_problem(), tests)["tests"]}
    assert out["real"]["n_behavioral_killed"] > 0
    assert out["smoke"]["n_behavioral_killed"] == 0
    assert out["swallowed"]["n_behavioral_killed"] == 0


def test_failing_test_is_dropped():
    tests = [{"family": "wrong", "family_kind": "assertive",
              "test_code": "def test_d():\n    assert below_zero([]) is True\n"}]
    res = label_problem(_problem(), tests)
    assert res["tests"] == []
    assert res["n_dropped_tests"] == 1


def test_smell_rules():
    assert smells("def test_x():\n    f(1)\n", "f") == ["unknown_test"]
    assert "redundant_assertion" in smells("def test_x():\n    assert f(1) == f(1)\n", "f")
    assert smells("def test_x():\n    assert f(1) == 2\n", "f") == []


def test_prompt_parse_roundtrip():
    assert parse("verdict: hollow\nreason: still passes if line 2") == ("hollow", "still passes if line 2")
    assert user_message("def f():\n    return 1\n", "def test_f():\n    assert f() == 1\n").count("| ") == 2
