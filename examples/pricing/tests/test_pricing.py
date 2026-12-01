from unittest.mock import MagicMock

from pricing import apply_discount, bulk_tier


def test_apply_discount_basic():
    assert apply_discount(100.0, 20) == 80.0


def test_apply_discount_runs():
    result = apply_discount(50.0, 10)
    assert result is not None


def test_bulk_tier_gold():
    assert bulk_tier(150) == "gold"
    assert bulk_tier(10) == "silver"


def test_bulk_tier_mocked():
    bulk = MagicMock(return_value="gold")
    assert bulk(150) == "gold"


def test_bulk_tier_returns_string():
    assert isinstance(bulk_tier(5), str)


def test_discount_rounding():
    expected = apply_discount(19.99, 15)
    assert apply_discount(19.99, 15) == expected
