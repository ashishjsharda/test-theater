def apply_discount(price: float, percent: float) -> float:
    """Return price after a percentage discount, never below zero."""
    if percent < 0 or percent > 100:
        raise ValueError("percent must be between 0 and 100")
    discounted = price * (1 - percent / 100)
    return max(round(discounted, 2), 0.0)


def bulk_tier(quantity: int) -> str:
    if quantity >= 100:
        return "gold"
    if quantity >= 10:
        return "silver"
    return "standard"
