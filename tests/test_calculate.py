import pytest

from finance_agent.core.calculate import CalculationError, safe_calculate


def test_basic_arithmetic() -> None:
    assert safe_calculate("(2634263 - 2345901) / 2345901 * 100") == pytest.approx(
        12.2915,
        rel=1e-3,
    )


def test_rejects_unsafe_expression() -> None:
    with pytest.raises(CalculationError):
        safe_calculate("__import__('os').system('ls')")


def test_division_by_zero() -> None:
    with pytest.raises(CalculationError):
        safe_calculate("1 / 0")
