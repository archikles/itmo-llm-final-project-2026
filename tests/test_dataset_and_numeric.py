from finance_agent.evaluation.dataset import load_evaluation_cases
from finance_agent.evaluation.numeric import pick_predicted_value


def test_benchmark_counts() -> None:
    cases = load_evaluation_cases()
    assert len(cases) == 63
    labeled = [case for case in cases if case.evidence_groups]
    assert len(labeled) == 60
    numeric = [case for case in cases if case.answer_value is not None]
    assert len(numeric) == 29


def test_numeric_extraction_prefers_gold_scale() -> None:
    predicted = pick_predicted_value(
        "Net sales were $5,277.935 million.",
        gold=5277.935,
        unit="USD million",
        tolerance=0.0005,
    )
    assert predicted == 5277.935


def test_numeric_extraction_scales_thousands_and_skips_pages() -> None:
    predicted = pick_predicted_value(
        "Equity was 2,348,160. Sources: page 3.",
        gold=2348.16,
        unit="USD million",
        tolerance=0.0005,
    )
    assert predicted == 2348.16
    dollars = pick_predicted_value(
        "Depreciation was $119,862,000.",
        gold=119.862,
        unit="USD million",
        tolerance=0.0005,
    )
    assert dollars == 119.862
    year_safe = pick_predicted_value(
        "For Q1 2023 diluted EPS was $6.88.",
        gold=6.88,
        unit="USD/share",
        tolerance=0.005,
    )
    assert year_safe == 6.88
    outflow = pick_predicted_value(
        "Net cash used was $(296,249) thousand dollars.",
        gold=296.249,
        unit="USD million outflow",
        tolerance=0.0005,
    )
    assert abs(outflow) == 296.249
    form_name = pick_predicted_value(
        "Cash declined by $241.998 million. Sources: Q1 2024 Form 10-Q.",
        gold=241.998,
        unit="USD million",
        tolerance=0.0005,
    )
    assert form_name == 241.998
