import numpy as np

from src.data_generator import (
    generate_experiment_data,
)
from src.statistics import (
    analyze_experiment,
    bootstrap_ci,
    conversion_test,
    revenue_test,
)


def test_conversion_output():
    df = generate_experiment_data(10000)

    result = conversion_test(df)

    assert "control_rate" in result
    assert "treatment_rate" in result
    assert "p_value" in result
    assert "ci_lower" in result
    assert "ci_upper" in result


def test_conversion_rates():
    df = generate_experiment_data(10000)

    result = conversion_test(df)

    assert 0 <= result["control_rate"] <= 1
    assert 0 <= result["treatment_rate"] <= 1


def test_bootstrap():
    control = np.arange(1, 101)
    treatment = control + 1

    result = bootstrap_ci(
        control,
        treatment,
        n_resamples=500,
    )

    assert (
        result["ci_lower"]
        <= result["estimate"]
        <= result["ci_upper"]
    )


def test_revenue():
    df = generate_experiment_data(10000)

    result = revenue_test(
        df,
        n_resamples=500,
    )

    assert "p_value" in result
    assert "bootstrap_ci_lower" in result
    assert "bootstrap_ci_upper" in result


def test_complete_analysis():
    df = generate_experiment_data(10000)

    result = analyze_experiment(
        df,
        n_resamples=500,
    )

    assert "conversion" in result
    assert "revenue" in result
    assert "guardrails" in result