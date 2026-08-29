from src.data_generator import (
    generate_experiment_data,
)
from src.validation import (
    validate_experiment,
)
from src.statistics import (
    analyze_experiment,
)
from src.diagnostics import (
    run_diagnostics,
)
from src.power_analysis import (
    calculate_observed_power,
)
from src.decision_engine import (
    evaluate_experiment,
)


def test_decision_engine():
    df = generate_experiment_data(
        10000
    )

    validation = validate_experiment(
        df
    )

    statistics = analyze_experiment(
        df,
        n_resamples=300,
    )

    diagnostics = run_diagnostics(
        df
    )

    conversion = statistics[
        "conversion"
    ]

    power = calculate_observed_power(
        conversion["control_rate"],
        conversion["treatment_rate"],
        conversion["control_users"],
        conversion["treatment_users"],
    )

    result = evaluate_experiment(
        validation,
        statistics,
        diagnostics,
        power,
    )

    assert 0 <= result[
        "trust_score"
    ] <= 100

    assert result[
        "confidence"
    ]

    assert result[
        "decision"
    ]["recommendation"]