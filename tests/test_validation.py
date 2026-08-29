import pandas as pd

from src.data_generator import (
    generate_experiment_data,
)
from src.validation import (
    duplicate_check,
    missing_data_check,
    schema_check,
    srm_check,
    validate_experiment,
)


def test_schema():
    df = generate_experiment_data(1000)

    result = schema_check(df)

    assert result["passed"]


def test_duplicates():
    df = generate_experiment_data(1000)

    result = duplicate_check(df)

    assert result["passed"]


def test_missing_data():
    df = generate_experiment_data(1000)

    result = missing_data_check(df)

    assert result["passed"]


def test_srm():
    df = generate_experiment_data(10000)

    result = srm_check(df)

    assert result["passed"]


def test_full_validation():
    df = generate_experiment_data(10000)

    result = validate_experiment(df)

    assert result["overall_passed"]


def test_duplicate_detection():
    df = generate_experiment_data(100)

    df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True,
    )

    result = duplicate_check(df)

    assert not result["passed"]
    assert result["duplicated_users"] == 1