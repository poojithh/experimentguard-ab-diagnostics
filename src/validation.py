"""
ExperimentGuard - Experiment Validation Module

Validates experiment data before statistical analysis.

Validation checks:
1. Schema validity
2. Duplicate users
3. Missing data
4. Sample Ratio Mismatch (SRM)
5. Baseline balance
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, chisquare, ttest_ind


# ============================================================
# Configuration
# ============================================================

EXPECTED_COLUMNS = [
    "user_id",
    "experiment_group",
    "experiment_day",
    "device",
    "traffic_source",
    "user_type",
    "pre_sessions",
    "checkout_started",
    "converted",
    "revenue",
    "cart_abandoned",
    "payment_failed",
    "page_load_time",
]

EXPECTED_GROUPS = ["A", "B"]

EXPECTED_ALLOCATION = {
    "A": 0.50,
    "B": 0.50,
}

CATEGORICAL_BALANCE_COLUMNS = [
    "device",
    "traffic_source",
    "user_type",
]

NUMERICAL_BALANCE_COLUMNS = [
    "pre_sessions",
]

# Practical imbalance thresholds.
#
# Cramer's V:
# < 0.10  -> negligible association
# 0.10-0.20 -> small association
# >= 0.20 -> potentially meaningful
#
# Standardized Mean Difference:
# < 0.10 -> generally considered well balanced
# 0.10-0.20 -> minor imbalance
# >= 0.20 -> potentially meaningful imbalance

CRAMERS_V_WARNING = 0.10
CRAMERS_V_FAILURE = 0.20

SMD_WARNING = 0.10
SMD_FAILURE = 0.20


# ============================================================
# 1. Schema Validation
# ============================================================

def schema_check(df: pd.DataFrame) -> dict:
    """Validate experiment dataset structure."""

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    extra_columns = [
        column
        for column in df.columns
        if column not in EXPECTED_COLUMNS
    ]

    invalid_groups = []

    if "experiment_group" in df.columns:
        invalid_groups = sorted(
            set(df["experiment_group"].dropna().unique())
            - set(EXPECTED_GROUPS)
        )

    passed = (
        len(missing_columns) == 0
        and len(invalid_groups) == 0
    )

    return {
        "check": "Schema",
        "passed": passed,
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "invalid_groups": invalid_groups,
    }


# ============================================================
# 2. Duplicate User Check
# ============================================================

def duplicate_check(df: pd.DataFrame) -> dict:
    """Detect duplicate rows and duplicate users."""

    duplicate_rows = int(
        df.duplicated().sum()
    )

    if "user_id" in df.columns:

        duplicated_user_mask = df["user_id"].duplicated(
            keep=False
        )

        duplicated_users = int(
            df.loc[
                duplicated_user_mask,
                "user_id"
            ].nunique()
        )

    else:
        duplicated_users = 0

    passed = (
        duplicate_rows == 0
        and duplicated_users == 0
    )

    return {
        "check": "Duplicate Users",
        "passed": passed,
        "duplicate_rows": duplicate_rows,
        "duplicated_users": duplicated_users,
        "duplicate_users": duplicated_users,
    }


# ============================================================
# 3. Missing Data Check
# ============================================================

def missing_data_check(df: pd.DataFrame) -> dict:
    """Check for missing values."""

    missing_by_column = df.isna().sum()

    total_missing = int(
        missing_by_column.sum()
    )

    missing_by_column = {
        column: int(value)
        for column, value in missing_by_column.items()
        if value > 0
    }

    return {
        "check": "Missing Data",
        "passed": total_missing == 0,
        "total_missing": total_missing,
        "missing_by_column": missing_by_column,
    }


# ============================================================
# 4. Sample Ratio Mismatch
# ============================================================

def srm_check(
    df: pd.DataFrame,
    expected_allocation: dict = EXPECTED_ALLOCATION,
    alpha: float = 0.05,
) -> dict:
    """
    Detect Sample Ratio Mismatch using a Chi-Square
    goodness-of-fit test.

    H0:
        Observed allocation follows expected allocation.

    H1:
        Observed allocation differs from expected allocation.
    """

    if "experiment_group" not in df.columns:
        raise ValueError(
            "experiment_group column is required."
        )

    observed_counts = (
        df["experiment_group"]
        .value_counts()
        .reindex(
            expected_allocation.keys(),
            fill_value=0,
        )
    )

    total_users = int(
        observed_counts.sum()
    )

    if total_users == 0:
        return {
            "check": "Sample Ratio Mismatch",
            "passed": False,
            "chi_square_statistic": np.nan,
            "p_value": np.nan,
            "observed_counts": {},
            "expected_counts": {},
            "observed_allocation": {},
            "expected_allocation": expected_allocation.copy(),
            "alpha": alpha,
        }

    expected_counts = np.array([
        total_users * expected_allocation[group]
        for group in expected_allocation
    ])

    observed_values = observed_counts.to_numpy(
        dtype=float
    )

    statistic, p_value = chisquare(
        f_obs=observed_values,
        f_exp=expected_counts,
    )

    observed_allocation = (
        observed_counts / total_users
    )

    passed = bool(
        p_value >= alpha
    )

    return {
        "check": "Sample Ratio Mismatch",
        "passed": passed,
        "chi_square_statistic": float(
            statistic
        ),
        "p_value": float(
            p_value
        ),
        "observed_counts": {
            group: int(
                observed_counts[group]
            )
            for group in expected_allocation
        },
        "expected_counts": {
            group: float(
                expected_counts[index]
            )
            for index, group
            in enumerate(expected_allocation)
        },
        "observed_allocation": {
            group: float(
                observed_allocation[group]
            )
            for group in expected_allocation
        },
        "expected_allocation":
            expected_allocation.copy(),
        "alpha": alpha,
    }


# ============================================================
# 5. Cramer's V
# ============================================================

def cramers_v(
    contingency_table: pd.DataFrame
) -> float:
    """
    Calculate Cramer's V for a contingency table.

    Cramer's V measures the strength of association between
    two categorical variables.
    """

    if contingency_table.empty:
        return 0.0

    if contingency_table.shape[0] < 2:
        return 0.0

    if contingency_table.shape[1] < 2:
        return 0.0

    chi2, _, _, _ = chi2_contingency(
        contingency_table
    )

    n = contingency_table.to_numpy().sum()

    if n == 0:
        return 0.0

    rows, columns = contingency_table.shape

    phi2 = chi2 / n

    correction = min(
        rows - 1,
        columns - 1
    )

    return float(
        np.sqrt(
            phi2 / correction
        )
    )


# ============================================================
# 6. Standardized Mean Difference
# ============================================================

def standardized_mean_difference(
    control: pd.Series,
    treatment: pd.Series,
) -> float:
    """
    Calculate Standardized Mean Difference (SMD).

    SMD = difference in means / pooled standard deviation.
    """

    control = control.dropna()
    treatment = treatment.dropna()

    if len(control) == 0 or len(treatment) == 0:
        return np.nan

    control_mean = control.mean()
    treatment_mean = treatment.mean()

    control_variance = control.var(ddof=1)
    treatment_variance = treatment.var(ddof=1)

    pooled_sd = np.sqrt(
        (
            control_variance
            + treatment_variance
        ) / 2
    )

    if pooled_sd == 0:
        return 0.0

    return float(
        abs(
            treatment_mean - control_mean
        ) / pooled_sd
    )


# ============================================================
# 7. Baseline Balance
# ============================================================

def balance_check(
    df: pd.DataFrame,
    alpha: float = 0.05,
) -> dict:
    """
    Check baseline balance between Control (A) and Treatment (B).

    Categorical variables:
        Chi-Square test + Cramer's V

    Numerical variables:
        Welch's t-test + Standardized Mean Difference

    Statistical significance alone does not determine failure.
    Practical effect size is also considered.
    """

    if "experiment_group" not in df.columns:
        raise ValueError(
            "experiment_group column is required."
        )

    control = df[
        df["experiment_group"] == "A"
    ]

    treatment = df[
        df["experiment_group"] == "B"
    ]

    results = {}

    # --------------------------------------------------------
    # Categorical variables
    # --------------------------------------------------------

    for column in CATEGORICAL_BALANCE_COLUMNS:

        if column not in df.columns:
            continue

        contingency_table = pd.crosstab(
            df[column],
            df["experiment_group"],
        )

        if contingency_table.shape[0] < 2:
            continue

        statistic, p_value, _, _ = (
            chi2_contingency(
                contingency_table
            )
        )

        effect_size = cramers_v(
            contingency_table
        )

        if effect_size >= CRAMERS_V_FAILURE:

            status = "FAIL"
            passed = False

        elif effect_size >= CRAMERS_V_WARNING:

            status = "WARNING"
            passed = True

        else:

            status = "PASS"
            passed = True

        results[column] = {
            "type": "categorical",
            "passed": passed,
            "status": status,
            "test": "Chi-Square",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "effect_size": effect_size,
            "effect_size_name": "Cramer's V",
        }

    # --------------------------------------------------------
    # Numerical variables
    # --------------------------------------------------------

    for column in NUMERICAL_BALANCE_COLUMNS:

        if column not in df.columns:
            continue

        control_values = (
            control[column]
            .dropna()
        )

        treatment_values = (
            treatment[column]
            .dropna()
        )

        statistic, p_value = ttest_ind(
            control_values,
            treatment_values,
            equal_var=False,
        )

        smd = standardized_mean_difference(
            control_values,
            treatment_values,
        )

        if smd >= SMD_FAILURE:

            status = "FAIL"
            passed = False

        elif smd >= SMD_WARNING:

            status = "WARNING"
            passed = True

        else:

            status = "PASS"
            passed = True

        results[column] = {
            "type": "numerical",
            "passed": passed,
            "status": status,
            "test": "Welch's t-test",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "effect_size": smd,
            "effect_size_name":
                "Standardized Mean Difference",
            "control_mean": float(
                control_values.mean()
            ),
            "treatment_mean": float(
                treatment_values.mean()
            ),
        }

    overall_passed = all(
        result["passed"]
        for result in results.values()
    )

    return {
        "check": "Baseline Balance",
        "passed": overall_passed,
        "variables": results,
        "alpha": alpha,
    }


# ============================================================
# 8. Complete Validation Pipeline
# ============================================================

def validate_experiment(
    df: pd.DataFrame,
    alpha: float = 0.05,
) -> dict:
    """Run all experiment validation checks."""

    schema_result = schema_check(df)

    if not schema_result["passed"]:
        return {
            "overall_passed": False,
            "schema": schema_result,
            "duplicates": None,
            "missing_data": None,
            "srm": None,
            "balance": None,
        }

    duplicate_result = duplicate_check(df)

    missing_result = missing_data_check(df)

    srm_result = srm_check(
        df,
        alpha=alpha,
    )

    balance_result = balance_check(
        df,
        alpha=alpha,
    )

    overall_passed = all([
        schema_result["passed"],
        duplicate_result["passed"],
        missing_result["passed"],
        srm_result["passed"],
        balance_result["passed"],
    ])

    return {
        "overall_passed": overall_passed,
        "schema": schema_result,
        "duplicates": duplicate_result,
        "missing_data": missing_result,
        "srm": srm_result,
        "balance": balance_result,
    }


# ============================================================
# 9. Console Report
# ============================================================

def print_validation_report(
    report: dict
) -> None:
    """Print a human-readable validation report."""

    print("=" * 60)
    print(
        "EXPERIMENTGUARD - EXPERIMENT VALIDATION"
    )
    print("=" * 60)

    print(
        f"\nOverall Validation: "
        f"{'PASS' if report['overall_passed'] else 'FAIL'}"
    )

    # --------------------------------------------------------
    # Schema
    # --------------------------------------------------------

    schema = report["schema"]

    print("\nSchema:")
    print(
        "PASS"
        if schema["passed"]
        else "FAIL"
    )

    if schema["missing_columns"]:
        print(
            f"Missing columns: "
            f"{schema['missing_columns']}"
        )

    if schema["extra_columns"]:
        print(
            f"Extra columns: "
            f"{schema['extra_columns']}"
        )

    if schema["invalid_groups"]:
        print(
            f"Invalid groups: "
            f"{schema['invalid_groups']}"
        )

    # --------------------------------------------------------
    # Duplicate users
    # --------------------------------------------------------

    duplicates = report["duplicates"]

    if duplicates is not None:

        print("\nDuplicate Users:")

        print(
            "PASS"
            if duplicates["passed"]
            else "FAIL"
        )

        print(
            f"Duplicate rows: "
            f"{duplicates['duplicate_rows']}"
        )

        print(
            f"Unique duplicated users: "
            f"{duplicates['duplicated_users']}"
        )

    # --------------------------------------------------------
    # Missing data
    # --------------------------------------------------------

    missing = report["missing_data"]

    if missing is not None:

        print("\nMissing Data:")

        print(
            "PASS"
            if missing["passed"]
            else "FAIL"
        )

        print(
            f"Total missing values: "
            f"{missing['total_missing']}"
        )

    # --------------------------------------------------------
    # SRM
    # --------------------------------------------------------

    srm = report["srm"]

    if srm is not None:

        print("\nSample Ratio Mismatch:")

        print(
            "PASS"
            if srm["passed"]
            else "FAIL"
        )

        print(
            f"Chi-square statistic: "
            f"{srm['chi_square_statistic']:.4f}"
        )

        print(
            f"p-value: "
            f"{srm['p_value']:.6f}"
        )

        print("\nObserved Allocation:")

        for group, proportion in (
            srm["observed_allocation"].items()
        ):
            print(
                f"  {group}: "
                f"{proportion:.4%}"
            )

        print("\nExpected Allocation:")

        for group, proportion in (
            srm["expected_allocation"].items()
        ):
            print(
                f"  {group}: "
                f"{proportion:.2%}"
            )

    # --------------------------------------------------------
    # Baseline balance
    # --------------------------------------------------------

    balance = report["balance"]

    if balance is not None:

        print("\nBaseline Balance:")

        print(
            "PASS"
            if balance["passed"]
            else "FAIL"
        )

        for column, result in (
            balance["variables"].items()
        ):

            print(
                f"  {column}: "
                f"{result['status']} "
                f"(p={result['p_value']:.6f})"
            )

            print(
                f"      "
                f"{result['effect_size_name']}: "
                f"{result['effect_size']:.4f}"
            )

            if result["type"] == "numerical":

                print(
                    f"      Control mean: "
                    f"{result['control_mean']:.4f}"
                )

                print(
                    f"      Treatment mean: "
                    f"{result['treatment_mean']:.4f}"
                )

    print("\n" + "=" * 60)


# ============================================================
# Main
# ============================================================

def main():

    data_path = Path(
        "data/raw/experiment_data.csv"
    )

    if not data_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Run data_generator.py first."
        )

    df = pd.read_csv(data_path)

    report = validate_experiment(df)

    print_validation_report(report)


if __name__ == "__main__":
    main()
