import numpy as np
import pandas as pd

from scipy.stats import (
    norm,
    ttest_ind,
)

from src.decision_engine import evaluate_guardrails


ALPHA = 0.05


# ============================================================
# 1. Conversion Rate Test
# ============================================================

def conversion_test(
    df,
    alpha=ALPHA,
):
    """
    Compare conversion rates between Control (A)
    and Treatment (B) using a two-proportion z-test.

    Returns:
        Conversion rates
        Absolute and relative lift
        Z-statistic
        p-value
        Confidence interval
        Statistical significance
    """

    control = df[
        df["experiment_group"] == "A"
    ]["converted"]

    treatment = df[
        df["experiment_group"] == "B"
    ]["converted"]

    if len(control) == 0 or len(treatment) == 0:
        raise ValueError(
            "Both experiment groups A and B must contain users."
        )

    control_rate = float(control.mean())
    treatment_rate = float(treatment.mean())

    control_n = len(control)
    treatment_n = len(treatment)

    control_successes = control.sum()
    treatment_successes = treatment.sum()

    pooled_rate = (
        control_successes + treatment_successes
    ) / (
        control_n + treatment_n
    )

    standard_error = np.sqrt(
        pooled_rate
        * (1 - pooled_rate)
        * (
            1 / control_n
            + 1 / treatment_n
        )
    )

    difference = (
        treatment_rate
        - control_rate
    )

    if standard_error == 0:
        z_stat = 0.0
        p_value = 1.0

    else:
        z_stat = difference / standard_error

        p_value = 2 * (
            1 - norm.cdf(abs(z_stat))
        )

    # --------------------------------------------------------
    # Confidence interval for treatment-control difference
    # --------------------------------------------------------

    ci_se = np.sqrt(
        (
            control_rate
            * (1 - control_rate)
            / control_n
        )
        +
        (
            treatment_rate
            * (1 - treatment_rate)
            / treatment_n
        )
    )

    critical_value = norm.ppf(
        1 - alpha / 2
    )

    ci_low = (
        difference
        - critical_value * ci_se
    )

    ci_high = (
        difference
        + critical_value * ci_se
    )

    absolute_lift = difference

    relative_lift = (
        difference / control_rate
        if control_rate != 0
        else np.nan
    )

    return {
        "control_rate": control_rate,
        "treatment_rate": treatment_rate,

        "control_users": control_n,
        "treatment_users": treatment_n,

        "control_conversions": int(
            control_successes
        ),
        "treatment_conversions": int(
            treatment_successes
        ),

        "absolute_lift": float(
            absolute_lift
        ),
        "relative_lift": float(
            relative_lift
        ),

        "z_statistic": float(
            z_stat
        ),
        "p_value": float(
            p_value
        ),

        "ci_lower": float(
            ci_low
        ),
        "ci_upper": float(
            ci_high
        ),

        "significant": bool(
            p_value < alpha
        ),

        "alpha": alpha,
    }


# ============================================================
# 2. Revenue Test
# ============================================================

def revenue_test(
    df,
    alpha=ALPHA,
    n_resamples=5000,
):
    """
    Compare average revenue between Control (A)
    and Treatment (B) using Welch's t-test.

    Also calculates a bootstrap confidence interval
    for the treatment-control revenue difference.
    """

    control = df[
        df["experiment_group"] == "A"
    ]["revenue"].dropna()

    treatment = df[
        df["experiment_group"] == "B"
    ]["revenue"].dropna()

    if len(control) == 0 or len(treatment) == 0:
        raise ValueError(
            "Both experiment groups A and B must contain revenue data."
        )

    statistic, p_value = ttest_ind(
        treatment,
        control,
        equal_var=False,
    )

    control_mean = float(
        control.mean()
    )

    treatment_mean = float(
        treatment.mean()
    )

    absolute_difference = (
        treatment_mean
        - control_mean
    )

    relative_difference = (
        absolute_difference / control_mean
        if control_mean != 0
        else np.nan
    )

    # --------------------------------------------------------
    # Bootstrap revenue difference
    # --------------------------------------------------------

    rng = np.random.default_rng(42)

    bootstrap_effects = np.empty(
        n_resamples
    )

    control_array = control.to_numpy()
    treatment_array = treatment.to_numpy()

    for i in range(n_resamples):

        control_sample = rng.choice(
            control_array,
            size=len(control_array),
            replace=True,
        )

        treatment_sample = rng.choice(
            treatment_array,
            size=len(treatment_array),
            replace=True,
        )

        bootstrap_effects[i] = (
            treatment_sample.mean()
            - control_sample.mean()
        )

    bootstrap_ci_lower = float(
        np.percentile(
            bootstrap_effects,
            2.5,
        )
    )

    bootstrap_ci_upper = float(
        np.percentile(
            bootstrap_effects,
            97.5,
        )
    )

    return {
        "control_mean": control_mean,
        "treatment_mean": treatment_mean,

        "control_users": len(control),
        "treatment_users": len(treatment),

        "absolute_difference": float(
            absolute_difference
        ),

        "relative_difference": float(
            relative_difference
        ),

        "t_statistic": float(
            statistic
        ),

        "p_value": float(
            p_value
        ),

        "significant": bool(
            p_value < alpha
        ),

        "bootstrap_ci_lower": (
            bootstrap_ci_lower
        ),

        "bootstrap_ci_upper": (
            bootstrap_ci_upper
        ),

        "alpha": alpha,
        "n_resamples": n_resamples,
    }


# ============================================================
# 3. Bootstrap Confidence Interval
# ============================================================

def bootstrap_ci(
    control_or_df,
    treatment=None,
    n_bootstrap=5000,
    confidence=0.95,
    seed=42,
    n_resamples=None,
):
    """
    Bootstrap confidence interval.

    Supports two APIs:

    1. DataFrame API:
       bootstrap_ci(df, n_bootstrap=5000)

    2. Array API:
       bootstrap_ci(control, treatment, n_resamples=500)
    """

    if n_resamples is not None:
        n_bootstrap = n_resamples

    rng = np.random.default_rng(seed)

    # --------------------------------------------------------
    # DataFrame API
    # --------------------------------------------------------

    if isinstance(control_or_df, pd.DataFrame):

        df = control_or_df

        control = df[
            df["experiment_group"] == "A"
        ]["converted"].to_numpy()

        treatment_values = df[
            df["experiment_group"] == "B"
        ]["converted"].to_numpy()

    # --------------------------------------------------------
    # Array API
    # --------------------------------------------------------

    else:

        if treatment is None:
            raise ValueError(
                "treatment data is required."
            )

        control = np.asarray(
            control_or_df,
            dtype=float,
        )

        treatment_values = np.asarray(
            treatment,
            dtype=float,
        )

    if len(control) == 0 or len(treatment_values) == 0:
        raise ValueError(
            "Control and treatment must contain observations."
        )

    bootstrap_effects = np.empty(
        n_bootstrap
    )

    for i in range(n_bootstrap):

        control_sample = rng.choice(
            control,
            size=len(control),
            replace=True,
        )

        treatment_sample = rng.choice(
            treatment_values,
            size=len(treatment_values),
            replace=True,
        )

        bootstrap_effects[i] = (
            treatment_sample.mean()
            - control_sample.mean()
        )

    lower_percentile = (
        (1 - confidence) / 2
    ) * 100

    upper_percentile = (
        1 - (1 - confidence) / 2
    ) * 100

    ci_lower = np.percentile(
        bootstrap_effects,
        lower_percentile,
    )

    ci_upper = np.percentile(
        bootstrap_effects,
        upper_percentile,
    )

    estimate = (
        treatment_values.mean()
        - control.mean()
    )

    return {
        "estimate": float(estimate),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "confidence": confidence,
        "n_bootstrap": n_bootstrap,
    }


# ============================================================
# 4. Guardrail Analysis
# ============================================================

def guardrail_test(
    df,
    max_payment_failure_increase=0.005,
    max_page_load_increase=0.25,
):
    """
    Evaluate experiment guardrails.

    Guardrails:
        1. Cart abandonment should not increase.
        2. Payment failure increase <= 0.5 percentage points.
        3. Page-load increase <= 0.25 seconds.
    """

    required_columns = {
        "experiment_group",
        "cart_abandoned",
        "payment_failed",
        "page_load_time",
    }

    missing = (
        required_columns
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            "Missing required guardrail columns: "
            f"{sorted(missing)}"
        )

    control = df[
        df["experiment_group"] == "A"
    ]

    treatment = df[
        df["experiment_group"] == "B"
    ]

    if len(control) == 0 or len(treatment) == 0:
        raise ValueError(
            "Both experiment groups A and B are required."
        )

    cart_abandonment_control = float(
        control["cart_abandoned"].mean()
    )

    cart_abandonment_treatment = float(
        treatment["cart_abandoned"].mean()
    )

    payment_failure_control = float(
        control["payment_failed"].mean()
    )

    payment_failure_treatment = float(
        treatment["payment_failed"].mean()
    )

    page_load_control = float(
        control["page_load_time"].mean()
    )

    page_load_treatment = float(
        treatment["page_load_time"].mean()
    )

    result = evaluate_guardrails(
        cart_abandonment_control=(
            cart_abandonment_control
        ),
        cart_abandonment_treatment=(
            cart_abandonment_treatment
        ),
        payment_failure_control=(
            payment_failure_control
        ),
        payment_failure_treatment=(
            payment_failure_treatment
        ),
        page_load_control=(
            page_load_control
        ),
        page_load_treatment=(
            page_load_treatment
        ),
        max_payment_failure_increase=(
            max_payment_failure_increase
        ),
        max_page_load_increase=(
            max_page_load_increase
        ),
    )

    return {
        "cart_abandonment_control": (
            cart_abandonment_control
        ),
        "cart_abandonment_treatment": (
            cart_abandonment_treatment
        ),

        "payment_failure_control": (
            payment_failure_control
        ),
        "payment_failure_treatment": (
            payment_failure_treatment
        ),

        "page_load_control": (
            page_load_control
        ),
        "page_load_treatment": (
            page_load_treatment
        ),

        "cart_abandonment_passed": (
            result["cart_abandonment_passed"]
        ),
        "payment_failure_passed": (
            result["payment_failure_passed"]
        ),
        "page_load_passed": (
            result["page_load_passed"]
        ),

        "payment_failure_change": (
            result["payment_failure_change"]
        ),
        "page_load_change": (
            result["page_load_change"]
        ),

        "all_passed": (
            result["all_passed"]
        ),
    }


# ============================================================
# 5. Complete Statistical Analysis
# ============================================================

def analyze_experiment(
    df,
    n_resamples=5000,
    alpha=ALPHA,
):
    conversion = conversion_test(
        df,
        alpha=alpha,
    )

    revenue = revenue_test(
        df,
        alpha=alpha,
        n_resamples=n_resamples,
    )

    guardrails = guardrail_test(df)

    bootstrap = bootstrap_ci(
        df,
        n_bootstrap=n_resamples,
    )

    return {
        "conversion": conversion,
        "revenue": revenue,
        "guardrails": guardrails,
        "bootstrap": bootstrap,
    }


# ============================================================
# 6. Console Report
# ============================================================

def print_analysis_report(
    result,
):
    """
    Print a human-readable statistical report.
    """

    conversion = result["conversion"]
    revenue = result["revenue"]
    guardrails = result["guardrails"]
    bootstrap = result["bootstrap"]

    print("=" * 60)
    print(
        "EXPERIMENTGUARD - STATISTICAL ANALYSIS"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # Conversion
    # --------------------------------------------------------

    print("\nConversion Analysis:")

    print(
        f"Control: "
        f"{conversion['control_rate']:.2%}"
    )

    print(
        f"Treatment: "
        f"{conversion['treatment_rate']:.2%}"
    )

    print(
        f"Absolute Lift: "
        f"{conversion['absolute_lift']:.2%}"
    )

    print(
        f"Relative Lift: "
        f"{conversion['relative_lift']:.2%}"
    )

    print(
        f"p-value: "
        f"{conversion['p_value']:.6f}"
    )

    print(
        f"Significant: "
        f"{conversion['significant']}"
    )

    print(
        f"95% CI: "
        f"[{conversion['ci_lower']:.4%}, "
        f"{conversion['ci_upper']:.4%}]"
    )

    # --------------------------------------------------------
    # Revenue
    # --------------------------------------------------------

    print("\nRevenue Analysis:")

    print(
        f"Control Mean: "
        f"{revenue['control_mean']:.2f}"
    )

    print(
        f"Treatment Mean: "
        f"{revenue['treatment_mean']:.2f}"
    )

    print(
        f"Revenue Difference: "
        f"{revenue['absolute_difference']:.2f}"
    )

    print(
        f"Revenue Relative Difference: "
        f"{revenue['relative_difference']:.2%}"
    )

    print(
        f"p-value: "
        f"{revenue['p_value']:.6f}"
    )

    # --------------------------------------------------------
    # Guardrails
    # --------------------------------------------------------

    print("\nGuardrails:")

    print(
        f"Cart Abandonment: "
        f"{'PASS' if guardrails['cart_abandonment_passed'] else 'FAIL'}"
    )

    print(
        f"Payment Failure: "
        f"{'PASS' if guardrails['payment_failure_passed'] else 'FAIL'}"
    )

    print(
        f"Page Load Time: "
        f"{'PASS' if guardrails['page_load_passed'] else 'FAIL'}"
    )

    print(
        f"All Guardrails: "
        f"{'PASS' if guardrails['all_passed'] else 'FAIL'}"
    )

    # --------------------------------------------------------
    # Bootstrap
    # --------------------------------------------------------

    print("\nBootstrap Confidence Interval:")

    print(
        f"Estimate: "
        f"{bootstrap['estimate']:.2%}"
    )

    print(
        f"95% CI: "
        f"[{bootstrap['ci_lower']:.2%}, "
        f"{bootstrap['ci_upper']:.2%}]"
    )

    print("\n" + "=" * 60)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    df = pd.read_csv(
        "data/raw/experiment_data.csv"
    )

    result = analyze_experiment(
        df
    )

    print_analysis_report(
        result
    )