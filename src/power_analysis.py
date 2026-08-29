import numpy as np

from statsmodels.stats.power import (
    NormalIndPower,
)

from statsmodels.stats.proportion import (
    proportion_effectsize,
)


ALPHA = 0.05
TARGET_POWER = 0.80
RELATIVE_MDE = 0.05


def calculate_mde(
    baseline_rate,
    sample_size,
    alpha=ALPHA,
    power=TARGET_POWER,
):
    """
    Calculate the minimum detectable effect.
    """

    if not 0 < baseline_rate < 1:
        raise ValueError(
            "baseline_rate must be between 0 and 1."
        )

    if sample_size <= 0:
        raise ValueError(
            "sample_size must be positive."
        )

    analysis = NormalIndPower()

    effect_size = analysis.solve_power(
        effect_size=None,
        nobs1=sample_size,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative="two-sided",
    )

    treatment_rate = _rate_from_cohens_h(
        baseline_rate,
        effect_size,
    )

    absolute_mde = (
        treatment_rate
        - baseline_rate
    )

    relative_mde = (
        absolute_mde
        / baseline_rate
    )

    return {
        "baseline_rate": baseline_rate,
        "treatment_rate": treatment_rate,
        "absolute_mde": absolute_mde,
        "relative_mde": relative_mde,
        "effect_size": effect_size,
        "sample_size_per_variant": sample_size,
        "power": power,
        "alpha": alpha,
    }


def calculate_required_sample_size(
    baseline_rate,
    relative_mde=RELATIVE_MDE,
    alpha=ALPHA,
    power=TARGET_POWER,
):
    """
    Calculate required sample size per variant.
    """

    if not 0 < baseline_rate < 1:
        raise ValueError(
            "baseline_rate must be between 0 and 1."
        )

    if relative_mde <= 0:
        raise ValueError(
            "relative_mde must be positive."
        )

    treatment_rate = (
        baseline_rate
        * (1 + relative_mde)
    )

    if treatment_rate >= 1:
        raise ValueError(
            "Treatment rate must remain below 1."
        )

    effect_size = proportion_effectsize(
        baseline_rate,
        treatment_rate,
    )

    analysis = NormalIndPower()

    sample_size = analysis.solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative="two-sided",
    )

    return int(
        np.ceil(sample_size)
    )


def calculate_power(
    baseline_rate,
    treatment_rate,
    sample_size_per_variant,
    alpha=ALPHA,
):
    """
    Calculate achieved statistical power.
    """

    if not 0 < baseline_rate < 1:
        raise ValueError(
            "baseline_rate must be between 0 and 1."
        )

    if not 0 < treatment_rate < 1:
        raise ValueError(
            "treatment_rate must be between 0 and 1."
        )

    if sample_size_per_variant <= 0:
        raise ValueError(
            "sample_size_per_variant must be positive."
        )

    effect_size = proportion_effectsize(
        baseline_rate,
        treatment_rate,
    )

    analysis = NormalIndPower()

    power = analysis.solve_power(
        effect_size=effect_size,
        nobs1=sample_size_per_variant,
        alpha=alpha,
        ratio=1.0,
        alternative="two-sided",
    )

    return float(power)


def calculate_observed_power(
    control_rate,
    treatment_rate,
    control_users,
    treatment_users,
    alpha=ALPHA,
):
    """
    Calculate observed statistical power using the
    observed conversion rates and sample sizes.
    """

    if control_users <= 0:
        raise ValueError(
            "control_users must be positive."
        )

    if treatment_users <= 0:
        raise ValueError(
            "treatment_users must be positive."
        )

    if not 0 <= control_rate <= 1:
        raise ValueError(
            "control_rate must be between 0 and 1."
        )

    if not 0 <= treatment_rate <= 1:
        raise ValueError(
            "treatment_rate must be between 0 and 1."
        )

    # Avoid invalid Cohen's h calculations at exact
    # boundary probabilities.
    control_rate = np.clip(
        control_rate,
        1e-10,
        1 - 1e-10,
    )

    treatment_rate = np.clip(
        treatment_rate,
        1e-10,
        1 - 1e-10,
    )

    effect_size = proportion_effectsize(
        control_rate,
        treatment_rate,
    )

    analysis = NormalIndPower()

    average_sample_size = (
        control_users
        + treatment_users
    ) / 2

    power = analysis.solve_power(
        effect_size=abs(effect_size),
        nobs1=average_sample_size,
        alpha=alpha,
        ratio=1.0,
        alternative="two-sided",
    )

    return float(power)


def power_curve(
    baseline_rate,
    relative_mde=RELATIVE_MDE,
    alpha=ALPHA,
    sample_sizes=None,
):
    """
    Generate statistical power across sample sizes.
    """

    if not 0 < baseline_rate < 1:
        raise ValueError(
            "baseline_rate must be between 0 and 1."
        )

    treatment_rate = (
        baseline_rate
        * (1 + relative_mde)
    )

    effect_size = proportion_effectsize(
        baseline_rate,
        treatment_rate,
    )

    if sample_sizes is None:
        sample_sizes = np.arange(
            1_000,
            100_001,
            1_000,
        )

    analysis = NormalIndPower()

    powers = []

    for sample_size in sample_sizes:

        power = analysis.solve_power(
            effect_size=effect_size,
            nobs1=sample_size,
            alpha=alpha,
            ratio=1.0,
            alternative="two-sided",
        )

        powers.append(power)

    return {
        "sample_size": np.asarray(
            sample_sizes
        ),
        "power": np.asarray(
            powers
        ),
        "baseline_rate": baseline_rate,
        "treatment_rate": treatment_rate,
        "relative_mde": relative_mde,
        "alpha": alpha,
    }


def _rate_from_cohens_h(
    baseline_rate,
    effect_size,
):
    """
    Convert Cohen's h back to an approximate
    treatment conversion rate.
    """

    baseline_angle = (
        2 * np.arcsin(
            np.sqrt(baseline_rate)
        )
    )

    treatment_angle = (
        baseline_angle
        + effect_size
    )

    treatment_rate = (
        np.sin(
            treatment_angle / 2
        ) ** 2
    )

    return float(
        np.clip(
            treatment_rate,
            0,
            1,
        )
    )


if __name__ == "__main__":

    baseline = 0.12

    required_sample = (
        calculate_required_sample_size(
            baseline_rate=baseline,
            relative_mde=0.05,
        )
    )

    print("=" * 60)
    print("EXPERIMENTGUARD - POWER ANALYSIS")
    print("=" * 60)

    print(
        f"\nBaseline Conversion Rate: "
        f"{baseline:.2%}"
    )

    print(
        "Relative MDE: 5.00%"
    )

    print(
        "Alpha: 0.05"
    )

    print(
        "Target Power: 80%"
    )

    print(
        f"\nRequired Sample Size / Variant: "
        f"{required_sample:,}"
    )

    achieved_power = calculate_power(
        baseline_rate=0.120298,
        treatment_rate=0.129853,
        sample_size_per_variant=50_000,
    )

    print(
        f"Achieved Power with ~50,000 "
        f"users/variant: "
        f"{achieved_power:.2%}"
    )