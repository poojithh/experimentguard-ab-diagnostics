def calculate_trust_score(
    srm_passed,
    data_quality_passed,
    balance_passed,
    power_adequate,
    effect_stable,
    guardrails_passed,
    confidence_interval_reliable,
):
    """
    Calculate ExperimentGuard's composite experiment
    trust score.

    This is a project-specific decision framework,
    not a standardized statistical score.
    """

    weights = {
        "srm": 20,
        "data_quality": 15,
        "balance": 15,
        "power": 15,
        "stability": 10,
        "guardrails": 15,
        "confidence_interval": 10,
    }

    checks = {
        "srm": srm_passed,
        "data_quality": data_quality_passed,
        "balance": balance_passed,
        "power": power_adequate,
        "stability": effect_stable,
        "guardrails": guardrails_passed,
        "confidence_interval":
            confidence_interval_reliable,
    }

    score = sum(
        weights[key]
        for key, passed in checks.items()
        if passed
    )

    return {
        "score": score,
        "max_score": 100,
        "checks": checks,
        "weights": weights,
    }


def classify_confidence(
    trust_score
):
    """
    Convert trust score into confidence category.
    """

    if trust_score >= 90:
        return "HIGH"

    if trust_score >= 70:
        return "MODERATE"

    if trust_score >= 50:
        return "LOW"

    return "INVALID"


def evaluate_experiment(
    statistical_significance,
    positive_effect=None,
    guardrails_passed=None,
    experiment_valid=None,
    power_adequate=None,
    effect_stable=None,
    confidence_interval_reliable=None,
    business_significance=True,
    trust_score=None,
):
    """
    Produce final SHIP / ITERATE / DO NOT SHIP decision.

    Supports both:

    1. High-level pipeline API:

       evaluate_experiment(
           validation,
           statistics,
           diagnostics,
           power
       )

    2. Direct boolean API.
    """

    # ========================================================
    # HIGH-LEVEL PIPELINE API
    # ========================================================

    if (
        isinstance(
            statistical_significance,
            dict,
        )
        and isinstance(
            positive_effect,
            dict,
        )
        and isinstance(
            guardrails_passed,
            dict,
        )
        and isinstance(
            experiment_valid,
            (dict, float, int),
        )
    ):

        validation = (
            statistical_significance
        )

        statistics = positive_effect

        diagnostics = (
            guardrails_passed
        )

        power = experiment_valid

        conversion = statistics[
            "conversion"
        ]

        # -----------------------------------------------
        # Statistical significance
        # -----------------------------------------------

        statistical_significance = bool(
            conversion.get(
                "significant",
                False,
            )
        )

        # -----------------------------------------------
        # Positive treatment effect
        # -----------------------------------------------

        positive_effect = bool(
            conversion.get(
                "absolute_lift",
                0,
            ) > 0
        )

        # -----------------------------------------------
        # Experiment validity
        # -----------------------------------------------

        experiment_valid = bool(
            validation.get(
                "overall_passed",
                validation.get(
                    "experiment_valid",
                    False,
                ),
            )
        )

        # -----------------------------------------------
        # Effect stability
        # -----------------------------------------------

        effect_stable = bool(
            diagnostics.get(
                "effect_stable",
                not diagnostics.get(
                    "novelty",
                    {},
                ).get(
                    "detected",
                    False,
                ),
            )
        )

        # -----------------------------------------------
        # Power
        # -----------------------------------------------

        if isinstance(power, dict):

            power_value = float(
                power.get(
                    "power",
                    power.get(
                        "observed_power",
                        0,
                    ),
                )
            )

        else:

            power_value = float(
                power
            )

        power_adequate = (
            power_value >= 0.80
        )

        # -----------------------------------------------
        # Guardrails
        # -----------------------------------------------

        guardrails_passed = bool(
            validation.get(
                "guardrails_passed",
                True,
            )
        )

        # -----------------------------------------------
        # Confidence interval
        # -----------------------------------------------

        ci_lower = conversion.get(
            "bootstrap_ci_lower",
            conversion.get(
                "ci_lower",
                None,
            ),
        )

        ci_upper = conversion.get(
            "bootstrap_ci_upper",
            conversion.get(
                "ci_upper",
                None,
            ),
        )

        if (
            ci_lower is not None
            and ci_upper is not None
        ):

            confidence_interval_reliable = (
                not (
                    ci_lower <= 0
                    <= ci_upper
                )
                if statistical_significance
                else True
            )

        else:

            confidence_interval_reliable = True

        # -----------------------------------------------
        # Business significance
        # -----------------------------------------------

        revenue = statistics.get(
            "revenue",
            {},
        )

        business_significance = bool(
            revenue.get(
                "treatment_mean",
                0,
            )
            >= revenue.get(
                "control_mean",
                0,
            )
        )

        # -----------------------------------------------
        # Trust score
        # -----------------------------------------------

        trust_result = calculate_trust_score(
            srm_passed=validation.get(
                "srm",
                {},
            ).get(
                "passed",
                True,
            ),

            data_quality_passed=(
                validation.get(
                    "duplicates",
                    {},
                ).get(
                    "passed",
                    True,
                )
                and
                validation.get(
                    "missing_data",
                    {},
                ).get(
                    "passed",
                    True,
                )
            ),

            balance_passed=validation.get(
                "balance",
                {},
            ).get(
                "passed",
                True,
            ),

            power_adequate=power_adequate,

            effect_stable=effect_stable,

            guardrails_passed=(
                guardrails_passed
            ),

            confidence_interval_reliable=(
                confidence_interval_reliable
            ),
        )

        trust_score = trust_result[
            "score"
        ]

    # ========================================================
    # NORMAL DIRECT API
    # ========================================================

    if trust_score is None:
        trust_score = 0

    confidence = classify_confidence(
        trust_score
    )

    if not experiment_valid:

        recommendation = (
            "DO NOT SHIP"
        )

        reason = (
            "Experiment validity checks failed."
        )

    elif not guardrails_passed:

        recommendation = (
            "DO NOT SHIP"
        )

        reason = (
            "One or more guardrail metrics "
            "violated."
        )

    elif (
        statistical_significance
        and positive_effect
        and business_significance
        and power_adequate
        and effect_stable
    ):

        recommendation = "SHIP"

        reason = (
            "Treatment shows a statistically "
            "significant and stable positive "
            "effect with acceptable business "
            "and guardrail performance."
        )

    elif (
        positive_effect
        and (
            not statistical_significance
            or not power_adequate
            or not effect_stable
            or not confidence_interval_reliable
        )
    ):

        recommendation = (
            "ITERATE / COLLECT MORE DATA"
        )

        reason = (
            "Treatment appears promising, "
            "but evidence is insufficient "
            "or unstable."
        )

    else:

        recommendation = (
            "DO NOT SHIP"
        )

        reason = (
            "Treatment does not demonstrate "
            "a sufficiently positive and "
            "reliable business effect."
        )

    return {
        "trust_score": trust_score,
        "confidence": confidence,

        "recommendation": (
            recommendation
        ),

        "reason": reason,

        "decision": {
            "recommendation": recommendation,
            "reason": reason,
        },

        "statistical_significance": (
            statistical_significance
        ),

        "positive_effect": (
            positive_effect
        ),

        "business_significance": (
            business_significance
        ),

        "guardrails_passed": (
            guardrails_passed
        ),

        "experiment_valid": (
            experiment_valid
        ),

        "power_adequate": (
            power_adequate
        ),

        "effect_stable": (
            effect_stable
        ),

        "confidence_interval_reliable": (
            confidence_interval_reliable
        ),
    }


def evaluate_guardrails(
    cart_abandonment_control,
    cart_abandonment_treatment,
    payment_failure_control,
    payment_failure_treatment,
    page_load_control,
    page_load_treatment,
    max_payment_failure_increase=0.005,
    max_page_load_increase=0.25,
):
    """
    Evaluate experiment guardrails.
    """

    cart_passed = (
        cart_abandonment_treatment
        <= cart_abandonment_control
    )

    payment_increase = (
        payment_failure_treatment
        - payment_failure_control
    )

    payment_passed = (
        payment_increase
        <= max_payment_failure_increase
    )

    page_load_increase = (
        page_load_treatment
        - page_load_control
    )

    page_load_passed = (
        page_load_increase
        <= max_page_load_increase
    )

    return {
        "cart_abandonment_passed": bool(
            cart_passed
        ),

        "payment_failure_passed": bool(
            payment_passed
        ),

        "page_load_passed": bool(
            page_load_passed
        ),

        "all_passed": bool(
            cart_passed
            and payment_passed
            and page_load_passed
        ),

        "payment_failure_change": float(
            payment_increase
        ),

        "page_load_change": float(
            page_load_increase
        ),
    }


if __name__ == "__main__":

    result = calculate_trust_score(
        srm_passed=True,
        data_quality_passed=True,
        balance_passed=True,
        power_adequate=True,
        effect_stable=True,
        guardrails_passed=True,
        confidence_interval_reliable=True,
    )

    print("=" * 60)
    print("EXPERIMENTGUARD - TRUST SCORE")
    print("=" * 60)

    print(
        f"\nTrust Score: "
        f"{result['score']}/100"
    )

    print(
        f"Confidence: "
        f"{classify_confidence(result['score'])}"
    )