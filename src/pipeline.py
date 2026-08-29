import os

import pandas as pd

from src.validation import (
    schema_check,
    duplicate_check,
    missing_data_check,
    srm_check,
    balance_check,
)

from src.statistics import (
    conversion_test,
    revenue_test,
    bootstrap_ci,
)

from src.power_analysis import (
    calculate_required_sample_size,
    calculate_power,
)

from src.diagnostics import (
    novelty_effect_analysis,
    segment_analysis,
)

from src.decision_engine import (
    calculate_trust_score,
    classify_confidence,
    evaluate_experiment,
    evaluate_guardrails,
)


DATA_PATH = "data/raw/experiment_data.csv"
PROCESSED_PATH = "data/processed/experiment_results.csv"


def run_pipeline(data_path=DATA_PATH):

    print("=" * 70)
    print("EXPERIMENTGUARD - END-TO-END ANALYSIS PIPELINE")
    print("=" * 70)

    # =========================================================
    # 1. LOAD DATA
    # =========================================================

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    print(f"\nDataset loaded successfully")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    # =========================================================
    # 2. EXPERIMENT VALIDATION
    # =========================================================

    print("\n" + "-" * 70)
    print("[1/6] EXPERIMENT VALIDATION")
    print("-" * 70)

    schema_result = schema_check(df)
    duplicate_result = duplicate_check(df)
    missing_result = missing_data_check(df)
    srm_result = srm_check(df)
    balance_result = balance_check(df)

    experiment_valid = (
        schema_result["passed"]
        and duplicate_result["passed"]
        and missing_result["passed"]
        and srm_result["passed"]
        and balance_result["passed"]
    )

    print(
        f"Schema Check:        "
        f"{'PASS' if schema_result['passed'] else 'FAIL'}"
    )

    print(
        f"Duplicate Check:     "
        f"{'PASS' if duplicate_result['passed'] else 'FAIL'}"
    )

    print(
        f"Missing Data Check:  "
        f"{'PASS' if missing_result['passed'] else 'FAIL'}"
    )

    print(
        f"SRM Check:           "
        f"{'PASS' if srm_result['passed'] else 'FAIL'}"
    )

    print(
        f"Baseline Balance:    "
        f"{'PASS' if balance_result['passed'] else 'FAIL'}"
    )

    print(
        f"\nOverall Experiment Validity: "
        f"{'PASS' if experiment_valid else 'FAIL'}"
    )

    # =========================================================
    # 3. STATISTICAL ANALYSIS
    # =========================================================

    print("\n" + "-" * 70)
    print("[2/6] TREATMENT EFFECT ANALYSIS")
    print("-" * 70)

    conversion_result = conversion_test(df)

    revenue_result = revenue_test(df)

    bootstrap_result = bootstrap_ci(df)

    print(
        f"\nControl Conversion:   "
        f"{conversion_result['control_rate']:.4%}"
    )

    print(
        f"Treatment Conversion: "
        f"{conversion_result['treatment_rate']:.4%}"
    )

    print(
        f"Absolute Lift:        "
        f"{conversion_result['absolute_lift']:.4%}"
    )

    print(
        f"Relative Lift:        "
        f"{conversion_result['relative_lift']:.2%}"
    )

    print(
        f"P-Value:              "
        f"{conversion_result['p_value']:.6f}"
    )

    print(
        f"Statistically Significant: "
        f"{'YES' if conversion_result['significant'] else 'NO'}"
    )

    print(
        f"\nControl Revenue/User:   "
        f"₹{revenue_result['control_mean']:.2f}"
    )

    print(
        f"Treatment Revenue/User: "
        f"₹{revenue_result['treatment_mean']:.2f}"
    )

    print(
        f"Revenue Difference:     "
        f"₹{revenue_result['treatment_mean'] - revenue_result['control_mean']:.2f}"
    )

    print(
        f"\nBootstrap 95% CI: "
        f"[{bootstrap_result['ci_lower']:.4f}, "
        f"{bootstrap_result['ci_upper']:.4f}]"
    )

    # =========================================================
    # 4. POWER ANALYSIS
    # =========================================================

    print("\n" + "-" * 70)
    print("[3/6] STATISTICAL POWER")
    print("-" * 70)

    baseline_rate = conversion_result["control_rate"]

    required_sample = calculate_required_sample_size(
        baseline_rate=baseline_rate,
        relative_mde=0.05,
    )

    actual_control_n = int(
        (df["experiment_group"] == "A").sum()
    )

    actual_treatment_n = int(
        (df["experiment_group"] == "B").sum()
    )

    achieved_power = calculate_power(
        baseline_rate=conversion_result["control_rate"],
        treatment_rate=conversion_result["treatment_rate"],
        sample_size_per_variant=min(
            actual_control_n,
            actual_treatment_n,
        ),
    )

    power_adequate = achieved_power >= 0.80

    print(
        f"\nRequired Sample / Variant: "
        f"{required_sample:,}"
    )

    print(
        f"Actual Control Users:     "
        f"{actual_control_n:,}"
    )

    print(
        f"Actual Treatment Users:   "
        f"{actual_treatment_n:,}"
    )

    print(
        f"Achieved Statistical Power:"
        f" {achieved_power:.2%}"
    )

    print(
        f"Power Target Met:          "
        f"{'YES' if power_adequate else 'NO'}"
    )

    # =========================================================
    # 5. ROBUSTNESS DIAGNOSTICS
    # =========================================================

    print("\n" + "-" * 70)
    print("[4/6] ROBUSTNESS DIAGNOSTICS")
    print("-" * 70)

    novelty_result = novelty_effect_analysis(df)

    segment_results = segment_analysis(df)

    effect_stable = not novelty_result["detected"]

    print(
        f"\nNovelty Effect Detected: "
        f"{'YES' if novelty_result['detected'] else 'NO'}"
    )

    print(
        f"First-Half Lift: "
        f"{novelty_result['first_half_lift']:.2%}"
    )

    print(
        f"Second-Half Lift: "
        f"{novelty_result['second_half_lift']:.2%}"
    )

    print(
        f"Effect Stability: "
        f"{'PASS' if effect_stable else 'WARNING'}"
    )

    print(
        f"\nSegments Analysed: "
        f"{len(segment_results)}"
    )

    # =========================================================
    # 6. GUARDRAIL ANALYSIS
    # =========================================================

    print("\n" + "-" * 70)
    print("[5/6] GUARDRAIL ANALYSIS")
    print("-" * 70)

    control = df[
        df["experiment_group"] == "A"
    ]

    treatment = df[
        df["experiment_group"] == "B"
    ]

    guardrails = evaluate_guardrails(
        cart_abandonment_control=control[
            "cart_abandoned"
        ].mean(),

        cart_abandonment_treatment=treatment[
            "cart_abandoned"
        ].mean(),

        payment_failure_control=control[
            "payment_failed"
        ].mean(),

        payment_failure_treatment=treatment[
            "payment_failed"
        ].mean(),

        page_load_control=control[
            "page_load_time"
        ].mean(),

        page_load_treatment=treatment[
            "page_load_time"
        ].mean(),
    )

    print(
        f"\nCart Abandonment: "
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

    # =========================================================
    # 7. TRUST SCORE
    # =========================================================

    print("\n" + "-" * 70)
    print("[6/6] EXPERIMENT TRUST & DECISION ENGINE")
    print("-" * 70)

    confidence_interval_reliable = (
        abs(
            bootstrap_result["ci_upper"]
            - bootstrap_result["ci_lower"]
        )
        < 0.05
    )

    trust_result = calculate_trust_score(
        srm_passed=srm_result["passed"],

        data_quality_passed=(
            missing_result["passed"]
            and duplicate_result["passed"]
        ),

        balance_passed=balance_result["passed"],

        power_adequate=power_adequate,

        effect_stable=effect_stable,

        guardrails_passed=guardrails["all_passed"],

        confidence_interval_reliable=(
            confidence_interval_reliable
        ),
    )

    trust_score = trust_result["score"]

    confidence = classify_confidence(
        trust_score
    )

    business_significance = (
        revenue_result["treatment_mean"]
        >= revenue_result["control_mean"]
    )

    positive_effect = (
        conversion_result["absolute_lift"] > 0
    )

    final_decision = evaluate_experiment(
        statistical_significance=(
            conversion_result["significant"]
        ),

        positive_effect=positive_effect,

        guardrails_passed=(
            guardrails["all_passed"]
        ),

        experiment_valid=experiment_valid,

        power_adequate=power_adequate,

        effect_stable=effect_stable,

        confidence_interval_reliable=(
            confidence_interval_reliable
        ),

        business_significance=business_significance,

        trust_score=trust_score,
    )

    # =========================================================
    # 8. FINAL REPORT
    # =========================================================

    print("\n" + "=" * 70)
    print("FINAL EXPERIMENT DECISION")
    print("=" * 70)

    print(
        f"\nTrust Score: "
        f"{trust_score}/100"
    )

    print(
        f"Confidence: "
        f"{confidence}"
    )

    print(
        f"Recommendation: "
        f"{final_decision['recommendation']}"
    )

    print(
        f"\nReason:"
    )

    print(
        final_decision["reason"]
    )

    # =========================================================
    # 9. SAVE PROCESSED RESULTS
    # =========================================================

    os.makedirs(
        "data/processed",
        exist_ok=True,
    )

    results = pd.DataFrame([
        {
            "control_conversion":
                conversion_result["control_rate"],

            "treatment_conversion":
                conversion_result["treatment_rate"],

            "absolute_lift":
                conversion_result["absolute_lift"],

            "relative_lift":
                conversion_result["relative_lift"],

            "conversion_p_value":
                conversion_result["p_value"],

            "statistically_significant":
                conversion_result["significant"],

            "bootstrap_ci_lower":
                bootstrap_result["ci_lower"],

            "bootstrap_ci_upper":
                bootstrap_result["ci_upper"],

            "control_revenue_per_user":
                revenue_result["control_mean"],

            "treatment_revenue_per_user":
                revenue_result["treatment_mean"],

            "required_sample_per_variant":
                required_sample,

            "actual_control_users":
                actual_control_n,

            "actual_treatment_users":
                actual_treatment_n,

            "achieved_power":
                achieved_power,

            "power_adequate":
                power_adequate,

            "novelty_effect_detected":
                novelty_result["detected"],

            "effect_stable":
                effect_stable,

            "cart_abandonment_passed":
                guardrails["cart_abandonment_passed"],

            "payment_failure_passed":
                guardrails["payment_failure_passed"],

            "page_load_passed":
                guardrails["page_load_passed"],

            "guardrails_passed":
                guardrails["all_passed"],

            "experiment_valid":
                experiment_valid,

            "trust_score":
                trust_score,

            "confidence":
                confidence,

            "recommendation":
                final_decision["recommendation"],
        }
    ])

    results.to_csv(
        PROCESSED_PATH,
        index=False,
    )

    print(
        f"\nProcessed results saved to:"
        f" {PROCESSED_PATH}"
    )

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)

    return {
        "data": df,

        "validation": {
            "schema": schema_result,
            "duplicates": duplicate_result,
            "missing": missing_result,
            "srm": srm_result,
            "balance": balance_result,
            "experiment_valid": experiment_valid,
        },

        "conversion": conversion_result,

        "revenue": revenue_result,

        "bootstrap": bootstrap_result,

        "power": {
            "required_sample": required_sample,
            "actual_control_n": actual_control_n,
            "actual_treatment_n": actual_treatment_n,
            "achieved_power": achieved_power,
            "power_adequate": power_adequate,
        },

        "novelty": novelty_result,

        "segments": segment_results,

        "guardrails": guardrails,

        "trust": trust_result,

        "decision": final_decision,
    }


if __name__ == "__main__":
    run_pipeline()
