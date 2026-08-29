import numpy as np
import pandas as pd


RANDOM_SEED = 42
N_USERS = 100_000
EXPERIMENT_DAYS = 14


def generate_experiment_data(
    n_users=N_USERS,
    seed=RANDOM_SEED
):
    """
    Generate a synthetic e-commerce A/B testing dataset.

    The experiment compares:
        A = Traditional multi-step checkout
        B = Simplified unified checkout

    The generated data contains:
        - User characteristics
        - Experiment assignment
        - Checkout funnel behavior
        - Conversion outcomes
        - Revenue
        - Guardrail metrics
        - Time-based treatment effects
    """

    rng = np.random.default_rng(seed)

    # ============================================================
    # 1. USER IDENTIFIERS
    # ============================================================

    user_id = np.arange(1, n_users + 1)

    # ============================================================
    # 2. EXPERIMENT ASSIGNMENT
    # ============================================================

    # 50/50 randomized experiment
    experiment_group = rng.choice(
        ["A", "B"],
        size=n_users,
        p=[0.5, 0.5]
    )

    # ============================================================
    # 3. USER CHARACTERISTICS
    # ============================================================

    # Device distribution
    device = rng.choice(
        ["mobile", "desktop"],
        size=n_users,
        p=[0.65, 0.35]
    )

    # Traffic acquisition source
    traffic_source = rng.choice(
        ["organic", "paid", "email"],
        size=n_users,
        p=[0.50, 0.35, 0.15]
    )

    # New vs returning users
    user_type = rng.choice(
        ["new", "returning"],
        size=n_users,
        p=[0.70, 0.30]
    )

    # Historical engagement
    pre_sessions = rng.poisson(
        lam=3,
        size=n_users
    )

    # ============================================================
    # 4. EXPERIMENT TIMING
    # ============================================================

    # Random exposure day over a 14-day experiment
    experiment_day = rng.integers(
        1,
        EXPERIMENT_DAYS + 1,
        size=n_users
    )

    # ============================================================
    # 5. CHECKOUT START
    # ============================================================

    # Treatment is designed to make checkout easier to start
    checkout_probability = np.where(
        experiment_group == "B",
        0.78,
        0.75
    )

    checkout_started = (
        rng.random(n_users)
        < checkout_probability
    ).astype(int)

    # ============================================================
    # 6. BASE CONVERSION PROBABILITY
    # ============================================================

    base_conversion = 0.10

    # Desktop users convert slightly more frequently
    device_effect = np.where(
        device == "desktop",
        1.10,
        1.00
    )

    # Returning users are more likely to convert
    user_type_effect = np.where(
        user_type == "returning",
        1.25,
        1.00
    )

    # Traffic-source conversion differences
    traffic_effect = np.select(
        [
            traffic_source == "organic",
            traffic_source == "paid",
            traffic_source == "email"
        ],
        [
            1.05,
            0.90,
            1.20
        ],
        default=1.00
    )

    # Higher historical engagement increases conversion
    engagement_effect = 1 + (
        0.02 * np.minimum(pre_sessions, 10)
    )

    # Combine baseline effects
    conversion_probability = (
        base_conversion
        * device_effect
        * user_type_effect
        * traffic_effect
        * engagement_effect
    )

    # ============================================================
    # 7. TREATMENT EFFECT
    # ============================================================

    # Variant B is designed to improve conversion by approximately
    # 6% relative to the baseline probability.
    treatment_effect = np.where(
        experiment_group == "B",
        1.06,
        1.00
    )

    conversion_probability *= treatment_effect

    # ============================================================
    # 8. NOVELTY EFFECT
    # ============================================================

    # Treatment initially receives an additional novelty boost.
    # The effect gradually decreases as users become accustomed
    # to the redesigned checkout.
    novelty_effect = np.where(
        experiment_group == "B",
        1 + 0.08 * np.exp(-experiment_day / 4),
        1.00
    )

    conversion_probability *= novelty_effect

    # Keep probabilities within valid bounds
    conversion_probability = np.clip(
        conversion_probability,
        0,
        0.95
    )

    # ============================================================
    # 9. CONVERSION OUTCOME
    # ============================================================

    converted = (
        rng.random(n_users)
        < conversion_probability
    ).astype(int)

    # ============================================================
    # 10. CART ABANDONMENT
    # ============================================================

    # Treatment is intended to slightly reduce abandonment.
    cart_abandonment_probability = np.where(
        experiment_group == "B",
        0.22,
        0.24
    )

    # Mobile users have slightly higher abandonment
    cart_abandonment_probability *= np.where(
        device == "mobile",
        1.10,
        1.00
    )

    cart_abandonment_probability = np.clip(
        cart_abandonment_probability,
        0,
        0.95
    )

    cart_abandoned = (
        (
            rng.random(n_users)
            < cart_abandonment_probability
        )
        & (checkout_started == 1)
        & (converted == 0)
    ).astype(int)

    # ============================================================
    # 11. PAYMENT FAILURE
    # ============================================================

    # Treatment has a small increase in payment failure.
    # This creates a realistic guardrail trade-off.
    payment_failure_probability = np.where(
        experiment_group == "B",
        0.025,
        0.020
    )

    # Mobile users have slightly higher payment failure rates
    payment_failure_probability *= np.where(
        device == "mobile",
        1.15,
        1.00
    )

    payment_failure_probability = np.clip(
        payment_failure_probability,
        0,
        0.50
    )

    payment_failed = (
        (
            rng.random(n_users)
            < payment_failure_probability
        )
        & (checkout_started == 1)
    ).astype(int)

    # ============================================================
    # 12. PAGE LOAD TIME
    # ============================================================

    # Base checkout load time
    base_load_time = rng.normal(
        loc=3.0,
        scale=0.6,
        size=n_users
    )

    # Simplified checkout is designed to load faster
    page_load_time = np.where(
        experiment_group == "B",
        base_load_time * 0.90,
        base_load_time
    )

    # Mobile devices are slightly slower
    page_load_time *= np.where(
        device == "mobile",
        1.10,
        1.00
    )

    # Prevent unrealistic values
    page_load_time = np.clip(
        page_load_time,
        0.5,
        10
    )

    # ============================================================
    # 13. REVENUE / ORDER VALUE
    # ============================================================

    # E-commerce order values are modeled using a log-normal
    # distribution to create realistic right-skewed revenue.
    order_value = rng.lognormal(
        mean=np.log(2000),
        sigma=0.55,
        size=n_users
    )

    # Treatment produces slightly lower average order value.
    # This creates a business trade-off against the conversion lift.
    order_value = np.where(
        experiment_group == "B",
        order_value * 0.96,
        order_value
    )

    # Revenue only exists for successful conversions
    revenue = np.where(
        converted == 1,
        order_value,
        0.0
    )

    # ============================================================
    # 14. CREATE DATAFRAME
    # ============================================================

    df = pd.DataFrame({
        "user_id": user_id,
        "experiment_group": experiment_group,
        "experiment_day": experiment_day,
        "device": device,
        "traffic_source": traffic_source,
        "user_type": user_type,
        "pre_sessions": pre_sessions,
        "checkout_started": checkout_started,
        "converted": converted,
        "revenue": revenue,
        "cart_abandoned": cart_abandoned,
        "payment_failed": payment_failed,
        "page_load_time": page_load_time
    })

    return df




if __name__ == "__main__":

    df = generate_experiment_data()

    

    output_path = "data/raw/experiment_data.csv"

    df.to_csv(
        output_path,
        index=False
    )

    print("=" * 60)
    print("EXPERIMENTGUARD - SYNTHETIC DATA GENERATOR")
    print("=" * 60)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Rows:")
    print(df.head())

    

    print("\nExperiment Group Distribution:")
    print(
        df["experiment_group"]
        .value_counts(normalize=True)
        .sort_index()
    )

    

    conversion_rates = (
        df.groupby("experiment_group")["converted"]
        .mean()
    )

    control_rate = conversion_rates["A"]
    treatment_rate = conversion_rates["B"]

    absolute_lift = (
        treatment_rate - control_rate
    )

    relative_lift = (
        treatment_rate / control_rate - 1
    )

    print("\nConversion Rate:")
    print(conversion_rates)

    print(
        f"\nControl Conversion Rate: "
        f"{control_rate:.4%}"
    )

    print(
        f"Treatment Conversion Rate: "
        f"{treatment_rate:.4%}"
    )

    print(
        f"Absolute Lift: "
        f"{absolute_lift:.4%}"
    )

    print(
        f"Relative Lift: "
        f"{relative_lift:.2%}"
    )

    

    revenue_per_user = (
        df.groupby("experiment_group")["revenue"]
        .mean()
    )

    print("\nRevenue Per User:")
    print(revenue_per_user)

    

    cart_abandonment = (
        df.groupby("experiment_group")["cart_abandoned"]
        .mean()
    )

    print("\nCart Abandonment Rate:")
    print(cart_abandonment)

    

    payment_failure = (
        df.groupby("experiment_group")["payment_failed"]
        .mean()
    )

    print("\nPayment Failure Rate:")
    print(payment_failure)

    
    

    load_time = (
        df.groupby("experiment_group")["page_load_time"]
        .mean()
    )

    print("\nAverage Page Load Time:")
    print(load_time)

    

    print("\nMissing Values:")
    print(df.isna().sum())

    

    daily_conversion = (
        df.groupby(
            ["experiment_day", "experiment_group"]
        )["converted"]
        .mean()
        .unstack()
    )

    daily_conversion["relative_lift"] = (
        daily_conversion["B"]
        / daily_conversion["A"]
        - 1
    )

    print("\nDaily Treatment Lift:")
    print(
        daily_conversion["relative_lift"]
        .round(4)
    )

    

    print("\n" + "=" * 60)
    print(f"Dataset saved to: {output_path}")
    print(f"Rows generated: {len(df):,}")
    print(f"Columns generated: {len(df.columns)}")
    print("=" * 60)