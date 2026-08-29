import numpy as np
import pandas as pd


def calculate_daily_effects(df):
    """
    Calculate daily conversion rates and treatment lift.
    """

    required_columns = {
        "experiment_day",
        "experiment_group",
        "converted",
    }

    missing = (
        required_columns
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    daily = (
        df.groupby(
            [
                "experiment_day",
                "experiment_group",
            ]
        )["converted"]
        .agg([
            "mean",
            "count",
            "sum",
        ])
        .reset_index()
    )

    rates = (
        daily
        .pivot(
            index="experiment_day",
            columns="experiment_group",
            values="mean",
        )
        .rename(
            columns={
                "A": "control_conversion",
                "B": "treatment_conversion",
            }
        )
    )

    rates["absolute_lift"] = (
        rates["treatment_conversion"]
        - rates["control_conversion"]
    )

    rates["relative_lift"] = np.where(
        rates["control_conversion"] > 0,
        (
            rates["treatment_conversion"]
            / rates["control_conversion"]
            - 1
        ),
        np.nan,
    )

    return rates.reset_index()


def novelty_effect_analysis(df):
    """
    Evaluate whether treatment lift declines over time.
    """

    daily = calculate_daily_effects(df)

    x = daily[
        "experiment_day"
    ].to_numpy()

    y = daily[
        "relative_lift"
    ].to_numpy()

    valid = np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 2:
        return {
            "detected": False,
            "slope": np.nan,
            "first_half_lift": np.nan,
            "second_half_lift": np.nan,
            "lift_decline": np.nan,
            "daily_results": daily,
        }

    slope = np.polyfit(
        x,
        y,
        1,
    )[0]

    median_day = daily[
        "experiment_day"
    ].median()

    first_half = daily[
        daily["experiment_day"]
        <= median_day
    ]["relative_lift"].mean()

    second_half = daily[
        daily["experiment_day"]
        > median_day
    ]["relative_lift"].mean()

    decline = (
        first_half
        - second_half
    )

    detected = (
        slope < 0
        and decline > 0.02
    )

    return {
        "detected": bool(detected),
        "slope": float(slope),
        "first_half_lift": float(first_half),
        "second_half_lift": float(second_half),
        "lift_decline": float(decline),
        "daily_results": daily,
    }


def segment_analysis(
    df,
    segment_columns=None,
):
    """
    Analyze treatment effects across predefined segments.
    """

    if segment_columns is None:
        segment_columns = [
            "device",
            "user_type",
            "traffic_source",
        ]

    required_columns = {
        "experiment_group",
        "converted",
    }

    missing = (
        required_columns
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    results = []

    for column in segment_columns:

        if column not in df.columns:
            continue

        values = (
            df[column]
            .dropna()
            .unique()
        )

        for segment_value in sorted(
            values,
            key=lambda value: str(value),
        ):

            segment_df = df[
                df[column] == segment_value
            ]

            control = segment_df[
                segment_df["experiment_group"]
                == "A"
            ]

            treatment = segment_df[
                segment_df["experiment_group"]
                == "B"
            ]

            if (
                len(control) == 0
                or len(treatment) == 0
            ):
                continue

            control_rate = (
                control["converted"].mean()
            )

            treatment_rate = (
                treatment["converted"].mean()
            )

            absolute_lift = (
                treatment_rate
                - control_rate
            )

            relative_lift = (
                treatment_rate
                / control_rate
                - 1
                if control_rate > 0
                else np.nan
            )

            results.append({
                "segment": column,
                "segment_value": segment_value,
                "control_users": len(control),
                "treatment_users": len(treatment),
                "control_conversion": control_rate,
                "treatment_conversion": treatment_rate,
                "absolute_lift": absolute_lift,
                "relative_lift": relative_lift,
            })

    return pd.DataFrame(results)


def segment_summary(segment_results):
    """
    Produce a compact summary of segment effects.
    """

    if segment_results.empty:
        return {
            "segments_analyzed": 0,
            "positive_segments": 0,
            "negative_segments": 0,
            "average_lift": np.nan,
        }

    return {
        "segments_analyzed": len(
            segment_results
        ),

        "positive_segments": int(
            (
                segment_results[
                    "relative_lift"
                ] > 0
            ).sum()
        ),

        "negative_segments": int(
            (
                segment_results[
                    "relative_lift"
                ] < 0
            ).sum()
        ),

        "average_lift": float(
            segment_results[
                "relative_lift"
            ].mean()
        ),
    }


def run_diagnostics(df):
    """
    Run the complete robustness diagnostic suite.
    """

    novelty = novelty_effect_analysis(
        df
    )

    segments = segment_analysis(
        df
    )

    summary = segment_summary(
        segments
    )

    return {
        "novelty": novelty,
        "segments": segments,
        "segment_summary": summary,
        "effect_stable": not novelty[
            "detected"
        ],
    }


if __name__ == "__main__":

    from src.data_generator import generate_experiment_data

    df = generate_experiment_data()

    print("=" * 60)
    print("EXPERIMENTGUARD - DIAGNOSTICS")
    print("=" * 60)

    novelty = novelty_effect_analysis(
        df
    )

    print("\nNovelty Effect:")

    print(
        f"Detected: "
        f"{novelty['detected']}"
    )

    print(
        f"First Half Lift: "
        f"{novelty['first_half_lift']:.2%}"
    )

    print(
        f"Second Half Lift: "
        f"{novelty['second_half_lift']:.2%}"
    )

    segments = segment_analysis(
        df
    )

    print("\nSegment Analysis:")

    print(
        segments.to_string(
            index=False
        )
    )