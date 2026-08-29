# Experiment Design

## Project

**ExperimentGuard** is a production-inspired A/B testing diagnostic and decision framework designed to evaluate both **experiment validity** and **treatment effectiveness** before recommending a business decision.

The framework does not simply determine whether Variant B "wins." It evaluates whether the experiment is trustworthy, whether the observed treatment effect is statistically and practically meaningful, whether guardrail metrics remain healthy, and whether the available evidence supports shipping the treatment.

---

# Business Scenario

An e-commerce platform is testing a redesigned checkout experience intended to reduce friction and increase completed purchases.

## Control — Variant A

Traditional multi-step checkout:

```text
Cart
  ↓
Shipping
  ↓
Payment
  ↓
Review
  ↓
Purchase
```

## Treatment — Variant B

Simplified unified checkout:

```text
Cart
  ↓
Unified Checkout
  ↓
Purchase
```

The treatment is expected to improve conversion by reducing the number of steps required to complete a purchase.

However, the simplified experience could introduce unintended effects such as:

* Lower revenue per user
* Increased payment failures
* Higher cart abandonment
* Increased page load time

Therefore, conversion rate alone should not determine the final business decision.

---

# Experiment Objective

Determine whether Variant B provides a sufficiently reliable and economically meaningful improvement over Variant A to justify deployment.

The experiment will evaluate:

1. Experiment validity
2. Statistical evidence
3. Treatment effect size
4. Effect stability
5. Guardrail performance
6. Business impact

---

# Hypotheses

## Primary Null Hypothesis

The redesigned checkout does not change the conversion rate.

$$
H_0: p_B - p_A = 0
$$

## Primary Alternative Hypothesis

The redesigned checkout changes the conversion rate.

$$
H_1: p_B - p_A \neq 0
$$

A two-sided hypothesis test will be used at a significance level of 0.05.

After testing for a statistically significant difference, the direction and magnitude of the treatment effect will determine whether the result is beneficial.

---

# Primary Metric

## Conversion Rate

$$
Conversion\ Rate =
\frac{Unique\ Purchasers}{Unique\ Exposed\ Users}
$$

The primary metric measures the proportion of experiment participants who complete a purchase.

### Primary effect measures

The framework will report:

* Control conversion rate
* Treatment conversion rate
* Absolute conversion lift
* Relative conversion lift
* p-value
* 95% confidence interval

---

# Secondary Metric

## Revenue Per User

$$
RPU =
\frac{Total\ Revenue}{Unique\ Exposed\ Users}
$$

Revenue per user provides a business-value perspective that conversion rate alone cannot capture.

A treatment may increase the number of purchases while simultaneously decreasing revenue generated per user.

Therefore, revenue per user will be evaluated alongside conversion.

---

# Guardrail Metrics

Guardrails identify unintended negative effects caused by the treatment.

## 1. Cart Abandonment Rate

The proportion of users who add items to their cart but do not complete a purchase.

**Threshold:**

Treatment should not increase cart abandonment by more than **2% relative to control**.

---

## 2. Payment Failure Rate

The proportion of payment attempts that fail.

**Threshold:**

Treatment should not increase payment failure rate by more than **1 percentage point** relative to control.

---

## 3. Page Load Time

Average checkout page load time.

**Threshold:**

Treatment should not increase page load time by more than **10% relative to control**.

---

# Experiment Parameters

| Parameter                |                              Value |
| ------------------------ | ---------------------------------: |
| Significance level (α)   |                               0.05 |
| Target statistical power |                                80% |
| Confidence level         |                                95% |
| Experimental MDE         | 5% relative conversion improvement |
| Statistical test         |                Two-proportion test |
| Revenue analysis         |      Welch's t-test + bootstrap CI |
| Assignment ratio         |        50% Control / 50% Treatment |

The 5% MDE represents the smallest relative conversion improvement the experiment is designed to reliably detect.

---

# Business Significance

Statistical significance alone will not determine the final recommendation.

The framework defines a **3% relative conversion improvement** as the minimum practically meaningful effect for the business scenario.

Therefore:

```text
Statistically significant
        +
Positive effect
        +
≥ 3% relative lift
```

is required for the primary conversion result to be considered both statistically and practically meaningful.

This threshold is a project-defined business assumption rather than a universal industry standard.

---

# Experiment Validity Requirements

The experiment must pass the following checks before its results can be considered trustworthy:

### Sample Ratio Mismatch

Expected assignment:

```text
Control   = 50%
Treatment = 50%
```

A chi-square test will be used to identify statistically significant deviations from the expected allocation.

---

### Data Quality

The framework will check:

* Missing values
* Duplicate users
* Invalid experiment assignments
* Invalid metric values
* Unexpected categorical values

---

### Baseline Balance

Pre-experiment characteristics will be compared across variants, including:

* Device type
* Traffic source
* User type
* Previous sessions

Large imbalances will be treated as an experiment-quality warning rather than automatically declaring the experiment invalid.

---

# Power Requirements

The experiment targets:

**80% statistical power**

at:

**α = 0.05**

for detecting the predefined:

**5% relative conversion MDE**

The framework will calculate the required sample size per variant before analyzing treatment results.

Power curves will also show how statistical power changes as sample size increases.

---

# Robustness Analysis

The framework will perform additional diagnostics beyond the primary statistical test.

## Bootstrap Confidence Intervals

Bootstrap resampling will be used to estimate confidence intervals for revenue-related effects and provide a distribution-free robustness check.

## Segment Analysis

Predefined segments will be analyzed to determine whether treatment effects are reasonably consistent across important user groups.

Initial segments:

* Mobile vs Desktop
* New vs Returning users
* Organic vs Paid traffic

Segment analysis will be treated as diagnostic evidence rather than automatically generating a winning result.

## Novelty Effect

Daily treatment effects will be examined to identify whether an initial treatment lift decreases over time.

Example:

```text
Day 1   +15%
Day 3   +10%
Day 7    +5%
Day 14   +2%
```

A declining effect may indicate that the initial improvement is partly driven by novelty rather than a persistent treatment benefit.

---

# Experiment Trust Score

ExperimentGuard will calculate a composite **Experiment Trust Score from 0–100**.

| Component                   |  Weight |
| --------------------------- | ------: |
| Sample Ratio Mismatch       |      20 |
| Data Quality                |      15 |
| Baseline Balance            |      15 |
| Statistical Power           |      15 |
| Effect Stability            |      10 |
| Guardrail Performance       |      15 |
| Confidence Interval Quality |      10 |
| **Total**                   | **100** |

Trust-score interpretation:

|  Score | Interpretation       |
| -----: | -------------------- |
| 90–100 | High Confidence      |
|  70–89 | Moderate Confidence  |
|  50–69 | Low Confidence       |
|    <50 | Invalid / Unreliable |

The Trust Score is a project-defined decision framework and is **not intended to represent a standardized statistical measure**.

---

# Decision Framework

ExperimentGuard produces one of three recommendations.

## SHIP

Recommended when:

* Experiment validity checks pass
* Treatment effect is statistically significant
* Treatment effect is positive
* Effect meets the practical business threshold
* Guardrails pass
* Evidence is sufficiently powered
* Effect is reasonably stable

---

## ITERATE / COLLECT MORE DATA

Recommended when:

* Treatment effect appears promising
* Evidence is insufficient
* Confidence interval is too wide
* Statistical power is inadequate
* Effect stability is uncertain

The treatment is not declared a winner or loser.

Additional experimentation or design iteration is recommended.

---

## DO NOT SHIP

Recommended when:

* Treatment produces a meaningful negative effect
* A critical guardrail is violated
* Experiment validity is compromised
* Evidence indicates the treatment is harmful

---

# Final Decision Logic

Conceptually:

```text
                 Experiment Data
                       │
                       ▼
              Experiment Valid?
                 /           \
               No             Yes
               │               │
        DO NOT SHIP            ▼
                         Significant Effect?
                           /          \
                         No            Yes
                         │              │
                         ▼              ▼
                    ITERATE        Business
                                   Significance?
                                   /        \
                                 No          Yes
                                 │            │
                                 ▼            ▼
                              ITERATE    Guardrails?
                                         /       \
                                       Fail      Pass
                                        │          │
                                        ▼          ▼
                                  DO NOT SHIP     SHIP
```

The final recommendation will combine statistical evidence, experiment quality, guardrail performance, and business significance rather than relying solely on a p-value.
