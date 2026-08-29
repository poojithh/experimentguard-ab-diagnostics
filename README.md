# ExperimentGuard — A/B Experiment Diagnostics & Decision Engine

ExperimentGuard is an end-to-end A/B testing diagnostics system that evaluates whether an experiment is statistically reliable, operationally safe, and strong enough to support a business decision.

Instead of treating statistical significance as the only criterion for shipping a treatment, ExperimentGuard combines **experiment validation, statistical analysis, power analysis, robustness diagnostics, guardrail monitoring, and a composite trust score** to produce a final **SHIP / ITERATE / DO NOT SHIP** recommendation.

## Key Capabilities

* **Experiment Validation**

  * Schema validation
  * Duplicate-user detection
  * Missing-data checks
  * Sample Ratio Mismatch (SRM) detection
  * Baseline balance analysis

* **Statistical Analysis**

  * Conversion-rate hypothesis testing
  * Absolute and relative treatment lift
  * Confidence intervals
  * Bootstrap confidence intervals
  * Revenue analysis

* **Power Analysis**

  * Minimum Detectable Effect (MDE)
  * Required sample-size estimation
  * Achieved statistical power
  * Power curves

* **Robustness Diagnostics**

  * Novelty-effect detection
  * Treatment-effect stability analysis
  * Predefined segment analysis

* **Business Guardrails**

  * Cart-abandonment monitoring
  * Payment-failure monitoring
  * Page-load performance monitoring

* **Decision Engine**

  * Composite experiment trust score
  * Confidence classification
  * SHIP / ITERATE / DO NOT SHIP recommendation

## System Architecture

```text
                  Synthetic Experiment Data
                           │
                           ▼
                  ┌──────────────────┐
                  │ Data Generation  │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │   Validation     │
                  │                  │
                  │ Schema           │
                  │ Duplicates       │
                  │ Missing Data     │
                  │ SRM              │
                  │ Balance          │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │ Statistical      │
                  │ Analysis         │
                  │                  │
                  │ Lift             │
                  │ Significance     │
                  │ Confidence CI    │
                  │ Revenue         │
                  │ Bootstrap        │
                  └────────┬─────────┘
                           │
             ┌─────────────┼─────────────┐
             ▼             ▼             ▼
      Power Analysis  Diagnostics    Guardrails
             │             │             │
             │       Novelty Effect     │
             │       Segments           │
             │       Stability          │
             └─────────────┼─────────────┘
                           ▼
                  ┌──────────────────┐
                  │   Trust Score    │
                  └────────┬─────────┘
                           │
                           ▼
                  ┌──────────────────┐
                  │ Decision Engine  │
                  └────────┬─────────┘
                           │
                           ▼
              SHIP / ITERATE / DO NOT SHIP
```

## Example Experiment

The included synthetic dataset contains **100,000 experiment users** split between control and treatment variants.

### Experiment Results

| Metric                      |             Result |
| --------------------------- | -----------------: |
| Users                       |            100,000 |
| Control conversion          |             12.03% |
| Treatment conversion        |             12.99% |
| Absolute lift               |             +0.96% |
| Relative lift               |         **+7.94%** |
| Conversion p-value          |       **0.000005** |
| 95% CI                      | **[0.55%, 1.37%]** |
| Revenue relative difference |             +1.66% |
| Revenue p-value             |              0.408 |
| Required sample / variant   |             47,031 |
| Achieved power              |         **99.54%** |

### Experiment Validation

```text
Schema                  PASS
Duplicate Users        PASS
Missing Data            PASS
Sample Ratio Mismatch   PASS
Baseline Balance        PASS
```

### Guardrails

```text
Cart Abandonment        PASS
Payment Failure         PASS
Page Load Time          PASS
All Guardrails          PASS
```

### Robustness Diagnostics

The experiment also detects a **novelty effect**:

```text
First-half lift:   10.60%
Second-half lift:   5.98%
```

This demonstrates why statistical significance alone should not automatically imply that a treatment is safe to ship.

## Trust Score

ExperimentGuard uses a project-specific weighted trust framework:

| Check                           |  Weight |
| ------------------------------- | ------: |
| Sample Ratio Mismatch           |      20 |
| Data Quality                    |      15 |
| Baseline Balance                |      15 |
| Statistical Power               |      15 |
| Effect Stability                |      10 |
| Guardrails                      |      15 |
| Confidence Interval Reliability |      10 |
| **Total**                       | **100** |

The score is converted into:

```text
90–100  → HIGH
70–89   → MODERATE
50–69   → LOW
< 50    → INVALID
```

The trust score is intentionally a **project-specific decision framework**, not a standardized statistical metric.

## Project Structure

```text
experimentguard-ab-diagnostics/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── experiment_data.csv
│   └── processed/
│       └── experiment_results.csv
│
├── docs/
│   └── experiment_design.md
│
├── notebooks/
│   ├── 01_experiment_design.ipynb
│   ├── 02_data_validation.ipynb
│   ├── 03_statistical_analysis.ipynb
│   └── 04_business_decision.ipynb
│
├── src/
│   ├── data_generator.py
│   ├── validation.py
│   ├── statistics.py
│   ├── diagnostics.py
│   ├── power_analysis.py
│   ├── decision_engine.py
│   └── pipeline.py
│
├── tests/
│   ├── test_validation.py
│   ├── test_statistics.py
│   ├── test_power_analysis.py
│   └── test_decision_engine.py
│
├── pytest.ini
├── requirements.txt
├── run_pipeline.py
└── README.md
```

## Tech Stack

* **Python**
* **NumPy**
* **Pandas**
* **SciPy**
* **Statsmodels**
* **Matplotlib**
* **Plotly / Dash**
* **Jupyter**
* **Pytest**

## Running the Project

Clone the repository and install dependencies:

```bash
git clone https://github.com/poojithh/experimentguard-ab-diagnostics.git
cd experimentguard-ab-diagnostics

pip install -r requirements.txt
```

Generate the experiment dataset:

```bash
python -m src.data_generator
```

Run individual modules:

```bash
python -m src.validation
python -m src.statistics
python -m src.diagnostics
python -m src.power_analysis
python -m src.decision_engine
```

Run the complete pipeline:

```bash
python run_pipeline.py
```

Run the test suite:

```bash
pytest -q
```

Expected result:

```text
12 passed
```

## Testing

The project includes automated tests covering:

* Validation logic
* SRM detection
* Baseline balance
* Statistical analysis
* Bootstrap confidence intervals
* Revenue analysis
* Power calculations
* Diagnostics
* Decision-engine behavior

Current test status:

```text
12 passed
```

## Design Philosophy

ExperimentGuard is designed around a simple principle:

> **Statistical significance is necessary, but it is not sufficient for a deployment decision.**

An experiment can produce a statistically significant improvement while still having:

* insufficient power,
* unstable treatment effects,
* sample-ratio problems,
* baseline imbalance,
* degraded user experience,
* payment failures,
* or other business guardrail violations.

ExperimentGuard evaluates these dimensions together before recommending a business action.

## Disclaimer

The synthetic experiment data and trust-score framework are intended for demonstration and educational purposes. The trust score is a project-specific decision framework and should not be interpreted as a standardized statistical confidence measure.
