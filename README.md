# JPMorgan Chase & Co. : Quantitative Research Job Simulation

This repository contains my solutions to the [JPMorgan Chase Quantitative Research Virtual Experience Program]on Forage. The simulation covers real-world quantitative finance problems across commodity pricing, credit risk, and machine learning ,an example of the kind of work done by JPMorgan's Quantitative Research (QR) team.

---

## Tasks Overview

### Task 1 — Natural Gas Price Prediction (`main.py`)

**Context:** A trading desk needs to price natural gas storage contracts. The desk takes monthly snapshots of natural gas prices (Oct 2020 – Sep 2024) and needs a model that can estimate the purchase price at any date (including future dates one year out).

**Approach:**
- Loaded and preprocessed monthly price data using pandas
- Built a **Linear Regression** model using year and month as features to capture trend and seasonality
- Improved this with a **Sine/Cosine decomposition** model by fitting a linear trend on days-from-start, then projecting residuals onto sin and cos basis functions to capture smooth seasonal cycles
- Visualised historical trend and seasonal patterns (month-level boxplots)
- Extrapolated prices for Oct 2024 – Sep 2025
- A `get_date_sine(date)` function that takes any date string and returns a price estimate

The plots and some function calls which are not relevant to model.py are commented out.You can bring them back if you wish to test them

![](pic1.png)

![](pic2.png)

![](pic3.png)
---

### Task 2 — Natural Gas Storage Contract Pricing (`model.py`)

**Context:** The client wants to buy gas in summer, store it, and sell it in winter. They needs a pricing model that calculates the value of such a contract given injection/withdrawal dates and associated costs.

**Approach:**
- Built a `price_contract()` function that accepts:
  - Lists of injection and withdrawal dates
  - Injection and withdrawal rates (MMBtu)
  - Maximum storage volume
  - Monthly storage cost
  - Injection/withdrawal cost per transaction
- Used `get_date_sine()` from Task 1 to automatically look up buy/sell prices on any given date
- Calculated all cash flows: revenue from gas sales, cost of gas purchases, storage rental, and transaction costs
- Added a volume  check to warn when storage capacity is exceeded
- Storage duration calculated from earliest injection to latest withdrawal

**Formula:**
```
Contract Value = Money In − Money Out − Storage Costs − Injection/Withdrawal Costs
```

---

### Task 3 — Probability of Default & Expected Loss (`credit.py`)

**Context:** The retail banking team is experiencing higher-than-expected loan defaults. They need a model that estimates the probability of default (PD) for any borrower, which can then be used to calculate expected loss for capital provisioning.

**Approach:**
- Loaded loan book data with features: credit lines outstanding, loan amount, total debt, income, years employed, FICO score
- Engineered two additional features: `debt_to_income` and `payment_to_income` ratios
- Trained and compared three classification models:
  - **Logistic Regression** (scaled features, most interpretable)
  - **Decision Tree** (no scaling needed)
  - **XGBoost** (most powerful)
- Evaluated each model using Accuracy and ROC-AUC score
- Built an `expected_loss()` function that:
  - Takes loan characteristics and model choice as input
  - Returns probability of default and expected loss

**Expected Loss Formula:**
```
Expected Loss = PD × LGD × EAD
             = PD × 0.90 × loan_amt_outstanding
```
(Assuming 10% recovery rate : LGD = 90%)

**Results:**

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 99.55% | 1.0000 |
| Decision Tree | 99.40% | 0.9896 |
| XGBoost | 99.45% | 0.9998 |


---

### Task 4 — FICO Score Bucketing via Log-Likelihood Maximisation (`fico.py`)

**Context:** The mortgage team needs to convert continuous FICO scores (300–850) into discrete rating buckets for use in a  ML model. The challenge was to find  bucket boundaries that best capture default behaviour.

**Approach:**
- Implemented a **log-likelihood function** that measures how well a set of boundaries separates defaulters from non-defaulters within each bucket
- Used a **greedy search over unique FICO score values** to find optimal boundaries that maximise log-likelihood, building up one boundary at a time
- Mapped each borrower to a rating (1 = highest risk, 5 = lowest risk)
- Validated results by checking default rates per bucket



**Results (5 buckets):**

| Rating | FICO Range | Default Rate |
|---|---|---|
| 1 (worst) | 408 – 611 | 34.4% |
| 2 | 611 – 650 | 16.4% |
| 3 | 650 – 720 | 9.0% |
| 4 | 720 – 733 | 4.3% |
| 5 (best) | 733 – 851 | 2.4% |

Default rate decreases monotonically across buckets , confirming the boundaries are meaningful.



## Tech Stack

- Python 3.13
- pandas, numpy, scikit-learn, XGBoost, matplotlib, seaborn



## About

Completed as part of the **JPMorgan Chase & Co. Quantitative Research Virtual Experience Program** on Forage.
