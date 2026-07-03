# Predicting Customer Dissatisfaction in E-Commerce
### A Data Quality, Feature Engineering & Model Comparison Case Study on the Olist Brazilian E-Commerce Dataset

## Problem Statement

E-commerce platforms lose customers not just through bad products, but through broken delivery experiences. This project asks: **can we predict, using order, delivery, product, and payment signals, whether an order is likely to receive a low review score (1-2 stars) — and what does that tell us about where customer experience actually breaks down?**

The goal isn't just a model — it's a documented, end-to-end analytical process: auditing real messy data, making and justifying cleaning decisions, iterating on features with evidence at each step, and comparing modeling approaches on business-relevant terms rather than raw accuracy.

**Dataset:** [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — ~100K real, anonymized orders across 9 relational tables (orders, items, payments, reviews, products, sellers, customers, geolocation).

---

## Project Structure

```
notebooks/
  01_data_audit.ipynb          — Data quality audit and cleaning decisions
  02_join_and_features.ipynb   — Table joins + 3 iterations of feature engineering
  03_model_comparison.ipynb    — Logistic Regression vs Random Forest vs XGBoost
README.md                      — This file
```

---

## Phase 1 — Data Audit & Quality Assessment

Rather than blanket-dropping nulls, every missing-data pattern was investigated for *why* it exists before deciding how to handle it.

| Finding | Decision |
|---|---|
| Missing `order_delivered_customer_date` is 100% explained by `order_status != 'delivered'` (canceled, in-transit, etc.) — not random | Restrict analysis to `order_status == 'delivered'` orders (97% of data retained) |
| A residual ~24 orders had missing timestamps even within "delivered" status (system edge cases) | Dropped — negligible volume, no discernible pattern |
| `product_category_name` missing for ~1.85% of products | Imputed as `'unknown'` rather than dropped, to preserve associated order rows |
| Review comment text missing 59-88% of the time | Ruled out text/NLP as the primary modeling approach; structured features used instead |

**Result:** 96,455 clean, delivered orders carried forward.

---

## Phase 2 — Feature Engineering (Iterative)

Features were built and evaluated in three deliberate versions rather than all at once, checking signal strength at each step.

| Version | Features | Signal Found |
|---|---|---|
| **v1 — Order basics** | item count, order value, delivery timing | `is_late` and delivery timing dominate: correlation up to 0.40 with target |
| **v2 — Time & seller context** | day/month/hour of purchase, seller historical late rate | Time-of-purchase features added almost nothing (corr ~0.00–0.03); seller late rate added modest signal (0.12) |
| **v3 — Product & payment** | product category, payment installments, freight ratio | Category showed real spread (up to ~40% relative difference in low-score rate); payment features were weak |

**Key transparency note:** `seller_late_rate` is computed using the full dataset rather than a rolling historical window, which introduces mild target leakage. This is documented as a known simplification rather than hidden — a real production system would compute this using only orders prior to the one being scored.

**Final dataset:** 95,808 orders × 17 numeric + 3 categorical features.

---

## Phase 3 — Model Comparison

Three models were compared using **recall and F1 on the low-score class** as the primary metrics (not raw accuracy), since the dataset is imbalanced (~13% low-score) and missing a dissatisfied customer is costlier than over-flagging a satisfied one.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.383 | 0.507 | 0.436 | 0.746 |
| **Random Forest** | 0.423 | 0.492 | **0.455** | 0.752 |
| XGBoost | 0.376 | 0.524 | 0.437 | 0.752 |

**Honest interpretation:** All three models land in a similar, moderate performance band (ROC-AUC ~0.75). This is expected — customer dissatisfaction depends on factors outside transactional data (expectations, product quality perception, communication). Random Forest was selected as the best F1 trade-off, but Logistic Regression's interpretability would be preferable in a setting where stakeholders need to understand *why* a flag was raised.

**Top predictive features:** `n_items`, `delivery_delta_days` (lateness), `n_sellers`, and specific product categories.

---

## Key Insights & Business Recommendations

1. **Delivery lateness is the dominant driver of dissatisfaction.** Late orders show a ~62% low-score rate vs. ~9% for on-time orders — a 6-7x gap that outweighs product category, payment method, or order value.
2. **Seller reliability compounds the effect** beyond any single order, suggesting seller-level SLA enforcement and scorecards would reduce dissatisfaction platform-wide, not just order-by-order.
3. **Multi-item orders carry disproportionate risk** (`n_items` was the single strongest feature) — likely tied to partial shipments or increased damage/complexity risk, worth further investigation.
4. **Recommended action:** a tiered system — real-time flagging once an order crosses its estimated delivery date without a scan, prioritized outreach for high-risk sellers/categories, and seller late-rate fed into performance scorecards.

## Limitations

- Seller late-rate feature has mild target leakage (documented in Phase 2)
- Order-level only — no customer repeat-purchase history factored in
- Review text unused due to high missingness (documented in Phase 1)

---

## Tech Stack

Python · Pandas · scikit-learn · XGBoost · Matplotlib
