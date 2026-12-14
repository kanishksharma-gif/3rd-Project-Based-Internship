# Exploratory Data Analysis of Large-Scale Retail Transaction Data

An internship project for NextHikes IT Solutions. It applies univariate, bivariate and multivariate statistical techniques to 100,000 retail transactions.

## Objectives

- Profile each variable, including skewness and kurtosis
- Detect and interpret outliers
- Measure relationships and correlation between variables
- Draw statistically supported business insights

## Dataset

`retail_large_dataset.csv` has 100,000 rows and 18 columns, with orders dated 1 January 2023 to 30 December 2025. It has no missing values or duplicate rows.

| Group | Columns |
|---|---|
| Customer | `customer_id`, `age`, `gender`, `city`, `state`, `customer_segment` |
| Order | `order_id`, `order_date`, `payment_method`, `return_status` |
| Product | `product_category`, `product_subcategory`, `product_price`, `quantity`, `discount_percentage`, `final_price` |
| Delivery | `shipping_type`, `delivery_days` |

`final_price = product_price × quantity × (1 − discount_percentage / 100)`

## Files

| File | Description |
|---|---|
| `Retail_EDA.ipynb` | Full analysis with code, charts and interpretations |
| `Retail_EDA.html` | Read-only copy of the notebook that opens in a browser |
| `requirements.txt` | Python dependencies |
| `retail_large_dataset.csv` | Input data (keep it in the same folder as the notebook) |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Retail_EDA.ipynb
```

Then choose **Run All**.

## Methods

- Descriptive statistics, histograms and frequency charts
- Outlier detection with boxplots, the IQR method and Z-scores
- Pearson correlation and variance inflation factor (VIF)
- One-way ANOVA and chi-square tests, with effect sizes
- Pivot tables, heatmaps and monthly revenue trend

## Key findings

- `final_price` is right-skewed (0.93) with low excess kurtosis (0.17). The other numerical variables are close to uniform.
- Only `final_price` has outliers: 1,335 orders by the IQR method, all for 4 units of high-priced items. They are valid sales and were kept.
- `final_price` correlates with `product_price` (0.73), `quantity` (0.58) and `discount_percentage` (−0.14).
- Orders with 0–10% discount have the highest average value.
- The return rate is 14.8%, with no significant link to category, segment, shipping type, payment method or delivery days.
- Express and Standard shipping both average about 5.5 delivery days.
- Customer segments do not differ significantly in average order value.

Several example insights in the project brief are not supported by the data. Section 8 of the notebook compares them.

## Recommendations

1. Test lower discount levels in place of 21–30% discounts.
2. Audit Express shipping performance.
3. Collect return reasons and product ratings to explain returns.
4. Review how customer segments are defined.

## Limitations

The variables are almost perfectly uniform and independent, which suggests the data is synthetically generated. The analysis is observational, so validate the recommendations on real data before acting on them.

## Tools

Python, NumPy, pandas, Matplotlib, Seaborn, SciPy and Jupyter.
