# Loan Data Analysis

Exploratory Data Analysis (EDA) of customer loan applications and loan performance using **Python, Pandas, NumPy and Matplotlib**.

## Project objective

The purpose of this project is to explore the supplied loan data, understand customer application patterns, inspect credit scores and payment behaviour, and summarize the loan-performance classifications.

**Project type:** Descriptive data analysis. This project does not train a machine-learning model or predict loan outcomes.

## Business questions and analysis

1. **Credit scores:** How many customers have a credit score below the average, and what are the minimum and maximum scores across the five credit-score variables? The analysis calculates the average, below-average count, minimum and maximum for each score.
2. **Customer and application patterns:** What do bank-account tenure, application dates, application status and requested loan amounts tell us about the customers and applications?
3. **Loan performance:** How many loans are classified as Good and Bad?
4. **Loan duration and payments:** How many customers received the same loan duration they requested versus a different duration? Which payment method and payment frequency are most common?
5. **Loan purpose:** How many customers plan to use the loan for each purpose, and which purpose is most common?
6. **Credit score and approved amount:** Among customers with a bank-card FICO score of at least 670, how many received an approved amount above the average approved loan amount?
7. **Payment relationships:** What relationships can be observed between monthly income, number of payments, ACH usage and payment amount?

## Dataset overview

| Dataset sheet | Rows | Columns |
|---|---:|---:|
| Application Data | 647 | 31 |
| Loan Performance | 1,285 | 2 |

The Application Data sheet contains customer, application, loan-term, payment and credit-score fields. The Loan Performance sheet contains `idLoan` and `flgGood`.

## Data cleaning

- No duplicate rows were found in either sheet.
- Application Data initially contained 308 missing values:
  - `other_phone_type`: 285
  - `payment_amount_approved`: 20
  - `how_use_money`: 2
  - `bank_account_duration`: 1
- The notebook replaces missing `other_phone_type` and `how_use_money` values with the text `nan`.
- Missing `payment_amount_approved` values are filled using that column's median.
- **One missing value remains** in `bank_account_duration` after the notebook's cleaning steps.

## Results and remarks

### 1. Credit score analysis

| Credit score variable | Average | Below average | Minimum | Maximum |
|---|---:|---:|---:|---:|
| raw_l2c_score | 594.10 | 336 | 50 | 808 |
| raw_FICO_telecom | 568.93 | 327 | 222 | 712 |
| raw_FICO_retail | 596.77 | 339 | 222 | 756 |
| raw_FICO_bank_card | 665.17 | 286 | 222 | 797 |
| raw_FICO_money | 603.15 | 307 | 222 | 662 |

**Remark:** The bank-card FICO variable has the highest average score (665.17). The below-average counts are descriptive comparisons against each variable's own mean; they are not credit-risk decisions.

### 2. Customer and application patterns

- All 647 application records have status **Approved**.
- Application dates range from **16 October 2010** to **17 April 2011**.
- Requested loan amount: average **597.60**, median **500**, minimum **250**, maximum **800**.
- Bank-account tenure: 327 customers have 3+ years, 133 have 1–2 years, 131 have 6 months or less, 55 have 7–12 months, and 1 value is missing.

**Remark:** The supplied application records cover a historical period and show only the Approved status. The data does not show a range of application outcomes in this sheet.

### 3. Good vs. Bad loan classification

| Classification | Count | Percentage |
|---|---:|---:|
| Good | 769 | 59.84% |
| Bad | 516 | 40.16% |
| **Total** | **1,285** | **100%** |

**Remark:** Good classifications form the larger share of the separate Loan Performance sheet. This count is not a customer-level comparison with Application Data.

### 4. Loan duration and payment preferences

- Same requested and approved duration: **520** customers.
- Different requested and approved duration: **127** customers.
- ACH payment: **646 True**, **1 False**.
- Payment frequency:
  - Bi-weekly: **329**
  - Monthly: **175**
  - Semi-monthly: **116**
  - Weekly: **27**

**Remark:** Bi-weekly is the most common payment frequency, and nearly all application records use ACH.

### 5. Loan purpose

| Purpose | Customers |
|---|---:|
| Other | 328 |
| Bills (General) | 89 |
| Bills | 61 |
| Bills (Auto) | 50 |
| Bills (Medical) | 32 |
| Car | 29 |
| Bills (Home / Utilities) | 17 |
| Pay off loans / overdrawn acct | 11 |
| Medical | 10 |
| Rent | 5 |
| School | 5 |
| Rent / Mortgage | 4 |
| Gifts / Leisure | 3 |
| Missing / recorded as nan | 2 |
| Won't say | 1 |

**Remark:** “Other” is the most common category (328 customers, 50.70%). Bill-related categories are also frequent. Categories are reported as they appear in the source data.

### 6. Credit score and approved loan amount

- Customers with bank-card FICO score of at least 670: **332**.
- Average approved loan amount across the application dataset: **525.35**.
- Good-credit customers with an approved amount above that average: **83**.
- Good-credit customers with an average or lower approved amount: **249**.

**Remark:** Of the 332 customers meeting the score threshold, 83 received an amount above the overall average approved amount. This is a descriptive grouping, not evidence that the score caused a higher approval.

### 7. Income and payment relationships

| Measure | Mean | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|
| Monthly income | 2,617.15 | 300 | 2,289 | 19,392 |
| Number of payments | 10.26 | 3 | 10 | 34 |
| Payment amount | 116.58 | 35.21 | 92.17 | 455.50 |

Correlation results:

| Variable pair | Correlation |
|---|---:|
| Monthly income and number of payments | -0.002 |
| Monthly income and payment amount | 0.086 |
| Number of payments and payment amount | -0.668 |

**Remark:** Number of payments and payment amount have a moderate negative correlation in this dataset. Monthly income has a very weak positive correlation with payment amount and is almost uncorrelated with number of payments. Correlation does not establish causation.

## Overall conclusion

This EDA identifies patterns in credit scores, requested loan amounts, loan performance, payment frequency, loan purpose and payment variables. The dataset contains more Good than Bad records in the Loan Performance sheet, bi-weekly payments are the most common, and “Other” is the largest loan-purpose category. The clearest numerical relationship observed is the negative correlation between number of payments and payment amount (-0.668).

## Important limitations

- The Loan Performance sheet was analyzed separately. The notebook does not join it to Application Data by customer or loan identifier, so the two sheets should not be interpreted as a linked customer-level result.
- The project is descriptive EDA only; it does not build or evaluate a predictive model.
- One missing value remains in `bank_account_duration`.
- The source workbook contains sensitive-style fields such as email, ZIP code and bank-routing information. The raw workbook is not included in this public repository.

## Tools and libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook


## Source code

- **[loan_analysis.ipynb](loan_analysis.ipynb)** — interactive Jupyter Notebook containing the step-by-step analysis, business questions, data cleaning, calculations and visualizations. Open it in GitHub to view the notebook, or run it in Jupyter.
- **[loan_analysis.py](loan_analysis.py)** — main Python script for loading the workbook, checking missing values and duplicates, analyzing credit scores, application patterns, loan performance, payment preferences, loan purpose, approved amounts and correlations. It also saves charts to `loan_analysis_outputs/`.

### Run the analysis

1. Download `loan_analysis.py` and place it in the same folder as `AssessmentDataScientist.xlsx`.
2. Install the required packages:

   ```bash
   pip install pandas numpy matplotlib openpyxl
   ```

3. Run:

   ```bash
   python loan_analysis.py
   ```

The script prints the analysis results and saves three charts in the `loan_analysis_outputs` folder. The original workbook is intentionally not committed because it contains sensitive-style customer and banking fields.

## Repository

This README is the single, GitHub-rendered project report, including the analysis questions, key outputs and remarks.
