"""
Loan Data Analysis (Exploratory Data Analysis)
----------------------------------------------
Dataset workbook: AssessmentDataScientist.xlsx

Place this script in the same folder as the Excel workbook, then run:
    python loan_analysis.py

Install dependencies:
    pip install pandas numpy matplotlib openpyxl

This script performs descriptive analysis only. It does not train an ML model.
The two workbook sheets are summarized separately; no customer-level join is
performed between Application Data and Loan Performance.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FILE = Path("AssessmentDataScientist.xlsx")
OUTPUT_DIR = Path("loan_analysis_outputs")

CREDIT_COLUMNS = [
    "raw_l2c_score",
    "raw_FICO_telecom",
    "raw_FICO_retail",
    "raw_FICO_bank_card",
    "raw_FICO_money",
]


def load_data():
    """Load the two source sheets from the Excel workbook."""
    if not FILE.exists():
        raise FileNotFoundError(
            f"Could not find {FILE}. Keep the workbook beside this script."
        )

    application = pd.read_excel(FILE, sheet_name="Application Data")
    performance = pd.read_excel(FILE, sheet_name="Loan Performance")
    return application, performance


def print_dataset_overview(application, performance):
    print("\n=== DATASET OVERVIEW ===")
    print(f"Application Data: {application.shape[0]} rows x {application.shape[1]} columns")
    print(f"Loan Performance: {performance.shape[0]} rows x {performance.shape[1]} columns")

    print("\n=== MISSING VALUES: APPLICATION DATA ===")
    missing = application.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "No missing values")

    print("\n=== DUPLICATE CHECK ===")
    print("Duplicate application rows:", application.duplicated().sum())
    if "customer_id" in application.columns:
        print("Duplicate customer IDs:", application["customer_id"].duplicated().sum())
    print("Duplicate performance rows:", performance.duplicated().sum())
    if "idLoan" in performance.columns:
        print("Duplicate loan IDs:", performance["idLoan"].duplicated().sum())


def analyze_credit_scores(application):
    print("\n=== CREDIT SCORE ANALYSIS ===")
    rows = []
    for column in CREDIT_COLUMNS:
        if column not in application.columns:
            continue
        values = pd.to_numeric(application[column], errors="coerce").dropna()
        if values.empty:
            continue
        rows.append({
            "credit_score": column,
            "average": round(values.mean(), 2),
            "below_average_count": int((values < values.mean()).sum()),
            "minimum": values.min(),
            "maximum": values.max(),
        })

    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    return result


def analyze_application_patterns(application):
    print("\n=== APPLICATION STATUS ===")
    if "status" in application.columns:
        print(application["status"].value_counts(dropna=False).to_string())

    print("\n=== REQUESTED LOAN AMOUNT ===")
    if "amount_requested" in application.columns:
        print(application["amount_requested"].describe().round(2).to_string())

    print("\n=== BANK ACCOUNT DURATION ===")
    if "bank_account_duration" in application.columns:
        print(application["bank_account_duration"].value_counts(dropna=False).to_string())

    if "application_when" in application.columns:
        dates = pd.to_datetime(application["application_when"], errors="coerce")
        print("\nApplication date range:", dates.min(), "to", dates.max())


def analyze_loan_performance(performance):
    print("\n=== LOAN PERFORMANCE CLASSIFICATION ===")
    if "flgGood" not in performance.columns:
        print("flgGood column was not found.")
        return pd.DataFrame()

    counts = performance["flgGood"].value_counts(dropna=False)
    percentages = performance["flgGood"].value_counts(normalize=True, dropna=False) * 100
    result = pd.DataFrame({
        "count": counts,
        "percentage": percentages.round(2),
    })
    print(result.to_string())
    return result


def analyze_payments_and_purpose(application):
    print("\n=== LOAN DURATION COMPARISON ===")
    if {"loan_duration", "duration_approved"}.issubset(application.columns):
        same = application["loan_duration"].eq(application["duration_approved"])
        print("Same requested and approved duration:", int(same.sum()))
        print("Different requested and approved duration:", int((~same).sum()))

    print("\n=== ACH PAYMENT ===")
    if "payment_ach" in application.columns:
        print(application["payment_ach"].value_counts(dropna=False).to_string())

    print("\n=== PAYMENT FREQUENCY ===")
    if "payment_frequency" in application.columns:
        print(application["payment_frequency"].value_counts(dropna=False).to_string())

    print("\n=== LOAN PURPOSE ===")
    if "how_use_money" in application.columns:
        print(application["how_use_money"].value_counts(dropna=False).to_string())


def analyze_credit_and_approved_amount(application):
    print("\n=== BANK-CARD FICO AND APPROVED AMOUNT ===")
    required = {"raw_FICO_bank_card", "amount_approved"}
    if not required.issubset(application.columns):
        print("Required columns are not available.")
        return

    average_approved = pd.to_numeric(
        application["amount_approved"], errors="coerce"
    ).mean()
    score = pd.to_numeric(application["raw_FICO_bank_card"], errors="coerce")
    approved = pd.to_numeric(application["amount_approved"], errors="coerce")
    selected = score >= 670

    print("Average approved amount:", round(average_approved, 2))
    print("Customers with bank-card FICO >= 670:", int(selected.sum()))
    print(
        "Selected customers with approved amount above overall average:",
        int((selected & (approved > average_approved)).sum()),
    )
    print(
        "Selected customers with approved amount at or below overall average:",
        int((selected & (approved <= average_approved)).sum()),
    )


def analyze_payment_relationships(application):
    print("\n=== INCOME AND PAYMENT SUMMARY ===")
    columns = [
        column for column in
        ["monthly_income_amount", "num_payments", "payment_amount"]
        if column in application.columns
    ]
    if columns:
        print(application[columns].describe().round(2).to_string())

    print("\n=== CORRELATIONS ===")
    if len(columns) >= 2:
        print(application[columns].corr(numeric_only=True).round(3).to_string())


def create_charts(application, performance, credit_summary):
    OUTPUT_DIR.mkdir(exist_ok=True)

    if not credit_summary.empty:
        ax = credit_summary.plot(
            x="credit_score", y="average", kind="bar",
            legend=False, title="Average Credit Score by Variable",
            ylabel="Average score", xlabel="Credit score variable",
            rot=25,
        )
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "average_credit_scores.png", dpi=150)
        plt.close()

    if "flgGood" in performance.columns:
        performance["flgGood"].value_counts().plot(
            kind="bar", title="Good vs Bad Loan Performance",
            xlabel="Classification", ylabel="Number of loans",
        )
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "loan_performance.png", dpi=150)
        plt.close()

    if "payment_frequency" in application.columns:
        application["payment_frequency"].value_counts().plot(
            kind="bar", title="Payment Frequency",
            xlabel="Frequency", ylabel="Number of applications",
        )
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "payment_frequency.png", dpi=150)
        plt.close()

    print(f"\nCharts saved in: {OUTPUT_DIR.resolve()}")


def main():
    application, performance = load_data()

    print_dataset_overview(application, performance)
    credit_summary = analyze_credit_scores(application)
    analyze_application_patterns(application)
    analyze_loan_performance(performance)
    analyze_payments_and_purpose(application)
    analyze_credit_and_approved_amount(application)
    analyze_payment_relationships(application)
    create_charts(application, performance, credit_summary)

    print("\nAnalysis completed. Review the printed results and generated charts.")


if __name__ == "__main__":
    main()
