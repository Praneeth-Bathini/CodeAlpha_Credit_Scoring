import joblib
import pandas as pd

MODEL_PATH = (
    "models/best_credit_scoring_model.pkl"
)

def predict_credit_risk(
    revenue,
    dti_n,
    loan_amnt,
    fico_n,
    experience_c,
    emp_length,
    purpose,
    home_ownership_n
):

    model = joblib.load(
        MODEL_PATH
    )

    income_to_loan_ratio = (
        revenue /
        (loan_amnt + 1)
    )

    loan_income_percentage = (
        loan_amnt /
        (revenue + 1)
    ) * 100

    estimated_annual_debt = (
        revenue *
        dti_n /
        100
    )

    monthly_income = (
        revenue / 12
    )

    applicant = pd.DataFrame(
        [{
            "revenue": revenue,
            "dti_n": dti_n,
            "loan_amnt": loan_amnt,
            "fico_n": fico_n,
            "experience_c": experience_c,
            "emp_length": emp_length,
            "purpose": purpose,
            "home_ownership_n": home_ownership_n,
            "income_to_loan_ratio":
                income_to_loan_ratio,
            "loan_income_percentage":
                loan_income_percentage,
            "estimated_annual_debt":
                estimated_annual_debt,
            "monthly_income":
                monthly_income
        }]
    )

    prediction = model.predict(
        applicant
    )[0]

    probability = model.predict_proba(
        applicant
    )[0][1]

    print(
        "\n" + "=" * 60
    )

    print(
        "          CREDIT RISK PREDICTION"
    )

    print(
        "=" * 60
    )


    if prediction == 1:

        print(
            "\nPrediction: HIGH CREDIT RISK"
        )

        print(
            "Likely to default."
        )

    else:

        print(
            "\nPrediction: LOWER CREDIT RISK"
        )

        print(
            "Likely to repay the loan."
        )

    print(
        f"\nDefault Probability: "
        f"{probability * 100:.2f}%"
    )

    print(
        "=" * 60
    )

if __name__ == "__main__":

    predict_credit_risk(

        revenue=65000,

        dti_n=16.5,

        loan_amnt=15000,

        fico_n=700,

        experience_c=1,

        emp_length="5 years",

        purpose="Debt consolidation",

        home_ownership_n="RENT"
    )