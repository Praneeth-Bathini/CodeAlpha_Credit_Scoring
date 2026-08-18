import os
import warnings
import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/LC_loans_granting_model_dataset.csv"
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

RANDOM_STATE = 42

# Full dataset = 1.3M+ records.
# A stratified sample keeps training practical on a normal PC.
TRAINING_SAMPLE_SIZE = 300_000

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# FEATURES
# ============================================================

BASE_FEATURES = [
    "revenue",
    "dti_n",
    "loan_amnt",
    "fico_n",
    "experience_c",
    "emp_length",
    "purpose",
    "home_ownership_n"
]

TARGET = "Default"

# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(data):

    data = data.copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data["income_to_loan_ratio"] = (
        data["revenue"] /
        (data["loan_amnt"] + 1)
    )

    data["loan_income_percentage"] = (
        data["loan_amnt"] /
        (data["revenue"] + 1)
    ) * 100

    data["estimated_annual_debt"] = (
        data["revenue"] *
        data["dti_n"] /
        100
    )

    data["monthly_income"] = (
        data["revenue"] / 12
    )

    return data

FEATURES = [
    "revenue",
    "dti_n",
    "loan_amnt",
    "fico_n",
    "experience_c",
    "emp_length",
    "purpose",
    "home_ownership_n",
    "income_to_loan_ratio",
    "loan_income_percentage",
    "estimated_annual_debt",
    "monthly_income"
]

NUMERIC_FEATURES = [
    "revenue",
    "dti_n",
    "loan_amnt",
    "fico_n",
    "experience_c",
    "income_to_loan_ratio",
    "loan_income_percentage",
    "estimated_annual_debt",
    "monthly_income"
]

CATEGORICAL_FEATURES = [
    "emp_length",
    "purpose",
    "home_ownership_n"
]

# ============================================================
# PLOTS
# ============================================================

def save_eda_plots(data):

    # 1. Target distribution
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=data,
        x=TARGET
    )

    plt.title("Credit Default Distribution")
    plt.xlabel("Default (0 = No Default, 1 = Default)")
    plt.ylabel("Number of Loans")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/default_distribution.png",
        dpi=300
    )

    plt.close()

    # 2. Income distribution
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=data,
        x="revenue",
        bins=50
    )

    plt.title("Annual Income Distribution")
    plt.xlabel("Annual Income")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/income_distribution.png",
        dpi=300
    )

    plt.close()

    # 3. FICO distribution
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=data,
        x="fico_n",
        bins=40,
        kde=True
    )

    plt.title("FICO Credit Score Distribution")
    plt.xlabel("FICO Score")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/fico_distribution.png",
        dpi=300
    )

    plt.close()

    # 4. DTI distribution
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=data,
        x="dti_n",
        bins=50
    )

    plt.title("Debt-to-Income Ratio Distribution")
    plt.xlabel("Debt-to-Income Ratio")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/dti_distribution.png",
        dpi=300
    )

    plt.close()

    # 5. Default rate by FICO group
    fico_groups = pd.cut(
        data["fico_n"],
        bins=[0, 650, 700, 750, 900],
        labels=[
            "Below 650",
            "650-700",
            "700-750",
            "750+"
        ]
    )

    fico_default = (
        data.groupby(
            fico_groups,
            observed=False
        )[TARGET]
        .mean()
        * 100
    )

    plt.figure(figsize=(8, 5))

    fico_default.plot(
        kind="bar"
    )

    plt.title("Default Rate by FICO Score")
    plt.xlabel("FICO Score Group")
    plt.ylabel("Default Rate (%)")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/default_rate_by_fico.png",
        dpi=300
    )

    plt.close()

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("           CODEALPHA - TASK 1")
    print("           CREDIT SCORING MODEL")
    print("=" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    if not os.path.exists(DATA_PATH):

        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_PATH}\n"
            "Place the CSV inside the data folder."
        )

    print("\nLoading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False
    )

    print("Dataset loaded successfully.")

    print(
        f"Rows    : {len(df):,}"
    )

    print(
        f"Columns : {len(df.columns)}"
    )

    # --------------------------------------------------------
    # Validate columns
    # --------------------------------------------------------

    required_columns = (
        BASE_FEATURES + [TARGET]
    )

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    # --------------------------------------------------------
    # Select relevant columns
    # --------------------------------------------------------

    df = df[
        required_columns
    ].copy()

    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    duplicate_count = (
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        df = df.drop_duplicates()

        print(
            f"Removed {duplicate_count:,} "
            "duplicate records."
        )

    # --------------------------------------------------------
    # Remove missing target
    # --------------------------------------------------------

    df = df.dropna(
        subset=[TARGET]
    )

    # --------------------------------------------------------
    # Feature engineering
    # --------------------------------------------------------

    print("\nCreating financial features...")

    df = create_features(df)

    # --------------------------------------------------------
    # EDA
    # --------------------------------------------------------

    print("Generating EDA visualizations...")

    save_eda_plots(df)

    # --------------------------------------------------------
    # Target distribution
    # --------------------------------------------------------

    print("\nTarget distribution:")

    print(
        df[TARGET]
        .value_counts()
    )

    print("\nTarget percentage:")

    print(
        (
            df[TARGET]
            .value_counts(normalize=True)
            * 100
        ).round(2)
    )

    # --------------------------------------------------------
    # Sampling
    # --------------------------------------------------------

    if len(df) > TRAINING_SAMPLE_SIZE:

        print(
            f"\nSelecting stratified sample of "
            f"{TRAINING_SAMPLE_SIZE:,} records..."
        )

        model_df, _ = train_test_split(
            df,
            train_size=TRAINING_SAMPLE_SIZE,
            stratify=df[TARGET],
            random_state=RANDOM_STATE
        )

    else:

        model_df = df.copy()


    print(
        f"Records used for ML: "
        f"{len(model_df):,}"
    )

    # --------------------------------------------------------
    # X / y
    # --------------------------------------------------------

    X = model_df[
        FEATURES
    ]

    y = model_df[
        TARGET
    ]

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=RANDOM_STATE,

        stratify=y
    )

    print(
        f"\nTraining records: {len(X_train):,}"
    )

    print(
        f"Testing records : {len(X_test):,}"
    )

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = {

        "Logistic Regression":
            LogisticRegression(
                class_weight="balanced",
                max_iter=500,
                random_state=RANDOM_STATE
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=12,
                min_samples_leaf=20,
                random_state=RANDOM_STATE
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=150,
                max_depth=15,
                min_samples_leaf=10,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE
            )
    }

    results = {}

    trained_models = {}

    # --------------------------------------------------------
    # Train models
    # --------------------------------------------------------

    for model_name, model in models.items():

        print(
            f"\nTraining {model_name}..."
        )

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor
                ),
                (
                    "model",
                    model
                )
            ]
        )

        pipeline.fit(
            X_train,
            y_train
        )


        predictions = pipeline.predict(
            X_test
        )

        probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]


        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )


        results[model_name] = {

            "Accuracy": accuracy,

            "Precision": precision,

            "Recall": recall,

            "F1-Score": f1,

            "ROC-AUC": roc_auc
        }


        trained_models[
            model_name
        ] = pipeline


        print(
            f"Accuracy : {accuracy:.4f}"
        )

        print(
            f"Precision: {precision:.4f}"
        )

        print(
            f"Recall   : {recall:.4f}"
        )

        print(
            f"F1-Score : {f1:.4f}"
        )

        print(
            f"ROC-AUC  : {roc_auc:.4f}"
        )

    # --------------------------------------------------------
    # Results dataframe
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    ).T

    results_df.index.name = "Model"

    results_df = results_df.sort_values(
        "ROC-AUC",
        ascending=False
    )

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.round(4)
    )

    results_df.to_csv(
        f"{OUTPUT_DIR}/model_comparison.csv"
    )

    # --------------------------------------------------------
    # Model comparison chart
    # --------------------------------------------------------

    results_df.plot(
        kind="bar",
        figsize=(12, 7)
    )

    plt.title(
        "Credit Scoring Model Comparison"
    )

    plt.ylabel("Score")

    plt.ylim(0, 1)

    plt.xticks(
        rotation=0
    )

    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/model_comparison.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Best model
    # --------------------------------------------------------

    best_model_name = (
        results_df.index[0]
    )

    best_model = trained_models[
        best_model_name
    ]


    print(
        f"\nBest Model: "
        f"{best_model_name}"
    )

    # --------------------------------------------------------
    # Save all models
    # --------------------------------------------------------

    for model_name, model in trained_models.items():

        filename = (
            model_name
            .lower()
            .replace(" ", "_")
            + ".pkl"
        )

        joblib.dump(
            model,
            f"{MODEL_DIR}/{filename}"
        )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    joblib.dump(
        best_model,
        f"{MODEL_DIR}/best_credit_scoring_model.pkl"
    )

    # --------------------------------------------------------
    # Best model predictions
    # --------------------------------------------------------

    best_predictions = best_model.predict(
        X_test
    )

    best_probabilities = best_model.predict_proba(
        X_test
    )[:, 1]

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        best_predictions,
        target_names=[
            "No Default",
            "Default"
        ],
        zero_division=0
    )


    print(
        "\n" + "=" * 70
    )

    print(
        f"CLASSIFICATION REPORT - "
        f"{best_model_name}"
    )

    print(
        "=" * 70
    )

    print(report)


    with open(
        f"{OUTPUT_DIR}/classification_report.txt",
        "w"
    ) as file:

        file.write(
            f"Best Model: {best_model_name}\n\n"
        )

        file.write(
            report
        )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        best_predictions
    )


    plt.figure(
        figsize=(7, 6)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "No Default",
            "Default"
        ],
        yticklabels=[
            "No Default",
            "Default"
        ]
    )

    plt.title(
        f"Confusion Matrix - "
        f"{best_model_name}"
    )

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/confusion_matrix.png",
        dpi=300
    )

    plt.close()


    # --------------------------------------------------------
    # ROC curve
    # --------------------------------------------------------

    plt.figure(
        figsize=(9, 6)
    )

    for model_name, model in trained_models.items():

        probabilities = model.predict_proba(
            X_test
        )[:, 1]


        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )


        auc_score = roc_auc_score(
            y_test,
            probabilities
        )


        plt.plot(
            fpr,
            tpr,
            label=(
                f"{model_name} "
                f"(AUC={auc_score:.3f})"
            )
        )


    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )


    plt.title(
        "ROC Curves - Credit Scoring Models"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/roc_curves.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "CREDIT SCORING PROJECT COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        f"\nBest Model : {best_model_name}"
    )

    print(
        f"ROC-AUC    : "
        f"{results_df.iloc[0]['ROC-AUC']:.4f}"
    )

    print(
        f"F1-Score   : "
        f"{results_df.iloc[0]['F1-Score']:.4f}"
    )

    print(
        f"Precision  : "
        f"{results_df.iloc[0]['Precision']:.4f}"
    )

    print(
        f"Recall     : "
        f"{results_df.iloc[0]['Recall']:.4f}"
    )

    print(
        "\nModels saved in: models/"
    )

    print(
        "Charts/results saved in: outputs/"
    )

if __name__ == "__main__":
    main()