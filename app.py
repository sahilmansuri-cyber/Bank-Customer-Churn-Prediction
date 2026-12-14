import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np

# Step 1: Load Dataset
df = pd.read_csv("European_Bank.csv")

# Step 2: Display first 5 rows
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# Step 3: Dataset Shape
print("\n--- DATASET SHAPE ---")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Step 4: Column Information
print("\n--- DATASET INFORMATION ---")
print(df.info())

# Step 5: Missing Values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Step 6: Duplicate Records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# Step 7: Statistical Summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# Step 8: Churn Distribution
print("\n--- CHURN DISTRIBUTION ---")
print(df["Exited"].value_counts())

# Step 9: Churn Percentage
print("\n--- CHURN PERCENTAGE ---")
print(df["Exited"].value_counts(normalize=True) * 100)  


# ==========================================
# EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

sns.set_theme(style="whitegrid")

# Create folder for graphs
os.makedirs("outputs", exist_ok=True)

# 1. Customer Churn Distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Exited")

plt.title("Customer Churn Distribution")
plt.xlabel("Exited (0 = Retained, 1 = Churned)")
plt.ylabel("Number of Customers")

plt.savefig("outputs/01_churn_distribution.png",
            dpi=300, bbox_inches="tight")
plt.show()

# 2. Churn Rate by Geography
geo_churn = df.groupby("Geography")["Exited"].mean() * 100

plt.figure(figsize=(7, 5))

sns.barplot(x=geo_churn.index, y=geo_churn.values)

plt.title("Churn Rate by Geography")
plt.xlabel("Geography")
plt.ylabel("Churn Rate (%)")

plt.savefig("outputs/02_geography_churn.png",
            dpi=300, bbox_inches="tight")
plt.show()

print("\n--- CHURN RATE BY GEOGRAPHY ---")
print(geo_churn)

# 3. Age Distribution by Churn
plt.figure(figsize=(7, 5))

sns.boxplot(data=df, x="Exited", y="Age")

plt.title("Age Distribution by Customer Churn")
plt.xlabel("Exited (0 = Retained, 1 = Churned)")
plt.ylabel("Customer Age")

plt.savefig("outputs/03_age_churn.png",
            dpi=300, bbox_inches="tight")
plt.show()

# 4. Churn Rate by Active Membership
active_churn = df.groupby("IsActiveMember")["Exited"].mean() * 100

plt.figure(figsize=(7, 5))

sns.barplot(x=active_churn.index, y=active_churn.values)

plt.title("Churn Rate by Active Membership")
plt.xlabel("Active Member (0 = No, 1 = Yes)")
plt.ylabel("Churn Rate (%)")

plt.savefig("outputs/04_active_member_churn.png",
            dpi=300, bbox_inches="tight")
plt.show()

print("\n--- CHURN RATE BY ACTIVE MEMBERSHIP ---")
print(active_churn)

print("\nEDA ANALYSIS COMPLETED SUCCESSFULLY!")

# ==========================================
# FEATURE ENGINEERING
# ==========================================

# 1. Balance-to-Salary Ratio
df["BalanceSalaryRatio"] = (
    df["Balance"] / df["EstimatedSalary"]
)

# 2. Product Density
# Products relative to customer tenure
df["ProductDensity"] = (
    df["NumOfProducts"] / (df["Tenure"] + 1)
)

# 3. Engagement- Product Interaction
df["EngagementProduct"] = (
    df["IsActiveMember"] * df["NumOfProducts"]
)

# 4. Age-Tenure Interaction
df["AgeTenureInteraction"] = (
    df["Age"] * df["Tenure"]
)

# Display newly created features
print("\n--- NEW FEATURES CREATED ---")

new_features = [
    "BalanceSalaryRatio",
    "ProductDensity",
    "EngagementProduct",
    "AgeTenureInteraction"
]

print(df[new_features].head())

# Check statistical summary
print("\n--- NEW FEATURES SUMMARY ---")
print(df[new_features].describe())

# Check missing and infinite values
print("\n--- FEATURE QUALITY CHECK ---")

print("Missing values:")
print(df[new_features].isnull().sum())

print("Infinite values:")
print(
    np.isinf(df[new_features])
    .sum()
)

# Save engineered dataset
df.to_csv(
    "outputs/engineered_bank_data.csv",
    index=False
)

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")


# ==========================================
# DATA PREPROCESSING
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# 1. Handle extreme Balance-to-Salary Ratio
df["BalanceSalaryRatio_log"] = np.log1p(
    df["BalanceSalaryRatio"]
)

# 2. Remove non-informative columns
X = df.drop(
    columns=[
        "Year",
        "CustomerId",
        "Surname",
        "Exited",
        "BalanceSalaryRatio"
    ]
)

# 3. Define target variable
y = df["Exited"]

print("\n--- FEATURES AND TARGET ---")
print("Features shape:", X.shape)
print("Target shape:", y.shape)

# 4. Define numerical and categorical columns
categorical_features = ["Geography", "Gender"]

numerical_features = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
    "BalanceSalaryRatio_log",
    "ProductDensity",
    "EngagementProduct",
    "AgeTenureInteraction"
]
# Binary columns
binary_features = [
    "HasCrCard",
    "IsActiveMember"
]

# 5. Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "binary",
            "passthrough",
            binary_features
        )
    ]
)

# 6. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

# 8. Display final results
print("\n--- TRAIN TEST SPLIT ---")

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

print("\n--- PROCESSED DATA SHAPE ---")

print("Training data:", X_train_processed.shape)
print("Testing data:", X_test_processed.shape)

print("\n--- CHURN DISTRIBUTION ---")

print("Training churn percentage:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting churn percentage:")
print(y_test.value_counts(normalize=True) * 100)

print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY!")


# ==========================================
# MACHINE LEARNING MODEL DEVELOPMENT
# ==========================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

import pandas as pd

# 1. Create Machine Learning Models

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# 2. Store model performance
results = []

trained_models = {}

# 3. Train and Evaluate Models

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train_processed, y_train)

    # Predict churn
    y_pred = model.predict(X_test_processed)

    # Predict churn probability
    y_probability = model.predict_proba(
        X_test_processed
    )[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, y_probability
    )

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    trained_models[name] = model

    print(f"{name} Training Completed!")

# 4. Compare Model Performance

results_df = pd.DataFrame(results)

print("\n--- MODEL PERFORMANCE COMPARISON ---")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# 5. Identify Best Model using ROC-AUC

best_model_name = results_df.loc[
    results_df["ROC-AUC"].idxmax(),
    "Model"
]

print("\n--- BEST MODEL ---")
print("Best Model:", best_model_name)

# 6. Save Model Comparison Results

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nMODEL DEVELOPMENT COMPLETED SUCCESSFULLY!")

# ==========================================
# CONFUSION MATRIX ANALYSIS
# ==========================================

from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Create confusion matrix for all models

for name, model in trained_models.items():

    print(f"\n--- {name} CONFUSION MATRIX ---")

    # Predictions
    y_pred = model.predict(X_test_processed)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    print(cm)

    # Classification report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Retained", "Churned"],
            zero_division=0
        )
    )

    # Plot confusion matrix
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Retained", "Churned"],
        yticklabels=["Retained", "Churned"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    # Save graph
    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"outputs/{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.show()
    plt.close()

print("\nCONFUSION MATRIX ANALYSIS COMPLETED!")

# FEATURE IMPORTANCE ANALYSIS

# Get Random Forest model
rf_model = trained_models["Random Forest"]

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Get feature importance values
importance_values = rf_model.feature_importances_

# Create feature importance dataframe
feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort features by importance
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display top 10 important features
print("\n--- TOP 10 IMPORTANT FEATURES ---")
print(feature_importance_df.head(10).to_string(index=False))

# Save feature importance
feature_importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

# Plot top 10 features
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance_df.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Customer Churn Factors")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "outputs/feature_importance.png",
    dpi=300
)

plt.show()
plt.close()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")

# MODEL PERFORMANCE VISUALIZATION

# Plot model accuracy
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("outputs/model_accuracy_comparison.png", dpi=300)
plt.show()
plt.close()


# Plot ROC-AUC comparison
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="ROC-AUC"
)

plt.title("Model ROC-AUC Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("ROC-AUC Score")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig("outputs/model_roc_auc_comparison.png", dpi=300)
plt.show()
plt.close()


# Save final model comparison
results_df.to_csv(
    "outputs/final_model_comparison.csv",
    index=False
)

print("\nMODEL PERFORMANCE VISUALIZATION COMPLETED!")

# CUSTOMER CHURN RISK SCORING

# Select best model
best_model = trained_models[best_model_name]

# Get churn probabilities for test customers
churn_probabilities = best_model.predict_proba(X_test_processed)[:, 1]

# Create risk scoring dataframe
risk_df = X_test.copy()

risk_df["Actual_Churn"] = y_test.values
risk_df["Churn_Probability"] = churn_probabilities

# Convert probability into percentage
risk_df["Churn_Risk_Percentage"] = (
    risk_df["Churn_Probability"] * 100
).round(2)

# Assign risk categories
def assign_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Medium Risk"

    else:
        return "High Risk"


risk_df["Risk_Category"] = risk_df["Churn_Probability"].apply(assign_risk)

# Display first 10 customer risk scores
print("\n--- CUSTOMER CHURN RISK SCORES ---")

print(
    risk_df[
        ["Actual_Churn", "Churn_Risk_Percentage", "Risk_Category"]
    ].head(10).to_string(index=False)
)

# Risk category distribution
print("\n--- RISK CATEGORY DISTRIBUTION ---")

print(risk_df["Risk_Category"].value_counts())

# Save customer risk scores
risk_df.to_csv(
    "outputs/customer_churn_risk_scores.csv",
    index=False
)

print("\nCUSTOMER CHURN RISK SCORING COMPLETED!")

# SAVE TRAINED MODEL AND PREPROCESSOR

import joblib
import os

# Save best model
joblib.dump(
    best_model,
    "outputs/best_churn_model.pkl"
)

# Save preprocessor
joblib.dump(
    preprocessor,
    "outputs/churn_preprocessor.pkl"
)

print("\nMODEL AND PREPROCESSOR SAVED SUCCESSFULLY!")

# PARTIAL DEPENDENCE ANALYSIS

from sklearn.inspection import PartialDependenceDisplay

# Select Random Forest model
rf_model = trained_models["Random Forest"]

# Get feature names
feature_names = preprocessor.get_feature_names_out()

# Create partial dependence plots
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

PartialDependenceDisplay.from_estimator(
    rf_model,
    X_train_processed,
    features=[1, 4],
    feature_names=feature_names,
    ax=ax
)

fig.suptitle(
    "Partial Dependence Analysis - Customer Churn",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    "outputs/partial_dependence_analysis.png",
    dpi=300
)

plt.show()
plt.close()

print("\nPARTIAL DEPENDENCE ANALYSIS COMPLETED!")