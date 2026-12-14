import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# Load saved model and preprocessor
model = joblib.load("outputs/best_churn_model.pkl")
preprocessor = joblib.load("outputs/churn_preprocessor.pkl")

# Dashboard title
st.title("🏦 Bank Customer Churn Prediction")
st.write("Predict customer churn risk using Machine Learning.")

# Load dataset
df = pd.read_csv("European_Bank.csv")

# Dashboard metrics
total_customers = len(df)
churned_customers = int(df["Exited"].sum())
retained_customers = total_customers - churned_customers
churn_rate = churned_customers / total_customers * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", churned_customers)
col3.metric("Retained Customers", retained_customers)
col4.metric("Churn Rate", f"{churn_rate:.2f}%")

st.divider()

# Churn distribution
st.subheader("Customer Churn Distribution")

churn_data = pd.DataFrame({
    "Customer Status": ["Retained", "Churned"],
    "Customers": [retained_customers, churned_customers]
})

fig, ax = plt.subplots(figsize=(7, 4))

sns.barplot(
    data=churn_data,
    x="Customer Status",
    y="Customers",
    ax=ax
)

st.pyplot(fig)
plt.close(fig)

st.divider()

# Feature importance
st.subheader("Top 10 Churn Factors")

importance_df = pd.read_csv("outputs/feature_importance.csv")
importance_df = importance_df.head(10)

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature",
    ax=ax
)

ax.set_title("Feature Importance")
st.pyplot(fig)
plt.close(fig)

st.divider()

# Customer risk prediction
st.subheader("Customer Churn Risk Calculator")

st.write("Enter customer details to predict churn probability.")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Credit Score", 350, 850, 650
        )

        geography = st.selectbox(
            "Geography", ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        age = st.number_input(
            "Age", 18, 100, 35
        )

        tenure = st.number_input(
            "Tenure", 0, 10, 5
        )

        balance = st.number_input(
            "Balance", min_value=0.0, value=50000.0
        )

    with col2:
        products = st.selectbox(
            "Number of Products", [1, 2, 3, 4]
        )

        has_card = st.selectbox(
            "Has Credit Card", [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        active = st.selectbox(
            "Is Active Member", [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        salary = st.number_input(
            "Estimated Salary",
            min_value=0.01,
            value=100000.0
        )

    submitted = st.form_submit_button("Predict Churn Risk")

if submitted:

    customer = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": has_card,
        "IsActiveMember": active,
        "EstimatedSalary": salary,
        "BalanceSalaryRatio": balance / salary,
        "ProductDensity": products / (tenure + 1),
        "EngagementProduct": active * products,
        "AgeTenureInteraction": age * tenure,
        "BalanceSalaryRatio_log": __import__("numpy").log1p(
            balance / salary
        )
    }])

    # Apply preprocessing
    customer_processed = preprocessor.transform(customer)

    # Predict churn probability
    probability = model.predict_proba(customer_processed)[0][1]

    risk_percentage = probability * 100

    st.subheader("Prediction Result")

    st.metric("Churn Probability", f"{risk_percentage:.2f}%")

    if probability < 0.30:
        st.success("Low Risk")
    elif probability < 0.60:
        st.warning("Medium Risk")
    else:
        st.error("High Risk")

    st.progress(float(probability))

st.divider()

st.caption("Bank Customer Churn Prediction")


# WHAT-IF SIMULATOR

import numpy as np

st.divider()

st.header("What-If Customer Churn Simulator")

st.write(
    "Change customer details and compare the predicted churn probability."
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Original Customer")

    base_age = st.slider("Original Age", 18, 90, 35, key="base_age")
    base_balance = st.number_input(
        "Original Balance", min_value=0.0,
        value=50000.0, key="base_balance"
    )
    base_products = st.selectbox(
        "Original Products", [1, 2, 3, 4], key="base_products"
    )
    base_active = st.selectbox(
        "Original Active Member", [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
        key="base_active"
    )

with col2:
    st.subheader("Changed Customer")

    new_age = st.slider("New Age", 18, 90, 45, key="new_age")
    new_balance = st.number_input(
        "New Balance", min_value=0.0,
        value=50000.0, key="new_balance"
    )
    new_products = st.selectbox(
        "New Products", [1, 2, 3, 4], key="new_products"
    )
    new_active = st.selectbox(
        "New Active Member", [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
        key="new_active"
    )


def create_customer(age, balance, products, active):

    salary = 100000.0
    tenure = 5

    return pd.DataFrame([{
        "CreditScore": 650,
        "Geography": "France",
        "Gender": "Male",
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": 1,
        "IsActiveMember": active,
        "EstimatedSalary": salary,
        "BalanceSalaryRatio_log": np.log1p(balance / salary),
        "ProductDensity": products / (tenure + 1),
        "EngagementProduct": active * products,
        "AgeTenureInteraction": age * tenure
    }])


if st.button("Compare Churn Risk", key="compare_risk"):

    original_customer = create_customer(
        base_age, base_balance, base_products, base_active
    )

    changed_customer = create_customer(
        new_age, new_balance, new_products, new_active
    )

    original_processed = preprocessor.transform(original_customer)
    changed_processed = preprocessor.transform(changed_customer)

    original_probability = model.predict_proba(
        original_processed
    )[0][1] * 100

    changed_probability = model.predict_proba(
        changed_processed
    )[0][1] * 100

    difference = changed_probability - original_probability

    st.subheader("Simulation Results")

    result1, result2, result3 = st.columns(3)

    result1.metric(
        "Original Churn Risk",
        f"{original_probability:.2f}%"
    )

    result2.metric(
        "Changed Churn Risk",
        f"{changed_probability:.2f}%"
    )

    result3.metric(
        "Risk Difference",
        f"{difference:+.2f}%",
        delta=f"{difference:+.2f}%"
    )

    st.write("### Risk Comparison")

    comparison_df = pd.DataFrame({
        "Customer": ["Original", "Changed"],
        "Churn Probability": [
            original_probability,
            changed_probability
        ]
    })

    st.bar_chart(
        comparison_df.set_index("Customer")
    )

    if difference < 0:
        st.success(
            "The changed customer profile has a lower predicted churn risk."
        )
    elif difference > 0:
        st.warning(
            "The changed customer profile has a higher predicted churn risk."
        )
    else:
        st.info("No change in predicted churn risk.")
