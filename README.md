# Predictive Modeling and Risk Scoring for Bank Customer Churn

## Project Overview
This project uses Machine Learning to predict whether a bank customer is likely to leave the bank. It analyzes customer information, identifies important churn-related factors, and estimates customer churn probability.

## Objectives
- Analyze customer churn patterns.
- Perform data cleaning and exploratory data analysis.
- Create meaningful features for prediction.
- Train and compare Machine Learning models.
- Identify important factors influencing model predictions.
- Predict customer churn probability and assign risk categories.
- Build an interactive Streamlit dashboard.

## Dataset
- Total Records: 10,000
- Total Original Columns: 14
- Retained Customers: 7,963
- Churned Customers: 2,037
- Churn Rate: 20.37%

Target column: `Exited`

- 0 = Retained
- 1 = Churned

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models
1. Logistic Regression
2. Decision Tree
3. Random Forest

## Model Performance

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 70.95% | 77.49% |
| Decision Tree | 76.10% | 79.10% |
| Random Forest | 82.75% | 86.20% |

Random Forest achieved the highest ROC-AUC score among the three evaluated models.

## Key Features
- Exploratory Data Analysis
- Feature Engineering
- Data Preprocessing
- Model Training and Evaluation
- Confusion Matrix Analysis
- Feature Importance Analysis
- Partial Dependence Analysis
- Customer Churn Risk Scoring
- Interactive Streamlit Dashboard
- What-If Customer Churn Simulator

## Risk Categories
- Below 30%: Low Risk
- 30% to below 60%: Medium Risk
- 60% and above: High Risk

These are project-defined risk thresholds.

## How to Run the Project

### 1. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### 2. Run the Machine Learning pipeline
```bash
python app.py
```

### 3. Launch the dashboard
```bash
streamlit run dashboard.py
```

## Project Outputs
The `outputs` folder contains model comparison results, feature importance, confusion matrices, risk scores, visualizations, and saved model files.

## Conclusion
This project demonstrates how Machine Learning can help banks identify customers who may leave their services. The Random Forest model achieved an accuracy of 82.75% and ROC-AUC of 86.20% on the test dataset. The interactive dashboard provides customer-level churn risk predictions and what-if analysis.

## Disclaimer
This is an educational internship project. Predictions are estimates based on the available dataset and are not guaranteed future customer behavior.