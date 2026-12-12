# Customer Churn Prediction (Route Academy AI/ML Final Project)

## 📌 Project Description
An end-to-end Machine Learning classification project that predicts whether a telecom customer is likely to leave the service (**Churn = Yes**) or stay (**Churn = No**) based on account details, subscribed services, contract type, and billing patterns. The model is built using **XGBoost** with class imbalance handling (`scale_pos_weight`) and deployed via an interactive **Streamlit** web application.

## 📊 Dataset Used
* **Name:** IBM Telco Customer Churn Dataset (`Telco-Customer-Churn.csv`)
* **Size:** 7,043 customer records and 21 features (demographics, services, tenure, monthly/total charges, and target `Churn`).

## 📂 Project Structure
```text
route-project-3.3/
├── app.py                  # Streamlit interactive user interface
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
├── .gitignore              # Ignored files for Git
├── code/
│   └── notebook.ipynb      # EDA, preprocessing, model training & evaluation
├── data/
│   └── Telco-Customer-Churn.csv
└── model/
    ├── __init__.py
    ├── preprocess.py       # Data cleaning and formatting logic
    ├── predict.py          # Model loading and inference() function
    ├── processor.joblib    # Fitted ColumnTransformer (OneHotEncoder + StandardScaler)
    └── xgb_model.joblib    # Trained XGBClassifier model