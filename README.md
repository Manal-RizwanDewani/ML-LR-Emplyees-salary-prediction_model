# Employee Salary Prediction using Machine Learning

A Machine Learning project that predicts employee annual salaries based on professional and employment-related features. Built using **Python, Scikit-learn, and Streamlit**.

## 🚀 Live Demo

[https://ml-lr-emplyees-salary-predictionmodel-gzqsuszjiflcjdv4limtnu.streamlit.app/]

## 📌 Project Overview

The goal of this project is to predict an employee's annual salary in USD using a trained Linear Regression model.

The project covers the complete Machine Learning workflow, from data preprocessing and model training to evaluation and deployment through an interactive Streamlit application.

## 📊 Dataset Information

- **Total Records:** 1,000
- **Input Features:** 12
- **Target Variable:** `annual_salary_usd`
- **Prediction Unit:** USD ($)

The model uses employee-related information, including age, education, years of experience, job role, city tier, performance score, number of skills, and remote work status.

## 🤖 Model Information

| Component | Details |
|---|---|
| Algorithm | Linear Regression |
| Learning Type | Supervised Learning |
| Feature Scaling | StandardScaler |
| Train-Test Split | 80:20 |
| Random State | 42 |
| Target | Annual Salary (USD) |

## 📈 Model Performance

The model was evaluated on the test dataset.

| Evaluation Metric | Result |
|---|---:|
| R² Score | **0.9852** |
| Mean Absolute Error (MAE) | **$3,549.11** |

**R² Score:** 0.9852 means the model explains approximately 98.52% of the variation in salary values in the test dataset.

**MAE:** The average absolute difference between actual and predicted salaries is approximately $3,549.11.

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## ⚙️ Machine Learning Workflow

1. Data Loading
2. Data Understanding
3. Data Cleaning
4. Train-Test Split
5. Feature Engineering
6. Data Preprocessing
7. Model Selection
8. Model Training
9. Model Evaluation
10. Model Saving
11. Streamlit Deployment

## ✨ Application Features

- Interactive employee input form
- Salary prediction using a trained Linear Regression model
- Organized input sections
- Predicted salary displayed in USD
- Model information and evaluation metrics
- Simple and user-friendly interface

## 📂 Project Structure

```text
ML-LR-Employees-Salary-Prediction/
│
├── streamlit/
│   ├── app.py
│   └── requirements.txt
│
├── linear_regression_model_reproduced.joblib
├── scaler_reproduced.joblib
├── model_weights.json
├── ML_Linear_Regression_Project1_Employee_Salary_Analysis.ipynb
├── .gitignore
└── README.md
```

*Note: File names and locations in this structure should match the files actually uploaded to the repository.*

## 💻 Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/Manal-RizwanDewani/ML-LR-Emplyees-salary-prediction_model.git
```

**2. Open the project folder**

```bash
cd ML-LR-Emplyees-salary-prediction_model
```

**3. Install dependencies**

```bash
pip install -r streamlit/requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run streamlit/app.py
```

The application will open in your browser.

## 🎯 Project Objective

This project represents my practical learning in Machine Learning, including data preprocessing, feature engineering, model training, evaluation, and deployment.

It is an important step in my journey towards becoming an AI & Data Science professional.

## 👩‍💻 Author

**Manal Rizwan Dewani**

Aspiring AI & Data Science

⭐ If you find this project interesting, feel free to explore the repository!
