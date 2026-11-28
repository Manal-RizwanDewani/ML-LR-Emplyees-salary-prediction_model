# Employee Salary Prediction

A Streamlit dashboard that estimates an employee's annual salary in USD from a profile of role, experience, education, location, performance, skills, and remote-work status.

## Features

- Validated employee inputs organized into clear sections
- Salary estimates produced by the saved linear regression model
- The saved `StandardScaler` is applied before model inference
- Education and job-role values use the project's saved training encodings
- Model information and reported evaluation metrics are available in the dashboard

## Model information

| Item | Value |
|---|---|
| Algorithm | Linear Regression |
| Preprocessing | StandardScaler |
| Input features | 12 |
| Training records | 1,000 |
| Reported R² score | 0.9852 |
| Reported MAE | $3,549.11 |
| Target | Annual Salary USD |

The application uses `linear_regression_model_reproduced.joblib` and `scaler_reproduced.joblib` from the repository directory. `model_weights.json` is read to check that the saved coefficients agree with the estimator; it is not used as a prediction fallback.

## Technologies

- Python 3.12
- Streamlit
- scikit-learn 1.6.1
- joblib
- pandas

## Setup

Run these commands from the repository directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at `http://localhost:8501` by default.

## Project files

- `app.py` — Streamlit interface and prediction flow
- `linear_regression_model_reproduced.joblib` — fitted Linear Regression estimator
- `scaler_reproduced.joblib` — fitted StandardScaler
- `model_weights.json` — read-only coefficient consistency check
- `requirements.txt` — runtime dependencies
- `.streamlit/config.toml` — dashboard theme

The raw training dataset and local Python environments are not required to run inference and are not included in this repository.
