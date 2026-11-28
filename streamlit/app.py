from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st


st.set_page_config(
    page_title="Employee Salary Predictor",
    page_icon=":material/payments:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_FILENAME = "linear_regression_model_reproduced.joblib"
SCALER_FILENAME = "scaler_reproduced.joblib"
WEIGHTS_FILENAME = "model_weights.json"
ARTIFACT_SKLEARN_VERSION = "1.6.1"

# This order is confirmed by feature_names_in_ on both saved sklearn artifacts.
MODEL_FEATURES = (
    "age",
    "years_experience",
    "education_level",
    "city_tier",
    "performance_score",
    "num_skills",
    "remote_work",
    "job_role_DevOps",
    "job_role_ML Engineer",
    "job_role_Product Manager",
    "job_role_QA Engineer",
    "job_role_Software Engineer",
)

# These category codes match the scaler statistics for the saved training split.
EDUCATION_CODES = {
    "High School": 0,
    "Bachelor": 1,
    "Master": 2,
    "PhD": 3,
}
ROLE_FEATURES = {
    "Data Analyst": None,  # Reference category; all role indicators are zero.
    "DevOps": "job_role_DevOps",
    "ML Engineer": "job_role_ML Engineer",
    "Product Manager": "job_role_Product Manager",
    "QA Engineer": "job_role_QA Engineer",
    "Software Engineer": "job_role_Software Engineer",
}
FEATURE_LABELS = {
    "age": "Age",
    "years_experience": "Years of experience",
    "education_level": "Education level",
    "city_tier": "City tier",
    "performance_score": "Performance score",
    "num_skills": "Number of skills",
    "remote_work": "Remote work",
    **{feature: f"{role} indicator" for role, feature in ROLE_FEATURES.items() if feature},
}


class ArtifactError(RuntimeError):
    """A saved artifact is missing, unreadable, or incompatible with this app."""


@dataclass(frozen=True)
class PredictionEngine:
    model: Any
    scaler: Any
    feature_names: tuple[str, ...]
    model_path: Path
    scaler_path: Path
    weights_path: Path


def _project_artifact_paths(filename: str) -> tuple[Path, ...]:
    return (APP_DIR / filename,)


def _first_existing(paths: tuple[Path, ...], description: str) -> Path:
    for path in paths:
        if path.is_file():
            return path
    filenames = ", ".join(path.name for path in paths)
    raise ArtifactError(f"Could not find {description}. Checked these filenames: {filenames}.")


def _error_detail(error: Exception) -> str:
    message = str(error)
    for folder, label in (
        (APP_DIR, "project folder"),
        (APP_DIR.parent, "project folder"),
    ):
        for spelling in (str(folder), folder.as_posix()):
            message = message.replace(spelling, label)
    return f"{type(error).__name__}: {message}"


@st.cache_resource(show_spinner=False)
def load_prediction_engine() -> PredictionEngine:
    try:
        import joblib
        import numpy as np
        import pandas as pd
        import sklearn
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import StandardScaler
    except Exception as error:
        raise ArtifactError(
            "Required prediction packages could not be imported "
            f"({type(error).__name__}: {error}). Install the dependencies from "
            "requirements.txt in Python 3.12."
        ) from error

    if sklearn.__version__ != ARTIFACT_SKLEARN_VERSION:
        raise ArtifactError(
            f"These artifacts were saved with scikit-learn {ARTIFACT_SKLEARN_VERSION}, "
            f"but this runtime has scikit-learn {sklearn.__version__}. Install the "
            f"version pinned in requirements.txt."
        )

    model_path = _first_existing(
        _project_artifact_paths(MODEL_FILENAME), MODEL_FILENAME
    )
    scaler_path = _first_existing(
        _project_artifact_paths(SCALER_FILENAME), SCALER_FILENAME
    )
    weights_path = _first_existing(
        _project_artifact_paths(WEIGHTS_FILENAME), WEIGHTS_FILENAME
    )

    try:
        model = joblib.load(model_path)
    except Exception as error:
        raise ArtifactError(
            f"Could not load {model_path.name} ({_error_detail(error)})."
        ) from error
    if not isinstance(model, LinearRegression):
        raise ArtifactError(
            f"Expected LinearRegression in {model_path.name}, "
            f"found {type(model).__name__}."
        )

    try:
        scaler = joblib.load(scaler_path)
    except Exception as error:
        raise ArtifactError(
            f"Could not load {scaler_path.name} ({_error_detail(error)})."
        ) from error
    if not isinstance(scaler, StandardScaler):
        raise ArtifactError(
            f"Expected a fitted StandardScaler in {scaler_path.name}, "
            f"found {type(scaler).__name__}."
        )

    try:
        with weights_path.open(encoding="utf-8") as weights_file:
            weights = json.load(weights_file)
        saved_coefficients = np.asarray(weights["coefficients"], dtype=float).reshape(-1)
        saved_intercept = float(weights["intercept"])
    except Exception as error:
        raise ArtifactError(
            f"Could not read {weights_path.name} ({_error_detail(error)})."
        ) from error

    scaler_feature_names = tuple(str(name) for name in getattr(scaler, "feature_names_in_", ()))
    if scaler_feature_names != MODEL_FEATURES:
        raise ArtifactError(
            "The saved scaler feature order does not match this dashboard. "
            f"Expected {list(MODEL_FEATURES)}, found {list(scaler_feature_names)}."
        )
    if getattr(scaler, "n_features_in_", None) != len(MODEL_FEATURES):
        raise ArtifactError(
            f"The saved scaler expects {getattr(scaler, 'n_features_in_', 'unknown')} "
            f"features; this dashboard provides {len(MODEL_FEATURES)}."
        )

    model_feature_names = tuple(
        str(name) for name in getattr(model, "feature_names_in_", ())
    )
    if model_feature_names != scaler_feature_names:
        raise ArtifactError(
            "The saved model and scaler use different feature names or orders. "
            f"Model: {list(model_feature_names)}; scaler: {list(scaler_feature_names)}."
        )
    if getattr(model, "n_features_in_", None) != len(MODEL_FEATURES):
        raise ArtifactError(
            f"The saved model expects {getattr(model, 'n_features_in_', 'unknown')} "
            f"features; this dashboard provides {len(MODEL_FEATURES)}."
        )

    model_coefficients = np.asarray(model.coef_, dtype=float).reshape(-1)
    model_intercept_values = np.asarray(model.intercept_, dtype=float).reshape(-1)
    if model_intercept_values.size != 1:
        raise ArtifactError(
            f"The saved LinearRegression model has {model_intercept_values.size} "
            "outputs; a single salary output is required."
        )
    if saved_coefficients.size != len(MODEL_FEATURES):
        raise ArtifactError(
            f"model_weights.json contains {saved_coefficients.size} coefficients; "
            f"the model has {len(MODEL_FEATURES)} features."
        )
    if not np.all(np.isfinite(saved_coefficients)) or not math.isfinite(saved_intercept):
        raise ArtifactError("model_weights.json contains non-finite values.")
    if not np.allclose(model_coefficients, saved_coefficients, rtol=1e-12, atol=1e-9):
        raise ArtifactError(
            "The coefficients in model_weights.json do not match the saved "
            "LinearRegression model."
        )
    if not math.isclose(
        float(model_intercept_values[0]), saved_intercept, rel_tol=1e-12, abs_tol=1e-9
    ):
        raise ArtifactError(
            "The intercept in model_weights.json does not match the saved "
            "LinearRegression model."
        )

    return PredictionEngine(
        model=model,
        scaler=scaler,
        feature_names=scaler_feature_names,
        model_path=model_path,
        scaler_path=scaler_path,
        weights_path=weights_path,
    )


def validate_inputs(
    age: int,
    experience: int,
    education_level: str,
    city_tier: int,
    performance_score: float,
    num_skills: int,
    remote_work: str,
    job_role: str,
) -> None:
    numeric_values = {
        "Age": (age, 22, 60),
        "Years of experience": (experience, 0, 40),
        "City tier": (city_tier, 1, 3),
        "Performance score": (performance_score, 2.0, 5.0),
        "Number of skills": (num_skills, 2, 12),
    }
    for label, (value, minimum, maximum) in numeric_values.items():
        if not math.isfinite(float(value)) or not minimum <= value <= maximum:
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    if education_level not in EDUCATION_CODES:
        raise ValueError("Choose one of the education levels used during training.")
    if remote_work not in ("No", "Yes"):
        raise ValueError("Choose Yes or No for remote work.")
    if job_role not in ROLE_FEATURES:
        raise ValueError("Choose a job role used during training.")


def make_feature_values(
    age: int,
    experience: int,
    education_level: str,
    city_tier: int,
    performance_score: float,
    num_skills: int,
    remote_work: str,
    job_role: str,
) -> dict[str, float]:
    values: dict[str, float] = {
        "age": float(age),
        "years_experience": float(experience),
        "education_level": float(EDUCATION_CODES[education_level]),
        "city_tier": float(city_tier),
        "performance_score": float(performance_score),
        "num_skills": float(num_skills),
        "remote_work": float(remote_work == "Yes"),
    }
    values.update({feature: 0.0 for feature in ROLE_FEATURES.values() if feature})
    role_feature = ROLE_FEATURES[job_role]
    if role_feature is not None:
        values[role_feature] = 1.0
    return values


def predict_salary(
    engine: PredictionEngine, raw_values: dict[str, float]
) -> tuple[float, list[tuple[str, float]]]:
    import numpy as np
    import pandas as pd

    missing = [name for name in engine.feature_names if name not in raw_values]
    unexpected = [name for name in raw_values if name not in engine.feature_names]
    if missing or unexpected:
        raise ValueError(
            f"Input feature mismatch. Missing: {missing}; unexpected: {unexpected}."
        )

    raw_frame = pd.DataFrame(
        [[float(raw_values[name]) for name in engine.feature_names]],
        columns=list(engine.feature_names),
    )
    if not np.isfinite(raw_frame.to_numpy(dtype=float)).all():
        raise ValueError("Input values must all be finite numbers.")

    scaled = engine.scaler.transform(raw_frame)
    if not np.isfinite(scaled).all():
        raise ValueError("The saved scaler produced non-finite feature values.")
    scaled_frame = pd.DataFrame(
        scaled, columns=list(engine.feature_names), index=raw_frame.index
    )
    prediction_values = np.asarray(engine.model.predict(scaled_frame), dtype=float).reshape(-1)
    if prediction_values.size != 1 or not np.isfinite(prediction_values[0]):
        raise ValueError("The saved model did not return one finite salary estimate.")

    coefficients = np.asarray(engine.model.coef_, dtype=float).reshape(-1)
    contributions = [
        (
            FEATURE_LABELS.get(name, name),
            float(coefficient * scaled_value),
        )
        for name, coefficient, scaled_value in zip(
            engine.feature_names, coefficients, scaled[0]
        )
    ]
    contributions.sort(key=lambda item: abs(item[1]), reverse=True)
    return float(prediction_values[0]), contributions[:4]


st.markdown(
    """
    <style>
    .stApp {
        font-family: Inter, "Segoe UI", system-ui, sans-serif;
        background:
            radial-gradient(900px circle at 8% -5%, rgba(15, 118, 110, .22), transparent 46%),
            radial-gradient(700px circle at 100% 8%, rgba(56, 189, 248, .10), transparent 42%),
            #0B1220;
    }
    [data-testid="stHeader"] { background: rgba(11, 18, 32, .72); }
    .block-container { max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { letter-spacing: -.025em; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: rgba(148, 163, 184, .20) !important;
        border-radius: 20px !important;
        background: rgba(20, 34, 53, .60);
        box-shadow: 0 14px 36px rgba(2, 8, 23, .16);
    }
    [data-testid="stWidgetLabel"] p { font-weight: 600; color: #E2E8F0; }
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        border-radius: 11px;
        border-color: rgba(148, 163, 184, .28);
        background: rgba(11, 18, 32, .56);
    }
    div[data-testid="stFormSubmitButton"] button,
    div.stButton > button[kind="primary"] {
        min-height: 3rem;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(105deg, #0F766E, #14B8A6);
        color: #F8FAFC;
        font-weight: 700;
        box-shadow: 0 8px 22px rgba(20, 184, 166, .20);
    }
    div[data-testid="stFormSubmitButton"] button:hover,
    div.stButton > button[kind="primary"]:hover {
        border: 0;
        background: linear-gradient(105deg, #0D9488, #2DD4BF);
        color: #FFFFFF;
    }
    .hero {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        padding: 1.7rem 2rem;
        margin: .3rem 0 1.4rem;
        border: 1px solid rgba(148, 163, 184, .20);
        border-radius: 24px;
        background: linear-gradient(112deg, rgba(15, 35, 57, .98), rgba(17, 61, 75, .92));
        box-shadow: 0 20px 48px rgba(2, 8, 23, .25);
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 260px;
        height: 260px;
        right: 13%;
        top: -180px;
        border-radius: 50%;
        border: 1px solid rgba(103, 232, 249, .16);
        box-shadow: 0 0 0 28px rgba(103, 232, 249, .025), 0 0 0 58px rgba(103, 232, 249, .02);
        pointer-events: none;
    }
    .hero-copy { position: relative; z-index: 1; }
    .hero-kicker {
        margin: 0 0 .45rem;
        color: #67E8F9;
        font-size: .73rem;
        font-weight: 800;
        letter-spacing: .17em;
        text-transform: uppercase;
    }
    .hero-title {
        margin: 0;
        color: #F8FAFC;
        font-size: clamp(1.8rem, 4vw, 2.65rem);
        font-weight: 750;
        letter-spacing: -.045em;
        line-height: 1.08;
    }
    .hero-subtitle { margin: .6rem 0 0; color: #CBD5E1; font-size: 1rem; }
    .model-badge {
        position: relative;
        z-index: 1;
        flex: 0 0 auto;
        padding: .65rem .9rem;
        border: 1px solid rgba(103, 232, 249, .25);
        border-radius: 999px;
        background: rgba(8, 25, 39, .52);
        color: #A5F3FC;
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .08em;
    }
    .section-eyebrow {
        margin: 0 0 .35rem;
        color: #67E8F9;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .salary-value {
        margin: .35rem 0 .2rem;
        color: #F8FAFC;
        font-size: clamp(2.5rem, 5vw, 3.7rem);
        font-weight: 780;
        letter-spacing: -.055em;
        line-height: 1.05;
    }
    .salary-unit { color: #94A3B8; font-size: .9rem; }
    .small-muted { color: #94A3B8; font-size: .86rem; }
    .status-line { color: #A7F3D0; font-size: .88rem; font-weight: 650; }
    .footer-note { padding-top: .8rem; color: #94A3B8; font-size: .78rem; }
    @media (max-width: 720px) {
        .hero { align-items: flex-start; flex-direction: column; padding: 1.35rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


try:
    engine: PredictionEngine | None = load_prediction_engine()
    engine_error: str | None = None
except Exception as error:
    engine = None
    engine_error = f"{type(error).__name__}: {error}"
    st.session_state.pop("last_prediction", None)

status_text = "Model Loaded Successfully" if engine is not None else "Model Not Loaded"
st.markdown(
    f"""
    <section class="hero">
      <div class="hero-copy">
        <p class="hero-kicker">People analytics · annual compensation</p>
        <h1 class="hero-title">Employee salary prediction</h1>
        <p class="hero-subtitle">Enter an employee profile to estimate annual salary in USD.</p>
      </div>
      <div class="model-badge">{status_text}</div>
    </section>
    """,
    unsafe_allow_html=True,
)

if engine is None:
    st.error("The salary model could not be loaded, so predictions are unavailable.")

left_column, right_column = st.columns([1.12, 0.88], gap="large")

with left_column:
    with st.container(border=True):
        st.markdown('<p class="section-eyebrow">Employee profile</p>', unsafe_allow_html=True)
        st.subheader("Enter employee details")
        st.caption("Complete the employee profile to get an annual salary estimate.")

        with st.form("salary_prediction_form"):
            st.markdown("**Personal & experience**")
            age = st.number_input(
                "Age",
                min_value=22,
                max_value=60,
                value=32,
                step=1,
                help="Enter an age from 22 to 60.",
            )
            experience = st.number_input(
                "Years of experience",
                min_value=0,
                max_value=40,
                value=5,
                step=1,
                help="Enter a value from 0 to 40 years.",
            )
            education_level = st.selectbox(
                "Education level",
                options=list(EDUCATION_CODES),
                index=1,
                help="Choose the employee's highest completed education level.",
            )

            st.divider()
            st.markdown("**Role & workplace**")
            job_role = st.selectbox(
                "Job role",
                options=list(ROLE_FEATURES),
                help="Choose the employee's current role.",
            )
            city_tier = st.selectbox(
                "City tier",
                options=[1, 2, 3],
                format_func=lambda tier: f"Tier {tier}",
                help="Choose the employee's city tier.",
            )
            remote_work = st.selectbox("Works remotely", options=["No", "Yes"])

            st.divider()
            st.markdown("**Performance & skills**")
            performance_score = st.number_input(
                "Performance score",
                min_value=2.0,
                max_value=5.0,
                value=4.0,
                step=0.1,
                format="%.1f",
                help="Enter a score from 2.0 to 5.0.",
            )
            num_skills = st.number_input(
                "Number of skills",
                min_value=2,
                max_value=12,
                value=8,
                step=1,
                help="Enter a value from 2 to 12 skills.",
            )

            submitted = st.form_submit_button(
                "Predict annual salary",
                type="primary",
                width="stretch",
                disabled=engine is None,
            )

        if submitted and engine is not None:
            try:
                validate_inputs(
                    age,
                    experience,
                    education_level,
                    city_tier,
                    performance_score,
                    num_skills,
                    remote_work,
                    job_role,
                )
                raw_values = make_feature_values(
                    age,
                    experience,
                    education_level,
                    city_tier,
                    performance_score,
                    num_skills,
                    remote_work,
                    job_role,
                )
                prediction, contributions = predict_salary(engine, raw_values)
                st.session_state["last_prediction"] = {
                    "salary": prediction,
                    "contributions": contributions,
                    "role": job_role,
                    "age": int(age),
                    "experience": int(experience),
                }
            except Exception as error:
                st.session_state.pop("last_prediction", None)
                st.error(f"Prediction failed ({type(error).__name__}): {error}")

with right_column:
    with st.container(border=True):
        st.markdown('<p class="section-eyebrow">Your estimate</p>', unsafe_allow_html=True)
        st.subheader("Annual salary")
        result = st.session_state.get("last_prediction")
        if result is None:
            st.info("Complete the profile and submit it to see the salary estimate.")
            st.markdown('<p class="small-muted">Prediction currency: USD</p>', unsafe_allow_html=True)
        else:
            salary = float(result["salary"])
            st.markdown(
                f'<div class="salary-value">${salary:,.2f}</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="salary-unit">USD per year</div>', unsafe_allow_html=True)
            st.write("")
            st.markdown(
                f'<div class="status-line">{html.escape(result["role"])} · '
                f'{result["age"]} years old · {result["experience"]} years experience</div>',
                unsafe_allow_html=True,
            )
            if salary < 0:
                st.warning(
                    "The saved model returned a negative estimate for this profile. "
                    "Review the inputs and their training ranges."
                )
            with st.expander("What influenced this estimate"):
                st.caption("Relative contributions of this employee profile to the estimate.")
                for label, contribution in result["contributions"]:
                    left, right = st.columns([1.2, 0.8])
                    left.write(label)
                    right.markdown(
                        f"<div style='text-align:right;font-weight:650'>{contribution:+,.0f} USD</div>",
                        unsafe_allow_html=True,
                    )

with st.expander("Technical Details", expanded=False):
    if engine is not None:
        st.markdown("**Model file checks**")
        st.write(f"Loaded model file: `{engine.model_path.name}`")
        st.write(f"Scaler file: `{engine.scaler_path.name}`")
        st.write(f"Weights file: `{engine.weights_path.name}`")
        st.write("Model and scaler feature order: **Match**")
        st.write("Model coefficients and intercept vs. weights file: **Match**")
        st.markdown("**Feature names in model order**")
        st.code("\n".join(engine.feature_names), language="text")
        st.markdown("**Category encoding**")
        st.write("Education: High School 0, Bachelor 1, Master 2, PhD 3.")
        st.write("Data Analyst is the reference job role.")
    else:
        st.markdown("**Model loading error**")
        st.code(engine_error or "Unknown model loading error", language="text")

with st.expander("Model Details", expanded=False):
    st.caption("Model performance and training information.")
    first_row = st.columns(4)
    first_row[0].metric("Model name", "Employee Salary Predictor")
    first_row[1].metric("Algorithm", "Linear Regression")
    first_row[2].metric("Preprocessing", "StandardScaler")
    first_row[3].metric("Input features", "12")

    second_row = st.columns(4)
    second_row[0].metric("Training records", "1,000")
    second_row[1].metric("R² score", "0.9852")
    second_row[2].metric("MAE", "$3,549.11")
    second_row[3].metric("Target variable", "Annual Salary USD")
