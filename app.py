import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests

st.set_page_config(page_title="Smart Recruitment Assistant", page_icon="🎯", layout="wide")

def hit_visit_counter():
    """Increments a persistent visit counter via a free, no-signup counting service, once
    per browser session (not once per widget interaction/rerun). Falls back silently if the
    API is unreachable, so the app never breaks because of this."""
    try:
        unique_key = "smart-recruitment-assistant-hcsdnzfma4swgtxnykguql-app-visits"
        resp = requests.get(f"https://countapi.mileshilliard.com/api/v1/hit/{unique_key}", timeout=3)
        if resp.ok:
            return resp.json().get("value")
    except Exception:
        pass
    return None

def get_visit_count():
    """Reads the current counter value without incrementing it — safe to call on every rerun."""
    try:
        unique_key = "smart-recruitment-assistant-hcsdnzfma4swgtxnykguql-app-visits"
        resp = requests.get(f"https://countapi.mileshilliard.com/api/v1/get/{unique_key}", timeout=3)
        if resp.ok:
            return resp.json().get("value")
    except Exception:
        pass
    return None

if "counted_visit" not in st.session_state:
    st.session_state.counted_visit = True
    visit_count = hit_visit_counter()
else:
    visit_count = get_visit_count()

@st.cache_resource
def load_model():
    pipe = joblib.load("recruitment_model.pkl")
    meta = joblib.load("model_meta.pkl")
    return pipe, meta

try:
    pipe, meta = load_model()
except FileNotFoundError:
    st.error(
        "Model files not found. Run the notebook (`Smart_Recruitment_Assistant.ipynb`) first — "
        "its last cell saves `recruitment_model.pkl` and `model_meta.pkl` into this same folder."
    )
    st.stop()

st.title("🎯 Smart Recruitment Assistant")
caption_text = (
    f"Model: {meta['model_name']}  ·  Test ROC-AUC: {meta['test_roc_auc']:.3f}  ·  "
    "Estimates the probability a candidate is actively looking for a new job, "
    "to help recruiters prioritize outreach."
)
if visit_count is not None:
    pass  # counter still runs in the background, just not shown to visitors
st.caption(caption_text)

tab_single, tab_batch, tab_about = st.tabs(["🔍 Score a candidate", "📋 Batch ranking", "ℹ️ About"])

def convert_experience(value):
    if value == ">20":
        return 21
    if value == "<1":
        return 0
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan

def convert_last_job(value):
    if value == ">4":
        return 5
    if value == "never":
        return 0
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan

def risk_bucket(p):
    if p >= 0.66:
        return "🔴 High", "high likelihood of actively job-seeking"
    if p >= 0.33:
        return "🟡 Medium", "some signals of openness to a move"
    return "🟢 Low", "likely not actively looking"

with tab_single:
    st.subheader("Enter candidate details")
    col1, col2, col3 = st.columns(3)

    with col1:
        cdi = st.slider("City development index", 0.0, 1.0, 0.75, 0.01)
        gender = st.selectbox("Gender", ["Male", "Female", "Other", "Unknown"])
        relevent_experience = st.selectbox(
            "Relevant experience", meta["categories"]["relevent_experience"]
        )
        enrolled_university = st.selectbox(
            "Enrolled university", meta["categories"]["enrolled_university"] + ["Unknown"]
        )

    with col2:
        education_level = st.selectbox(
            "Education level", meta["categories"]["education_level"] + ["Unknown"]
        )
        major_discipline = st.selectbox(
            "Major discipline", meta["categories"]["major_discipline"] + ["Unknown"]
        )
        experience_raw = st.selectbox(
            "Years of experience", ["<1"] + [str(i) for i in range(1, 21)] + [">20"], index=5
        )
        last_new_job_raw = st.selectbox(
            "Years since last job change", ["never", "1", "2", "3", "4", ">4"], index=1
        )

    with col3:
        company_size = st.selectbox(
            "Company size", meta["categories"]["company_size"] + ["Unknown"]
        )
        company_type = st.selectbox(
            "Company type", meta["categories"]["company_type"] + ["Unknown"]
        )
        training_hours = st.number_input("Training hours completed", 0, 400, 50)

    if st.button("Score candidate", type="primary"):
        row = pd.DataFrame([{
            "city_development_index": cdi,
            "gender": gender,
            "relevent_experience": relevent_experience,
            "enrolled_university": enrolled_university,
            "education_level": education_level,
            "major_discipline": major_discipline,
            "company_size": company_size,
            "company_type": company_type,
            "training_hours": training_hours,
            "experience_years": convert_experience(experience_raw),
            "last_new_job_years": convert_last_job(last_new_job_raw),
        }])

        proba = pipe.predict_proba(row)[0, 1]
        label, desc = risk_bucket(proba)

        st.divider()
        m1, m2 = st.columns([1, 2])
        with m1:
            st.metric("Job-change probability", f"{proba:.0%}")
        with m2:
            st.markdown(f"### {label} priority")
            st.write(desc.capitalize() + ".")
        st.progress(min(max(proba, 0.0), 1.0))

with tab_batch:
    st.subheader("Upload a CSV of candidates to rank")
    st.write(
        "Expected columns: `city_development_index, gender, relevent_experience, "
        "enrolled_university, education_level, major_discipline, experience, company_size, "
        "company_type, last_new_job, training_hours` (same schema as the training data)."
    )
    uploaded = st.file_uploader("Candidate CSV", type=["csv"])

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        work = batch_df.copy()
        if "experience" in work.columns:
            work["experience_years"] = work["experience"].apply(convert_experience)
        if "last_new_job" in work.columns:
            work["last_new_job_years"] = work["last_new_job"].apply(convert_last_job)

        feature_cols = meta["numeric_features"] + meta["categorical_features"]
        missing_cols = [c for c in feature_cols if c not in work.columns]
        if missing_cols:
            st.error(f"CSV is missing required columns: {missing_cols}")
        else:
            proba = pipe.predict_proba(work[feature_cols])[:, 1]
            out = batch_df.copy()
            out["job_change_probability"] = proba
            out["priority"] = [risk_bucket(p)[0] for p in proba]
            out = out.sort_values("job_change_probability", ascending=False)

            st.success(f"Scored {len(out)} candidates.")
            st.dataframe(out, use_container_width=True)
            st.download_button(
                "Download ranked CSV",
                out.to_csv(index=False).encode("utf-8"),
                "ranked_candidates.csv",
                "text/csv",
            )

with tab_about:
    st.markdown(
        f"""
        **Model:** {meta['model_name']}, tuned with cross-validated grid search, trained with
        class-weighting to correct for the ~75/25 class imbalance in the source data.

        **Test-set ROC-AUC:** {meta['test_roc_auc']:.3f}

        **How to read the score:** the probability reflects likelihood of being an active job-seeker,
        not a judgment of candidate quality. It's meant as a triage aid — use it to prioritize who to
        reach out to first, not as a sole hiring/rejection signal.

        Built on the "HR Analytics: Job Change of Data Scientists" dataset. See the accompanying
        notebook (`Smart_Recruitment_Assistant.ipynb`) for the full EDA, model comparison, and
        evaluation plots behind this app.
        """
    )
