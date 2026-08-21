# Smart Recruitment Assistant

An end-to-end machine learning project that predicts the probability a candidate is actively
looking for a new job — helping recruiters prioritize who to review first — built and deployed
as a live, interactive web app.

**🔗 Live demo:** https://smart-recruitment-assistant-hcsdnzfma4swgtxnykguql.streamlit.app/

![App screenshot](app_screenshot.png)

## The problem

Recruitment teams often receive far more candidate profiles than they can manually review in
detail. This project builds a model that scores each candidate by how likely they are to be
open to a new opportunity, so outreach can be prioritized — used as a triage aid alongside human
judgment, not a replacement for it.

## Dataset

**HR Analytics: Job Change of Data Scientists** (Kaggle, `aug_train.csv`) — 19,158 candidate
profiles, 14 features:

| Feature | What it means |
|---|---|
| `city_development_index` | Economic development score (0–1) of the candidate's city |
| `gender`, `relevent_experience`, `education_level`, `major_discipline` | Candidate background |
| `enrolled_university` | Current university enrollment status |
| `experience` | Years of total work experience |
| `company_size`, `company_type` | Candidate's current employer, if any |
| `last_new_job` | Years since the candidate's last job change |
| `training_hours` | Hours of training completed |
| `target` | 1 = actively looking for a new job, 0 = not (the value being predicted) |

The target classes are imbalanced — about 75% not job-seeking vs 25% job-seeking — which shapes
several of the modeling decisions below.

## What's in this repo

- **`Smart_Recruitment_Assistant.ipynb`** — the full analysis: EDA, missing-value handling,
  feature engineering, preprocessing pipeline, model training, tuning, evaluation, feature
  importance, and candidate ranking. The last cell exports the trained model.
- **`app.py`** — the Streamlit app (single-candidate scoring + batch CSV ranking).
- **`recruitment_model.pkl`**, **`model_meta.pkl`** — the trained model and its metadata, loaded
  by the app.
- **`requirements.txt`**

## Methodology and why

- **Preprocessing pipeline (`ColumnTransformer`):** numeric features are median-imputed and
  scaled; categorical features are imputed with an explicit "Unknown" category and **one-hot
  encoded** rather than label-encoded — categories like education level or company type have no
  natural order, and label encoding would falsely imply one, misleading a linear model in
  particular. Wrapping this in a pipeline also means imputation/encoding are fit only on the
  training fold, avoiding data leakage.
- **Class-weighted training:** with a 75/25 class split, an unweighted model tends to just favor
  the majority class. Both models use `class_weight="balanced"` so the minority (job-seeking)
  class isn't ignored during training.
- **Hyperparameter tuning:** the Random Forest is tuned with `GridSearchCV` (3-fold
  cross-validation, scored on ROC-AUC) over tree depth, leaf size, and estimator count, rather
  than using default settings.
- **Evaluation beyond accuracy:** ROC-AUC and PR-AUC are tracked alongside accuracy/precision/
  recall/F1, since accuracy alone can look fine on imbalanced data while hiding poor performance
  on the class that actually matters.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.73 | 0.47 | 0.78 | 0.59 | 0.789 | 0.520 |
| Random Forest (tuned) | 0.78 | 0.54 | 0.78 | 0.64 | **0.809** | 0.544 |

Class-weighting and tuning took the Random Forest's recall on job-seeking candidates from ~0.49
(unweighted, untuned baseline) to 0.78 — nearly identifying twice as many actual job-seekers,
which matters more than accuracy for a screening tool where missing a genuine candidate is
costlier than reviewing an extra one.

**Top predictor:** `city_development_index` — candidates in less economically developed cities
(index ≤ 0.6) had a 57.9% job-change rate vs 16.0% in the most developed cities (index > 0.8).

## Running it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To retrain the model yourself instead of using the included `.pkl` files, run all cells in
`Smart_Recruitment_Assistant.ipynb` first — its last cell regenerates `recruitment_model.pkl`
and `model_meta.pkl`.

## Scope and limitations

The probability score reflects likelihood of active job-seeking, not candidate quality or fit —
it's meant to help prioritize outreach, not as a standalone hiring or rejection signal. It's a
portfolio/learning project built on a public Kaggle dataset, not a production HR system.

---
Dataset: [HR Analytics: Job Change of Data Scientists](https://www.kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists) (Kaggle)
