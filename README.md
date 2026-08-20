# Smart Recruitment Assistant

Predicts the probability that a candidate is actively looking for a new job, and ranks
candidates for recruiter review — with a Streamlit front end on top of the model.

Built on the "HR Analytics: Job Change of Data Scientists" dataset (`aug_train.csv`, ~19K candidates).

## What's in here

- **`Smart_Recruitment_Assistant.ipynb`** — full analysis: EDA, missing-value handling, feature
  engineering, a leakage-safe preprocessing pipeline (median/constant imputation + scaling +
  one-hot encoding), two models (Logistic Regression, Random Forest) trained with class-weighting
  to handle the ~75/25 class imbalance, Random Forest hyperparameter tuning via cross-validated
  grid search, evaluation (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, ROC/PR curves), feature
  importances, and a candidate ranking table. The last cell exports the trained pipeline.
- **`app.py`** — Streamlit app with two modes: score one candidate via a form, or upload a CSV of
  candidates and get a ranked, downloadable list.
- **`requirements.txt`**

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.73 | 0.47 | 0.78 | 0.59 | 0.789 | 0.520 |
| Random Forest (tuned) | 0.78 | 0.54 | 0.78 | 0.64 | **0.809** | 0.544 |

Class-weighting + tuning took the Random Forest's recall on the minority (job-seeking) class from
~0.49 to 0.78 versus an untuned, unweighted baseline — the metric that actually matters for a
screening tool, where missing an active job-seeker is costlier than an extra review.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook Smart_Recruitment_Assistant.ipynb   # run all cells once, to (re)generate the model files
streamlit run app.py
```

The notebook's last cell saves `recruitment_model.pkl` and `model_meta.pkl`, which `app.py` loads.

## Notes on scope

The probability score reflects likelihood of active job-seeking, not candidate quality — it's meant
to help recruiters prioritize outreach, not as a standalone hiring/rejection signal.
