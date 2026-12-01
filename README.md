# An Optimized Machine Learning for Early Detection of Amyotrophic Lateral Sclerosis Using Public Clinical Dataset

Final Year Design Project (FYDP), Department of Computer Science and Engineering, Daffodil International University.

**Team:** Rifat Munshi, Farhan Hossain Fahad
**Supervisor:** MD. Ashaf Uddaula, Lecturer · **Co-supervisor:** Dr. Md. Ali Hossain, Associate Professor

This project uses one explainable machine learning pipeline for two ALS problems:

- **Part A: detection from voice.** Separates ALS from healthy speakers using 131 acoustic features of sustained vowels (Minsk2020 dataset, 64 subjects).
- **Part B: progression prediction.** Uses the first 3 months of follow-up to predict whether a patient's ALSFRS-R score will fall fast or slowly over the next 9 months (PRO-ACT database, 5,337 patients).

![Methodology](figures/fig_3_1_methodology.png)

## Results

| Part | Model | Nested CV ROC-AUC | Nested CV accuracy |
|---|---|---|---|
| A: ALS detection (Minsk2020) | Random Forest, 10 RFE features | 0.846 ± 0.138 | 0.772 ± 0.143 |
| B: Fast vs slow progression (PRO-ACT) | Random Forest, 18 features | 0.658 ± 0.008 | 0.612 ± 0.008 |

- In Part A, pitch variability on the vowel /a/ (PVI_a, PFR_a) and the cepstral coefficient CCi(2) matter most. CCi(2) was selected in all 15 outer folds.
- In Part B, the strongest predictors are the early ALSFRS-R slope, followed by the baseline speech and bulbar scores.

All tables and figures are in [`outputs/`](outputs) (Part A), [`outputs_proact/`](outputs_proact) (Part B) and [`figures/`](figures).

## Repository contents

| File / folder | What it is |
|---|---|
| `als_pipeline.py` | Part A: model comparison, tuning, nested CV, feature stability, SHAP, saves the model |
| `proact_progression.py` | Part B: builds one row per patient from PRO-ACT, then the same pipeline |
| `predict_als.py` | Demo: loads the saved Part A model and classifies new subjects |
| `outputs/` | Part A results and the trained model (`als_rf_model.joblib`) |
| `outputs_proact/` | Part B summary results (no patient-level data) |
| `figures/` | Figures used in the report |
| `requirements.txt` | Python packages |

## Data (not included)

The datasets are **not** in this repository.

- **Minsk2020:** published with M. Vashkevich and Y. Rushkevich, "Classification of ALS patients based on acoustic analysis of sustained vowel phonations," *Biomedical Signal Processing and Control*, vol. 65, 2021, doi: [10.1016/j.bspc.2020.102350](https://doi.org/10.1016/j.bspc.2020.102350). Save it as `Minsk2020_ALS_dataset.csv` in the repository root.
- **PRO-ACT:** register and download at [ncri1.partners.org/ProACT](https://ncri1.partners.org/ProACT). PRO-ACT data may not be redistributed, so it is never committed here. Put these CSVs in `proact/`: `PROACT_ALSFRS.csv`, `PROACT_DEMOGRAPHICS.csv`, `PROACT_FVC.csv`, `PROACT_VITALSIGNS.csv`, `PROACT_RILUZOLE.csv` (and `PROACT_ALSHISTORY.csv` if you have it). Downloaded files may start with `F_`; remove that prefix.

## How to run

### Google Colab (recommended)

```python
!git clone https://github.com/<your-username>/als-early-detection-ml.git
%cd als-early-detection-ml
!pip install -q -r requirements.txt
# upload Minsk2020_ALS_dataset.csv to this folder and the PRO-ACT CSVs to proact/
!python als_pipeline.py          # Part A, about 5-10 minutes
!python proact_progression.py    # Part B, about 20-30 minutes
```

### Local

```bash
git clone https://github.com/<your-username>/als-early-detection-ml.git
cd als-early-detection-ml
pip install -r requirements.txt
python als_pipeline.py
python proact_progression.py
```

### Predict on new subjects

```bash
python predict_als.py new_subjects.csv
```

The CSV needs the same feature columns as Minsk2020. The script writes `predictions.csv` with each subject's ALS probability and label.

The saved model was trained in Google Colab. If it fails to load on a different scikit-learn version, run `python als_pipeline.py` again to recreate it.

## Method summary

1. **Prepare:** encode sex and scale features. For PRO-ACT, features come from days 0 to 91 and the target (ALSFRS-R slope) from days 92 to 365.
2. **Select features:** Recursive Feature Elimination inside a scikit-learn `Pipeline`, refit in every training fold.
3. **Compare models:** Logistic Regression, Random Forest, SVM and KNN with repeated stratified 5-fold CV.
4. **Tune and validate:** `GridSearchCV` for Random Forest, then nested CV for an unbiased score.
5. **Explain:** SHAP values and Random Forest importance.

All runs use `random_state = 42`.

## Disclaimer

This is a research prototype for an undergraduate project. It is not a medical device and must not be used to diagnose anyone.
