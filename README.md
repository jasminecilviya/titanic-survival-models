# Titanic Survival Models

Logistic Regression vs Random Forest on the Titanic dataset. Both models use the same five features and the same stratified 80/20 split, so the comparison is fair.

## Files

- `notebooks/week3_titanic_models.ipynb` — executed notebook: data loading, preprocessing, EDA, training, evaluation, and prediction comparison.
- `reports/Week3_ML_Report.docx` — written week-3 report.
- `requirements.txt` — packages needed to run the notebook.

## Data

The notebook downloads `titanic.csv` from the datasciencedojo datasets GitHub repository. It has 891 passenger rows and 12 columns. The features are `Pclass`, `Sex`, `Age`, `SibSp`, and `Parch`; the target is `Survived`.

No data file is committed. The notebook fetches the CSV at runtime.

## Method

- Stratified 80/20 split with `random_state=42`: 712 training rows and 179 test rows.
- Numeric features: median imputation, then standard scaling.
- `Sex`: most-frequent imputation, then one-hot encoding.
- The preprocessor is fit on the training set only and applied to the test set. This produces six model inputs.
- `Pclass` is treated as numeric. That is a simplification for this exercise, not a claim that it is the best encoding.

## Results

Both models are trained and evaluated on the same processed data.

| Metric | Logistic Regression | Random Forest |
| --- | ---: | ---: |
| Accuracy | 0.7933 | 0.7933 |
| Precision | 0.7581 | 0.7581 |
| Recall | 0.6812 | 0.6812 |
| F1-score | 0.7176 | 0.7176 |

Both confusion matrices are `[[95, 15], [22, 47]]` (TN, FP, FN, TP). The models disagree on 28 of 179 test predictions. Each model is correct on 14 of those disagreements, so the tied scores do not mean the models made the same decisions.

## Run

Open `notebooks/week3_titanic_models.ipynb` in Jupyter or Colab and run all cells. Or locally:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

The notebook downloads the dataset at runtime.

## Limitations

This is a single train/test split, with no cross-validation or hyperparameter tuning. Only five features are used, and `Pclass` is treated as numeric. The report discusses these limits. The results are a comparison exercise, not a production survival model.