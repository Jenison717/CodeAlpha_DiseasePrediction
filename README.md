# Disease Prediction from Medical Data

Predicts whether a tumor is malignant or benign using the Breast Cancer Wisconsin diagnostic dataset.

## Model

The script compares Logistic Regression, Random Forest, and Support Vector Machine classifiers. The model with the highest ROC-AUC on the test set is selected.

## Run

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 src\train.py
```

Outputs:

- `output/metrics.json`
- `output/confusion_matrix.png`
- `output/best_model.joblib`
