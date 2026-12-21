# Breast Cancer Classification

A machine-learning portfolio project that classifies breast tumors as **malignant** or **benign** using the Breast Cancer Wisconsin (Diagnostic) dataset available in scikit-learn.

## Dataset

- 569 samples
- 30 numeric features calculated from digitized images of breast masses
- Target: `0 = malignant`, `1 = benign`

## Approach

1. Split the dataset into 80% training and 20% testing data using stratified sampling.
2. Compared two models:
   - Logistic Regression with `StandardScaler`
   - Random Forest with 300 trees
3. Evaluated the models using accuracy, ROC-AUC, confusion matrix, precision, recall, and F1-score.
4. Extracted Random Forest feature importance to identify the most influential measurements.

## Results

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.9825 | 0.9954 |
| Random Forest | 0.9474 | 0.9937 |

Logistic Regression performed better on this test split. Its confusion matrix was:

```text
[[41,  1]
 [ 1, 71]]
```

## Top features

The most influential Random Forest features were `worst perimeter`, `worst area`, `worst concave points`, `mean concave points`, and `worst radius`. Full values are available in `top_features.csv`, and running `train.py` also generates a feature-importance chart.

## How to run

```bash
pip install -r requirements.txt
python train.py
```

The script generates:

- `results.json`
- `top_features.csv`
- `feature_importance.png`

## Tools used

- Python
- Pandas
- scikit-learn
- Matplotlib

## Note

This is a learning and portfolio project. It is not a medical diagnostic tool and must not be used for clinical decisions.
