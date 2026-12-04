# Heart disease prediction (UCI Cleveland)

A notebook that cleans the Cleveland heart disease data and compares Naive Bayes and regularized linear models for predicting whether a patient has heart disease.

## Problem

Binary classification on the UCI Heart Disease (Cleveland) dataset: 303 patients, 13 clinical features. The original 0-4 diagnosis label is collapsed to disease / no disease (164 / 139).

## Approach

- Dropped the 6 rows with missing `ca` or `thal` (297 rows left) rather than imputing them.
- One-hot encoded the categorical codes (`cp`, `thal`, `restecg`, `slope`), standardized the continuous features, and added a few engineered ones (`cardiac_reserve`, `age_bp`, log cholesterol, an age-group bin, two interaction terms). 18 features after preprocessing.
- Stratified 80/20 split (237 train, 60 test), preprocessing fit on the training set only.
- Compared GaussianNB (4 smoothing values), BernoulliNB (2 alphas), and linear regression thresholded at 0.5, plain, Ridge and Lasso.

## Results (60-example test set)

| Model | Test accuracy |
|---|---|
| GaussianNB, var_smoothing=1.0 | 0.8833 |
| BernoulliNB (both alphas) | 0.8500 |
| LinearRegression, Ridge, Lasso (best settings) | 0.8500 |
| GaussianNB, var_smoothing=1e-9 | 0.8167 |

With 60 test examples, one prediction is about 1.7 points, so the gaps between models are small. The notebook also has confusion matrices, ROC curves and a written discussion.

## Run it

Download `processed.cleveland.data` from the [UCI repository](https://archive.ics.uci.edu/dataset/45/heart+disease) into a `heart_disease/` folder, install `numpy pandas scikit-learn matplotlib seaborn jupyter`, then run `a1_heart_disease.ipynb`.

## Context

Course assignment, Applied Machine Learning (COMS 4995), Columbia University, spring 2026.
