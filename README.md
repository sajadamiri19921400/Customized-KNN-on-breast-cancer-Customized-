# KNN from scratch + feature selection that minimises missed cancers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sajadamiri19921400/knn-breast-cancer-feature-selection/blob/main/knn_feature_selection.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A k-nearest-neighbours classifier written from scratch with NumPy, combined with a simple **wrapper
feature-selection** search, on the
[Wisconsin Diagnostic Breast Cancer dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
(569 tumours, 30 features).

In screening, a **false negative (a missed malignant tumour)** is worse than a false positive. The search
therefore prefers feature subsets with **fewer false negatives first** and higher accuracy second.

## How it works

1. **Custom KNN** — Euclidean distance, majority vote of the *k* = 11 nearest training cases.
2. **Hill-climbing feature selection** — start from a random subset of the 30 features; 200 times, flip one
   feature in or out and keep the change if the result is at least as good.
3. **Scoring** — each subset is scored with stratified 5-fold cross-validation on 80 % of the data
   (features are standardised inside each fold).
4. **Final check** — the chosen subset is tested once on the remaining 20 % and compared with using all 30 features.

Malignant is treated as the **positive** class (scikit-learn stores it as `0`, so the labels are re-coded).

## Example result

`RANDOM_STATE = 123`, `OBJECTIVE = "min_fn"`:

| | Cross-validated FN (development data) | Test accuracy | Test sensitivity | Test FN |
|---|---|---|---|---|
| Random start (13 features) | 19 | – | – | – |
| Selected subset (15 features) | **10** | 0.947 | 0.952 | 2 |
| All 30 features | – | 0.947 | 0.952 | 2 |

The search halves the cross-validated missed cancers compared with the random start, and the final model
matches the all-feature model on the test set with half the features. Set `OBJECTIVE = "accuracy"` to
optimise accuracy only.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook knn_feature_selection.ipynb
```

The dataset ships with scikit-learn, so nothing needs to be downloaded. Settings (`K`, `N_ITERATIONS`,
`OBJECTIVE`, `SCALE_FEATURES`, `CV_FOLDS`, `RANDOM_STATE`) are at the top of the notebook.

## Changes from the first upload

- **Positive class fixed:** scikit-learn codes malignant as `0`, so the first version counted *benign* cases
  called malignant as "false negatives". Malignant is now the positive class.
- False negatives now actually guide the search (the first version computed them but selected on accuracy only).
- Features are chosen with cross-validation and reported on a separate test split, so the reported score is
  no longer measured on the same data used to pick the features.
- Features are standardised (KNN is distance-based), the code is vectorised and the run is reproducible
  with a fixed seed.

## License

[MIT](LICENSE) © Sajad Amiri
