"""Evaluation protocol: grouped cross validation and official validation with computing time"""

import time
import pandas as pd
import numpy as np
from sklearn.base import clone # for making an untrained copy of a model
from sklearn.model_selection import GroupKFold 
from src.metrics import summary

N_SPLITS = 5 # folds

def evaluate_cv(model, X, y, groups):
    """Grouped 5-fold cross validation on training set. Returns metrics and predictions"""
    parts = []
    fit_time = 0
    predict_time = 0
    for fit_idx, test_idx in GroupKFold(n_splits=N_SPLITS).split(X, groups=groups):
        m = clone(model) # untrained copy so no fold can use what another fold learns
        start = time.perf_counter()
        m.fit(X[fit_idx], y.iloc[fit_idx])
        fit_time += time.perf_counter() - start # adds training time of this turn
        start = time.perf_counter() # restarts clock
        pred = m.predict(X[test_idx]) # predicts the left out fold
        predict_time += time.perf_counter() - start # adds prediction time of this turn
        pred.index = test_idx
        parts.append(pred)
    pred_cv = pd.concat(parts).sort_index()
    results = summary(y, pred_cv)
    results["fit_time_s"] = fit_time / N_SPLITS # mean training time per fold
    results["predict_time_ms"] = 1000 * predict_time / len(X) # prediction time per fingerprint
    return results, pred_cv

def evaluate_cv_new_phone(model, X, y, groups, phones):
    """Grouped 5-fold CV where each fingerprint is predicted without its reference point and without its phone"""
    parts = []
    fit_time = 0
    predict_time = 0
    n_fits = 0
    for fit_idx, test_idx in GroupKFold(n_splits=N_SPLITS).split(X, groups=groups):  # same folds as evaluate_cv
        for phone in np.unique(phones[test_idx]):  # one phone of the left out fold at a time
            test_p = test_idx[phones[test_idx] == phone]  # its fingerprints in the left out fold
            fit_p = fit_idx[phones[fit_idx] != phone]  # training fingerprints of the other phones
            m = clone(model)
            start = time.perf_counter()
            m.fit(X[fit_p], y.iloc[fit_p])
            fit_time += time.perf_counter() - start
            n_fits += 1
            start = time.perf_counter()
            pred = m.predict(X[test_p])
            predict_time += time.perf_counter() - start
            pred.index = test_p
            parts.append(pred)
    pred_cv = pd.concat(parts).sort_index()
    results = summary(y, pred_cv)
    results["fit_time_s"] = fit_time / n_fits  # mean training time per fit
    results["predict_time_ms"] = 1000 * predict_time / len(X)  # prediction time per fingerprint
    return results, pred_cv

def evaluate_val(model, X_train, y_train, X_val, y_val):
    """Train on the complete training set and evaluate once on the validation set"""
    m = clone(model)
    start = time.perf_counter()
    m.fit(X_train, y_train)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    pred = m.predict(X_val)
    predict_time = time.perf_counter() - start
    results = summary(y_val, pred)
    results["fit_time_s"] = fit_time # training time 
    results["predict_time_ms"] = 1000 * predict_time / len(X_val) # predicion time per fingerprint
    return results, pred