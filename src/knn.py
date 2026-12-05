"""k-NN positioning: one neighbour search gives building, floor and coordinates"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator  # gets get_params, so clone() can copy the model
from sklearn.metrics import pairwise_distances  # distances between two sets of fingerprints
from src.data import TARGET_COLS  

TIE_TOL = 1e-12  # two distances closer than this count as equal
WEIGHT_EPS = 1e-9  # added to distances before inverting them, avoids dividing by 0


class KNNPositioning(BaseEstimator):
    """k-NN that finds the neighbours once and uses them for building, floor and coordinates"""

    def __init__(self, k=1, metric="euclidean", weights="uniform", label_rule="vote",
                 include_ties=True, common_ap=False):
        self.k = k
        self.metric = metric  # "euclidean", "manhattan" or "braycurtis" (Sørensen)
        self.weights = weights  # "uniform": all neighbours count the same; "distance": closer ones count more
        self.label_rule = label_rule  # building and floor by "vote" or "mean" (rounded mean)
        self.include_ties = include_ties  # True: uses fingerprints as close as the k-th neighbour
        self.common_ap = common_ap  # True: filters so neighbours must share at least one detected WAP

    def fit(self, X, y):
        """k-NN stores the radio map"""
        self.X_ = np.ascontiguousarray(X, dtype=float)  # stored by rows: Bray-Curtis reads each fingerprint in one block of memory
        self.null_ = self.X_.min()  # value of not detected WAPs, lowest in every representation
        self.y_ = y[TARGET_COLS].to_numpy(dtype=float)
        return self

    def predict(self, X):
        """Predicts building, floor and coordinates for signals X"""
        X = np.ascontiguousarray(X, dtype=float)
        dist = pairwise_distances(X, self.X_, metric=self.metric)  # 1) all distances: row i = new fingerprint i, column j = training j
        if self.common_ap:  # 2) optional filter, all new fingerprints at once
            shares_all = ((X > self.null_).astype(float) @ (self.X_ > self.null_).astype(float).T) > 0  # True when training and new fingerprint share at least one WAP
        rows = []
        for i, d in enumerate(dist):  # i = number of the new fingerprint, d = its distances
            if self.common_ap:
                shares = shares_all[i]
                if shares.any():
                    d = np.where(shares, d, np.inf)  # infinite distance for fingerprints with no common WAPs
            n = min(self.k, int(np.isfinite(d).sum()))  # 3) k neighbours or fewer if there are not enough candidates
            if self.include_ties:
                limit = np.partition(d, n - 1)[n - 1]  # distance of the k-th closest without sorting everything
                idx = np.flatnonzero(d <= limit + TIE_TOL)  # rows at most that far: k neighbours plus their ties
            else:
                idx = np.argsort(d, kind="stable")[:n]  # exactly the k closest; equal distances keep row order
            if self.weights == "distance":  # 4) weight of each neighbour
                w = 1 / (d[idx] + WEIGHT_EPS)  # inverse distance, WEIGHT_EPS avoids dividing by 0
            else:
                w = np.ones(len(idx))  # every neighbour counts the same
            w = w / w.sum()
            nb = self.y_[idx]  # 5) the neighbours answers, one row each
            rows.append([self._label(nb[:, 0], w),  # building
                         self._label(nb[:, 1], w),  # floor
                         np.sum(w * nb[:, 2]),  # longitude as weighted mean
                         np.sum(w * nb[:, 3])])  # latitude as weighted mean
        return pd.DataFrame(rows, columns=TARGET_COLS)  # same format as PositioningModel

    def _label(self, labels, w):
        """Building or floor from the neighbours' labels and weights"""
        if self.label_rule == "mean":
            return np.floor(np.sum(w * labels) + 0.5)  # rounded mean, 0.5 goes up to next whole number
        values = np.unique(labels)  # different labels among the neighbours, sorted
        votes = [w[labels == v].sum() for v in values]  # total weight of each label
        return values[np.argmax(votes)]  # most voted, a draw goes to the first label
