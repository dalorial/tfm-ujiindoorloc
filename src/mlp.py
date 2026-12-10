"""Multilayer perceptron in PyTorch: one network with three outputs for building, floor and coordinates"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic mode on the GPU needs it before the first matrix product

import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.base import BaseEstimator  # gets get_params, so clone() can copy the model
from src.data import reference_point_ids
from src.metrics import error_evaal

N_BUILDINGS = 3  # building ids 0-2
N_FLOORS = 5  # floor ids 0-4
SIGNAL_SCALE = 105  # positive goes from 0 to 105 (0 dBm); dividing keeps the inputs between 0 and 1

class ThreeHeadNet(nn.Module):
    """Shared hidden layers (trunk) and three outputs (heads)"""

    def __init__(self, n_inputs, hidden_layers, dropout):
        super().__init__()
        layers, size = [], n_inputs
        for h in hidden_layers:  # each hidden layer: weighted sums, ReLU, dropout
            layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(dropout)]
            size = h
        self.trunk = nn.Sequential(*layers)
        self.building = nn.Linear(size, N_BUILDINGS)  # one score per building
        self.floor = nn.Linear(size, N_FLOORS)  # one score per floor
        self.coords = nn.Linear(size, 2)  # standardized longitude and latitude

    def forward(self, x):
        z = self.trunk(x)  # what the trunk reads in the fingerprint
        return self.building(z), self.floor(z), self.coords(z)


def init_weights(net, init):
    """Starting weights: "default" keeps PyTorch's; "glorot" and "he" replace them (biases start at 0)"""
    if init == "default":
        return
    for layer in net.modules():
        if isinstance(layer, nn.Linear):
            if init == "glorot":
                nn.init.xavier_uniform_(layer.weight)  # Glorot and Bengio (2010)
            elif init == "he":
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")  # He et al. (2015)
            else:
                raise ValueError(f"unknown init: {init}")
            nn.init.zeros_(layer.bias)

class MLPPositioning(BaseEstimator):
    """Multilayer perceptron with three heads, trained with early stopping on a held-out part of the training data"""

    def __init__(self, hidden_layers=(256, 128), dropout=0.2, learning_rate=1e-3, batch_size=256,
                 max_epochs=300, patience=20, init="default", holdout="points", holdout_frac=0.1,
                 seed=40, deterministic=True, device="cuda"):
        self.hidden_layers = hidden_layers  # neurons of each hidden layer
        self.dropout = dropout  # share of neurons switched off at random in each training step
        self.learning_rate = learning_rate  # size of each step of Adam
        self.batch_size = batch_size  # fingerprints per step
        self.max_epochs = max_epochs  # limit in case early stopping never stops
        self.patience = patience  # epochs without improvement before stopping
        self.init = init  # starting weights: "default", "glorot" or "he"
        self.holdout = holdout  # what is kept apart to decide when to stop: "points" or "phone"
        self.holdout_frac = holdout_frac  # share of reference points kept apart (holdout="points")
        self.seed = seed  # controls starting weights, batch order, dropout and the held-out part
        self.deterministic = deterministic  # True: same seed gives exactly the same result on the GPU
        self.device = device  # "cuda" (GPU) or "cpu"

    def fit(self, X, y):
        """Trains the network; keeps the epoch with the lowest mean EvAAL error on the held-out part"""
        torch.use_deterministic_algorithms(self.deterministic)
        torch.manual_seed(self.seed)  # starting weights and dropout
        rng = np.random.default_rng(self.seed)  # held-out part and batch order
        hold = self._holdout(y, rng)  # True for fingerprints used only to decide when to stop
        X_fit, y_fit, X_hold, y_hold = X[~hold], y[~hold], X[hold], y[hold]

        coords = y_fit[["LONGITUDE", "LATITUDE"]].to_numpy(dtype=float)
        self.coord_mean_ = coords.mean(axis=0)  # standardization learnt only from the training part
        self.coord_std_ = coords.std(axis=0)
        Xt = self._tensor(X_fit)
        bt = torch.as_tensor(y_fit["BUILDINGID"].to_numpy(), dtype=torch.long, device=self.device)
        ft = torch.as_tensor(y_fit["FLOOR"].to_numpy(), dtype=torch.long, device=self.device)
        ct = torch.as_tensor((coords - self.coord_mean_) / self.coord_std_, dtype=torch.float32, device=self.device)

        self.net_ = ThreeHeadNet(X.shape[1], self.hidden_layers, self.dropout).to(self.device)
        init_weights(self.net_, self.init)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.learning_rate)
        ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()  # loss of the classes and of the coordinates

        best_err, best_state, wait = np.inf, None, 0
        self.history_ = []  # held-out mean EvAAL error after each epoch (for the training curves)
        for epoch in range(self.max_epochs):
            self.net_.train()  # dropout on
            order = torch.as_tensor(rng.permutation(len(Xt)), device=self.device)  # new batch order every epoch
            for start in range(0, len(Xt), self.batch_size):
                i = order[start:start + self.batch_size]
                out_b, out_f, out_c = self.net_(Xt[i])
                loss = ce(out_b, bt[i]) + ce(out_f, ft[i]) + mse(out_c, ct[i])  # the three losses count the same
                opt.zero_grad()
                loss.backward()  # gradient of every weight
                opt.step()  # one small step for every weight
            err = error_evaal(y_hold, self.predict(X_hold)).mean()
            self.history_.append(float(err))
            if err < best_err:  # new best epoch: keep a copy of the weights
                best_err, best_state, wait = err, copy.deepcopy(self.net_.state_dict()), 0
                self.best_epoch_ = epoch + 1
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)  # back to the best epoch
        return self

    def predict(self, X):
        """Predicts building, floor and coordinates for signals X"""
        self.net_.eval()  # dropout off
        with torch.no_grad():  # no gradients needed to predict
            out_b, out_f, out_c = self.net_(self._tensor(X))
        coords = out_c.cpu().numpy().astype(float) * self.coord_std_ + self.coord_mean_  # back to meters, in float64
        return pd.DataFrame({"BUILDINGID": out_b.argmax(dim=1).cpu().numpy(),  # class with the highest score
                             "FLOOR": out_f.argmax(dim=1).cpu().numpy(),
                             "LONGITUDE": coords[:, 0],
                             "LATITUDE": coords[:, 1]})  # same format as PositioningModel and KNNPositioning

    def _tensor(self, X):
        """Signals as a float32 tensor on the device, scaled to 0-1"""
        return torch.as_tensor(np.asarray(X, dtype=np.float32) / SIGNAL_SCALE, device=self.device)

    def _holdout(self, y, rng):
        """Marks the fingerprints kept apart for early stopping"""
        if self.holdout == "points":  # a share of whole reference points, with all their fingerprints
            rp = reference_point_ids(y)
            points = np.unique(rp)
            chosen = rng.choice(points, size=round(self.holdout_frac * len(points)), replace=False)
            return np.isin(rp, chosen)
        if self.holdout == "phone":  # one whole phone with 5-15% of the fingerprints (needs a PHONEID column in y)
            phones = y["PHONEID"].to_numpy()
            values, counts = np.unique(phones, return_counts=True)
            share = counts / len(phones)
            candidates = values[(share >= 0.05) & (share <= 0.15)]
            if len(candidates) == 0:
                candidates = values[[np.argmin(np.abs(share - 0.10))]]  # the closest to 10%
            return phones == rng.choice(candidates)
        raise ValueError(f"unknown holdout: {self.holdout}")
