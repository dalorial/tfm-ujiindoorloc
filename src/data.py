"""Load and clean the UJIIndoorLoc dataset"""

from pathlib import Path
import pandas as pd
import numpy as np

NOT_DETECTED = 100 # value in UJIIndoor when WAP is not detected
TARGET_COLS = ["BUILDINGID", "FLOOR", "LONGITUDE", "LATITUDE"] # what models must predict
RP_COLS = ["BUILDINGID", "FLOOR", "LONGITUDE", "LATITUDE"] # a reference point = building + floor + coordinates

def load_uji(data_dir):
    """Read training and validation CSV files"""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "trainingData.csv")
    val = pd.read_csv (data_dir / "validationData.csv")
    return train, val 

def wap_columns(df):
    """Returns the 520 signal column names"""
    return [c for c in df.columns if c.startswith("WAP")]

def remove_empty(df):
    """Drops fingerprints where no WAP was detected (returns UJI 1 from training set)"""
    waps = wap_columns(df)
    empty = (df[waps] == NOT_DETECTED).all(axis=1)
    return df[~empty].reset_index(drop=True)

def reference_point_ids(df):
    """Number the reference points: fingerprints taken at same point share the same ID"""
    return df.groupby(RP_COLS).ngroup().to_numpy()

def to_positive(df):
    """Signals as positive numbers: not detected = 0, weakest signal (-104 dBm) = 1, strongest (0 dBm) = 105""" 
    X = df[wap_columns(df)].to_numpy()
    return np.where( X == NOT_DETECTED, 0, X + 105)

def to_exponential(df, alpha=24):
    """Exponential representation (Torres-Sospedra et al., 2015): not detected = exp(-105/alpha) = 0.0126, strongest (0 dBm) = 1"""
    X = to_positive(df)
    return np.exp(X / alpha) / np.exp(105 / alpha)

def to_powed(df, beta=np.e):
    """Powed representation (Torres-Sospedra et al., 2015): not detected = 0, strongest (0 dBm) = 1"""
    X = to_positive(df)
    return X ** beta / 105 ** beta

def to_max_diff(df):
    """Alternative representation: difference of every value to the strongest WAP of its fingerprint.
    Strongest WAP = 0; not detected (-105 dBm) = maximum + 105"""
    X = to_positive(df)
    return X.max(axis=1, keepdims=True) - X

def to_max_relative(df):
    """Same differences as to_max_diff for detected WAPs, but strongest = 105 and not detected = 0 (positive scale)"""
    X = to_positive(df)
    return np.where(X == 0, 0, X + 105 - X.max(axis=1, keepdims=True))