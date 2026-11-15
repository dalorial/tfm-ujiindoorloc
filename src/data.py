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
