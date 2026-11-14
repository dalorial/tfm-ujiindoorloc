"""Load and clean the UJIIndoorLoc dataset"""

from pathlib import Path
import pandas as pd

NOT_DETECTED = 100 # value in UJIIndoor when WAP is not detected
TARGET_COLS = ["BUILDINGID", "FLOOR", "LONGITUDE", "LATITUDE"] # what models must predict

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