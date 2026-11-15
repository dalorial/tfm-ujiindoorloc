"""Evaluation metrics for indoor positioning"""

import numpy as np

FLOOR_PENALTY = 4 # meters added per floor of difference (EvAAL-ETRI 2015)
BUILDING_PENALTY = 50  # meters added when building is wrong (EvAAL-ETRI 2015)

def error_2d(y_true, y_pred):
    """Horizontal distance in meters measured between true and predicted position"""
    dx = y_true["LONGITUDE"].to_numpy() - y_pred["LONGITUDE"].to_numpy() # difference in x 
    dy = y_true["LATITUDE"].to_numpy() - y_pred["LATITUDE"].to_numpy() # difference in y 
    return np.sqrt(dx**2 + dy**2) # Euclidean distance from Pythagoras

def error_evaal(y_true, y_pred):
    """EvAAL-ETRI 2015 error penalty is 2D error plus 4m per floor of difference and plus 50m if building is incorrect"""
    floor_diff = np.abs(y_true["FLOOR"].to_numpy() - y_pred["FLOOR"].to_numpy()) # number of floor difference
    wrong_building = y_true["BUILDINGID"].to_numpy() != y_pred["BUILDINGID"].to_numpy() # True when building is wrong
    return error_2d(y_true, y_pred) + floor_diff * FLOOR_PENALTY + wrong_building * BUILDING_PENALTY

def summary(y_true, y_pred):
    """Metrics of model in a dictionary"""
    building_ok = y_true["BUILDINGID"].to_numpy() == y_pred["BUILDINGID"].to_numpy()
    floor_ok = y_true["FLOOR"].to_numpy() == y_pred["FLOOR"].to_numpy()
    both_ok = building_ok & floor_ok
    e2d = error_2d(y_true, y_pred)
    evaal = error_evaal(y_true, y_pred)
    return {
        "building_hit": 100 * building_ok.mean(), # % of fingerprints with correct building
        "floor_hit": 100 * both_ok.mean(), # % of fingerprints with correct building and floor
        "error_2d_mean": e2d[both_ok].mean(), # mean 2D error when building and floor are correct
        "error_2d_p75": np.percentile(e2d[both_ok], 75), # 75th percentile of 2D error
        "error_evaal_mean": evaal.mean(), # mean EvAAL error over all fingerprints
        "error_evaal_p75": np.percentile(evaal, 75) # 75th percentile of EvAAL error
    }