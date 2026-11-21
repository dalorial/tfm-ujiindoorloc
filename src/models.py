"""Positioning models where building, floor and coordinates are predicted together"""

import pandas as pd
from sklearn.base import BaseEstimator

class PositioningModel(BaseEstimator):
    """Wraps three scikit-learn models: one for building one for floor and one for the coordinates"""

    def __init__(self, building_model, floor_model, coords_model):
        self.building_model = building_model # classifier for BUILDINGID
        self.floor_model = floor_model # classifier for FLOOR
        self.coords_model = coords_model # regresor for LONGTITUDE and LATITUDE

    def fit(self, X, y):
        """Train three models on signals X and answers Y"""
        self.building_model.fit(X, y["BUILDINGID"]) # learns building
        self.floor_model.fit(X, y["FLOOR"]) # learns floor
        self.coords_model.fit(X, y[["LONGITUDE", "LATITUDE"]]) # learns both coordinates
        return self

    def predict(self, X):
        """Predict building floor and coordinates for signals X"""
        coords = self.coords_model.predict(X)
        return pd.DataFrame({
            "BUILDINGID": self.building_model.predict(X),
            "FLOOR": self.floor_model.predict(X),
            "LONGITUDE": coords[:,0],
            "LATITUDE": coords[:,1]
        })