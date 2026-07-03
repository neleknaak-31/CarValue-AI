from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("models/autoscope_model.pkl")


class Predictor:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

    def predict(self, vehicle_data: dict):

        df = pd.DataFrame([vehicle_data])

        prediction = float(self.model.predict(df)[0])

        return prediction