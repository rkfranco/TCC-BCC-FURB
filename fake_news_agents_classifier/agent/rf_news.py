import os

import pandas as pd
from joblib import load


class RFMetadataAnalyzer:
    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'rf', 'modelo_rf_noticias.joblib')
        self.model = load(model_path)

    def analyze(self, features: dict) -> float:
        features_df = pd.DataFrame([features])
        probas = self.model.predict_proba(features_df)
        return probas[0][1]  # Probabilidade de ser classe "1" (notícia verdadeira)
