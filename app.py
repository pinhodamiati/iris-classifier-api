"""
app.py
API FastAPI che carica il modello Iris e restituisce previsioni.
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

# Carica il modello una sola volta, all'avvio dell'app
modello = joblib.load("model.joblib")

# Mappa numero classe -> nome specie (ordine del dataset Iris di scikit-learn)
NOMI_CLASSI = ["setosa", "versicolor", "virginica"]

app = FastAPI(title="Iris Classifier API")


class IrisFeatures(BaseModel):
    """Corpo della richiesta POST /predict: 4 misure del fiore."""
    sepal_length: float = Field(..., description="Lunghezza sepalo (cm)")
    sepal_width: float = Field(..., description="Larghezza sepalo (cm)")
    petal_length: float = Field(..., description="Lunghezza petalo (cm)")
    petal_width: float = Field(..., description="Larghezza petalo (cm)")


@app.get("/")
def stato():
    """Endpoint di stato: conferma che il servizio è attivo."""
    return {"stato": "ok", "servizio": "Iris Classifier API"}


@app.post("/predict")
def predict(features: IrisFeatures):
    """Riceve 4 numeri e restituisce la classe prevista dal modello."""
    dati_input = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]])

    previsione = modello.predict(dati_input)[0]
    probabilita = modello.predict_proba(dati_input)[0]

    return {
        "classe_prevista": NOMI_CLASSI[previsione],
        "indice_classe": int(previsione),
        "probabilita": {
            NOMI_CLASSI[i]: round(float(p), 4) for i, p in enumerate(probabilita)
        }
    }