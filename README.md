# Iris Classifier API

API REST che espone un classificatore Machine Learning (Random Forest) addestrato sul dataset Iris, containerizzata con Docker.

## Struttura del progetto
- `train.py` — allena il modello e salva `model.joblib`
- `app.py` — API FastAPI con gli endpoint
- `Dockerfile` — costruisce l'immagine dell'applicazione
- `compose.yaml` — avvia il servizio con Docker Compose
- `requirements.txt` — dipendenze Python

## Endpoint disponibili
- `GET /` → stato del servizio
- `POST /predict` → riceve 4 misure (sepal_length, sepal_width, petal_length, petal_width) e restituisce la classe prevista (setosa, versicolor, virginica)

## Come eseguire (con Docker Compose — consigliato)

```bash
docker compose up --build
```

L'API sarà disponibile su `http://localhost:8000`.

Per fermare:
```bash
docker compose down
```

## Come eseguire (con Docker, senza Compose)

```bash
docker build -t iris-api:1.0 .
docker run -d -p 8000:8000 --name iris-container iris-api:1.0
```

## Come testare

**Stato del servizio:**
```bash
curl http://localhost:8000/
```

**Previsione:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

Risposta attesa:
```json
{
  "classe_prevista": "setosa",
  "indice_classe": 0,
  "probabilita": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}
}
```