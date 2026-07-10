# Dockerfile

# 1. Immagine base leggera con Python 3.11
FROM python:3.11-slim

# 2. Cartella di lavoro dentro il container
WORKDIR /app

# 3. Copia SOLO requirements.txt prima (per sfruttare la cache di Docker)
COPY requirements.txt .

# 4. Installa le dipendenze
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copia il resto del codice dell'applicazione
COPY train.py .
COPY app.py .

# 6. Allena il modello durante la build (crea model.joblib)
RUN python train.py

# 7. Espone la porta su cui girerà l'API
EXPOSE 8000

# 8. Comando di avvio del container
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]