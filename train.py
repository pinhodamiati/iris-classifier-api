"""
train.py
Allena un classificatore sul dataset Iris e salva il modello addestrato.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

def main():
    # 1. Carica il dataset Iris (dati + etichette)
    dati = load_iris()
    X = dati.data      # 4 features: lunghezza/larghezza sepalo e petalo
    y = dati.target    # 3 classi: setosa, versicolor, virginica

    # 2. Divide in training e test set (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Allena il modello
    modello = RandomForestClassifier(n_estimators=100, random_state=42)
    modello.fit(X_train, y_train)

    # 4. Valuta rapidamente l'accuratezza
    previsioni = modello.predict(X_test)
    accuratezza = accuracy_score(y_test, previsioni)
    print(f"Accuratezza sul test set: {accuratezza:.2%}")

    # 5. Salva il modello addestrato su disco
    joblib.dump(modello, "model.joblib")
    print("Modello salvato in model.joblib")

if __name__ == "__main__":
    main()