

import pandas as pd
import joblib

from pathlib import Path
from sklearn.base import clone

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


class AnalizadorSentimientos:

    def __init__(self):

        self.modelo = Pipeline([
            ("tfidf", TfidfVectorizer(
                strip_accents="unicode",
                lowercase=True,
                ngram_range=(1, 2),
                min_df=1,
                max_features=5000,
                sublinear_tf=True
            )),
            ("svm", LinearSVC(
                C=1.0,
                class_weight="balanced",
                random_state=42
            ))
        ])

        self.entrenado = False

    def cargar_datos(self, archivo):

        df = pd.read_csv(
            archivo,
            encoding="cp1252",
            sep=","
        )

        df = df.dropna(
            subset=["mensaje", "sentimiento"]
        )

        df["mensaje"] = df["mensaje"].astype(str).str.strip()
        df["sentimiento"] = (
            df["sentimiento"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

        df = df[df["mensaje"] != ""]

        if df.empty:
            raise ValueError("No hay datos válidos para entrenar.")

        return df

    def entrenar(self, archivo="datos_sentimientos.csv"):

        df = self.cargar_datos(archivo)

        X = df["mensaje"]
        y = df["sentimiento"]

        if y.nunique() < 2:
            raise ValueError(
                "Se requieren al menos dos categorías."
            )

        if y.value_counts().min() < 2:
            raise ValueError(
                "Cada categoría necesita al menos dos ejemplos."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        self.modelo.fit(X_train, y_train)

        self.entrenado = True

        predicciones = self.modelo.predict(X_test)

        self.mostrar_metricas(y_test, predicciones)

    def evaluar(self, archivo_csv="datos_sentimientos.csv"):

        df = pd.read_csv(archivo_csv, encoding="cp1252")

        df = df.dropna(subset=["mensaje", "sentimiento"])

        X = df["mensaje"].astype(str)
        y = df["sentimiento"].astype(str).str.lower().str.strip()

        print("\nTOTAL DE REGISTROS:", len(df))
        print("\nDISTRIBUCIÓN DE SENTIMIENTOS:")
        print(y.value_counts())

        if y.nunique() < 2:
            raise ValueError("Se necesitan al menos dos categorías.")

        if y.value_counts().min() < 2:
            raise ValueError(
                "Cada categoría necesita al menos dos registros."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        # Crear una copia independiente del pipeline
        modelo_prueba = clone(self.modelo)

        # Entrenar exclusivamente con los datos de entrenamiento
        modelo_prueba.fit(X_train, y_train)

        # Predecir datos que el modelo no ha visto
        predicciones = modelo_prueba.predict(X_test)

        print("\n" + "=" * 50)
        print("EVALUACIÓN DEL MODELO SVM")
        print("=" * 50)

        print("\nACCURACY:")
        print(accuracy_score(y_test, predicciones))

        print("\nREPORTE DE CLASIFICACIÓN:")
        print(
            classification_report(
                y_test,
                predicciones,
                labels=["negativo", "neutral", "positivo"],
                zero_division=0
            )
        )

        print("\nMATRIZ DE CONFUSIÓN:")
        print(
            confusion_matrix(
                y_test,
                predicciones,
                labels=["negativo", "neutral", "positivo"]
            )
        )
        
    def mostrar_metricas(self, reales, predicciones):

        print("\n" + "=" * 50)
        print("       EVALUACIÓN DEL MODELO SVM")
        print("=" * 50)

        print("\nCantidad de registros:", len(reales))

        print("\nAccuracy:")
        print(f"{accuracy_score(reales, predicciones):.2%}")

        print("\nReporte de clasificación:")

        print(
            classification_report(
                reales,
                predicciones,
                zero_division=0
            )
        )

        etiquetas = ["negativo", "neutral", "positivo"]

        print("\nMatriz de confusión:")

        print(
            confusion_matrix(
                reales,
                predicciones,
                labels=etiquetas
            )
        )

    def analizar(self, mensaje):

        if not self.entrenado:
            raise RuntimeError(
                "Modelo de sentimientos no entrenado."
            )

        return self.modelo.predict([mensaje])[0]

    def guardar(self, archivo="modelo_sentimientos.pkl"):

        joblib.dump(self.modelo, archivo)

        print(f"Modelo guardado en: {archivo}")

    def cargar(self, archivo="modelo_sentimientos.pkl"):

        self.modelo = joblib.load(archivo)
        self.entrenado = True

        print(f"Modelo cargado desde: {archivo}")
