
from pathlib import Path
import unicodedata

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.naive_bayes import MultinomialNB

from sklearn.linear_model import LogisticRegression

from sklearn.svm import LinearSVC

from sklearn.calibration import CalibratedClassifierCV

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)


ROOT = Path(__file__).resolve().parents[1]

DATASET = (
    ROOT / "datos" / "entrenamiento" / "intenciones.csv"
)

MODELO = ROOT / "modelos" / "modelo_intenciones.pkl"

REPORTE = (
    ROOT / "modelos" / "comparacion_intenciones.csv"
)


# =====================================================
# 1. NORMALIZACIÓN PARA DETECTAR DUPLICADOS
# =====================================================

def normalizar(texto):

    texto = str(texto).strip().lower()

    texto = unicodedata.normalize("NFD", texto)

    texto = "".join(
        c for c in texto
        if unicodedata.category(c) != "Mn"
    )

    return " ".join(texto.split())


# =====================================================
# 2. CARGAR Y SANITIZAR DATASET
# =====================================================

def cargar_datos():

    try:

        df = pd.read_csv(
            DATASET,
            encoding="utf-8-sig",
            sep=None,
            engine="python"
        )

    except UnicodeDecodeError:

        df = pd.read_csv(
            DATASET,
            encoding="cp1252",
            sep=None,
            engine="python"
        )

    df.columns = [
        normalizar(c)
        for c in df.columns
    ]

    if not {"mensaje", "intencion"}.issubset(df.columns):

        raise ValueError(
            "Se requieren las columnas mensaje e intencion."
        )

    df = df.dropna(
        subset=["mensaje", "intencion"]
    ).copy()

    df["mensaje"] = df["mensaje"].astype(str).str.strip()

    df["intencion"] = (
        df["intencion"].astype(str).str.strip().str.lower()
    )

    df["normalizado"] = df["mensaje"].map(normalizar)

    invalidos = {"", "nan", "none", "null", "<na>"}

    df = df[
        ~df["normalizado"].isin(invalidos)
        & ~df["intencion"].isin(invalidos)
    ].copy()

    conflictos = (
        df.groupby("normalizado")["intencion"]
        .nunique()
    )

    if (conflictos > 1).any():

        raise ValueError(
            "Existen mensajes iguales con etiquetas diferentes. "
            "Revisa el dataset."
        )

    df = df.drop_duplicates(
        subset=["normalizado"]
    )

    conteo = df["intencion"].value_counts()

    if len(conteo) < 2:

        raise ValueError(
            "Se necesitan al menos dos intenciones."
        )

    if conteo.min() < 10:

        raise ValueError(
            "Agrega al menos 10 mensajes distintos "
            "por cada intención."
        )

    print("\nDistribución del dataset:")

    print(conteo)

    return df


# =====================================================
# 3. CONSTRUIR MODELOS
# =====================================================

def construir_modelos():

    algoritmos = {

        "Naive Bayes": MultinomialNB(
            alpha=0.5
        ),

        "Regresion Logistica": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "LinearSVC": LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=42
        )
    }

    modelos = {}

    for nombre, algoritmo in algoritmos.items():

        modelos[nombre] = Pipeline([

            ("tfidf", TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                sublinear_tf=True,
                max_features=10000
            )),

            ("clasificador", algoritmo)

        ])

    return modelos


# =====================================================
# 4. ENTRENAMIENTO Y VALIDACIÓN
# =====================================================

def entrenar():

    df = cargar_datos()

    X = df["mensaje"].tolist()

    y = df["intencion"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y

    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    metricas = {

        "accuracy": "accuracy",

        "precision": "precision_macro",

        "recall": "recall_macro",

        "f1": "f1_macro"

    }

    modelos = construir_modelos()

    resultados = []

    for nombre, modelo in modelos.items():

        print(f"\nEvaluando: {nombre}")

        scores = cross_validate(

            modelo,

            X_train,

            y_train,

            cv=cv,

            scoring=metricas,

            error_score="raise"

        )

        resultados.append({

            "Modelo": nombre,

            "Accuracy": scores["test_accuracy"].mean(),

            "Precision": scores["test_precision"].mean(),

            "Recall": scores["test_recall"].mean(),

            "F1-score": scores["test_f1"].mean(),

            "F1_std": scores["test_f1"].std()

        })

    comparacion = pd.DataFrame(resultados)

    comparacion = comparacion.sort_values(

        "F1-score",

        ascending=False

    )

    print("\n===== COMPARACIÓN DE MODELOS =====")

    print(comparacion.to_string(index=False))

    # Seleccionar por validación cruzada,
    # sin utilizar el conjunto de prueba.

    mejor_nombre = comparacion.iloc[0]["Modelo"]

    print("\nMejor modelo:", mejor_nombre)

    # Calibración para obtener probabilidades

    mejor_modelo = CalibratedClassifierCV(

        estimator=modelos[mejor_nombre],

        method="sigmoid",

        cv=3

    )

    mejor_modelo.fit(X_train, y_train)

    # Comparación sin calibración y con calibración

    modelo_original = modelos[mejor_nombre]

    modelo_original.fit(X_train, y_train)

    pred_original = modelo_original.predict(X_test)

    pred_calibrado = mejor_modelo.predict(X_test)

    comparacion_final = pd.DataFrame([

    {
        "Modelo": "LinearSVC original",
        "Accuracy": accuracy_score(
            y_test, pred_original
        ),
        "F1-score": f1_score(
            y_test,
            pred_original,
            average="macro",
            zero_division=0
        )
    },

    {
        "Modelo": "LinearSVC calibrado",
        "Accuracy": accuracy_score(
            y_test, pred_calibrado
        ),
        "F1-score": f1_score(
            y_test,
            pred_calibrado,
            average="macro",
            zero_division=0
        )
    }

    ])

    print("\n===== EFECTO DE LA CALIBRACIÓN =====")

    print(comparacion_final.to_string(index=False))
    # Evaluación final con datos reservados

    predicciones = mejor_modelo.predict(X_test)
    
    detalle = pd.DataFrame({

        "mensaje": X_test,

        "intencion_real": y_test,

        "intencion_predicha": predicciones,

        "confianza": mejor_modelo.predict_proba(
            X_test
        ).max(axis=1)

    })

    detalle["correcto"] = (
        detalle["intencion_real"]
        == detalle["intencion_predicha"]
    )

    errores = detalle.loc[~detalle["correcto"]]

    print("\n===== MENSAJES INCORRECTOS =====")

    print(errores.to_string(index=False))

    detalle.to_csv(

        ROOT / "modelos" / "detalle_prueba_intenciones.csv",

        index=False,

        encoding="utf-8-sig"

)

    print("\n===== EVALUACIÓN FINAL =====")

    print("Accuracy:", accuracy_score(
        y_test, predicciones
    ))

    print("F1 macro:", f1_score(
        y_test,
        predicciones,
        average="macro",
        zero_division=0
    ))

    print("\nReporte de clasificación:")

    print(classification_report(
        y_test,
        predicciones,
        zero_division=0
    ))

    print("\nMatriz de confusión:")

    print(confusion_matrix(
        y_test,
        predicciones,
        labels=mejor_modelo.classes_
    ))

    MODELO.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump({

        "nombre": mejor_nombre,

        "modelo": mejor_modelo,

        "clases": mejor_modelo.classes_.tolist()

    }, MODELO)

    comparacion.to_csv(

        REPORTE,

        index=False,

        encoding="utf-8-sig"

    )

    print("\nModelo guardado:", MODELO)

    print("Comparación guardada:", REPORTE)


if __name__ == "__main__":

    entrenar()
