from pathlib import Path
import unicodedata

import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import GridSearchCV
from sklearn.base import clone
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate
)
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, make_scorer, precision_score, recall_score
)



ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'datos' / 'entrenamiento' / 'intenciones.csv'
MODELO = ROOT / 'modelos' / 'modelo_intenciones.pkl'
REPORTE = ROOT / 'modelos' / 'comparacion_intenciones.csv'


def normalizar(texto):
    texto = unicodedata.normalize('NFD', str(texto).strip().lower())
    return ' '.join(''.join(c for c in texto
                            if unicodedata.category(c) != 'Mn').split())


def cargar_datos():

    import pandas as pd
    from pathlib import Path

    # Ruta absoluta del dataset
    archivo = (
        Path(__file__).resolve().parent.parent
        / "datos"
        / "intenciones.csv"
    )

    # Validar existencia del archivo
    if not archivo.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset: {archivo}"
        )

    # Cargar CSV detectando el separador
    try:
        df = pd.read_csv(
            archivo,
            encoding="utf-8-sig",
            sep=None,
            engine="python"
        )

    except UnicodeDecodeError:
        df = pd.read_csv(
            archivo,
            encoding="cp1252",
            sep=None,
            engine="python"
        )

    # Normalizar nombres de columnas
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    print("\nColumnas encontradas:")
    print(df.columns.tolist())

    # Validar columnas requeridas
    requeridas = {"mensaje", "intencion"}

    if not requeridas.issubset(df.columns):
        raise ValueError(
            f"Se requieren las columnas mensaje e intencion. "
            f"Columnas encontradas: {df.columns.tolist()}"
        )

    print("\nRegistros originales:", len(df))

    # Eliminar valores nulos
    df = df.dropna(
        subset=["mensaje", "intencion"]
    ).copy()

    # Limpiar contenido
    df["mensaje"] = (
        df["mensaje"]
        .astype(str)
        .str.strip()
    )

    df["intencion"] = (
        df["intencion"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Normalizar mensajes
    df["normalizado"] = df["mensaje"].map(normalizar)

    # Eliminar registros inválidos
    invalidos = {"", "nan", "none", "null", "<na>"}

    df = df[
        ~df["normalizado"].isin(invalidos)
        & ~df["intencion"].isin(invalidos)
    ].copy()

    # Detectar mensajes con etiquetas contradictorias
    conflictos = (
        df.groupby("normalizado")["intencion"]
        .nunique()
    )

    conflictos = conflictos[conflictos > 1]

    if not conflictos.empty:

        print("\nMensajes con intenciones contradictorias:")

        print(
            df[df["normalizado"].isin(conflictos.index)]
            [["mensaje", "intencion"]]
        )

        raise ValueError(
            "Existen mensajes iguales con etiquetas diferentes."
        )

    # Eliminar mensajes duplicados
    df = df.drop_duplicates(
        subset=["normalizado"]
    ).copy()

    # Distribución de clases
    conteo = df["intencion"].value_counts()

    print("\nRegistros después de limpieza:", len(df))

    print("\nDistribución del dataset:")
    print(conteo)

    # Validar cantidad de ejemplos
    if len(conteo) < 2 or conteo.min() < 10:
        raise ValueError(
            "Se requieren al menos dos clases "
            "y 10 mensajes distintos por clase."
        )

    return df.reset_index(drop=True)


def construir_modelos():
    algoritmos = {
        'Naive Bayes': MultinomialNB(alpha=0.5),
        'Regresion Logistica': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42),
        'LinearSVC': LinearSVC(C=1.0, class_weight='balanced', random_state=42)
    }
    modelos = {}
    for nombre, algoritmo in algoritmos.items():
        caracteristicas = FeatureUnion([
            ('palabras', TfidfVectorizer(
                analyzer='word', lowercase=True, strip_accents='unicode',
                ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b',
                sublinear_tf=True, max_features=10000)),
            ('caracteres', TfidfVectorizer(
                analyzer='char_wb', lowercase=True, strip_accents='unicode',
                ngram_range=(2, 5), sublinear_tf=True, max_features=20000))
        ])
        modelos[nombre] = Pipeline([
            ('tfidf', caracteristicas), ('clasificador', algoritmo)
        ])
    return modelos


def optimizar_modelo(modelo, X_train, y_train):

    parametros = {

        "clasificador__C": [
            0.1,
            0.5,
            1.0,
            2.0,
            5.0,
            10.0
        ],

        "tfidf__transformer_weights": [

            {"palabras": 1.0, "caracteres": 0.5},

            {"palabras": 1.0, "caracteres": 1.0},

            {"palabras": 0.5, "caracteres": 1.0},

            {"palabras": 1.0, "caracteres": 2.0}

        ]

    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    busqueda = GridSearchCV(

        estimator=modelo,

        param_grid=parametros,

        scoring="f1_macro",

        cv=cv,

        n_jobs=-1,

        refit=True,

        error_score="raise"

    )

    busqueda.fit(X_train, y_train)

    print("\n===== OPTIMIZACIÓN =====")

    print("Mejores parámetros:")

    print(busqueda.best_params_)

    print(
        f"Mejor F1 macro: "
        f"{busqueda.best_score_:.2%}"
    )

    return busqueda.best_estimator_

def evaluar_umbrales(modelo, X, y):

    import numpy as np
    import pandas as pd

    probabilidades = modelo.predict_proba(X)

    confianza = probabilidades.max(axis=1)

    indices = probabilidades.argmax(axis=1)

    predicciones = modelo.classes_[indices]

    y_real = np.asarray(y)

    correctos = predicciones == y_real

    resultados = []

    umbrales = [
        0.00,
        0.20,
        0.30,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.70,
        0.80
    ]

    for umbral in umbrales:

        aceptados = confianza >= umbral

        total_aceptados = aceptados.sum()

        aciertos = (aceptados & correctos).sum()

        errores = (aceptados & ~correctos).sum()

        rechazados = (~aceptados).sum()

        correctos_rechazados = (
            ~aceptados & correctos
        ).sum()

        accuracy = (
            aciertos / total_aceptados
            if total_aceptados > 0
            else np.nan
        )

        resultados.append({
            "Umbral": umbral,
            "Aceptados": total_aceptados,
            "Rechazados": rechazados,
            "Aciertos": aciertos,
            "Errores": errores,
            "Correctos_rechazados": correctos_rechazados,
            "Cobertura": aceptados.mean(),
            "Accuracy_aceptados": accuracy
        })

    tabla = pd.DataFrame(resultados)

    print("\n===== EVALUACIÓN DE UMBRALES =====")

    print(tabla.round(4).to_string(index=False))

    return tabla

def entrenar():
    df = cargar_datos()
    X_train, X_test, y_train, y_test = train_test_split(
        df['mensaje'].tolist(), df['intencion'].tolist(),
        test_size=0.20, random_state=42, stratify=df['intencion'].tolist()
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metricas = {
        'accuracy': 'accuracy',
        'precision': make_scorer(precision_score, average='macro', zero_division=0),
        'recall': make_scorer(recall_score, average='macro', zero_division=0),
        'f1': make_scorer(f1_score, average='macro', zero_division=0)
    }
    modelos = construir_modelos()
    resultados = []
    for nombre, modelo in modelos.items():
        print(f'\nEvaluando: {nombre}', flush=True)
        scores = cross_validate(modelo, X_train, y_train, cv=cv,
                                scoring=metricas, error_score='raise')
        resultados.append({
            'Modelo': nombre,
            'Accuracy': scores['test_accuracy'].mean(),
            'Precision': scores['test_precision'].mean(),
            'Recall': scores['test_recall'].mean(),
            'F1-score': scores['test_f1'].mean(),
            'F1_std': scores['test_f1'].std()
        })
    comparacion = pd.DataFrame(resultados).sort_values('F1-score', ascending=False)
    print('\n===== COMPARACIÓN DE MODELOS =====')
    print(comparacion.to_string(index=False))
    mejor_nombre = comparacion.iloc[0]['Modelo']
    print('\nMejor modelo:', mejor_nombre)

    # Entrenar modelo original
    modelo_original = clone(modelos[mejor_nombre])

    modelo_original.fit(X_train, y_train)

# Optimizar hiperparámetros
    modelo_optimizado = optimizar_modelo(
    clone(modelos[mejor_nombre]),
    X_train,
    y_train
)
    mejor_modelo = CalibratedClassifierCV(
        estimator=clone(modelos[mejor_nombre]), method='sigmoid', cv=3).fit(X_train, y_train)
    
    print('\n===== DIAGNÓSTICO TF-IDF =====')
    union = modelo_original.named_steps['tfidf']
    ramas = dict(union.transformer_list)
    mensajes_prueba = ['adios', 'nos vemos', 'bye', 'costo del lote', 'quiero reservar dia']
    for mensaje in mensajes_prueba:
        palabras = ramas['palabras'].transform([mensaje]).nnz
        caracteres = ramas['caracteres'].transform([mensaje]).nnz
        print(f'{mensaje} | Palabras: {palabras} | Caracteres: {caracteres} | Total: {palabras + caracteres}')

    pred_original = modelo_original.predict(X_test)
    pred_calibrado = mejor_modelo.predict(X_test)
    clases = mejor_modelo.classes_.tolist()
    comparacion_final = pd.DataFrame([
        {'Modelo': f'{mejor_nombre} {version}',
         'Accuracy': accuracy_score(y_test, pred),
         'F1-score': f1_score(y_test, pred, labels=clases, average='macro', zero_division=0)}
        for version, pred in [('original', pred_original), ('calibrado', pred_calibrado)]
    ])
    print('\n===== EFECTO DE LA CALIBRACIÓN =====')
    print(comparacion_final.to_string(index=False))

    detalle = pd.DataFrame({
        'mensaje': X_test, 'intencion_real': y_test,
        'prediccion_original': pred_original,
        'intencion_predicha': pred_calibrado,
        'confianza': mejor_modelo.predict_proba(X_test).max(axis=1),
        'caracteristicas_original': union.transform(X_test).getnnz(axis=1)
    })
    detalle['correcto'] = detalle['intencion_real'] == detalle['intencion_predicha']
    print('\n===== MENSAJES INCORRECTOS =====')
    print(detalle.loc[~detalle['correcto']].to_string(index=False))
    print('\n===== EVALUACIÓN FINAL =====')
    print('Accuracy:', accuracy_score(y_test, pred_calibrado))
    print('F1 macro:', f1_score(y_test, pred_calibrado, labels=clases, average='macro', zero_division=0))
    print('\nReporte de clasificación:')
    print(classification_report(y_test, pred_calibrado, labels=clases, zero_division=0))
    print('\nMatriz de confusión (orden de clases):', clases)
    print(confusion_matrix(y_test, pred_calibrado, labels=clases))

    MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'nombre': mejor_nombre, 'modelo': mejor_modelo,
                 'clases': clases, 'version': 'V3'}, MODELO)
    joblib.dump(modelo_original, MODELO.parent / 'modelo_intenciones_original.pkl')
    comparacion.to_csv(REPORTE, index=False, encoding='utf-8-sig')
    comparacion_final.to_csv(MODELO.parent / 'efecto_calibracion.csv', index=False, encoding='utf-8-sig')
    detalle.to_csv(MODELO.parent / 'detalle_prueba_intenciones.csv', index=False, encoding='utf-8-sig')
    print('\nModelo guardado:', MODELO)
    print('Comparación guardada:', REPORTE)
    
    


if __name__ == '__main__':
    entrenar()
