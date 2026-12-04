

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def calcular_metricas(y_real, y_pred):

    if len(y_real) == 0:
        raise ValueError("No existen muestras para evaluar.")

    etiquetas = sorted(set(y_real) | set(y_pred))

    return {
        "accuracy": accuracy_score(y_real, y_pred),

        "precision": precision_score(
            y_real, y_pred,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            y_real, y_pred,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            y_real, y_pred,
            average="macro",
            zero_division=0
        ),

        "matriz": confusion_matrix(
            y_real, y_pred,
            labels=etiquetas
        ),

        "etiquetas": etiquetas,

        "reporte": pd.DataFrame(
            classification_report(
                y_real,
                y_pred,
                labels=etiquetas,
                output_dict=True,
                zero_division=0
            )
        ).transpose(),

        "muestras": len(y_real)
    }


def graficar_matriz(resultado):

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.heatmap(
        resultado["matriz"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=resultado["etiquetas"],
        yticklabels=resultado["etiquetas"],
        ax=ax
    )

    ax.set_xlabel("Predicción")
    ax.set_ylabel("Categoría real")
    ax.set_title("Matriz de confusión")

    fig.tight_layout()

    return fig
