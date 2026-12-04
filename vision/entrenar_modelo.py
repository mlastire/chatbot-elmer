"""
Entrenamiento inicial por transferencia de aprendizaje (MobileNetV2).

Organiza las imágenes así:
dataset_vehiculos/
    automovil/
    camioneta/
    motocicleta/

Incluye imágenes variadas: frente, lateral, parte trasera, exteriores,
interiores de estacionamiento, distintos colores, fondos y condiciones de luz.
No uses fotos de un solo vehículo repetidas.
"""
from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset_vehiculos"
MODEL_DIR = ROOT / "modelos"
IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42

def main():
    if not DATASET.exists():
        raise FileNotFoundError(f"No existe el directorio: {DATASET}")

    train = tf.keras.utils.image_dataset_from_directory(
        DATASET, validation_split=0.2, subset="training", seed=SEED,
        image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical"
    )
    val = tf.keras.utils.image_dataset_from_directory(
        DATASET, validation_split=0.2, subset="validation", seed=SEED,
        image_size=IMG_SIZE, batch_size=BATCH, label_mode="categorical"
    )

    class_names = train.class_names
    expected = ["automovil", "camioneta", "motocicleta"]
    if class_names != expected:
        raise ValueError(
            f"Las carpetas deben producir este orden: {expected}. "
            f"Orden detectado: {class_names}. Revisa los nombres."
        )

    autotune = tf.data.AUTOTUNE
    train = train.shuffle(500).prefetch(autotune)
    val = val.prefetch(autotune)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "vehiculos.keras", save_best_only=True
        )
    ]
    MODEL_DIR.mkdir(exist_ok=True)
    model.fit(train, validation_data=val, epochs=20, callbacks=callbacks)
    print("Modelo guardado en modelos/vehiculos.keras")
    print("Evalúa precisión, recall y matriz de confusión antes de usarlo en producción.")

if __name__ == "__main__":
    main()
