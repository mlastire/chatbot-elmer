from pathlib import Path
from functools import lru_cache
import joblib

RUTA_MODELO = Path(__file__).resolve().parents[1] / 'modelos' / 'modelo_intenciones.pkl'

class ClasificadorIntenciones:
    def __init__(self, umbral=0.50):
        self.umbral = umbral
        contenido = joblib.load(RUTA_MODELO)
        self.modelo = contenido['modelo']
        self.nombre = contenido['nombre']
        self.clases = contenido['clases']
        self.version = contenido['version']
        if not hasattr(self.modelo, 'predict_proba'):
            raise TypeError('El modelo no admite predict_proba')

    def predecir(self, mensaje, umbral=None):
        umbral = self.umbral if umbral is None else float(umbral)
        if not 0 <= umbral <= 1:
            raise ValueError('Umbral fuera de rango')
        p = self.modelo.predict_proba([mensaje])[0]
        i = p.argmax()
        confianza = float(p[i])
        original = str(self.modelo.classes_[i])
        aceptado = confianza >= umbral
        return dict(intencion=original if aceptado else 'desconocida',
                    intencion_original=original, confianza=confianza,
                    aceptado=aceptado, umbral=umbral, metodo='ML')

    def obtener_probabilidades(self, mensaje):
        return dict(zip(self.modelo.classes_, map(float, self.modelo.predict_proba([mensaje])[0])))

@lru_cache(maxsize=1)
def obtener_clasificador():
    return ClasificadorIntenciones()

def clasificar_intencion(mensaje):
    r = obtener_clasificador().predecir(mensaje, umbral=0)
    return r['intencion_original'], r['confianza']
