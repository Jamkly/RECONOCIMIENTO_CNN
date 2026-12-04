from __future__ import annotations

import numpy as np

from .datos import PATHS, ProjectData


class ModelRuntime:
    """Carga diferida de los tres modelos. Todos se usan solo para inferencia."""

    _models: dict[str, object] = {}
    _paths = {
        "COMPACTA": PATHS["model_compact"],
        "PROFUNDA": PATHS["model_deep"],
        "EMULADORA": PATHS["emulator_model"],
    }

    @classmethod
    def _load(cls, name: str):
        if name in cls._models:
            return cls._models[name]

        if name not in cls._paths:
            raise ValueError(f"Modelo no reconocido: {name}")

        path = cls._paths[name]
        if not path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo {name.lower()}: {path}"
            )

        # TensorFlow se importa únicamente al solicitar una inferencia.
        # compile=False evita recompilar el modelo y no altera sus pesos.
        import tensorflow as tf

        model = tf.keras.models.load_model(path, compile=False)
        if tuple(model.input_shape[1:]) != (8, 8, 1):
            raise ValueError(
                f"La entrada del modelo {name} no es 8×8×1: {model.input_shape}"
            )
        if int(model.output_shape[-1]) != 36:
            raise ValueError(
                f"El modelo {name} no tiene 36 salidas: {model.output_shape}"
            )

        cls._models[name] = model
        return model

    @classmethod
    def predict_all(cls, matrix: np.ndarray) -> dict:
        data = ProjectData()
        array = np.asarray(matrix, dtype=np.float32)

        if array.shape != (8, 8):
            raise ValueError("La matriz debe tener exactamente 8 filas y 8 columnas.")
        if not np.isin(array, [0, 1]).all():
            raise ValueError("La matriz solo puede contener valores 0 y 1.")

        if not data.emulator_mapping_valid:
            raise ValueError(
                "El mapa de clases de la emuladora no coincide con los 36 patrones "
                "originales. No se ejecutará una predicción con direcciones dudosas. "
                f"Verifica: {PATHS['emulator_mapping']}"
            )

        batch = array.reshape(1, 8, 8, 1)
        results: dict[str, list[dict]] = {}

        for model_name in ("COMPACTA", "PROFUNDA", "EMULADORA"):
            model = cls._load(model_name)
            probabilities = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float64)

            if probabilities.shape != (36,) or not np.isfinite(probabilities).all():
                raise ValueError(
                    f"El modelo {model_name} devolvió una salida inválida."
                )

            top_indices = np.argsort(probabilities)[-3:][::-1]
            top = []
            for class_id in top_indices:
                class_id = int(class_id)
                if model_name == "EMULADORA":
                    character = data.emulator_class_name(class_id)
                    address = data.emulator_address(class_id)
                else:
                    character = data.class_name(class_id)
                    address = data.address(class_id)

                if address < 0:
                    raise ValueError(
                        f"No existe dirección EPROM para la clase {class_id} del modelo {model_name}."
                    )

                top.append({
                    "class_id": class_id,
                    "character": character,
                    "address": address,
                    "probability": float(probabilities[class_id]),
                })
            results[model_name] = top

        predicted = [results[name][0]["class_id"] for name in ("COMPACTA", "PROFUNDA", "EMULADORA")]
        results["coinciden"] = predicted[0] == predicted[1]
        results["coinciden_todas"] = len(set(predicted)) == 1
        return results
