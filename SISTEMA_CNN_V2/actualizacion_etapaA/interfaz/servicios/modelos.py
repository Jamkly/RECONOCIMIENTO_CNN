from __future__ import annotations

from pathlib import Path
import numpy as np

from .datos import PATHS, PROJECT_ROOT, ProjectData


class ModelRuntime:
    """Carga diferida y reutilizable de los modelos Keras V3."""

    _models: dict[str, object] = {}

    @classmethod
    def _load(cls, name: str):
        if name in cls._models:
            return cls._models[name]

        path = PATHS["model_compact"] if name == "COMPACTA" else PATHS["model_deep"]
        if not path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo {name.lower()}: {path}"
            )

        # TensorFlow se importa únicamente cuando se solicita una predicción.
        import tensorflow as tf

        model = tf.keras.models.load_model(path, compile=False)
        cls._models[name] = model
        return model

    @classmethod
    def predict_both(cls, matrix: np.ndarray) -> dict:
        data = ProjectData()
        array = np.asarray(matrix, dtype=np.float32)

        if array.shape != (8, 8):
            raise ValueError("La matriz debe tener exactamente 8 filas y 8 columnas.")

        if not np.isin(array, [0, 1]).all():
            raise ValueError("La matriz solo puede contener valores 0 y 1.")

        batch = array.reshape(1, 8, 8, 1)
        results = {}

        for model_name in ("COMPACTA", "PROFUNDA"):
            model = cls._load(model_name)
            probabilities = model.predict(batch, verbose=0)[0]
            top_indices = np.argsort(probabilities)[-3:][::-1]

            top = []
            for class_id in top_indices:
                class_id = int(class_id)
                top.append({
                    "class_id": class_id,
                    "character": data.class_name(class_id),
                    "address": data.address(class_id),
                    "probability": float(probabilities[class_id]),
                })

            results[model_name] = top

        results["coinciden"] = (
            results["COMPACTA"][0]["class_id"]
            == results["PROFUNDA"][0]["class_id"]
        )
        return results
