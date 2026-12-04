from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Todas las rutas son de lectura. La interfaz no crea ni sobrescribe estos archivos.
PATHS = {
    "patterns": PROJECT_ROOT / "memoria" / "patrones.json",
    "dataset": PROJECT_ROOT / "datos" / "reconocimiento" / "v3" / "dataset_reconocimiento_v3.npz",
    "metadata": PROJECT_ROOT / "datos" / "reconocimiento" / "v3" / "metadatos_dataset_v3.json",
    "training": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa8" / "resumen_entrenamiento_v3.json",
    "evaluation": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa9" / "evaluacion_final_v3.json",
    "robustness": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa10_robustez_final" / "resumen_robustez_final.json",
    "curve_compact": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa8" / "curvas_compacta_v3.png",
    "curve_deep": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa8" / "curvas_profunda_v3.png",
    "confusion_compact": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa9" / "matriz_confusion_compacta.png",
    "confusion_deep": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa9" / "matriz_confusion_profunda.png",
    "model_compact": PROJECT_ROOT / "modelos" / "v3" / "cnn_compacta_v3.keras",
    "model_deep": PROJECT_ROOT / "modelos" / "v3" / "cnn_profunda_v3.keras",
    "class_compact": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa9" / "metricas_clase_compacta.csv",
    "class_deep": PROJECT_ROOT / "resultados" / "reconocimiento" / "v3" / "etapa9" / "metricas_clase_profunda.csv",
}


def read_json(path: Path, default: Any = None) -> Any:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        pass
    return default if default is not None else {}


def read_csv(path: Path) -> list[dict[str, str]]:
    try:
        if path.exists():
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))
    except OSError:
        pass
    return []


class ProjectData:
    """Acceso de solo lectura a los datos, modelos y resultados del proyecto."""

    def __init__(self) -> None:
        self.patterns_data = read_json(PATHS["patterns"], {})
        self.metadata = read_json(PATHS["metadata"], {})
        self.training = read_json(PATHS["training"], {})
        self.evaluation = read_json(PATHS["evaluation"], {})
        self.robustness = read_json(PATHS["robustness"], {})
        self._dataset_cache: dict[str, Any] | None = None

        self.patterns = self.patterns_data.get("patrones", [])
        self.classes = sorted(
            self.patterns,
            key=lambda item: int(item.get("etiqueta", 0))
        )
        self.class_by_id = {
            int(item["etiqueta"]): item for item in self.classes
        }
        self.class_by_char = {
            str(item["caracter"]): item for item in self.classes
        }

    def exists(self, key: str) -> bool:
        return PATHS.get(key, Path("__missing__")).exists()

    def project_status(self) -> dict[str, bool]:
        required = (
            "patterns", "dataset", "metadata", "training", "evaluation",
            "robustness", "model_compact", "model_deep",
            "curve_compact", "curve_deep", "confusion_compact", "confusion_deep"
        )
        return {key: self.exists(key) for key in required}

    def class_name(self, class_id: int) -> str:
        item = self.class_by_id.get(int(class_id), {})
        return str(item.get("caracter", f"Clase {class_id}"))

    def address(self, class_id: int) -> int:
        item = self.class_by_id.get(int(class_id), {})
        return int(item.get("direccion_real", 0))

    def class_metrics(self, model: str) -> list[dict[str, str]]:
        key = "class_compact" if model.lower() == "compacta" else "class_deep"
        return read_csv(PATHS[key])

    def load_dataset(self) -> dict[str, Any] | None:
        """Carga el NPZ una sola vez y devuelve copias de solo lectura lógica.

        No guarda, modifica ni reserializa el dataset original.
        """
        if self._dataset_cache is not None:
            return self._dataset_cache
        path = PATHS["dataset"]
        if not path.exists():
            return None
        try:
            import numpy as np

            with np.load(path, allow_pickle=False) as archive:
                required = ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")
                if not all(key in archive.files for key in required):
                    return None
                self._dataset_cache = {key: archive[key].copy() for key in required}
            return self._dataset_cache
        except (OSError, ValueError, KeyError):
            return None
