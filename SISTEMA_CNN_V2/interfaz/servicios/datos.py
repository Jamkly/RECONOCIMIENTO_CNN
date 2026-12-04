from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Todas las rutas se consultan en modo de solo lectura.
PATHS = {
    # CNN de reconocimiento V3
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

    # CNN emuladora B3.4: modelo, dataset, metadatos y evaluación final
    "emulator_model": PROJECT_ROOT / "modelos" / "emuladora" / "piloto_v1" / "sin_pesos" / "cnn_emuladora_sin_pesos_v1.keras",
    "emulator_dataset": PROJECT_ROOT / "datos" / "emuladora" / "piloto_100k_v1" / "dividido_v1" / "dataset_emuladora_split_v1.npz",
    "emulator_split_metadata": PROJECT_ROOT / "datos" / "emuladora" / "piloto_100k_v1" / "dividido_v1" / "metadatos_split_emuladora_v1.json",
    "emulator_pilot_summary": PROJECT_ROOT / "datos" / "emuladora" / "piloto_100k_v1" / "resumen_piloto_emuladora_v1.json",
    "emulator_mapping": PROJECT_ROOT / "resultados" / "emuladora" / "piloto_100k_v1" / "mapa_clases_emuladora_v1.json",
    "emulator_training": PROJECT_ROOT / "resultados" / "emuladora" / "piloto_v1" / "resumen_entrenamiento_emuladora_piloto_v1.json",
    "emulator_evaluation": PROJECT_ROOT / "resultados" / "emuladora" / "piloto_v1" / "evaluacion_final_sin_pesos" / "resumen_evaluacion_final_v1.json",
    "emulator_curve": PROJECT_ROOT / "resultados" / "emuladora" / "piloto_v1" / "sin_pesos" / "curvas_sin_pesos_v1.png",
    "emulator_confusion": PROJECT_ROOT / "resultados" / "emuladora" / "piloto_v1" / "evaluacion_final_sin_pesos" / "matriz_confusion_v1.png",
    "emulator_confusion_normalized": PROJECT_ROOT / "resultados" / "emuladora" / "piloto_v1" / "evaluacion_final_sin_pesos" / "matriz_confusion_normalizada_v1.png",
    "emulator_class_report": PROJECT_ROOT / "resultados" / "emuladora" / "piloto_v1" / "evaluacion_final_sin_pesos" / "reporte_por_clase_v1.csv",
    "emulator_errors": PROJECT_ROOT / "resultados" / "emuladora" / "piloto_v1" / "evaluacion_final_sin_pesos" / "errores_prueba_v1.csv",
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
        # Recursos de las dos CNN V3 de reconocimiento.
        self.patterns_data = read_json(PATHS["patterns"], {})
        self.metadata = read_json(PATHS["metadata"], {})
        self.training = read_json(PATHS["training"], {})
        self.evaluation = read_json(PATHS["evaluation"], {})
        self.robustness = read_json(PATHS["robustness"], {})

        # Recursos de la tercera CNN emuladora.
        self.emulator_training = read_json(PATHS["emulator_training"], {})
        self.emulator_evaluation = read_json(PATHS["emulator_evaluation"], {})
        self.emulator_pilot_summary = read_json(PATHS["emulator_pilot_summary"], {})
        self.emulator_split_metadata = read_json(PATHS["emulator_split_metadata"], {})
        mapping = read_json(PATHS["emulator_mapping"], [])
        if isinstance(mapping, list):
            self.emulator_classes = sorted(
                mapping, key=lambda item: int(item.get("etiqueta", -1))
            )
        else:
            self.emulator_classes = []
        self.emulator_class_by_id = {
            int(item["etiqueta"]): item
            for item in self.emulator_classes
            if "etiqueta" in item
        }

        self._dataset_cache: dict[str, Any] | None = None
        self._emulator_dataset_cache: dict[str, Any] | None = None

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

        # Verifica que el mapa de la emuladora conserve las mismas 36 clases
        # y direcciones que los patrones originales antes de mostrar resultados.
        labels = [int(item.get("etiqueta", -1)) for item in self.emulator_classes]
        characters = [str(item.get("caracter", "")) for item in self.emulator_classes]
        addresses = [int(item.get("direccion_real", -1)) for item in self.emulator_classes]
        self.emulator_mapping_valid = (
            len(self.emulator_classes) == 36
            and labels == list(range(36))
            and len(set(characters)) == 36
            and len(set(addresses)) == 36
        )
        if self.emulator_mapping_valid and self.class_by_id:
            for item in self.emulator_classes:
                class_id = int(item["etiqueta"])
                original = self.class_by_id.get(class_id)
                if original is None or (
                    str(original.get("caracter", "")) != str(item.get("caracter", ""))
                    or int(original.get("direccion_real", -1)) != int(item.get("direccion_real", -1))
                ):
                    self.emulator_mapping_valid = False
                    break

    def exists(self, key: str) -> bool:
        return PATHS.get(key, Path("__missing__")).exists()

    def project_status(self) -> dict[str, bool]:
        required = (
            "patterns", "dataset", "metadata", "training", "evaluation",
            "robustness", "model_compact", "model_deep",
            "curve_compact", "curve_deep", "confusion_compact", "confusion_deep",
            "emulator_model", "emulator_dataset", "emulator_split_metadata",
            "emulator_mapping", "emulator_training", "emulator_evaluation",
            "emulator_curve", "emulator_confusion", "emulator_confusion_normalized",
        )
        return {key: self.exists(key) for key in required}

    def class_name(self, class_id: int) -> str:
        item = self.class_by_id.get(int(class_id), {})
        return str(item.get("caracter", f"Clase {class_id}"))

    def address(self, class_id: int) -> int:
        item = self.class_by_id.get(int(class_id), {})
        return int(item.get("direccion_real", 0))

    def emulator_class_name(self, class_id: int) -> str:
        item = self.emulator_class_by_id.get(int(class_id), {})
        return str(item.get("caracter", f"Clase {class_id}"))

    def emulator_address(self, class_id: int) -> int:
        item = self.emulator_class_by_id.get(int(class_id), {})
        return int(item.get("direccion_real", -1))

    def class_metrics(self, model: str) -> list[dict[str, str]]:
        key = "class_compact" if model.lower() == "compacta" else "class_deep"
        return read_csv(PATHS[key])

    def load_dataset(self) -> dict[str, Any] | None:
        """Carga el NPZ de reconocimiento una sola vez, sin modificarlo."""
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

    def load_emulator_split(self) -> dict[str, Any] | None:
        """Carga los tres subconjuntos sintéticos usados por la emuladora."""
        if self._emulator_dataset_cache is not None:
            return self._emulator_dataset_cache
        path = PATHS["emulator_dataset"]
        if not path.exists():
            return None

        required = []
        for split in ("train", "val", "test"):
            required.extend((
                f"X_{split}", f"y_{split}", f"direccion_{split}",
                f"distancia_{split}", f"empate_{split}", f"ganadores_{split}",
                f"indices_{split}",
            ))

        try:
            import numpy as np

            with np.load(path, allow_pickle=False) as archive:
                if not all(key in archive.files for key in required):
                    return None
                loaded = {key: archive[key].copy() for key in required}

            for split in ("train", "val", "test"):
                x = loaded[f"X_{split}"]
                y = loaded[f"y_{split}"]
                if x.ndim != 4 or x.shape[1:] != (8, 8, 1):
                    return None
                if len(x) != len(y):
                    return None
            self._emulator_dataset_cache = loaded
            return self._emulator_dataset_cache
        except (OSError, ValueError, KeyError):
            return None
