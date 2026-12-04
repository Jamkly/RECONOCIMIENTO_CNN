"""
Auditoria del dataset piloto de la CNN emuladora.
Ejecutar desde cualquier directorio:
    ..\\.venv\\Scripts\\python.exe .\\src\\auditar_dataset_emuladora_v1.py
"""

from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datos" / "emuladora" / "piloto_100k_v1"
DATASET_PATH = DATA_DIR / "dataset_piloto_emuladora_v1.npz"
SUMMARY_PATH = DATA_DIR / "resumen_piloto_emuladora_v1.json"
PATTERNS_PATH = ROOT / "memoria" / "patrones.json"
ROM_PATH = ROOT / "memoria" / "num_mayus.bin"

RESULT_DIR = ROOT / "resultados" / "emuladora" / "piloto_100k_v1"
REPORT_PATH = RESULT_DIR / "auditoria_dataset_emuladora_v1.json"
CLASS_CSV_PATH = RESULT_DIR / "distribucion_clases_auditada_v1.csv"
MAPPING_PATH = RESULT_DIR / "mapa_clases_emuladora_v1.json"

CHUNK_SIZE = 4096
EXPECTED_CLASSES = 36
CHARACTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_patterns():
    if not PATTERNS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el archivo de referencia: {PATTERNS_PATH}"
        )

    with open(PATTERNS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    patterns = data.get("patrones", [])
    if len(patterns) != EXPECTED_CLASSES:
        raise ValueError(
            f"Se esperaban {EXPECTED_CLASSES} patrones; se encontraron {len(patterns)}."
        )

    matrices, labels, addresses, characters = [], [], [], []

    for item in patterns:
        matrix = np.asarray(item["matriz"], dtype=np.uint8)
        if matrix.shape != (8, 8):
            raise ValueError(f"Matriz invalida para {item.get('caracter')}.")
        if not np.isin(matrix, [0, 1]).all():
            raise ValueError(f"Valores no binarios en {item.get('caracter')}.")

        matrices.append(matrix.reshape(64))
        labels.append(int(item["etiqueta"]))
        addresses.append(int(item["direccion_real"]))
        characters.append(str(item["caracter"]))

    matrices = np.asarray(matrices, dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.uint8)
    addresses = np.asarray(addresses, dtype=np.uint16)

    order = np.argsort(labels)
    matrices = matrices[order]
    labels = labels[order]
    addresses = addresses[order]
    characters = [characters[i] for i in order]

    if not np.array_equal(labels, np.arange(EXPECTED_CLASSES)):
        raise ValueError("Las etiquetas de patrones no son exactamente 0..35.")
    if len(np.unique(matrices, axis=0)) != EXPECTED_CLASSES:
        raise ValueError("Hay patrones EPROM originales duplicados.")
    if len(np.unique(addresses)) != EXPECTED_CLASSES:
        raise ValueError("Hay direcciones EPROM duplicadas.")

    return matrices, labels, addresses, characters, data


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"No se encontro el dataset: {DATASET_PATH}")
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"No se encontraron los metadatos: {SUMMARY_PATH}")

    with open(SUMMARY_PATH, "r", encoding="utf-8-sig") as f:
        source_summary = json.load(f)

    with np.load(DATASET_PATH, allow_pickle=False) as npz:
        required = {
            "X", "y", "direccion_real", "distancia_minima",
            "empate", "cantidad_ganadores"
        }
        missing = sorted(required.difference(npz.files))
        if missing:
            raise ValueError(f"Faltan arrays en el NPZ: {missing}")

        X = npz["X"]
        y = npz["y"]
        addresses = npz["direccion_real"]
        min_distances = npz["distancia_minima"]
        ties = npz["empate"]
        winner_counts = npz["cantidad_ganadores"]

    n = len(y)
    errors = []

    if X.shape != (n, 8, 8, 1):
        errors.append(f"Forma de X incorrecta: {X.shape}")
    if n != 100000:
        errors.append(f"Se esperaban 100000 muestras; hay {n}.")
    if any(len(a) != n for a in (addresses, min_distances, ties, winner_counts)):
        errors.append("Los arrays auxiliares no tienen la misma longitud que y.")
    if not np.isin(X, [0, 1]).all():
        errors.append("X contiene valores distintos de 0 y 1.")
    if not np.isin(y, np.arange(EXPECTED_CLASSES)).all():
        errors.append("y contiene etiquetas fuera del rango 0..35.")
    if np.any(winner_counts < 1):
        errors.append("Hay muestras con menos de un ganador.")
    if np.any(ties != (winner_counts > 1)):
        errors.append("El indicador empate no coincide con cantidad_ganadores.")

    patterns, pattern_labels, pattern_addresses, chars, _ = load_patterns()

    # Mapa de clase a dirección: una clase debe apuntar a una sola dirección.
    mapping = []
    for cls in range(EXPECTED_CLASSES):
        idx = np.flatnonzero(pattern_labels == cls)
        mapping.append({
            "etiqueta": int(cls),
            "caracter": chars[int(idx[0])],
            "direccion_real": int(pattern_addresses[int(idx[0])]),
            "direccion_hex": f"0x{int(pattern_addresses[int(idx[0])]):03X}"
        })

    address_map = np.asarray(
        [item["direccion_real"] for item in mapping], dtype=np.uint16
    )

    # Recalcular de forma independiente el comparador de Hamming.
    flat_X = X.reshape(n, 64).astype(np.uint8, copy=False)
    expected_labels = np.empty(n, dtype=np.uint8)
    expected_addresses = np.empty(n, dtype=np.uint16)
    expected_distances = np.empty(n, dtype=np.uint8)
    expected_ties = np.empty(n, dtype=bool)
    expected_winners = np.empty(n, dtype=np.uint8)

    max_address = np.iinfo(np.uint16).max

    for start in range(0, n, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n)
        batch = flat_X[start:end]

        distances = np.count_nonzero(
            batch[:, None, :] != patterns[None, :, :],
            axis=2
        )
        minimum = distances.min(axis=1)
        winner_mask = distances == minimum[:, None]
        counts = winner_mask.sum(axis=1).astype(np.uint8)

        # Desempate explícito por menor dirección física EPROM.
        candidate_addresses = np.where(
            winner_mask,
            pattern_addresses[None, :],
            max_address
        )
        selected_index = np.argmin(candidate_addresses, axis=1)

        expected_labels[start:end] = pattern_labels[selected_index]
        expected_addresses[start:end] = pattern_addresses[selected_index]
        expected_distances[start:end] = minimum.astype(np.uint8)
        expected_winners[start:end] = counts
        expected_ties[start:end] = counts > 1

    mismatches = {
        "etiqueta": int(np.count_nonzero(y != expected_labels)),
        "direccion_real": int(np.count_nonzero(addresses != expected_addresses)),
        "distancia_minima": int(np.count_nonzero(min_distances != expected_distances)),
        "empate": int(np.count_nonzero(ties != expected_ties)),
        "cantidad_ganadores": int(np.count_nonzero(winner_counts != expected_winners))
    }
    for field, count in mismatches.items():
        if count:
            errors.append(f"{count} discrepancias en {field}.")

    unique_count = int(np.unique(flat_X, axis=0).shape[0])
    if unique_count != n:
        errors.append(f"Se detectaron {n - unique_count} matrices duplicadas.")

    class_counts = np.bincount(y.astype(np.int64), minlength=EXPECTED_CLASSES)
    if np.any(class_counts == 0):
        errors.append("Hay clases sin muestras.")

    # Comprobar que la dirección asociada a cada etiqueta sea unívoca.
    label_address_errors = 0
    for cls in range(EXPECTED_CLASSES):
        values = np.unique(addresses[y == cls])
        if len(values) != 1 or (len(values) == 1 and values[0] != address_map[cls]):
            label_address_errors += 1
    if label_address_errors:
        errors.append(f"{label_address_errors} clases tienen mapeo etiqueta-direccion inconsistente.")

    # Verificación opcional de la ROM física contra el SHA-256 de los metadatos.
    rom_check = {"archivo_encontrado": ROM_PATH.exists()}
    if ROM_PATH.exists():
        actual_hash = sha256_file(ROM_PATH)
        expected_hash = source_summary.get("referencia", {}).get("sha256_memoria")
        rom_check.update({
            "sha256_actual": actual_hash,
            "sha256_metadatos": expected_hash,
            "coincide": actual_hash == expected_hash
        })
        if expected_hash and actual_hash != expected_hash:
            errors.append("El SHA-256 de num_mayus.bin no coincide con los metadatos.")
    else:
        rom_check["nota"] = "No se encontro num_mayus.bin; se verifico contra patrones.json."

    # Distribución y métricas descriptivas.
    tie_count = int(np.count_nonzero(ties))
    summary = {
        "nombre": "Auditoria del dataset piloto de la CNN emuladora",
        "version": "B3-auditoria-v1",
        "estado": "APTO_PARA_ENTRENAR" if not errors else "NO_APTO",
        "muestras": int(n),
        "matrices_unicas": unique_count,
        "duplicados": int(n - unique_count),
        "forma_X": list(X.shape),
        "tipo_X": str(X.dtype),
        "rango_X": [int(X.min()), int(X.max())],
        "clases": int(len(np.unique(y))),
        "rango_etiquetas": [int(y.min()), int(y.max())],
        "empates": tie_count,
        "porcentaje_empates": float(tie_count / n * 100),
        "distancia_minima": {
            "minima": int(min_distances.min()),
            "maxima": int(min_distances.max()),
            "media": float(min_distances.mean()),
            "mediana": float(np.median(min_distances))
        },
        "ganadores_por_muestra": {
            "minimo": int(winner_counts.min()),
            "maximo": int(winner_counts.max())
        },
        "recomparacion_hamming": {
            "muestras_verificadas": int(n),
            "discrepancias": mismatches,
            "coincidencia_total": bool(all(v == 0 for v in mismatches.values()))
        },
        "verificacion_rom": rom_check,
        "distribucion_clases": {
            str(cls): {
                "caracter": chars[cls],
                "direccion_real": int(address_map[cls]),
                "muestras": int(class_counts[cls]),
                "porcentaje": float(class_counts[cls] / n * 100)
            }
            for cls in range(EXPECTED_CLASSES)
        },
        "errores": errors
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    with open(CLASS_CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["etiqueta", "caracter", "direccion_real", "direccion_hex", "muestras", "porcentaje"])
        for cls in range(EXPECTED_CLASSES):
            writer.writerow([
                cls, chars[cls], int(address_map[cls]),
                f"0x{int(address_map[cls]):03X}",
                int(class_counts[cls]), f"{class_counts[cls] / n * 100:.4f}"
            ])

    with open(MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=4)

    print("=" * 68)
    print("AUDITORIA DEL DATASET - CNN EMULADORA V1")
    print("=" * 68)
    print("Muestras:", f"{n:,}")
    print("Matrices unicas:", f"{unique_count:,}")
    print("Clases:", len(np.unique(y)))
    print("Empates:", f"{tie_count:,}", f"({tie_count / n * 100:.3f}%)")
    print("Distancia media:", f"{min_distances.mean():.4f}")
    print("Discrepancias:", mismatches)
    print("Estado:", summary["estado"])
    print("\nReporte:", REPORT_PATH)
    print("Distribucion:", CLASS_CSV_PATH)
    print("Mapa de clases:", MAPPING_PATH)

    if errors:
        print("\nERRORES:")
        for error in errors:
            print("-", error)
        return 1

    print("\nAUDITORIA COMPLETADA: DATASET APTO PARA ENTRENAMIENTO.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
