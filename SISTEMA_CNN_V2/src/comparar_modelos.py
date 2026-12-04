"""Resumen estructural de las dos arquitecturas CNN candidatas."""

from pathlib import Path
import json
from modelo_cnn import crear_modelo

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "resultados" / "reconocimiento" / "v3" / "etapa7"


def main():
    print("=" * 72)
    print("COMPARACION ESTRUCTURAL DE ARQUITECTURAS CNN")
    print("=" * 72)
    resumen = {}
    for nombre in ("compacta", "profunda"):
        modelo = crear_modelo(nombre)
        params = int(modelo.count_params())
        resumen[nombre] = {
            "nombre_modelo": modelo.name,
            "forma_entrada": [8, 8, 1],
            "clases_salida": 36,
            "parametros_totales": params,
            "capas": len(modelo.layers),
            "optimizador": "Adam",
            "learning_rate": 0.001,
            "loss": "sparse_categorical_crossentropy",
        }
        print(f"\n{nombre.upper()}")
        print(f"  Modelo:       {modelo.name}")
        print(f"  Capas:        {len(modelo.layers)}")
        print(f"  Parámetros:   {params:,}")
        print(f"  Entrada:      (8, 8, 1)")
        print(f"  Salida:       36 clases")

    menor = min(resumen, key=lambda k: resumen[k]["parametros_totales"])
    mayor = max(resumen, key=lambda k: resumen[k]["parametros_totales"])
    resumen["nota"] = (
        "La comparación es estructural. La arquitectura definitiva no se elige por cantidad de parámetros; "
        "se decidirá después de entrenar ambas con los mismos datos y evaluar el conjunto de prueba."
    )
    resumen["menor_numero_parametros"] = menor
    resumen["mayor_numero_parametros"] = mayor

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    destino = OUTPUT_DIR / "comparacion_arquitecturas_v3.json"
    destino.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nLa comparación estructural se guardó en:")
    print(destino)
    print("\nTodavía no se ha seleccionado una arquitectura ganadora.")


if __name__ == "__main__":
    main()
