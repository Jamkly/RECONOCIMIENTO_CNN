
import json

RUTA = "memoria/patrones.json"

with open(RUTA, "r", encoding="utf-8") as archivo:
    datos = json.load(archivo)

print("=" * 45)
print("VERIFICACION DE LOS 36 PATRONES EPROM")
print("=" * 45)

print("Clases:", datos["numero_clases"])
print("Dimension:", datos["dimension_matriz"])
print("Orden de bits:", datos["orden_bits"])

print("\nID | CARACTER | DIRECCION")
print("-" * 35)

for patron in datos["patrones"]:
    etiqueta = patron["etiqueta"]
    caracter = patron["caracter"]
    direccion = patron["direccion_hex"]

    print(f"{etiqueta:2} | {caracter:8} | {direccion}")

print("\nTotal de patrones:", len(datos["patrones"]))

print("\nVerificacion de matrices:")

for patron in datos["patrones"]:
    matriz = patron["matriz"]

    assert len(matriz) == 8
    assert all(len(fila) == 8 for fila in matriz)
    assert all(bit in (0, 1) for fila in matriz for bit in fila)

print("Las 36 matrices tienen dimensiones 8x8 y valores binarios validos.")
print("VERIFICACION COMPLETADA")
