
import serial

PUERTO = "COM5"
BAUDIOS = 38400

try:
    conexion = serial.Serial(
        port=PUERTO,
        baudrate=BAUDIOS,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=1
    )

    print("Puerto conectado correctamente")
    print("Esperando datos a 38400 baudios...")
    print("-" * 50)

    contador = 0

    while True:
        dato = conexion.read(1)

        if dato:
            contador += 1

            decimal = dato[0]
            binario = format(decimal, "08b")
            hexadecimal = format(decimal, "02X")

            print(
                f"Dato {contador:04d} | "
                f"BIN: {binario} | "
                f"DEC: {decimal:3d} | "
                f"HEX: {hexadecimal}"
            )

except serial.SerialException as e:
    print("Error serial:", e)

except KeyboardInterrupt:
    print("\nRecepcion detenida")

finally:
    if "conexion" in locals() and conexion.is_open:
        conexion.close()
        print("Puerto cerrado")
