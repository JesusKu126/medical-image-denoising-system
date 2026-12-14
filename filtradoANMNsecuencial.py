import math
import sys
import time
import cv2
import numpy as np

# Variables globales
renglones = 0
columnas = 0
sn0 = None
cs0 = None
imgname = ""

# Parametros del funcional
LAMBDA1 = 1.0
LAMBDA2 = 1.0
LAMBDA3 = 1.0
LAMBDA4 = 0.1
LAMBDA5 = 0.1
LAMBDA = 1.0
TIPO = 9
K = 3
BETA = 1.0e-3

# Criterios de paro
EPSILON1 = 1.0e-6
EPSILON2 = 1.0e-6
ITER_MAX1 = 200000


# Fase sintetica
def funcionPhase(x: float, y: float) -> float:
    tipo = TIPO
    phase = 0.0

    if tipo == 0:
        phase = 0.25 * math.pi * (x * x + y * y) / 0.2
    elif tipo == 1:
        phase = 5.0 * (
            3.0 * (1.0 - x) * (1.0 - x) * math.exp(-x * x - (y + 1.0) * (y + 1.0))
            - 10.0 * ((x / 5.0) - x * x * x - y * y * y * y * y) * math.exp(-x * x - y * y)
            - (1.0 / 3.0) * math.exp(-(x + 1.0) * (x + 1.0) - y * y)
        )
    elif tipo == 2:
        phase = 0.5 * (
            2.6
            - 3.9 * x
            - 2.6 * (1.0 - 6.0 * y * y - 6.0 * x * x + 6.0 * y * y * y * y + 12.0 * x * x * y * y + 6.0 * x * x * x * x)
            + 6.93 * (5.0 * x * y * y * y * y - 10.0 * x * x * x * y * y + x * x * x * x * x)
            + 0.86 * (
                3.0 * x
                - 12.0 * x * y * y
                - 12.0 * x * x * x
                + 10.0 * x * y * y * y * y
                + 20.0 * x * x * x * y * y
                + 10.0 * x * x * x * x * x
            )
            + 5.2 * (
                -4.0 * y * y * y
                + 12.0 * x * x * y
                + 5.0 * y * y * y * y * y
                - 10.0 * x * x * y * y * y
                - 15.0 * x * x * x * x * y
            )
        )
    elif tipo == 3:
        phase = (
            5.0
            - 5.0 * (1.0 - 6.0 * y * y - 6.0 * x * x + 6.0 * y * y * y * y + 12.0 * x * x * y * y + 6.0 * x * x * x * x)
            + (
                3.0 * x
                - 12.0 * x * y * y
                - 12.0 * x * x * x
                + 10.0 * x * y * y * y * y
                + 20.0 * x * x * x * y * y
                + 10.0 * x * x * x * x * x
            )
        )
    elif tipo == 4:
        phase = (
            3.0
            - 4.5 * x
            - 3.0 * (1.0 - 6.0 * y * y - 6.0 * x * x + 6.0 * y * y * y * y + 12.0 * x * x * y * y + 6.0 * x * x * x * x)
            + 8.0 * (5.0 * x * y * y * y * y - 10.0 * x * x * x * y * y + x * x * x * x * x)
            + (
                3.0 * x
                - 12.0 * x * y * y
                - 12.0 * x * x * x
                + 10.0 * x * y * y * y * y
                + 20.0 * x * x * x * y * y
                + 10.0 * x * x * x * x * x
            )
            + 6.0 * (
                -4.0 * y * y * y
                + 12.0 * x * x * y
                + 5.0 * y * y * y * y * y
                - 10.0 * x * x * y * y * y
                - 15.0 * x * x * x * x * y
            )
        )
    elif tipo == 5:
        x *= 2.0
        y *= 2.0
        phase = 2.0 * x * y + 4.0 * (2.0 * (x * x + y * y) - 1.0) + 2.0 * (3.0 * (x * x + y * y) * y - 2.0 * y)
    elif tipo == 6:
        x -= 0.5
        phase = 45.0 * (2.0 * x * y + 8.0 * (x * x + y * y) + 6.0 * (x * x * x * x + y * y * y * y) * y - 4.0 * (y + 1))
    elif tipo == 7:
        x -= 0.1
        y -= 0.05
        phase = 5.0 * (
            30.0 * (x * x + y * y - x * x * x * x - y * y * y * y)
            - 60.0 * x * x * y * y
            + 3.0 * x
            - 12.0 * (x * y * y + x * x * x)
            + 10.0 * x * y * y * y * y
            + 20 * x * x * x * y * y
            + 10 * x * x * x * x * x
        )
    elif tipo == 8:
        x += 0.2
        y += 0.2
        phase = 13.75 * (
            -1.5 * x
            + 18.0 * (x * x + y * y)
            - 12.0 * y * y * y * y
            - 36.0 * x * x * y * y
            - 18.0 * x * x * x * x
            + 50.0 * x * y * y * y * y
            - 60.0 * x * x * x * y * y
            + 8.0 * x * x * x * x * x
            - 12.0 * (x * y * y + x * x * x)
            + 10.0 * x * x * x * x * x
            - 24.0 * y * y * y
            + 72.0 * x * x * y
            + 30.0 * y * y * y * y * y
            - 60.0 * x * x * y * y * y
            + 90.0 * x * x * x * x * y
        )
    elif tipo == 9:
        phase = 4.0 * math.pi * x
        if y < 0.0:
            phase = -1.0 * phase - 0.0
    elif tipo == 10:
        phase = 2.0 * math.pi * x
    elif tipo == 11:
        phase = 2.0 * 2.0 * math.pi * (x * x + y * y) / 0.2
        if x < 0.0:
            phase *= -1.0

    return phase


# Condiciones de frontera de Neumann
def boundaryCond1(T1: np.ndarray, T2: np.ndarray, renglones_val: int, columnas_val: int):
    for c in range(columnas_val):
        T1[0, c] = T1[1, c]
        T1[renglones_val - 1, c] = T1[renglones_val - 2, c]
        T2[0, c] = T2[1, c]
        T2[renglones_val - 1, c] = T2[renglones_val - 2, c]

    for r in range(renglones_val):
        T1[r, 0] = T1[r, 1]
        T1[r, columnas_val - 1] = T1[r, columnas_val - 2]
        T2[r, 0] = T2[r, 1]
        T2[r, columnas_val - 1] = T2[r, columnas_val - 2]

    T1[0, 0] = T1[1, 1]
    T1[0, columnas_val - 1] = T1[1, columnas_val - 2]
    T1[renglones_val - 1, 0] = T1[renglones_val - 2, 1]
    T1[renglones_val - 1, columnas_val - 1] = T1[renglones_val - 2, columnas_val - 2]

    T2[0, 0] = T2[1, 1]
    T2[0, columnas_val - 1] = T2[1, columnas_val - 2]
    T2[renglones_val - 1, 0] = T2[renglones_val - 2, 1]
    T2[renglones_val - 1, columnas_val - 1] = T2[renglones_val - 2, columnas_val - 2]


# Operador min-mod
def minMod(a: float, b: float) -> float:
    signa = 1.0 if a > 0.0 else (-1.0 if a < 0.0 else 0.0)
    signb = 1.0 if b > 0.0 else (-1.0 if b < 0.0 else 0.0)
    minim = abs(a) if abs(a) <= abs(b) else abs(b)
    return (signa + signb) * minim / 2.0


# Funcional variacional
def Funcional(Is_h: np.ndarray, Ic_h: np.ndarray) -> float:
    lambda1 = LAMBDA1
    lambda2 = LAMBDA2
    lambda3 = LAMBDA3
    lambda4 = LAMBDA4
    lambda5 = LAMBDA5
    lambda_val = LAMBDA
    hx = 1.0 / (float(renglones) - 1.0)
    hy = 1.0 / (float(columnas) - 1.0)

    dyIs = np.empty_like(Is_h)
    dyIc = np.empty_like(Ic_h)
    dxIs = np.empty_like(Is_h)
    dxIc = np.empty_like(Ic_h)

    if columnas > 1:
        dyIs[:, :-1] = Is_h[:, 1:] - Is_h[:, :-1]
        dyIc[:, :-1] = Ic_h[:, 1:] - Ic_h[:, :-1]
        dyIs[:, -1] = Is_h[:, -1] - Is_h[:, -2]
        dyIc[:, -1] = Ic_h[:, -1] - Ic_h[:, -2]
    else:
        dyIs[:, :] = 0.0
        dyIc[:, :] = 0.0

    if renglones > 1:
        dxIs[:-1, :] = Is_h[1:, :] - Is_h[:-1, :]
        dxIc[:-1, :] = Ic_h[1:, :] - Ic_h[:-1, :]
        dxIs[-1, :] = Is_h[-1, :] - Is_h[-2, :]
        dxIc[-1, :] = Ic_h[-1, :] - Ic_h[-2, :]
    else:
        dxIs[:, :] = 0.0
        dxIc[:, :] = 0.0

    a1 = Is_h - sn0
    a2 = Ic_h - cs0
    a3 = Is_h * Is_h + Ic_h * Ic_h - 1.0
    t1 = Is_h + sn0 * np.exp(-Is_h)
    t2 = Ic_h + cs0 * np.exp(-Ic_h)

    v0 = 0.5 * lambda3 * a3 * a3
    v1 = 0.5 * lambda2 * a1 * a1 + 0.5 * lambda1 * a2 * a2
    v2 = lambda_val * np.sqrt(dxIs * dxIs + dyIs * dyIs)
    v3 = lambda_val * np.sqrt(dxIc * dxIc + dyIc * dyIc)
    v4 = lambda5 * t1 + lambda4 * t2

    val = float(np.sum(v0 + v1 + v2 + v3 + v4))
    return val * hx * hy


# Gradiente fase envuelta
def gradientWrap(p1: float, p2: float) -> float:
    r = p1 - p2
    return math.atan2(math.sin(r), math.cos(r))


# Error relativo
def error_relativo(Re: np.ndarray, Reo: np.ndarray, Im: np.ndarray, Imo: np.ndarray):
    difRe = Re - Reo
    sum_pow2difRRo = float(np.sum(difRe * difRe))
    sum_pow2Reo = float(np.sum(Reo * Reo))

    difIm = Im - Imo
    sum_pow2difIIo = float(np.sum(difIm * difIm))
    sum_pow2Imo = float(np.sum(Imo * Imo))

    errorRe = math.sqrt(sum_pow2difRRo) / math.sqrt(sum_pow2Reo)
    errorIm = math.sqrt(sum_pow2difIIo) / math.sqrt(sum_pow2Imo)
    return errorRe, errorIm


# Iteracion Gauss-Seidel Red-Black
def iteracion_Gauss_Seidel_RB(Ic_h: np.ndarray, Is_h: np.ndarray, Ic1_h: np.ndarray, Is1_h: np.ndarray, R_B: int):
    lambda1 = LAMBDA1
    lambda2 = LAMBDA2
    lambda3 = LAMBDA3
    lambda4 = LAMBDA4
    lambda5 = LAMBDA5
    lambda_val = LAMBDA
    beta = BETA

    if renglones <= 2 or columnas <= 2:
        return

    rr, cc = np.indices((renglones, columnas))
    mask = (
        (rr >= 1)
        & (rr < renglones - 1)
        & (cc >= 1)
        & (cc < columnas - 1)
        & (((rr + cc) % 2) == R_B)
    )
    r_idx, c_idx = np.where(mask)

    rp1 = r_idx + 1
    rm1 = r_idx - 1
    cp1 = c_idx + 1
    cm1 = c_idx - 1

    is_rc = Is_h[r_idx, c_idx]
    is_rp1_c = Is_h[rp1, c_idx]
    is_r_cp1 = Is_h[r_idx, cp1]
    is_rm1_c = Is_h[rm1, c_idx]
    is_rm1_cp1 = Is_h[rm1, cp1]
    is_rp1_cm1 = Is_h[rp1, cm1]
    is_r_cm1 = Is_h[r_idx, cm1]

    ic_rc = Ic_h[r_idx, c_idx]
    ic_rp1_c = Ic_h[rp1, c_idx]
    ic_r_cp1 = Ic_h[r_idx, cp1]
    ic_rm1_c = Ic_h[rm1, c_idx]
    ic_rm1_cp1 = Ic_h[rm1, cp1]
    ic_rp1_cm1 = Ic_h[rp1, cm1]
    ic_r_cm1 = Ic_h[r_idx, cm1]

    Ux = is_rp1_c - is_rc
    Uy = is_r_cp1 - is_rc
    AIs = 1.0 / np.sqrt(Ux * Ux + Uy * Uy + beta)
    Ux = ic_rp1_c - ic_rc
    Uy = ic_r_cp1 - ic_rc
    AIc = 1.0 / np.sqrt(Ux * Ux + Uy * Uy + beta)

    Ux = is_rc - is_rm1_c
    Uy = is_rm1_cp1 - is_rm1_c
    BIs = 1.0 / np.sqrt(Ux * Ux + Uy * Uy + beta)
    Ux = ic_rc - ic_rm1_c
    Uy = ic_rm1_cp1 - ic_rm1_c
    BIc = 1.0 / np.sqrt(Ux * Ux + Uy * Uy + beta)

    Ux = is_rp1_cm1 - is_r_cm1
    Uy = is_rc - is_r_cm1
    DIs = 1.0 / np.sqrt(Ux * Ux + Uy * Uy + beta)
    Ux = ic_rp1_cm1 - ic_r_cm1
    Uy = ic_rc - ic_r_cm1
    DIc = 1.0 / np.sqrt(Ux * Ux + Uy * Uy + beta)

    sn0_rc = sn0[r_idx, c_idx]
    cs0_rc = cs0[r_idx, c_idx]
    is1_rm1_c = Is1_h[rm1, c_idx]
    is1_r_cm1 = Is1_h[r_idx, cm1]
    ic1_rm1_c = Ic1_h[rm1, c_idx]
    ic1_r_cm1 = Ic1_h[r_idx, cm1]

    numIs = (
        lambda2 * sn0_rc
        + 2.0 * lambda3 * is_rc
        + lambda_val * (AIs * is_rp1_c + BIs * is1_rm1_c + AIs * is_r_cp1 + DIs * is1_r_cm1)
        - lambda5 * (1.0 - sn0_rc)
    )
    numIc = (
        lambda1 * cs0_rc
        + 2.0 * lambda3 * ic_rc
        + lambda_val * (AIc * ic_rp1_c + BIc * ic1_rm1_c + AIc * ic_r_cp1 + DIc * ic1_r_cm1)
        - lambda4 * (1.0 - cs0_rc)
    )

    aux = 2.0 * lambda3 * (is_rc * is_rc + ic_rc * ic_rc)

    denIs = lambda5 * sn0_rc + lambda2 + aux + lambda_val * (2.0 * AIs + BIs + DIs)
    denIc = lambda4 * cs0_rc + lambda1 + aux + lambda_val * (2.0 * AIc + BIc + DIc)

    Is1_h[r_idx, c_idx] = numIs / denIs
    Ic1_h[r_idx, c_idx] = numIc / denIc


# Punto fijo con Gauss-Seidel Red-Black
def punto_Fijo_TV_ANMN(Is_h: np.ndarray, Ic_h: np.ndarray, Is1_h: np.ndarray, Ic1_h: np.ndarray):
    boundaryCond1(Ic_h, Is_h, renglones, columnas)
    np.copyto(Is1_h, Is_h)
    np.copyto(Ic1_h, Ic_h)

    for _ in range(K):
        iteracion_Gauss_Seidel_RB(Ic_h, Is_h, Ic1_h, Is1_h, 0)
        iteracion_Gauss_Seidel_RB(Ic_h, Is_h, Ic1_h, Is1_h, 1)

        iteracion_Gauss_Seidel_RB(Ic1_h, Is1_h, Ic_h, Is_h, 0)
        iteracion_Gauss_Seidel_RB(Ic1_h, Is1_h, Ic_h, Is_h, 1)


def main():
    global imgname, renglones, columnas, sn0, cs0

    # Argumentos de entrada
    if len(sys.argv) >= 2:
        imgname = sys.argv[1]
    else:
        print(f"Uso: {sys.argv[0]} <ruta_imagen>", file=sys.stderr)
        sys.exit(1)

    print("\nInicia procesamiento...\n")

    # Carga de imagen
    IMAGEN = cv2.imread(imgname, cv2.IMREAD_GRAYSCALE)
    if IMAGEN is None or IMAGEN.size == 0:
        print(f"Error al leer la imagen: {imgname}", file=sys.stderr)
        sys.exit(1)

    renglones, columnas = IMAGEN.shape

    # Tabla de fase
    tonos = 256
    omega = 2.0 * math.pi / float(tonos)
    LUT = np.empty(tonos, dtype=np.float64)
    for x in range(tonos):
        fase = omega * float(x + 1) - math.pi
        LUT[x] = math.atan2(math.sin(fase), math.cos(fase))

    # Reserva e inicializacion de arreglos
    Phase = LUT[IMAGEN]
    sn0 = np.sin(Phase)
    cs0 = np.cos(Phase)

    Is0_h = sn0.copy()
    Ic0_h = cs0.copy()

    Is_h = Is0_h.copy()
    Ic_h = Ic0_h.copy()

    Is1_h = np.empty_like(Is_h)
    Ic1_h = np.empty_like(Ic_h)

    # Ciclo principal
    start_time = time.perf_counter()

    epsilon1 = EPSILON1
    epsilon2 = EPSILON2
    ITER1 = ITER_MAX1
    iter_num = 0
    flag = True
    SizeImage = renglones * columnas

    Fx0 = Funcional(Is_h, Ic_h)

    while flag:
        np.copyto(Is0_h, Is_h)
        np.copyto(Ic0_h, Ic_h)

        punto_Fijo_TV_ANMN(Is_h, Ic_h, Is1_h, Ic1_h)

        Fx = Funcional(Is_h, Ic_h)
        difF = abs(Fx0 - Fx)
        Fx0 = Fx

        errIc, errIs = error_relativo(Ic_h, Ic0_h, Is_h, Is0_h)
        if (iter_num % 50) == 0:
            print(f"iteracion : {iter_num} Fx= {Fx} ||Is||= {errIs} ||Ic||= {errIc}")

        if (iter_num >= ITER1) or (errIs < epsilon1) or (errIc < epsilon2):
            print(f"iteracion : {iter_num} Fx = {Fx} ||Is||= {errIs} ||Ic||= {errIc}")
            flag = False

        iter_num += 1

    end_time = time.perf_counter()
    print(f"\nTiempo empleado : {end_time - start_time}")

    # Reconstruccion y guardado de imagen filtrada
    fase_filt = np.arctan2(Is_h, Ic_h)
    valores_filt = np.clip((fase_filt + math.pi) / (2.0 * math.pi) * 255.0, 0.0, 255.0)
    ImagenFiltrada = valores_filt.astype(np.uint8)

    cv2.imwrite("imagenFiltrada.png", ImagenFiltrada)
    print("Imagen guardada exitosamente como 'imagenFiltrada.png'")

    # Calculo y guardado del residual
    ResidualAbs = cv2.absdiff(IMAGEN, ImagenFiltrada)
    cv2.imwrite("residualANMN.png", ResidualAbs)

    diff = IMAGEN.astype(np.float64) - ImagenFiltrada.astype(np.float64)
    suma_res = float(np.sum(np.abs(diff)))
    suma_res2 = float(np.sum(diff * diff))
    mae_res = suma_res / float(SizeImage)
    rmse_res = math.sqrt(suma_res2 / float(SizeImage))
    print("Residual guardado exitosamente como 'residualANMN.png'")
    print(f"Residual |orig - filt| medio (MAE): {mae_res} | RMSE: {rmse_res}")


if __name__ == "__main__":
    main()
