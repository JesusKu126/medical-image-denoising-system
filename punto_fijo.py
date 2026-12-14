import argparse
import math
import sys
import time
import cv2
import numpy as np

# Variables globales
renglones = 0
columnas = 0
U0 = None
TAO = 0.001
EPSILON = 1.0e-8
coefR = 15.0
BETA = 0.005
LAMBDA = 10.0
MAXITER = 200000
K = 5
imgnameNoisy = ""


# SNR de denoising
def calcularSNR_denoising(ruidosa: np.ndarray, filtrada: np.ndarray) -> float:
    r64 = ruidosa.astype(np.float64)
    f64 = filtrada.astype(np.float64)
    ruido = r64 - f64

    _, sS = cv2.meanStdDev(f64)
    _, sN = cv2.meanStdDev(ruido)

    varSenal = float(sS[0][0]) * float(sS[0][0])
    varRuido = float(sN[0][0]) * float(sN[0][0])

    if varRuido <= 1e-10:
        return math.inf
    if varSenal <= 1e-10:
        return -math.inf
    return 10.0 * math.log10(varSenal / varRuido)


# Reduccion de varianza
def reduccionVarianza(ruidosa: np.ndarray, filtrada: np.ndarray) -> float:
    r64 = ruidosa.astype(np.float64)
    f64 = filtrada.astype(np.float64)
    _, sR = cv2.meanStdDev(r64)
    _, sF = cv2.meanStdDev(f64)

    varR = float(sR[0][0]) * float(sR[0][0])
    varF = float(sF[0][0]) * float(sF[0][0])
    if varR <= 1e-12:
        return 0.0
    return (1.0 - varF / varR) * 100.0


# Energia del gradiente
def energiaGradiente(img: np.ndarray) -> float:
    g = img.astype(np.float64)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return float(np.mean(mag))


# Ratio de bordes
def ratioBordes(ruidosa: np.ndarray, filtrada: np.ndarray) -> float:
    gR = energiaGradiente(ruidosa)
    gF = energiaGradiente(filtrada)
    return (gF / gR) if gR > 1e-12 else 0.0


# Densidad de bordes Canny
def densidadBordesCanny(img: np.ndarray) -> float:
    g = img.astype(np.uint8)
    edges = cv2.Canny(g, 30, 90)
    return float(np.count_nonzero(edges)) / float(img.shape[0] * img.shape[1])


# Fuga estructural en el residual
def calcularFugaResidual(ruidosa: np.ndarray, filtrada: np.ndarray) -> float:
    r64 = ruidosa.astype(np.float64)
    f64 = filtrada.astype(np.float64)
    diff64 = cv2.absdiff(r64, f64)

    gxR = cv2.Sobel(r64, cv2.CV_64F, 1, 0, ksize=3)
    gyR = cv2.Sobel(r64, cv2.CV_64F, 0, 1, ksize=3)
    magR = np.hypot(gxR, gyR)

    gxD = cv2.Sobel(diff64, cv2.CV_64F, 1, 0, ksize=3)
    gyD = cv2.Sobel(diff64, cv2.CV_64F, 0, 1, ksize=3)
    magD = np.hypot(gxD, gyD)

    eRuido = float(np.sum(magR * magR))
    eDiff = float(np.sum(magD * magD))

    if eRuido <= 1e-12:
        return 0.0
    return eDiff / eRuido


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


# Puntuación
def calcularScore(ruidosa: np.ndarray, filtrada: np.ndarray) -> float:
    rBordes = ratioBordes(ruidosa, filtrada)
    redVar = reduccionVarianza(ruidosa, filtrada)

    cR = densidadBordesCanny(ruidosa)
    cF = densidadBordesCanny(filtrada)
    rCanny = (cF / cR) if cR > 1e-6 else 0.0

    fugaResidual = calcularFugaResidual(ruidosa, filtrada)

    sLimpieza = 0.0
    if redVar >= 5.0:
        if redVar <= 20.0:
            sLimpieza = (redVar - 5.0) / 15.0
        elif redVar <= 35.0:
            sLimpieza = 1.0 - 0.35 * ((redVar - 20.0) / 15.0)
        else:
            sLimpieza = 0.50

    sBordes = 1.0 - abs(rBordes - 0.52) / 0.40
    sBordes = _clamp(sBordes, 0.0, 1.0)

    sCanny = 1.0 - abs(rCanny - 0.55) / 0.45
    sCanny = _clamp(sCanny, 0.0, 1.0)

    sResidual = 1.0 - _clamp(fugaResidual / 0.25, 0.0, 1.0)

    score = (
        0.32 * sLimpieza
        + 0.28 * sBordes
        + 0.20 * sCanny
        + 0.20 * sResidual
    )

    if rCanny < 0.25 or rBordes < 0.42:
        score -= 0.70
    if redVar < 4.0:
        score -= 0.60

    return score


# Red-Black
def ejecutarFiltroRB(ruidosa8U: np.ndarray, lambda_val: float, beta_val: float, k_val: int) -> np.ndarray:
    global LAMBDA, BETA, K, U0

    LAMBDA = lambda_val
    BETA = beta_val
    K = k_val

    R, C = ruidosa8U.shape

    U0_loc = ruidosa8U.astype(np.float64) / 255.0
    U_h = U0_loc.copy()
    Uaux_h = np.empty_like(U_h)

    U0 = U0_loc
    call_punto_fijo(U_h, U0_loc, Uaux_h)

    v_clip = np.clip(U_h, 0.0, 1.0)
    salida = (v_clip * 255.0).astype(np.uint8)
    return salida


# Autotuning
class Parametros:
    def __init__(self, lambda_val: float = 10.0, beta_val: float = 0.005, k_val: int = 3):
        self.lambda_val = lambda_val
        self.beta_val = beta_val
        self.k_val = k_val


class ResultadoTuning:
    def __init__(self):
        self.params = Parametros()
        self.score = -1e30
        self.filtrada = None


# Busqueda y ajuste de parametros
def autotuning(ruidosa8U: np.ndarray) -> ResultadoTuning:
    mejor = ResultadoTuning()
    mejor.score = -1e30
    mejor.params.lambda_val = 10.0
    mejor.params.beta_val = 0.005
    mejor.params.k_val = 3

    # Busqueda gruesa de LAMBDA
    lambdasGruesos = [0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 100.0]
    betaFijo = 0.005
    kFijo = 5

    print("\n=== FASE 1: Busqueda gruesa de LAMBDA ===")
    print(f"Probando {len(lambdasGruesos)} valores...")

    scoresGruesos = []
    lambdasProbados = []

    for lam in lambdasGruesos:
        filtrada = ejecutarFiltroRB(ruidosa8U, lam, betaFijo, kFijo)
        score = calcularScore(ruidosa8U, filtrada)

        print(f"  LAMBDA={lam:8g} -Puntuacion ={score:.4f}")

        scoresGruesos.append(score)
        lambdasProbados.append(lam)

        if score > mejor.score:
            mejor.score = score
            mejor.params.lambda_val = lam
            mejor.params.beta_val = betaFijo
            mejor.params.k_val = kFijo
            mejor.filtrada = filtrada.copy()

    def redPaso(val: float, paso: float) -> float:
        return round(val / paso) * paso

    idxMejor = 0
    for i in range(1, len(scoresGruesos)):
        if scoresGruesos[i] > scoresGruesos[idxMejor]:
            idxMejor = i

    esMaximo = (idxMejor == len(lambdasProbados) - 1)
    esMinimo = (idxMejor == 0)

    lam0 = lambdasProbados[idxMejor]
    score0 = scoresGruesos[idxMejor]

    def evalLam(cand: float, tag: str) -> float:
        f = ejecutarFiltroRB(ruidosa8U, cand, betaFijo, kFijo)
        s = calcularScore(ruidosa8U, f)
        print(f"  [{tag}] LAMBDA={cand:.2f} -Puntuacion={s:.4f}")

        if s > mejor.score:
            mejor.score = s
            mejor.params.lambda_val = cand
            mejor.params.beta_val = betaFijo
            mejor.params.k_val = kFijo
            mejor.filtrada = f.copy()
        return s

    # Busqueda guiada de LAMBDA
    print(f"\nFASE 2: Busqueda guiada LAMBDA={lam0}")

    pasoIni = 0.01 if (lam0 < 1.0) else 0.1
    izq = lam0
    der = lam0
    hayIntervalo = False

    if not esMaximo:
        lamMas = redPaso(lam0 + pasoIni, pasoIni)
        sMas = evalLam(lamMas, "+paso_ini")
        if sMas > score0:
            izq = lam0
            der = lambdasProbados[idxMejor + 1]
            hayIntervalo = True

    if not hayIntervalo and not esMinimo:
        lamMenos = redPaso(lam0 - pasoIni, pasoIni)
        if lamMenos > 0.0:
            sMenos = evalLam(lamMenos, "-paso_ini")
            if sMenos > score0:
                izq = lambdasProbados[idxMejor - 1]
                der = lam0
                hayIntervalo = True

    if hayIntervalo:
        umbralStop = 0.1 if (der < 1.0) else 1.0

        while (der - izq) > umbralStop + 1e-9:
            paso = 0.01 if (der < 1.0) else 0.1
            m = redPaso(0.5 * (izq + der), paso)

            if m <= izq or m >= der:
                break

            sM = evalLam(m, "media")

            mMas = redPaso(m + paso, paso)
            sMas = -1e30
            if not esMaximo or mMas <= lambdasProbados[-1]:
                sMas = evalLam(mMas, "media+paso")

            mMenos = redPaso(m - paso, paso)
            sMenos = evalLam(mMenos, "media-paso") if (mMenos > 0.0) else -1e30

            mejorTerna = max(sM, sMas, sMenos)

            if mejorTerna < mejor.score:
                if abs(mejor.params.lambda_val - izq) < abs(mejor.params.lambda_val - der):
                    der = m
                else:
                    izq = m
            elif sMas > sM and sMas >= sMenos:
                izq = m
            elif sMenos > sM and sMenos > sMas:
                der = m
            else:
                izq = der = m
                break

            print(f"    -Nuevo rango: [{izq}, {der}]")

        if der > izq:
            pasoFin = 0.01 if (der < 1.0) else 0.1
            print(f"  Barrido final en [{izq}, {der}] cada {pasoFin}:")
            c = redPaso(izq + pasoFin, pasoFin)
            while c < der - 1e-9:
                evalLam(c, "final")
                c = redPaso(c + pasoFin, pasoFin)

    # Refinamiento de BETA
    print(f"\nFASE 3: Refinando BETA={mejor.params.lambda_val}")

    betas = [0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1]
    for bet in betas:
        filtrada = ejecutarFiltroRB(ruidosa8U, mejor.params.lambda_val, bet, kFijo)
        score = calcularScore(ruidosa8U, filtrada)

        print(f"  BETA={bet:10g} -Puntuacion={score:.4f}")

        if score > mejor.score:
            mejor.score = score
            mejor.params.beta_val = bet
            mejor.filtrada = filtrada.copy()

    # Refinamiento de K
    print(f"\nFASE 4: Refinando K={mejor.params.lambda_val}, BETA={mejor.params.beta_val}")

    ks = [1, 3, 5]
    for kk in ks:
        filtrada = ejecutarFiltroRB(ruidosa8U, mejor.params.lambda_val, mejor.params.beta_val, kk)
        score = calcularScore(ruidosa8U, filtrada)

        print(f"  K={kk} -Puntuacion={score:.4f}")

        if score > mejor.score:
            mejor.score = score
            mejor.params.k_val = kk
            mejor.filtrada = filtrada.copy()

    # Busqueda local de LAMBDA
    print(f"\nFASE 5: Busqueda alrededor de LAMBDA={mejor.params.lambda_val}")

    maxIteracionesLocales = 3
    deltaInicial = 0.1

    for it in range(maxIteracionesLocales):
        lamActual = mejor.params.lambda_val
        delta = deltaInicial / (it + 1)

        vecinos = [
            lamActual - delta,
            lamActual + delta,
            lamActual - 2.0 * delta,
            lamActual + 2.0 * delta,
        ]

        mejoro = False

        for lam in vecinos:
            if lam <= 0.0:
                continue

            filtrada = ejecutarFiltroRB(
                ruidosa8U, lam, mejor.params.beta_val, mejor.params.k_val
            )
            score = calcularScore(ruidosa8U, filtrada)

            print(f"  [it {it}] LAMBDA={lam:8g} -Puntuacion={score:.4f}")

            if score > mejor.score:
                mejor.score = score
                mejor.params.lambda_val = lam
                mejor.filtrada = filtrada.copy()
                mejoro = True

        if not mejoro:
            print(f"  Sin mejora en iteracion {it}.")
            break

    print("Mejores parametros encontrados:")
    print(f"  LAMBDA = {mejor.params.lambda_val}")
    print(f"  BETA   = {mejor.params.beta_val}")
    print(f"  K      = {mejor.params.k_val}")
    print(f"  Puntuacion  = {mejor.score}")

    return mejor


# Condiciones de frontera de Neumann
def boundaryCond1(T: np.ndarray, renglones_val: int, columnas_val: int):
    try:
        for c in range(columnas_val):
            T[0, c] = T[1, c]
            T[renglones_val - 1, c] = T[renglones_val - 2, c]
        for r in range(renglones_val):
            T[r, 0] = T[r, 1]
            T[r, columnas_val - 1] = T[r, columnas_val - 2]
        T[0, 0] = T[1, 1]
        T[0, columnas_val - 1] = T[1, columnas_val - 2]
        T[renglones_val - 1, 0] = T[renglones_val - 2, 1]
        T[renglones_val - 1, columnas_val - 1] = T[renglones_val - 2, columnas_val - 2]
    except Exception as e:
        print(f"[boundaryCond1] EXCEPCION: {e}")


# Error relativo
def error_relativo(Re: np.ndarray, Reo: np.ndarray) -> float:
    difRe = Re - Reo
    sum_pow2difRRo = float(np.sum(difRe * difRe))
    sum_pow2Reo = float(np.sum(Reo * Reo))
    if sum_pow2Reo == 0.0:
        return 0.0
    return math.sqrt(sum_pow2difRRo) / math.sqrt(sum_pow2Reo)


# Funcional variacional
def Funcional(P: np.ndarray, Phase0: np.ndarray) -> float:
    lambda_val = LAMBDA
    hx = 1.0 / (float(renglones) - 1.0)
    hy = 1.0 / (float(columnas) - 1.0)

    dx = np.empty_like(P)
    dy = np.empty_like(P)

    dx[0, :] = P[1, :] - P[0, :]
    dx[-1, :] = P[-1, :] - P[-2, :]
    if renglones > 2:
        dx[1:-1, :] = 0.5 * (P[2:, :] - P[:-2, :])

    dy[:, 0] = P[:, 1] - P[:, 0]
    dy[:, -1] = P[:, -1] - P[:, -2]
    if columnas > 2:
        dy[:, 1:-1] = 0.5 * (P[:, 2:] - P[:, :-2])

    v1 = P - Phase0
    suma = float(np.sum(0.5 * lambda_val * (v1 * v1) + np.sqrt(dx * dx + dy * dy)))
    return suma * hx * hy


# Iteracion Gauss-Seidel Red-Black
def iteracion_Gauss_Seidel_RB(U_h: np.ndarray, U0_loc: np.ndarray, Uaux_h: np.ndarray, R_B: int):
    beta = BETA
    lambda_val = LAMBDA
    R = renglones
    C = columnas

    np.copyto(Uaux_h, U_h)

    inv_sqrt_beta = 1.0 / math.sqrt(beta)

    # Indices de las celdas que cumplen ((r + c) & 1) == R_B
    rr, cc = np.indices((R, C))
    mask = ((rr + cc) & 1) == R_B
    r_idx, c_idx = np.where(mask)

    rp1 = np.where(r_idx < R - 1, r_idx + 1, r_idx)
    rm1 = np.where(r_idx > 0, r_idx - 1, r_idx)
    cp1 = np.where(c_idx < C - 1, c_idx + 1, c_idx)
    cm1 = np.where(c_idx > 0, c_idx - 1, c_idx)
    rm1_cp1_r = np.where((r_idx > 0) & (c_idx < C - 1), r_idx - 1, r_idx)
    rm1_cp1_c = np.where((r_idx > 0) & (c_idx < C - 1), c_idx + 1, c_idx)
    rp1_cm1_r = np.where((r_idx < R - 1) & (c_idx > 0), r_idx + 1, r_idx)
    rp1_cm1_c = np.where((r_idx < R - 1) & (c_idx > 0), c_idx - 1, c_idx)

    u_rc = Uaux_h[r_idx, c_idx]
    u_rp1_c = Uaux_h[rp1, c_idx]
    u_r_cp1 = Uaux_h[r_idx, cp1]
    u_rm1_c = Uaux_h[rm1, c_idx]
    u_rm1_cp1 = Uaux_h[rm1_cp1_r, rm1_cp1_c]
    u_rp1_cm1 = Uaux_h[rp1_cm1_r, rp1_cm1_c]
    u_r_cm1 = Uaux_h[r_idx, cm1]

    Ux = u_rp1_c - u_rc
    Uy = u_r_cp1 - u_rc
    d1 = np.sqrt(Ux * Ux + Uy * Uy + beta)
    A = np.where(d1 > 1e-12, 1.0 / d1, inv_sqrt_beta)

    Ux = u_rc - u_rm1_c
    Uy = u_rm1_cp1 - u_rm1_c
    d2 = np.sqrt(Ux * Ux + Uy * Uy + beta)
    B = np.where(d2 > 1e-12, 1.0 / d2, inv_sqrt_beta)

    Ux = u_rp1_cm1 - u_r_cm1
    Uy = u_rc - u_r_cm1
    d3 = np.sqrt(Ux * Ux + Uy * Uy + beta)
    D = np.where(d3 > 1e-12, 1.0 / d3, inv_sqrt_beta)

    # En la version C++, u_rm1_c y u_r_cm1 se leen directamente de U_h (que ya pudo
    # actualizarse en este mismo paso si era del color opuesto), y u_rp1_c / u_r_cp1 de Uaux_h.
    u_rm1_c_live = U_h[rm1, c_idx]
    u_r_cm1_live = U_h[r_idx, cm1]
    u0_rc = U0_loc[r_idx, c_idx]

    num = (
        A * u_rp1_c
        + B * u_rm1_c_live
        + A * u_r_cp1
        + D * u_r_cm1_live
        + lambda_val * u0_rc
    )
    den = 2.0 * A + B + D + lambda_val

    U_h[r_idx, c_idx] = np.where(np.abs(den) > 1e-12, num / den, u0_rc)


# K pasos de Gauss-Seidel Red-Black
def punto_fijo(U_h: np.ndarray, U0_loc: np.ndarray, Uaux_h: np.ndarray):
    boundaryCond1(U_h, renglones, columnas)

    for _ in range(K):
        iteracion_Gauss_Seidel_RB(U_h, U0_loc, Uaux_h, 0)
        iteracion_Gauss_Seidel_RB(U_h, U0_loc, Uaux_h, 1)


# Ciclo de punto fijo
def call_punto_fijo(U_h: np.ndarray, U0_loc: np.ndarray, Uaux_h: np.ndarray):
    Fx0 = Funcional(U_h, U0_loc)
    Fx = Fx0
    epsilon = EPSILON
    iter_num = 0

    flag = True
    while flag:
        np.copyto(Uaux_h, U_h)

        punto_fijo(U_h, U0_loc, Uaux_h)
        Fx0 = Fx

        Fx = Funcional(U_h, U0_loc)
        difF = abs(Fx0 - Fx)

        errp = error_relativo(U_h, Uaux_h)

        if (iter_num % 100) == 0:
            print(f"iteracion : {iter_num} Fx= {Fx} ||d_p||= {errp}")

        if (iter_num >= MAXITER) or (errp < epsilon) or (difF < epsilon * errp):
            print(f"iteracion : {iter_num} Fx= {Fx} ||d_p||= {errp}")
            flag = False

        iter_num += 1


def main():
    global imgnameNoisy, renglones, columnas

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("args", nargs="*")
    parsed = parser.parse_args()
    argv_list = parsed.args

    # Argumentos de entrada
    modoDirecto = False
    lamArg = 0.0
    betArg = 0.0
    kArg = 0

    if len(argv_list) == 1:
        imgnameNoisy = argv_list[0]
    elif len(argv_list) == 4:
        imgnameNoisy = argv_list[0]
        try:
            lamArg = float(argv_list[1])
            betArg = float(argv_list[2])
            kArg = int(argv_list[3])
        except Exception as e:
            print(f"ERROR al convertir parametros: {e}")
            sys.exit(-1)
        if lamArg <= 0.0 or betArg <= 0.0 or kArg <= 0:
            print("ERROR: lambda y beta deben ser > 0, y k debe ser entero > 0.")
            sys.exit(-1)
        modoDirecto = True
    else:
        print("ERROR: Numero de argumentos invalido.")
        print(f"  Modo autotuning: {sys.argv[0]} noisy.png")
        print(f"  Modo directo:    {sys.argv[0]} noisy.png <lambda> <beta> <k>")
        sys.exit(-1)

    print(f"\nInicia procesamiento ({'modo directo' if modoDirecto else 'modo autotuning'})...")

    # Carga de imagen
    IMAGEN_Noisy = cv2.imread(imgnameNoisy, cv2.IMREAD_GRAYSCALE)
    if IMAGEN_Noisy is None or IMAGEN_Noisy.size == 0:
        print("Error en la lectura de la imagen...")
        sys.exit(-1)

    renglones, columnas = IMAGEN_Noisy.shape
    print(f"Imagen cargada: {renglones}x{columnas}")

    # autotuning
    start = time.perf_counter()

    if modoDirecto:
        print(f"Ejecutando filtro directo con LAMBDA={lamArg}, BETA={betArg}, K={kArg}...")
        filtrada = ejecutarFiltroRB(IMAGEN_Noisy, lamArg, betArg, kArg)
    else:
        mejor = autotuning(IMAGEN_Noisy)
        filtrada = mejor.filtrada

    end = time.perf_counter()
    ms = (end - start) * 1000.0
    print(f"\nTiempo total de procesamiento: {ms} ms")

    # Guardado de imagen filtrada y residual
    cv2.imwrite("estimacionFinal_autotuning.png", filtrada)
    print("Imagen filtrada guardada: estimacionFinal_autotuning.png")

    diff = cv2.absdiff(IMAGEN_Noisy, filtrada)
    diffVis = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    cv2.imwrite("residual_normalizado.png", diffVis)
    print("Residual guardado: residual_normalizado.png")

    # Calculo de metricas finales
    snr = calcularSNR_denoising(IMAGEN_Noisy, filtrada)
    rB = ratioBordes(IMAGEN_Noisy, filtrada)
    rV = reduccionVarianza(IMAGEN_Noisy, filtrada)
    cR = densidadBordesCanny(IMAGEN_Noisy)
    cF = densidadBordesCanny(filtrada)
    rC = (cF / cR) if cR > 1e-6 else 1.0

    print("\nMetricas finales:")
    print(f"  SNR reduccion de ruido: {snr} dB")
    print(f"  Ratio de bordes:        {rB}")
    print(f"  Reduccion de varianza:  {rV} %")
    print(f"  Ratio Canny:            {rC}")


if __name__ == "__main__":
    main()
