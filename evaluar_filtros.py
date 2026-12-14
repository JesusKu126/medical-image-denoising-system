import csv
import glob
import os
import shutil
import subprocess
import time
import cv2
import numpy as np
import pandas as pd


# Detecta casos delicados con fondo oscuro o bordes finos para usar punto_fijo
def es_estructura_delicada_baja_textura(nombre_img, feats):
    nombre_lower = (nombre_img or "").lower()
    if "craneo" in nombre_lower:
        return True

    proteccion_radiografia = (
        float(feats.get("textura_lap", 999.0)) < 35.0
        and float(feats.get("densidad_canny", 0.0)) >= 0.18
        and float(feats.get("dark_pixels", 0.0)) > 0.45
    )

    baja_textura_fondo_oscuro = (
        float(feats.get("textura_lap", 999.0)) < 15.0
        and float(feats.get("energia_grad", 999.0)) < 35.0
        and float(feats.get("densidad_canny", 1.0)) < 0.08
        and float(feats.get("dark_pixels", 0.0)) > 0.50
    )

    return proteccion_radiografia or baja_textura_fondo_oscuro


# Calcula estadisticas y gradientes de la imagen
def extraer_features(ruta_img):
    img = cv2.imread(ruta_img, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"No se pudo leer '{ruta_img}'")

    g64 = img.astype(np.float64)
    _, std_val = cv2.meanStdDev(g64)

    gx = cv2.Sobel(g64, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g64, cv2.CV_64F, 0, 1, ksize=3)
    energia_grad = float(np.mean(np.hypot(gx, gy)))

    edges = cv2.Canny(img, 30, 90)
    densidad_canny = float(np.count_nonzero(edges) / float(img.size))

    lap = cv2.Laplacian(img, cv2.CV_64F)
    _, std_lap = cv2.meanStdDev(lap)

    dark_pixels = float(np.sum(img < 30) / float(img.size))
    rango = float(np.max(img) - np.min(img))

    return {
        "std_intensidad": float(std_val[0][0]),
        "energia_grad": energia_grad,
        "densidad_canny": densidad_canny,
        "textura_lap": float(std_lap[0][0]),
        "dark_pixels": dark_pixels,
        "rango_dinamico": rango,
    }


# Evalua limpieza en alta frecuencia y conservacion de bordes
def puntuar_salida(ruta_orig, ruta_filt):
    orig = cv2.imread(ruta_orig, cv2.IMREAD_GRAYSCALE)
    filt = cv2.imread(ruta_filt, cv2.IMREAD_GRAYSCALE)
    if orig is None or filt is None:
        return None

    if orig.shape != filt.shape:
        filt = cv2.resize(filt, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)

    o64 = orig.astype(np.float64)
    f64 = filt.astype(np.float64)

    _, std_o = cv2.meanStdDev(o64)
    _, std_f = cv2.meanStdDev(f64)

    lap_o = np.abs(cv2.Laplacian(o64, cv2.CV_64F))
    lap_f = np.abs(cv2.Laplacian(f64, cv2.CV_64F))
    limpieza_hf = (np.mean(lap_o) - np.mean(lap_f)) / (np.mean(lap_o) + 1e-9)

    gx_o = cv2.Sobel(o64, cv2.CV_64F, 1, 0, ksize=3)
    gy_o = cv2.Sobel(o64, cv2.CV_64F, 0, 1, ksize=3)
    gx_f = cv2.Sobel(f64, cv2.CV_64F, 1, 0, ksize=3)
    gy_f = cv2.Sobel(f64, cv2.CV_64F, 0, 1, ksize=3)

    mag_o = np.hypot(gx_o, gy_o)
    mag_f = np.hypot(gx_f, gy_f)
    ratio_grad = float(np.mean(mag_f) / (np.mean(mag_o) + 1e-9))

    res_std = float(np.std(o64 - f64) / (std_o[0][0] + 1e-9))

    penal_bordes = max(0.0, 0.55 - ratio_grad) * 4.0
    penal_res = max(0.0, res_std - 0.85) * 2.5

    score = (1.0 + limpieza_hf) * min(ratio_grad, 1.15) - penal_bordes - penal_res
    return {
        "score": float(score),
        "limpieza_hf": float(limpieza_hf),
        "ratio_grad": ratio_grad,
        "std_filt": float(std_f[0][0]),
    }


# Guarda la diferencia absoluta entre original y filtrada
def guardar_residual(ruta_orig, ruta_filt, ruta_residual):
    orig = cv2.imread(ruta_orig, cv2.IMREAD_GRAYSCALE)
    filt = cv2.imread(ruta_filt, cv2.IMREAD_GRAYSCALE)
    if orig is None or filt is None:
        return None
    if orig.shape != filt.shape:
        filt = cv2.resize(filt, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)
    residuo = cv2.absdiff(orig, filt)
    cv2.imwrite(ruta_residual, residuo)
    return ruta_residual


# Guarda una copia temporal sin espacios ni nombres largos
def preparar_ruidosa_segura(ruta_entrada, carpeta_trabajo="ruidosa_temp"):
    img = cv2.imread(ruta_entrada, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"No se pudo leer '{ruta_entrada}'")
    os.makedirs(carpeta_trabajo, exist_ok=True)
    ruta_segura = os.path.join(carpeta_trabajo, "Ruidosa.png")
    if not cv2.imwrite(ruta_segura, img):
        raise IOError(f"No se pudo guardar '{ruta_segura}'")
    return ruta_segura


# Busca el archivo generado por punto_fijo
def localizar_salida_punto_fijo(carpeta_trabajo, nombre_base):
    candidatos = [
        os.path.join(carpeta_trabajo, "estimacionFinal_autotuning.png"),
        os.path.join(carpeta_trabajo, "imagenFiltrada_pf.png"),
        os.path.join(carpeta_trabajo, "resultado_pf.png"),
        os.path.join(carpeta_trabajo, "salida_pf.png"),
    ]
    for c in candidatos:
        if os.path.exists(c):
            return c
    return None


# Escribe una fila en el CSV y fuerza el vaciado a disco
def append_fila_csv_inmediato(salida_csv, fila):
    archivo_nuevo = not os.path.exists(salida_csv) or os.path.getsize(salida_csv) == 0
    with open(salida_csv, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fila.keys()))
        if archivo_nuevo:
            writer.writeheader()
        writer.writerow(fila)
        f.flush()
        os.fsync(f.fileno())


# Carga nombres de imagenes ya guardadas en el CSV
def cargar_imagenes_ya_evaluadas(salida_csv):
    ya_evaluadas = set()
    if os.path.exists(salida_csv) and os.path.getsize(salida_csv) > 0:
        try:
            df_prev = pd.read_csv(salida_csv)
            if "imagen" in df_prev.columns:
                ya_evaluadas.update(df_prev["imagen"].dropna().astype(str).tolist())
        except Exception as e:
            print(f"No se pudo leer '{salida_csv}': {e}")
    return ya_evaluadas


# Ordena imagenes de menor a mayor cantidad de pixeles
def ordenar_rutas_menor_a_mayor_tamano(rutas):
    info_rutas = []
    for ruta in rutas:
        img = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            alto, ancho = img.shape[:2]
            pixeles = int(alto) * int(ancho)
        else:
            alto, ancho, pixeles = 0, 0, float("inf")
        peso_bytes = os.path.getsize(ruta) if os.path.exists(ruta) else 0
        info_rutas.append((pixeles, peso_bytes, os.path.basename(ruta), ruta, ancho, alto))

    info_rutas.sort(key=lambda item: (item[0], item[1], item[2]))
    return info_rutas


# Decide que filtro conviene mas segun reglas y scores
def resolver_ganador_evaluador(nombre_img, feats, met_anmn, met_pf):
    if es_estructura_delicada_baja_textura(nombre_img, feats) and met_pf is not None:
        return "punto_fijo", "proteccion_detalle_estructura"

    bajo_std_y_grad = (
        float(feats.get("std_intensidad", 999.0)) <= 63.5
        and float(feats.get("energia_grad", 999.0)) <= 125.0
        and float(feats.get("densidad_canny", 1.0)) <= 0.375
    )
    if bajo_std_y_grad and met_anmn is not None:
        return "anmn", "patron_balance_anmn"

    if met_anmn and met_pf:
        ganador = "anmn" if met_anmn["score"] >= met_pf["score"] else "punto_fijo"
        return ganador, "comparacion_score"
    elif met_anmn and not met_pf:
        return "anmn_solo_evaluado", "solo_anmn"
    elif met_pf and not met_anmn:
        return "punto_fijo_solo_evaluado", "solo_punto_fijo"
    else:
        return "sin_salida", "sin_salida"


# Prueba ambos filtros en una carpeta y guarda comparativas
def evaluar_carpeta(
    carpeta_imgs="imgs_ruidosas",
    bin_punto_fijo="./punto_fijo",
    bin_anmn="./test_sec",
    carpeta_salidas="resultados_comparativa",
    salida_csv="comparativa_selectores.csv",
    saltar_duplicados=True,
):
    os.makedirs(carpeta_salidas, exist_ok=True)
    ya_evaluadas = cargar_imagenes_ya_evaluadas(salida_csv) if saltar_duplicados else set()

    extensiones = ("*.png", "*.jpg", "*.jpeg")
    rutas = []
    for ext in extensiones:
        rutas.extend(glob.glob(os.path.join(carpeta_imgs, ext)))

    if not rutas:
        print(f"No hay imagenes en '{carpeta_imgs}'.")
        return

    rutas_ordenadas = ordenar_rutas_menor_a_mayor_tamano(rutas)
    print(f"Imagenes ordenadas ({len(rutas_ordenadas)}):")
    for idx, (pixeles, _, nombre, _, ancho, alto) in enumerate(rutas_ordenadas, start=1):
        px_str = str(int(pixeles)) if pixeles != float("inf") else "?"
        print(f"  {idx:2d}. {nombre:38s} -> {ancho}x{alto} ({px_str} px)")

    nuevas_filas = 0
    for pixeles, _, nombre_img, ruta, ancho, alto in rutas_ordenadas:
        if saltar_duplicados and nombre_img in ya_evaluadas:
            print(f"Saltando {nombre_img} (ya esta en {salida_csv}).")
            continue

        base = os.path.splitext(nombre_img)[0]
        dir_img = os.path.join(carpeta_salidas, base)
        os.makedirs(dir_img, exist_ok=True)

        try:
            ruta_ruidosa_segura = preparar_ruidosa_segura(ruta)
            feats = extraer_features(ruta_ruidosa_segura)
        except Exception as e:
            print(f"Error preparando {base}: {e}")
            continue

        dest_ruidosa = os.path.join(dir_img, "Ruidosa.png")
        shutil.copy2(ruta_ruidosa_segura, dest_ruidosa)

        pf_prev = localizar_salida_punto_fijo(".", "Ruidosa.png")
        if pf_prev and os.path.exists(pf_prev):
            os.remove(pf_prev)

        t0 = time.perf_counter()
        proc_pf = subprocess.run([bin_punto_fijo, ruta_ruidosa_segura], capture_output=True, text=True)
        t_pf = (time.perf_counter() - t0) * 1000.0

        archivo_anmn_def = "imagenFiltrada.png"
        if os.path.exists(archivo_anmn_def):
            os.remove(archivo_anmn_def)

        t0 = time.perf_counter()
        proc_anmn = subprocess.run([bin_anmn, ruta_ruidosa_segura], capture_output=True, text=True)
        t_anmn = (time.perf_counter() - t0) * 1000.0

        out_anmn = None
        res_anmn = None
        if os.path.exists(archivo_anmn_def):
            out_anmn = os.path.join(dir_img, f"{base}_anmn.png")
            shutil.move(archivo_anmn_def, out_anmn)
            res_anmn = os.path.join(dir_img, f"{base}_ruido_anmn.png")
            guardar_residual(dest_ruidosa, out_anmn, res_anmn)

        out_pf = None
        res_pf = None
        pf_generado = localizar_salida_punto_fijo(".", "Ruidosa.png")
        if pf_generado and os.path.exists(pf_generado):
            out_pf = os.path.join(dir_img, f"{base}_pf.png")
            shutil.copy2(pf_generado, out_pf)
            res_pf = os.path.join(dir_img, f"{base}_ruido_pf.png")
            guardar_residual(dest_ruidosa, out_pf, res_pf)

        met_anmn = puntuar_salida(dest_ruidosa, out_anmn) if out_anmn else None
        met_pf = puntuar_salida(dest_ruidosa, out_pf) if out_pf else None

        ganador, criterio = resolver_ganador_evaluador(nombre_img, feats, met_anmn, met_pf)

        elegida_filt = None
        elegida_ruido = None
        if ganador == "anmn" and out_anmn:
            elegida_filt, elegida_ruido = out_anmn, res_anmn
        elif ganador == "punto_fijo" and out_pf:
            elegida_filt, elegida_ruido = out_pf, res_pf
        elif out_pf:
            elegida_filt, elegida_ruido = out_pf, res_pf
        elif out_anmn:
            elegida_filt, elegida_ruido = out_anmn, res_anmn

        if elegida_filt and os.path.exists(elegida_filt):
            shutil.copy2(elegida_filt, os.path.join(dir_img, "Filtrada.png"))
        if elegida_ruido and os.path.exists(elegida_ruido):
            shutil.copy2(elegida_ruido, os.path.join(dir_img, "Ruido.png"))

        fila = {
            "imagen": nombre_img,
            "ancho": ancho,
            "alto": alto,
            "pixeles": int(pixeles) if pixeles != float("inf") else None,
            "mejor_filtro": ganador,
            "criterio_ganador": criterio,
            "score_anmn": met_anmn["score"] if met_anmn else None,
            "score_pf": met_pf["score"] if met_pf else None,
            "limpieza_hf_anmn": met_anmn["limpieza_hf"] if met_anmn else None,
            "ratio_grad_anmn": met_anmn["ratio_grad"] if met_anmn else None,
            "limpieza_hf_pf": met_pf["limpieza_hf"] if met_pf else None,
            "ratio_grad_pf": met_pf["ratio_grad"] if met_pf else None,
            "tiempo_pf_ms": round(t_pf, 2),
            "tiempo_anmn_ms": round(t_anmn, 2),
            "rc_pf": proc_pf.returncode,
            "rc_anmn": proc_anmn.returncode,
        }
        fila.update(feats)

        append_fila_csv_inmediato(salida_csv, fila)
        ya_evaluadas.add(nombre_img)
        nuevas_filas += 1

        print(
            f"  {base} ({ancho}x{alto}) -> {ganador} ({criterio}) "
            f"| anmn={fila['score_anmn']} | pf={fila['score_pf']}"
        )

    print(f"\nListo: {nuevas_filas} filas nuevas en '{salida_csv}'.")
    if os.path.exists(salida_csv) and os.path.getsize(salida_csv) > 0:
        df_total = pd.read_csv(salida_csv)
        print(f"Total en '{salida_csv}': {len(df_total)} filas.")
        if "mejor_filtro" in df_total.columns:
            print("\nConteo por filtro:")
            print(df_total["mejor_filtro"].value_counts())


if __name__ == "__main__":
    evaluar_carpeta(
        carpeta_imgs="imgs_ruidosas",
        bin_punto_fijo="./punto_fijo",
        bin_anmn="./test_sec",
        carpeta_salidas="resultados_comparativa",
        salida_csv="comparativa_selectores.csv",
    )