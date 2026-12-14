import argparse
import csv
import math
import re
import subprocess
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd

EXTENSIONES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ARCHIVOS_EXCLUIDOS = {"estimacionFinal_autotuning.png", "residual_normalizado.png"}

COLUMNAS = [
    "archivo",
    "ancho",
    "alto",
    "pixeles",
    "media_intensidad",
    "std_intensidad",
    "dark_pixels",
    "bright_pixels",
    "energia_grad",
    "densidad_canny",
    "lambda_pred",
    "beta_pred",
    "k_raw",
    "k_pred",
    "snr_db",
    "ratio_bordes",
    "reduccion_varianza",
    "ratio_canny",
    "tiempo_cpp_ms",
    "tiempo_total_seg",
    "estado",
    "detalle_error",
]


# Ajusta k a 1, 3 o 5
def ajustar_k_valido(valor_k: float) -> int:
    validos = np.array([1, 3, 5])
    return int(validos[np.argmin(np.abs(validos - valor_k))])


# Extrae caracteristicas de la imagen en grises
def extraer_features(ruta_imagen: Path) -> dict:
    gris = cv2.imread(str(ruta_imagen), cv2.IMREAD_GRAYSCALE)
    if gris is None:
        raise ValueError(f"No se pudo leer '{ruta_imagen}'")

    alto, ancho = gris.shape
    total = float(alto * ancho)
    img_f64 = gris.astype(np.float64)

    gx = cv2.Sobel(img_f64, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f64, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    edges = cv2.Canny(gris, 30, 90)

    return {
        "archivo": ruta_imagen.name,
        "ancho": int(ancho),
        "alto": int(alto),
        "pixeles": int(alto * ancho),
        "media_intensidad": float(np.mean(img_f64)),
        "std_intensidad": float(np.std(img_f64)),
        "dark_pixels": float(np.sum(gris < 40)) / total if total > 0 else 0.0,
        "bright_pixels": float(np.sum(gris > 215)) / total if total > 0 else 0.0,
        "energia_grad": float(np.mean(mag)),
        "densidad_canny": float(np.count_nonzero(edges)) / total if total > 0 else 0.0,
    }


# Extrae un numero con regex
def extraer_numero(patron: str, texto: str):
    match = re.search(patron, texto, flags=re.IGNORECASE)
    if not match:
        return math.nan
    return float(match.group(1))


# Lee metricas y tiempo de la ejecucion directa
def parsear_salida_directa(stdout: str) -> dict:
    idx_metricas = stdout.find("Metricas finales:")
    bloque_metricas = stdout[idx_metricas:] if idx_metricas != -1 else stdout

    return {
        "snr_db": extraer_numero(
            r"SNR reduccion de ruido:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            bloque_metricas,
        ),
        "ratio_bordes": extraer_numero(
            r"Ratio de bordes:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            bloque_metricas,
        ),
        "reduccion_varianza": extraer_numero(
            r"Reduccion de varianza:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            bloque_metricas,
        ),
        "ratio_canny": extraer_numero(
            r"Ratio Canny:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            bloque_metricas,
        ),
        "tiempo_cpp_ms": extraer_numero(
            r"Tiempo total de procesamiento:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*ms",
            stdout,
        ),
    }


# Devuelve archivos ya procesados con estado ok
def ya_procesados(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    hechos = set()
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("estado") == "ok" and row.get("archivo"):
                hechos.add(row["archivo"])
    return hechos


# Predice parametros con el modelo, corre punto_fijo y guarda el CSV
def main():
    parser = argparse.ArgumentParser(
        description="Predice parametros con el modelo, corre punto_fijo y guarda metricas en CSV."
    )
    parser.add_argument("--binario", default="./punto_fijo", help="Ejecutable de punto_fijo")
    parser.add_argument("--modelo", default="modelo_parametros_mlp.joblib", help="Modelo .joblib")
    parser.add_argument("--imagenes", required=True, help="Carpeta de imagenes")
    parser.add_argument("--salida", default="dataset_predicciones.csv", help="CSV de salida")
    parser.add_argument(
        "--dataset-ref",
        default="",
        help="CSV de autotuning opcional para comparar errores",
    )
    parser.add_argument("--timeout", type=int, default=300, help="Tiempo limite por imagen en segundos")
    args = parser.parse_args()

    binario = Path(args.binario).resolve()
    modelo_path = Path(args.modelo).resolve()
    carpeta_imgs = Path(args.imagenes).resolve()
    csv_salida = Path(args.salida).resolve()

    if not binario.is_file():
        raise FileNotFoundError(f"No existe el binario '{binario}'")
    if not modelo_path.is_file():
        raise FileNotFoundError(f"No existe el modelo '{modelo_path}'")
    if not carpeta_imgs.is_dir():
        raise NotADirectoryError(f"No existe la carpeta '{carpeta_imgs}'")

    paquete = joblib.load(modelo_path)
    modelos = paquete["modelos"]
    features_cols = paquete["features"]

    imagenes = sorted(
        (
            p for p in carpeta_imgs.iterdir()
            if p.is_file()
            and p.suffix.lower() in EXTENSIONES
            and p.name not in ARCHIVOS_EXCLUIDOS
        ),
        key=lambda p: (p.stat().st_size, p.name),
    )
    if not imagenes:
        print("No hay imagenes en la carpeta.")
        return

    procesados = ya_procesados(csv_salida)
    nuevo_archivo = not csv_salida.exists()

    with csv_salida.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNAS)
        if nuevo_archivo:
            writer.writeheader()

        for i, img_path in enumerate(imagenes, start=1):
            peso_kb = img_path.stat().st_size / 1024.0
            if img_path.name in procesados:
                print(f"[{i}/{len(imagenes)}] {img_path.name} ({peso_kb:.1f} KB) ya esta listo, se salta.")
                continue

            print(f"[{i}/{len(imagenes)}] {img_path.name} ({peso_kb:.1f} KB)...")
            t0 = time.perf_counter()

            try:
                feats = extraer_features(img_path)
                X_input = pd.DataFrame([[feats[col] for col in features_cols]], columns=features_cols)

                lam_pred = max(1e-4, float(modelos["lambda"].predict(X_input)[0]))
                bet_pred = max(1e-6, float(modelos["beta"].predict(X_input)[0]))
                k_raw = float(modelos["k"].predict(X_input)[0])
                k_pred = ajustar_k_valido(k_raw)

                comando = [
                    str(binario),
                    img_path.name,
                    f"{lam_pred:.6f}",
                    f"{bet_pred:.6f}",
                    str(k_pred),
                ]
                res = subprocess.run(
                    comando,
                    cwd=str(carpeta_imgs),
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                )
                dt = round(time.perf_counter() - t0, 3)

                fila_base = {c: "" for c in COLUMNAS}
                fila_base.update(feats)
                fila_base.update({
                    "lambda_pred": round(lam_pred, 6),
                    "beta_pred": round(bet_pred, 6),
                    "k_raw": round(k_raw, 4),
                    "k_pred": k_pred,
                    "tiempo_total_seg": dt,
                })

                if res.returncode != 0:
                    err = (res.stderr or res.stdout or "").strip().replace("\n", " | ")[:300]
                    fila_base.update({"estado": f"error_{res.returncode}", "detalle_error": err})
                    writer.writerow(fila_base)
                    f.flush()
                    print(f"  Error ({res.returncode}): {err}")
                    continue

                metricas = parsear_salida_directa(res.stdout)
                fila_base.update(metricas)
                fila_base.update({"estado": "ok", "detalle_error": ""})
                writer.writerow(fila_base)
                f.flush()

                print(
                    f"  Listo ({dt}s) | lam={lam_pred:.4f}, bet={bet_pred:.6f}, k={k_pred} | "
                    f"SNR={metricas['snr_db']:.2f} dB, rBordes={metricas['ratio_bordes']:.4f}, "
                    f"redVar={metricas['reduccion_varianza']:.2f}%"
                )

            except subprocess.TimeoutExpired:
                dt = round(time.perf_counter() - t0, 3)
                fila = {c: "" for c in COLUMNAS}
                fila.update({"archivo": img_path.name, "tiempo_total_seg": dt, "estado": "timeout", "detalle_error": "Timeout"})
                writer.writerow(fila)
                f.flush()
                print(f"  Tiempo agotado ({args.timeout}s).")

            except Exception as e:
                dt = round(time.perf_counter() - t0, 3)
                fila = {c: "" for c in COLUMNAS}
                fila.update({"archivo": img_path.name, "tiempo_total_seg": dt, "estado": "error", "detalle_error": str(e)[:300]})
                writer.writerow(fila)
                f.flush()
                print(f"  Fallo: {e}")

    print(f"\nGuardado en: {csv_salida}")

    if args.dataset_ref:
        ref_path = Path(args.dataset_ref).resolve()
        if ref_path.is_file():
            df_pred = pd.read_csv(csv_salida)
            df_ref = pd.read_csv(ref_path)
            if "estado" in df_ref.columns:
                df_ref = df_ref[df_ref["estado"] == "ok"]

            cols_ref = [
                c for c in [
                    "archivo", "lambda", "beta", "k", "score",
                    "snr_db", "ratio_bordes", "reduccion_varianza", "ratio_canny", "tiempo_total_seg"
                ]
                if c in df_ref.columns
            ]
            df_comp = pd.merge(
                df_pred[df_pred["estado"] == "ok"],
                df_ref[cols_ref],
                on="archivo",
                how="inner",
                suffixes=("_ia", "_auto"),
            )
            if not df_comp.empty:
                df_comp["err_abs_lambda"] = (df_comp["lambda_pred"] - df_comp["lambda"]).abs()
                df_comp["err_abs_beta"] = (df_comp["beta_pred"] - df_comp["beta"]).abs()
                df_comp["acierto_k"] = (df_comp["k_pred"] == df_comp["k"]).astype(int)

                comp_salida = csv_salida.with_name(csv_salida.stem + "_comparacion.csv")
                df_comp.to_csv(comp_salida, index=False)

                print(f"Comparacion guardada en: {comp_salida}")
                print("Resumen vs autotuning:")
                print(f"  Imagenes : {len(df_comp)}")
                print(f"  MAE LAMBDA: {df_comp['err_abs_lambda'].mean():.4f}")
                print(f"  MAE BETA  : {df_comp['err_abs_beta'].mean():.6f}")
                print(f"  Acierto K : {df_comp['acierto_k'].mean() * 100:.2f}%")
                if "snr_db_ia" in df_comp.columns and "snr_db_auto" in df_comp.columns:
                    print(f"  SNR medio : {df_comp['snr_db_ia'].mean():.2f} / {df_comp['snr_db_auto'].mean():.2f} dB")
        else:
            print(f"No se encontro '{ref_path}'")


if __name__ == "__main__":
    main()