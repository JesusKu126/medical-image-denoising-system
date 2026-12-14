import argparse
import csv
import math
import re
import subprocess
import time
from pathlib import Path
import cv2
import numpy as np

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
    "lambda",
    "beta",
    "k",
    "score",
    "snr_db",
    "ratio_bordes",
    "reduccion_varianza",
    "ratio_canny",
    "tiempo_cpp_ms",
    "tiempo_total_seg",
    "estado",
    "detalle_error",
]


# Saca las caracteristicas de la imagen en grises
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


# Busca un valor numerico en texto con regex
def extraer_numero(patron: str, texto: str, como_int: bool = False):
    match = re.search(patron, texto, flags=re.IGNORECASE)
    if not match:
        return None if como_int else math.nan
    return int(match.group(1)) if como_int else float(match.group(1))


# Lee parametros, score y metricas de la salida del binario
def parsear_salida(stdout: str) -> dict:
    idx_mejor = stdout.find("MEJOR COMBINACION ENCONTRADA:")
    bloque_mejor = stdout[idx_mejor:] if idx_mejor != -1 else stdout

    idx_metricas = stdout.find("Metricas finales:")
    bloque_metricas = stdout[idx_metricas:] if idx_metricas != -1 else stdout

    return {
        "lambda": extraer_numero(r"LAMBDA\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", bloque_mejor),
        "beta": extraer_numero(r"BETA\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", bloque_mejor),
        "k": extraer_numero(r"\bK\s*=\s*(\d+)", bloque_mejor, como_int=True),
        "score": extraer_numero(r"Score\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", bloque_mejor),
        "snr_db": extraer_numero(r"SNR reduccion de ruido:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", bloque_metricas),
        "ratio_bordes": extraer_numero(r"Ratio de bordes:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", bloque_metricas),
        "reduccion_varianza": extraer_numero(r"Reduccion de varianza:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", bloque_metricas),
        "ratio_canny": extraer_numero(r"Ratio Canny:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", bloque_metricas),
        "tiempo_cpp_ms": extraer_numero(r"Tiempo total de autotuning:\s*([+-]?\d+(?:\.\d+)?)\s*ms", stdout),
    }


# Devuelve los archivos ya registrados como ok en el CSV
def ya_procesados(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    hechos = set()
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("estado") == "ok" and row.get("archivo"):
                hechos.add(row["archivo"])
    return hechos


# Corre el autotuning en una carpeta y guarda resultados en CSV
def main():
    parser = argparse.ArgumentParser(
        description="Genera un CSV de parametros y metricas ejecutando autotuning en una carpeta."
    )
    parser.add_argument("--binario", required=True, help="Ruta del ejecutable de punto_fijo")
    parser.add_argument("--imagenes", required=True, help="Carpeta con las imagenes")
    parser.add_argument("--salida", default="dataset.csv", help="CSV de salida")
    parser.add_argument("--timeout", type=int, default=1000, help="Tiempo limite por imagen en segundos")
    args = parser.parse_args()

    binario = Path(args.binario).resolve()
    carpeta_imgs = Path(args.imagenes).resolve()
    csv_salida = Path(args.salida).resolve()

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
                res = subprocess.run(
                    [str(binario), img_path.name],
                    cwd=str(carpeta_imgs),
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                )
                dt = round(time.perf_counter() - t0, 3)

                if res.returncode != 0:
                    err = (res.stderr or res.stdout or "").strip().replace("\n", " | ")[:300]
                    fila = {c: "" for c in COLUMNAS}
                    fila.update(feats)
                    fila.update({"tiempo_total_seg": dt, "estado": f"error_{res.returncode}", "detalle_error": err})
                    writer.writerow(fila)
                    f.flush()
                    print(f"  Error ({res.returncode}): {err}")
                    continue

                parsed = parsear_salida(res.stdout)
                if math.isnan(parsed["lambda"]) or math.isnan(parsed["beta"]) or parsed["k"] is None:
                    fila = {c: "" for c in COLUMNAS}
                    fila.update(feats)
                    fila.update({"tiempo_total_seg": dt, "estado": "parse_error", "detalle_error": "Faltan LAMBDA/BETA/K"})
                    writer.writerow(fila)
                    f.flush()
                    print("  No se encontraron LAMBDA, BETA o K en la salida.")
                    continue

                fila = {c: "" for c in COLUMNAS}
                fila.update(feats)
                fila.update(parsed)
                fila.update({"tiempo_total_seg": dt, "estado": "ok", "detalle_error": ""})
                writer.writerow(fila)
                f.flush()
                print(
                    f"  Listo ({dt}s) | lambda={parsed['lambda']}, beta={parsed['beta']}, "
                    f"k={parsed['k']}, score={parsed['score']}"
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

    print(f"\nCSV guardado en: {csv_salida}")


if __name__ == "__main__":
    main()