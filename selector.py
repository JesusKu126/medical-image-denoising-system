import argparse
import os
import pickle
import shutil
import subprocess
import time
import cv2
import joblib
import numpy as np
import pandas as pd

from evaluar_filtros import (
    es_estructura_delicada_baja_textura,
    extraer_features,
    localizar_salida_punto_fijo,
)

try:
    from sklearn.tree import DecisionTreeClassifier

    SKLEARN_DISPONIBLE = True
except ImportError:
    SKLEARN_DISPONIBLE = False

# Features y rutas por defecto
FEATURES_DEFAULT = [
    "std_intensidad",
    "energia_grad",
    "densidad_canny",
    "textura_lap",
    "dark_pixels",
    "rango_dinamico",
]

RUTA_MODELO_DEFAULT = "selector_modelo.pkl"
RUTA_MODELO_PARAMETROS_DEFAULT = "modelo_parametros_mlp.joblib"
CSV_DEFAULT = "comparativa_selectores.csv"


# Entrena el arbol selector desde el CSV
def entrenar_selector_modelo(
    csv_path=CSV_DEFAULT,
    salida_modelo=RUTA_MODELO_DEFAULT,
    features=None,
):
    if features is None:
        features = FEATURES_DEFAULT

    if not SKLEARN_DISPONIBLE:
        raise RuntimeError(
            "Falta scikit-learn. Instalalo con: sudo apt install -y python3-sklearn"
        )

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No existe el CSV '{csv_path}'")

    df = pd.read_csv(csv_path)
    df_valido = df.dropna(subset=features + ["mejor_filtro"]).copy()
    if df_valido.empty:
        raise ValueError(f"Sin datos validos en '{csv_path}' para entrenar")

    X = df_valido[features]
    y = df_valido["mejor_filtro"].astype(str)

    modelo = DecisionTreeClassifier(max_depth=4, min_samples_leaf=2, random_state=42)
    modelo.fit(X, y)

    paquete = {
        "modelo": modelo,
        "features": features,
    }
    with open(salida_modelo, "wb") as f:
        pickle.dump(paquete, f)

    return paquete


# Carga el selector o lo entrena si hace falta
def cargar_o_entrenar_selector(
    ruta_modelo=RUTA_MODELO_DEFAULT,
    csv_path=CSV_DEFAULT,
    reentrenar=False,
):
    if not reentrenar and os.path.exists(ruta_modelo):
        with open(ruta_modelo, "rb") as f:
            return pickle.load(f)
    return entrenar_selector_modelo(csv_path=csv_path, salida_modelo=ruta_modelo)


# Carga el modelo de parametros si existe
def cargar_modelo_parametros(ruta_modelo=RUTA_MODELO_PARAMETROS_DEFAULT):
    if ruta_modelo and os.path.exists(ruta_modelo):
        return joblib.load(ruta_modelo)
    return None


# Redondea k al valor permitido mas cercano
def ajustar_k_valido(valor_k: float) -> int:
    validos = np.array([1, 3, 5])
    return int(validos[np.argmin(np.abs(validos - valor_k))])


# Calcula las 9 caracteristicas para predecir parametros
def extraer_features_parametros(ruta_imagen: str) -> dict:
    gris = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)
    if gris is None:
        raise ValueError(f"No se pudo abrir '{ruta_imagen}'")

    alto, ancho = gris.shape
    total = float(alto * ancho)
    img_f64 = gris.astype(np.float64)

    gx = cv2.Sobel(img_f64, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f64, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    edges = cv2.Canny(gris, 30, 90)

    return {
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


# Predice lambda, beta y k para punto_fijo
def predecir_parametros_pf(ruta_segura: str, paquete_params: dict | None) -> dict | None:
    if not paquete_params or "modelos" not in paquete_params or "features" not in paquete_params:
        return None

    feats = extraer_features_parametros(ruta_segura)
    cols = paquete_params["features"]
    modelos = paquete_params["modelos"]

    X_input = pd.DataFrame([[float(feats[c]) for c in cols]], columns=cols)
    lam_pred = max(1e-4, float(modelos["lambda"].predict(X_input)[0]))
    bet_pred = max(1e-6, float(modelos["beta"].predict(X_input)[0]))
    k_raw = float(modelos["k"].predict(X_input)[0])
    k_pred = ajustar_k_valido(k_raw)

    return {
        "lambda": round(lam_pred, 6),
        "beta": round(bet_pred, 6),
        "k_raw": round(k_raw, 4),
        "k": k_pred,
    }


# Elige filtro con el arbol entrenado
def decidir_filtro_con_modelo(feats, paquete):
    if paquete is None or "modelo" not in paquete or "features" not in paquete:
        raise RuntimeError("No hay modelo cargado para decidir el filtro")

    cols = paquete["features"]
    X_new = pd.DataFrame([[float(feats[c]) for c in cols]], columns=cols)
    pred = str(paquete["modelo"].predict(X_new)[0])
    return pred, "modelo_entrenado"


# Guarda copia limpia en escala de grises
def preparar_imagen_segura(
    ruta_entrada,
    carpeta_trabajo="work_selector",
    nombre_seguro="entrada_segura.png",
):
    if not os.path.isfile(ruta_entrada):
        raise FileNotFoundError(f"No se encontro '{ruta_entrada}'")

    img = cv2.imread(ruta_entrada, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"No se pudo leer '{ruta_entrada}' en escala de grises")

    os.makedirs(carpeta_trabajo, exist_ok=True)
    ruta_segura = os.path.join(carpeta_trabajo, nombre_seguro)
    if not cv2.imwrite(ruta_segura, img):
        raise IOError(f"No se pudo guardar '{ruta_segura}'")

    return ruta_segura


# Corre el ejecutable elegido y devuelve ruta y tiempo
def ejecutar_filtro_elegido(
    filtro,
    ruta_segura,
    bin_pf="./punto_fijo",
    bin_anmn="./test_sec",
    parametros_pf=None,
):
    archivo_pf = "estimacionFinal_autotuning.png"
    archivo_anmn = "imagenFiltrada.png"

    for f in (archivo_pf, archivo_anmn):
        if os.path.exists(f):
            os.remove(f)

    if filtro == "punto_fijo":
        if parametros_pf:
            cmd = [
                bin_pf,
                ruta_segura,
                f"{float(parametros_pf['lambda']):.6f}",
                f"{float(parametros_pf['beta']):.6f}",
                str(int(parametros_pf["k"])),
            ]
        else:
            cmd = [bin_pf, ruta_segura]
    else:
        cmd = [bin_anmn, ruta_segura]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if filtro == "punto_fijo":
        salida = localizar_salida_punto_fijo(".", os.path.basename(ruta_segura))
    else:
        salida = archivo_anmn if os.path.exists(archivo_anmn) else None

    return salida, elapsed_ms, proc.returncode, proc.stderr


# Procesa una imagen y mueve el resultado a su destino
def procesar_imagen_usuario(
    ruta_imagen,
    salida_final=None,
    ruta_modelo=RUTA_MODELO_DEFAULT,
    ruta_modelo_params=RUTA_MODELO_PARAMETROS_DEFAULT,
    csv_path=CSV_DEFAULT,
    reentrenar=False,
    bin_pf="./punto_fijo",
    bin_anmn="./test_sec",
    carpeta_trabajo="imgs_filtradas"
):
    nombre_original = os.path.basename(ruta_imagen)
    ruta_segura = preparar_imagen_segura(ruta_imagen, carpeta_trabajo=carpeta_trabajo)
    feats = extraer_features(ruta_segura)

    if es_estructura_delicada_baja_textura(nombre_original, feats):
        filtro = "punto_fijo"
        motivo = "proteccion_detalle_estructura"
    else:
        paquete = cargar_o_entrenar_selector(
            ruta_modelo=ruta_modelo,
            csv_path=csv_path,
            reentrenar=reentrenar,
        )
        filtro, motivo = decidir_filtro_con_modelo(feats, paquete)

    parametros_pf = None
    if filtro == "punto_fijo":
        paquete_params = cargar_modelo_parametros(ruta_modelo_params)
        parametros_pf = predecir_parametros_pf(ruta_segura, paquete_params)

    print(f"Imagen: {ruta_imagen}")
    print(f"Copia:  {ruta_segura}")
    print(f"Filtro: {filtro} ({motivo})")
    if parametros_pf:
        print(
            f"Params PF: lambda={parametros_pf['lambda']:.6f}, "
            f"beta={parametros_pf['beta']:.6f}, k={parametros_pf['k']} (raw={parametros_pf['k_raw']})"
        )
    print(
        f"Metricas: std={feats['std_intensidad']:.2f}, grad={feats['energia_grad']:.2f}, "
        f"canny={feats['densidad_canny']:.4f}, lap={feats['textura_lap']:.2f}, "
        f"dark={feats['dark_pixels']:.4f}"
    )

    salida_raw, tiempo_ms, rc, stderr = ejecutar_filtro_elegido(
        filtro,
        ruta_segura,
        bin_pf=bin_pf,
        bin_anmn=bin_anmn,
        parametros_pf=parametros_pf,
    )
    print(f"Salida del binario: rc={rc}, tiempo={tiempo_ms:.1f} ms")

    if rc != 0 and stderr:
        print(f"Error en binario: {stderr.strip()}")

    if not salida_raw or not os.path.exists(salida_raw):
        print("No se genero imagen de salida.")
        return None

    if salida_final is None:
        base_limpio = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_"
            for ch in os.path.splitext(nombre_original)[0]
        ).strip("_") or "imagen"
        os.makedirs("salidas_filtradas", exist_ok=True)
        salida_final = os.path.join("salidas_filtradas", f"{base_limpio}_{filtro}.png")

    os.makedirs(os.path.dirname(os.path.abspath(salida_final)), exist_ok=True)
    shutil.move(salida_raw, salida_final)
    print(f"Guardado en: {salida_final}")
    return salida_final


# Lectura de argumentos por consola
def main():
    parser = argparse.ArgumentParser(
        description="Elige entre anmn y punto_fijo y predice parametros para punto_fijo."
    )
    parser.add_argument("imagen", nargs="?", help="Ruta de la imagen")
    parser.add_argument("-o", "--salida", help="Ruta de salida")
    parser.add_argument("--modelo", default=RUTA_MODELO_DEFAULT, help="Archivo .pkl del selector")
    parser.add_argument(
        "--modelo-params",
        default=RUTA_MODELO_PARAMETROS_DEFAULT,
        help="Archivo .joblib de parametros",
    )
    parser.add_argument("--csv", default=CSV_DEFAULT, help="CSV base para entrenar")
    parser.add_argument(
        "--reentrenar",
        action="store_true",
        help="Vuelve a entrenar el selector antes de correr",
    )
    parser.add_argument("--bin-pf", default="./punto_fijo", help="Ejecutable de punto_fijo")
    parser.add_argument("--bin-anmn", default="./test_sec", help="Ejecutable de ANMN")
    args = parser.parse_args()

    ruta_img = args.imagen
    if not ruta_img:
        ruta_img = input("Ruta de la imagen: ").strip().strip('"').strip("'")

    procesar_imagen_usuario(
        ruta_img,
        salida_final=args.salida,
        ruta_modelo=args.modelo,
        ruta_modelo_params=args.modelo_params,
        csv_path=args.csv,
        reentrenar=args.reentrenar,
        bin_pf=args.bin_pf,
        bin_anmn=args.bin_anmn,
    )


if __name__ == "__main__":
    main()