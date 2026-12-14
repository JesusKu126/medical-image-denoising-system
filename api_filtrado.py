import base64
import os
import shutil
import threading
import uuid

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from evaluar_filtros import (
    es_estructura_delicada_baja_textura,
    extraer_features,
)
from selector import (
    RUTA_MODELO_PARAMETROS_DEFAULT,
    cargar_modelo_parametros,
    cargar_o_entrenar_selector,
    decidir_filtro_con_modelo,
    ejecutar_filtro_elegido,
    predecir_parametros_pf,
    preparar_imagen_segura,
)

# Configuracion de la API y CORS
app = FastAPI(title="API Filtrado de Imagenes")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BIN_PF = "./punto_fijo"
BIN_ANMN = "./test_sec"

PAQUETE_MODELO = cargar_o_entrenar_selector()
PAQUETE_PARAMETROS = cargar_modelo_parametros(RUTA_MODELO_PARAMETROS_DEFAULT)

# Evita que dos peticiones pisen los mismos archivos temporales
EXEC_LOCK = threading.Lock()


# Revisa si el servicio y los modelos estan listos
@app.get("/salud")
def verificar_salud():
    return {
        "estado": "ok",
        "modelo_cargado": PAQUETE_MODELO is not None,
        "modelo_parametros_cargado": PAQUETE_PARAMETROS is not None,
        "features": PAQUETE_MODELO.get("features", []),
        "features_parametros": PAQUETE_PARAMETROS.get("features", []) if PAQUETE_PARAMETROS else [],
    }


# Recibe una imagen, aplica el filtro y devuelve la salida en base64
@app.post("/filtrar")
async def filtrar_imagen(file: UploadFile = File(...)):
    nombre_original = os.path.basename(file.filename or "entrada.png")
    work_dir = f"work_api_{uuid.uuid4().hex[:8]}"
    os.makedirs(work_dir, exist_ok=True)
    ruta_subida = os.path.join(work_dir, nombre_original)

    try:
        with open(ruta_subida, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        ruta_segura = preparar_imagen_segura(
            ruta_subida,
            carpeta_trabajo=work_dir,
            nombre_seguro="entrada_segura.png",
        )
        feats = extraer_features(ruta_segura)

        if es_estructura_delicada_baja_textura(nombre_original, feats):
            filtro = "punto_fijo"
            motivo = "proteccion_detalle_estructura"
        else:
            filtro, motivo = decidir_filtro_con_modelo(feats, PAQUETE_MODELO)

        parametros_pf = None
        if filtro == "punto_fijo":
            parametros_pf = predecir_parametros_pf(ruta_segura, PAQUETE_PARAMETROS)

        with EXEC_LOCK:
            salida_raw, tiempo_ms, rc, stderr = ejecutar_filtro_elegido(
                filtro,
                ruta_segura,
                bin_pf=BIN_PF,
                bin_anmn=BIN_ANMN,
                parametros_pf=parametros_pf,
            )

            if rc != 0 or not salida_raw or not os.path.exists(salida_raw):
                return {
                    "error": "Fallo al generar la imagen filtrada.",
                    "filtro_elegido": filtro,
                    "parametros_pf": parametros_pf,
                    "returncode": rc,
                    "detalle": (stderr or "").strip(),
                }

            ruta_salida = os.path.join(work_dir, "filtrada_final.png")
            shutil.move(salida_raw, ruta_salida)

        with open(ruta_salida, "rb") as f_img:
            img_b64 = base64.b64encode(f_img.read()).decode("utf-8")

        return {
            "filtro_elegido": filtro,
            "criterio": motivo,
            "parametros_pf": parametros_pf,
            "tiempo_ms": round(tiempo_ms, 2),
            "features": feats,
            "imagen_filtrada_base64": img_b64,
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)