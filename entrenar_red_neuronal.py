import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "ancho",
    "alto",
    "pixeles",
    "media_intensidad",
    "std_intensidad",
    "dark_pixels",
    "bright_pixels",
    "energia_grad",
    "densidad_canny",
]

TARGETS = ["lambda", "beta", "k"]


def ajustar_k_valido(valor_k: float) -> int:
    """Ajusta k al valor más cercano (1, 3 o 5)."""
    validos = np.array([1, 3, 5])
    return int(validos[np.argmin(np.abs(validos - valor_k))])


def crear_modelo_mlp(
    hidden_layers=(32, 16),
    alpha=1.0,
    max_iter=2000,
    random_state=42,
) -> TransformedTargetRegressor:
    """Crea un MLPRegressor"""
    pipeline_x = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            activation="relu",
            solver="lbfgs",
            alpha=alpha,
            max_iter=max_iter,
            random_state=random_state,
        )),
    ])
    return TransformedTargetRegressor(
        regressor=pipeline_x,
        transformer=StandardScaler(),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Entrena una red neuronal para predecir LAMBDA, BETA y K."
    )
    parser.add_argument("--dataset", default="dataset.csv", help="Ruta al CSV de entrenamiento")
    parser.add_argument("--salida", default="modelo_parametros_mlp.joblib", help="Archivo .joblib de salida")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proporción para prueba")
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    args = parser.parse_args()

    dataset_path = Path(args.dataset).resolve()
    salida_path = Path(args.salida).resolve()

    if not dataset_path.is_file():
        raise FileNotFoundError(f"No se encontró el dataset: {dataset_path}")

    df = pd.read_csv(dataset_path)
    if "estado" in df.columns:
        df = df[df["estado"] == "ok"].copy()

    df = df.dropna(subset=FEATURES + TARGETS).copy()
    if len(df) < 10:
        raise ValueError(f"Insuficientes registros para entrenar ({len(df)}).")

    X = df[FEATURES]
    y = df[TARGETS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )

    modelos = {}
    metricas = {}

    print(f"Entrenando red neuronal")
    for target in TARGETS:
        modelo = crear_modelo_mlp(random_state=args.seed)
        modelo.fit(X_train, y_train[target])

        preds = modelo.predict(X_test)
        mae = float(mean_absolute_error(y_test[target], preds))
        r2 = float(r2_score(y_test[target], preds))

        modelos[target] = modelo
        metricas[target] = {"mae": mae, "r2": r2}

        if target == "k":
            k_ajustado = np.array([ajustar_k_valido(v) for v in preds])
            acc_k = float(np.mean(k_ajustado == y_test[target].to_numpy(dtype=int)) * 100.0)
            metricas[target]["exactitud_k_pct"] = acc_k
            print(f"  - {target}: MAE={mae:.4f} | R2={r2:.4f} | Exactitud K ajustado={acc_k:.2f}%")
        else:
            print(f"  - {target}: MAE={mae:.6f} | R2={r2:.4f}")

    paquete = {
        "tipo_modelo": "MLPRegressor",
        "modelos": modelos,
        "features": FEATURES,
        "targets": TARGETS,
        "metricas_test": metricas,
    }

    joblib.dump(paquete, salida_path)
    print(f"\nGuardado correctamente: {salida_path}")


if __name__ == "__main__":
    main()
