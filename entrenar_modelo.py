import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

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


# Redondea valores continuos de k a 1, 3 o 5
def ajustar_k_valido(valores_k: np.ndarray) -> np.ndarray:
    validos = np.array([1, 3, 5])
    return np.array([validos[np.argmin(np.abs(validos - v))] for v in valores_k])


# Entrena un RandomForest por parametro y guarda el paquete en .joblib
def main():
    parser = argparse.ArgumentParser(description="Entrena regresores Random Forest para lambda, beta y k.")
    parser.add_argument("--dataset", default="dataset.csv", help="CSV con los datos")
    parser.add_argument("--salida", default="modelo_parametros.joblib", help="Archivo .joblib de salida")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraccion para prueba")
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    if "estado" in df.columns:
        df = df[df["estado"] == "ok"].copy()

    df = df.dropna(subset=FEATURES + TARGETS)
    print(f"Registros validos: {len(df)}")

    if len(df) < 10:
        raise ValueError("Pocos datos validos para entrenar y probar.")

    X = df[FEATURES].astype(float)
    y = df[TARGETS].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    modelos = {}
    for target in TARGETS:
        reg = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        reg.fit(X_train, y_train[target])
        modelos[target] = reg

    print("\nMetricas en prueba:")
    for target in TARGETS:
        pred = modelos[target].predict(X_test)
        if target == "k":
            pred = ajustar_k_valido(pred)
        mae = mean_absolute_error(y_test[target], pred)
        r2 = r2_score(y_test[target], pred)
        print(f"  {target.upper():<6} -> MAE: {mae:.4f} | R2: {r2:.4f}")

    for target in TARGETS:
        modelos[target].fit(X, y[target])

    paquete_modelo = {
        "modelos": modelos,
        "features": FEATURES,
        "targets": TARGETS,
    }

    joblib.dump(paquete_modelo, args.salida)
    print(f"\nGuardado en: {args.salida}")


if __name__ == "__main__":
    main()
```[cite: 12]

### `entrenar_red_neuronal_3.py`

```python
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


# Redondea k a 1, 3 o 5
def ajustar_k_valido(valor_k: float) -> int:
    validos = np.array([1, 3, 5])
    return int(validos[np.argmin(np.abs(validos - valor_k))])


# Arma el MLP con escalado en entrada y salida
def crear_modelo_mlp(
    hidden_layers=(32, 16),
    alpha=1.0,
    max_iter=2000,
    random_state=42,
) -> TransformedTargetRegressor:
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


# Entrena un MLP por objetivo y guarda el modelo en .joblib
def main():
    parser = argparse.ArgumentParser(
        description="Entrena un MLPRegressor para estimar lambda, beta y k."
    )
    parser.add_argument("--dataset", default="dataset.csv", help="CSV con los datos")
    parser.add_argument("--salida", default="modelo_parametros_mlp.joblib", help="Archivo .joblib de salida")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraccion para prueba")
    parser.add_argument("--seed", type=int, default=42, help="Semilla")
    args = parser.parse_args()

    dataset_path = Path(args.dataset).resolve()
    salida_path = Path(args.salida).resolve()

    if not dataset_path.is_file():
        raise FileNotFoundError(f"No existe '{dataset_path}'")

    df = pd.read_csv(dataset_path)
    if "estado" in df.columns:
        df = df[df["estado"] == "ok"].copy()

    df = df.dropna(subset=FEATURES + TARGETS).copy()
    if len(df) < 10:
        raise ValueError(f"Pocos datos validos ({len(df)}).")

    X = df[FEATURES]
    y = df[TARGETS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )

    modelos = {}
    metricas = {}

    print(f"Entrenando MLP ({len(X_train)} train, {len(X_test)} test)...")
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
            print(f"  {target}: MAE={mae:.4f} | R2={r2:.4f} | acierto k={acc_k:.2f}%")
        else:
            print(f"  {target}: MAE={mae:.6f} | R2={r2:.4f}")

    paquete = {
        "tipo_modelo": "MLPRegressor",
        "modelos": modelos,
        "features": FEATURES,
        "targets": TARGETS,
        "metricas_test": metricas,
    }

    joblib.dump(paquete, salida_path)
    print(f"\nGuardado en: {salida_path}")


if __name__ == "__main__":
    main()