# medical-image-denoising-system
% MID : Medical Image Denoising & Phase Filtering System

# ABOUT

- Author          : Jesús Alejandro Ku Delgado
- Base Algorithms : Iván de Jesús May-Cen <ivan.mc@progreso.tecnm.mx>
- Institution     : Instituto Tecnológico de Mérida (ITM) / CIMAT Unidad Mérida
- Copyright       : 2026
- Licence         : 

# ACKNOWLEDGMENTS & DATASET CREDITS

Test images used during development and evaluation were obtained from the **fastMRI** dataset. We thank the fastMRI team and its contributors for providing access to these medical imaging data.

Note: The fastMRI test images are not included or distributed in this Git repository, nor are they attached to the technical reports or user manuals. Anyone wishing to use those test images must request and obtain them directly from fastMRI according to their terms and access policies.*

# OVERVIEW

This repository contains an end-to-end system for medical image denoising and wrapped phase filtering. It integrates numerical filtering algorithms implemented in C++ and Python, automated parameter prediction using Machine Learning (`RandomForestRegressor` and Multi-Layer Perceptron), rule-based/ML filter selection, a Dockerized FastAPI REST service, and a cross-platform mobile application (Android APK), alongside technical reports and user manuals.

# REPOSITORY STRUCTURE

- **Core Numerical Filters (C++ & Python):**
  - `punto_fijo.cpp` / `punto_fijo.py`: Fixed-point variational filtering with Red-Black Gauss-Seidel optimization, rule-based logic, and parameter autotuning.
  - `filtradoANMNsecuencial.cpp` / `filtradoANMNsecuencial.py`: Sequential filtering for combined Additive and Multiplicative Noise (ANMN).
  - `punto_fijo` / `test_sec`: Precompiled Linux binaries.

- **Machine Learning & Evaluation:**
  - `entrenar_modelo.py` / `modelo_parametros.joblib`: Multi-target `RandomForestRegressor` training and serialized model for regularization parameters ($\lambda$, $\beta$, $k$).
  - `entrenar_red_neuronal.py` / `modelo_parametros_mlp.joblib`: Neural network (MLP) parameter predictor and benchmark (`prueba_mlp.csv`).
  - `prediccion_pf.py`: Inference pipeline for parameter prediction and fixed-point filtering.
  - `selector.py` / `selector_modelo.pkl` / `comparativa_selectores.csv`: Hybrid and ML-based filter selection scripts and comparative metrics.
  - `entrenamiento.py` / `evaluar_filtros.py`: Feature extraction, dataset generation (`dataset.csv`, `dataset_predicciones.csv`, `dataset_predicciones_comparacion.csv`), and quantitative evaluation.

- **REST API & Deployment:**
  - `api_filtrado.py`: FastAPI backend service exposing the C++/Python denoising pipeline.
  - `dockerfile` & `requerimientos.txt`: Container configuration (Ubuntu 22.04, `g++`, OpenCV, Blitz++, OpenMP, Python dependencies) for cloud deployment.

- **Mobile Application:**
  - `app-release.apk`: Compiled Android application for medical image denoising.

- **Documentation & Manuals (PDF):**
  - User Manuals: `Manual del usuario cdigos.pdf`, `Manual del usuario herramientas de denoising.pdf`, `Manual de usuario red neuronal.pdf`, `Manual de usuario servicio de red.pdf`, `Manual del usuario app movil.pdf`.
  - Technical Reports: `Informe_identificacin_de_mtodos.pdf`, `informe_de_implementacin_de_mtodos.pdf`, `Informe_tcnicas_de_ciencias_de_datos.pdf`, `Informe_mtodo_de_ciencias_de_datos.pdf`, `Informe_de_herramientas_de_inteligencia_artificial.pdf`, `Informe_Implementar_de_una_red_neuronal.pdf`, `Informe_app_movil.pdf`.

# UNIX/LINUX USER GUIDE

The C++ source codes are compilable on Unix/Linux environments.

- **Libraries Required:**
  - C++: OpenCV 4, Blitz++, OpenMP, and standard real-time library (`-lrt`).
  - Python: See `requerimientos.txt` (`numpy`, `pandas`, `scikit-learn`, `joblib`, `opencv-python`, `fastapi`, `uvicorn`).

- **Compilation (C++):**
  ```bash
  g++ -O2 -fopenmp punto_fijo.cpp -o punto_fijo -lrt -lblitz `pkg-config --cflags --libs opencv4`
  g++ -O2 filtradoANMNsecuencial.cpp -o test_sec -lrt -lblitz `pkg-config --cflags --libs opencv4`
