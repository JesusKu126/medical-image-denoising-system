//*************************************************************************
// Programa que resuelve el modelo variacional de punto fijo con
// Gauss-Seidel Red-Black, autotuning de parametros y evaluacion de metricas
//
// Author       : Iván de Jesús May-Cen
// Language     : C++
// Compiler     : g++ / OpenMP
//
//  para compilar :
//    g++ -O3 -fopenmp punto_fijo.cpp -o punto_fijo `pkg-config --cflags --libs opencv4`
//  para ejecutar:
//    ./punto_fijo imagenRuidosa.png
//    ./punto_fijo imagenRuidosa.png <lambda> <beta> <k>
//*************************************************************************
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <blitz/array.h>
#include <random/uniform.h>
#include <random/normal.h>
#include <cmath>
#include <float.h>
#include <iostream>
#include <fstream>
#include <exception>
#include <chrono>
#include <omp.h>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <string>

using namespace std;
using namespace cv;
using namespace blitz;
using namespace ranlib;

// Variables globales
long int renglones, columnas;
double* U0;
double TAO = 0.001, EPSILON = 1.0e-8, coefR = 15.0, BETA, LAMBDA;
int MAXITER = 200000, K = 5;
char imgnameNoisy[256];

// Declaracion de funciones
double Funcional(double* P, double* Phase0);
void boundaryCond1(double* T, int renglones, int columnas);
void error_relativo(double* errorRe, double* Re, double* Reo);
void punto_fijo(double* U_h, double* U0, double* Uaux_h);
void call_punto_fijo(double* U_h, double* U0, double* Uaux_h);
void iteracion_Gauss_Seidel_RB(double* U_h, double* U0, double* Uaux_h, int R_B);

// SNR de denoising
double calcularSNR_denoising(const Mat& ruidosa, const Mat& filtrada)
{
    Mat r64, f64, ruido;
    ruidosa.convertTo(r64, CV_64F);
    filtrada.convertTo(f64, CV_64F);
    ruido = r64 - f64;

    Scalar mS, sS, mN, sN;
    meanStdDev(f64, mS, sS);
    meanStdDev(ruido, mN, sN);

    double varSenal = sS[0] * sS[0];
    double varRuido = sN[0] * sN[0];

    if (varRuido <= 1e-10) return INFINITY;
    if (varSenal <= 1e-10) return -INFINITY;
    return 10.0 * log10(varSenal / varRuido);
}

// Reduccion de varianza
double reduccionVarianza(const Mat& ruidosa, const Mat& filtrada)
{
    Scalar mR, sR, mF, sF;
    Mat r64, f64;
    ruidosa.convertTo(r64, CV_64F);
    filtrada.convertTo(f64, CV_64F);
    meanStdDev(r64, mR, sR);
    meanStdDev(f64, mF, sF);

    double varR = sR[0] * sR[0];
    double varF = sF[0] * sF[0];
    if (varR <= 1e-12) return 0.0;
    return (1.0 - varF / varR) * 100.0;
}

// Energia del gradiente
double energiaGradiente(const Mat& img)
{
    Mat g, gx, gy;
    img.convertTo(g, CV_64F);
    Sobel(g, gx, CV_64F, 1, 0, 3);
    Sobel(g, gy, CV_64F, 0, 1, 3);
    Mat mag; magnitude(gx, gy, mag);
    return mean(mag)[0];
}

// Ratio de bordes
double ratioBordes(const Mat& ruidosa, const Mat& filtrada)
{
    double gR = energiaGradiente(ruidosa);
    double gF = energiaGradiente(filtrada);
    return (gR > 1e-12) ? gF / gR : 0.0;
}

// Densidad de bordes Canny
double densidadBordesCanny(const Mat& img)
{
    Mat g, edges;
    img.convertTo(g, CV_8U);
    Canny(g, edges, 30, 90);
    return countNonZero(edges) / (double)(img.rows * img.cols);
}

// Fuga estructural en el residual
double calcularFugaResidual(const Mat& ruidosa, const Mat& filtrada)
{
    Mat r64, f64, diff64;
    ruidosa.convertTo(r64, CV_64F);
    filtrada.convertTo(f64, CV_64F);
    absdiff(r64, f64, diff64);

    Mat gxR, gyR, magR, gxD, gyD, magD;
    Sobel(r64, gxR, CV_64F, 1, 0, 3);
    Sobel(r64, gyR, CV_64F, 0, 1, 3);
    magnitude(gxR, gyR, magR);

    Sobel(diff64, gxD, CV_64F, 1, 0, 3);
    Sobel(diff64, gyD, CV_64F, 0, 1, 3);
    magnitude(gxD, gyD, magD);

    double eRuido = sum(magR.mul(magR))[0];
    double eDiff  = sum(magD.mul(magD))[0];

    if (eRuido <= 1e-12) return 0.0;
    return eDiff / eRuido;
}

// Puntuación
double calcularScore(const Mat& ruidosa, const Mat& filtrada)
{
    double rBordes = ratioBordes(ruidosa, filtrada);
    double redVar  = reduccionVarianza(ruidosa, filtrada);

    double cR = densidadBordesCanny(ruidosa);
    double cF = densidadBordesCanny(filtrada);
    double rCanny = (cR > 1e-6) ? (cF / cR) : 0.0;

    double fugaResidual = calcularFugaResidual(ruidosa, filtrada);

    double sLimpieza = 0.0;
    if (redVar >= 5.0) {
        if (redVar <= 20.0) {
            sLimpieza = (redVar - 5.0) / 15.0;
        } else if (redVar <= 35.0) {
            sLimpieza = 1.0 - 0.35 * ((redVar - 20.0) / 15.0);
        } else {
            sLimpieza = 0.50;
        }
    }

    double sBordes = 1.0 - std::abs(rBordes - 0.52) / 0.40;
    sBordes = std::clamp(sBordes, 0.0, 1.0);

    double sCanny = 1.0 - std::abs(rCanny - 0.55) / 0.45;
    sCanny = std::clamp(sCanny, 0.0, 1.0);

    double sResidual = 1.0 - std::clamp(fugaResidual / 0.25, 0.0, 1.0);

    double score = 0.32 * sLimpieza
                 + 0.28 * sBordes
                 + 0.20 * sCanny
                 + 0.20 * sResidual;

    if (rCanny < 0.25 || rBordes < 0.42) {
        score -= 0.70;
    }
    if (redVar < 4.0) {
        score -= 0.60;
    }

    return score;
}

//Red-Black
Mat ejecutarFiltroRB(const Mat& ruidosa8U, double lambda, double beta, int k)
{
    LAMBDA = lambda;
    BETA   = beta;
    K      = k;

    int R = ruidosa8U.rows, C = ruidosa8U.cols;
    long int size = (long int)R * (long int)C;
    size_t bytes = size * sizeof(double);

    double* U_h    = (double*)malloc(bytes);
    double* U0_loc = (double*)malloc(bytes);
    double* Uaux_h = (double*)malloc(bytes);

    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) {
            long int idx = (long int)r * C + c;
            double v = (double)ruidosa8U.at<uchar>(r, c) / 255.0;
            U0_loc[idx] = v;
            U_h[idx]    = v;
        }

    U0 = U0_loc;
    call_punto_fijo(U_h, U0_loc, Uaux_h);

    Mat salida(R, C, CV_8U);
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) {
            long int idx = (long int)r * C + c;
            double v = U_h[idx];
            if (v < 0.0) v = 0.0;
            if (v > 1.0) v = 1.0;
            salida.at<uchar>(r, c) = (uchar)(v * 255.0);
        }

    free(U_h); free(U0_loc); free(Uaux_h);
    return salida;
}

// Autotuning
struct Parametros { double lambda; double beta; int k; };
struct ResultadoTuning { Parametros params; double score; Mat filtrada; };

// Busqueda y ajuste de parametros
ResultadoTuning autotuning(const Mat& ruidosa8U)
{
    ResultadoTuning mejor;
    mejor.score = -1e30;
    mejor.params.lambda = 10.0;
    mejor.params.beta   = 0.005;
    mejor.params.k      = 3;

    // Busqueda gruesa de LAMBDA
    vector<double> lambdasGruesos = {0.05,0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 100.0 };
    double betaFijo = 0.005;
    int kFijo = 5;

    cout << "\n=== FASE 1: Busqueda gruesa de LAMBDA ===\n";
    cout << "Probando " << lambdasGruesos.size() << " valores...\n";

    vector<double> scoresGruesos;
    vector<double> lambdasProbados;

    for (double lam : lambdasGruesos) {
        Mat filtrada = ejecutarFiltroRB(ruidosa8U, lam, betaFijo, kFijo);
        double score = calcularScore(ruidosa8U, filtrada);

        cout << "  LAMBDA=" << setw(8) << lam
             << " -Puntuacion =" << fixed << setprecision(4) << score << "\n";

        scoresGruesos.push_back(score);
        lambdasProbados.push_back(lam);

        if (score > mejor.score) {
            mejor.score = score;
            mejor.params.lambda = lam;
            mejor.params.beta   = betaFijo;
            mejor.params.k      = kFijo;
            mejor.filtrada = filtrada.clone();
        }
    }

    auto redPaso = [](double val, double paso) {
        return std::round(val / paso) * paso;
    };

    int idxMejor = 0;
    for (int i = 1; i < (int)scoresGruesos.size(); i++) {
        if (scoresGruesos[i] > scoresGruesos[idxMejor]) idxMejor = i;
    }

    bool esMaximo = (idxMejor == (int)lambdasProbados.size() - 1);
    bool esMinimo = (idxMejor == 0);

    double lam0   = lambdasProbados[idxMejor];
    double score0 = scoresGruesos[idxMejor];

    auto evalLam = [&](double cand, const string& tag) -> double {
        Mat f = ejecutarFiltroRB(ruidosa8U, cand, betaFijo, kFijo);
        double s = calcularScore(ruidosa8U, f);
        cout << "  [" << tag << "] LAMBDA=" << fixed << setprecision(2) << cand
             << " -Puntuacion=" << setprecision(4) << s << "\n";

        if (s > mejor.score) {
            mejor.score = s;
            mejor.params.lambda = cand;
            mejor.params.beta   = betaFijo;
            mejor.params.k      = kFijo;
            mejor.filtrada      = f.clone();
        }
        return s;
    };

    // Busqueda guiada de LAMBDA
    cout << "\nFASE 2: Busqueda guiada LAMBDA=" << lam0 << "\n";

    double pasoIni = (lam0 < 1.0) ? 0.01 : 0.1;
    double izq = lam0, der = lam0;
    bool hayIntervalo = false;

    if (!esMaximo) {
        double lamMas = redPaso(lam0 + pasoIni, pasoIni);
        double sMas   = evalLam(lamMas, "+paso_ini");
        if (sMas > score0) {
            izq = lam0;
            der = lambdasProbados[idxMejor + 1];
            hayIntervalo = true;
        }
    }

    if (!hayIntervalo && !esMinimo) {
        double lamMenos = redPaso(lam0 - pasoIni, pasoIni);
        if (lamMenos > 0.0) {
            double sMenos = evalLam(lamMenos, "-paso_ini");
            if (sMenos > score0) {
                izq = lambdasProbados[idxMejor - 1];
                der = lam0;
                hayIntervalo = true;
            }
        }
    }

    if (hayIntervalo) {
        double umbralStop = (der < 1.0) ? 0.1 : 1.0;

        while ((der - izq) > umbralStop + 1e-9) {
            double paso = (der < 1.0) ? 0.01 : 0.1;
            double m = redPaso(0.5 * (izq + der), paso);

            if (m <= izq || m >= der) break;

            double sM = evalLam(m, "media");

            double mMas = redPaso(m + paso, paso);
            double sMas = -1e30;
            if (!esMaximo || mMas <= lambdasProbados.back()) {
                sMas = evalLam(mMas, "media+paso");
            }

            double mMenos = redPaso(m - paso, paso);
            double sMenos = (mMenos > 0.0) ? evalLam(mMenos, "media-paso") : -1e30;

            double mejorTerna = std::max({sM, sMas, sMenos});

            if (mejorTerna < mejor.score) {
                if (std::fabs(mejor.params.lambda - izq) < std::fabs(mejor.params.lambda - der)) {
                    der = m;
                } else {
                    izq = m;
                }
            } else if (sMas > sM && sMas >= sMenos) {
                izq = m;
            } else if (sMenos > sM && sMenos > sMas) {
                der = m;
            } else {
                izq = der = m;
                break;
            }

            cout << "    -Nuevo rango: [" << izq << ", " << der << "]\n";
        }

        if (der > izq) {
            double pasoFin = (der < 1.0) ? 0.01 : 0.1;
            cout << "  Barrido final en [" << izq << ", " << der << "] cada " << pasoFin << ":\n";
            for (double c = redPaso(izq + pasoFin, pasoFin); c < der - 1e-9; c = redPaso(c + pasoFin, pasoFin)) {
                evalLam(c, "final");
            }
        }
    }

    // Refinamiento de BETA
    cout << "\nFASE 3: Refinando BETA="
         << mejor.params.lambda << "\n";

    vector<double> betas = { 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1 };
    for (double bet : betas) {
        Mat filtrada = ejecutarFiltroRB(ruidosa8U, mejor.params.lambda, bet, kFijo);
        double score = calcularScore(ruidosa8U, filtrada);

        cout << "  BETA=" << setw(10) << bet
             << " -Puntuacion=" << fixed << setprecision(4) << score << "\n";

        if (score > mejor.score) {
            mejor.score = score;
            mejor.params.beta = bet;
            mejor.filtrada = filtrada.clone();
        }
    }

    // Refinamiento de K
    cout << "\nFASE 4: Refinando K="
         << mejor.params.lambda << ", BETA=" << mejor.params.beta << "\n";

    vector<int> ks = { 1, 3, 5 };
    for (int kk : ks) {
        Mat filtrada = ejecutarFiltroRB(ruidosa8U, mejor.params.lambda, mejor.params.beta, kk);
        double score = calcularScore(ruidosa8U, filtrada);

        cout << "  K=" << kk
             << " -Puntuacion=" << fixed << setprecision(4) << score << "\n";

        if (score > mejor.score) {
            mejor.score = score;
            mejor.params.k = kk;
            mejor.filtrada = filtrada.clone();
        }
    }

    // Busqueda local de LAMBDA
    cout << "\nFASE 5: Busqueda alrededor de LAMBDA="
         << mejor.params.lambda << "\n";

    int maxIteracionesLocales = 3;
    double deltaInicial = 0.1;

    for (int it = 0; it < maxIteracionesLocales; it++) {
        double lamActual = mejor.params.lambda;
        double delta = deltaInicial / (it + 1);

        vector<double> vecinos = {
            lamActual - delta,
            lamActual + delta,
            lamActual - 2.0 * delta,
            lamActual + 2.0 * delta
        };

        bool mejoro = false;

        for (double lam : vecinos) {
            if (lam <= 0.0) continue;

            Mat filtrada = ejecutarFiltroRB(ruidosa8U, lam,
                                            mejor.params.beta, mejor.params.k);
            double score = calcularScore(ruidosa8U, filtrada);

            cout << "  [it " << it << "] LAMBDA=" << setw(8) << lam
                 << " -Puntuacion=" << fixed << setprecision(4) << score << "\n";

            if (score > mejor.score) {
                mejor.score = score;
                mejor.params.lambda = lam;
                mejor.filtrada = filtrada.clone();
                mejoro = true;
            }
        }

        if (!mejoro) {
            cout << "  Sin mejora en iteracion " << it << ".\n";
            break;
        }
    }

    cout << "Mejores parametros encontrados:\n";
    cout << "  LAMBDA = " << mejor.params.lambda << "\n";
    cout << "  BETA   = " << mejor.params.beta   << "\n";
    cout << "  K      = " << mejor.params.k      << "\n";
    cout << "  Puntuacion  = " << mejor.score          << "\n";


    return mejor;
}

int main(int argc, char** argv)
{
    // Argumentos de entrada
    bool modoDirecto = false;
    double lamArg = 0.0, betArg = 0.0;
    int kArg = 0;

    if (argc == 2) {
        std::snprintf(imgnameNoisy, sizeof(imgnameNoisy), "%s", argv[1]);
    } else if (argc == 5) {
        std::snprintf(imgnameNoisy, sizeof(imgnameNoisy), "%s", argv[1]);
        try {
            lamArg = std::stod(argv[2]);
            betArg = std::stod(argv[3]);
            kArg   = std::stoi(argv[4]);
        } catch (const std::exception& e) {
            cout << "ERROR al convertir parametros: " << e.what() << endl;
            return -1;
        }
        if (lamArg <= 0.0 || betArg <= 0.0 || kArg <= 0) {
            cout << "ERROR: lambda y beta deben ser > 0, y k debe ser entero > 0." << endl;
            return -1;
        }
        modoDirecto = true;
    } else {
        cout << "ERROR: Numero de argumentos invalido." << endl;
        cout << "  Modo autotuning: " << argv[0] << " noisy.png" << endl;
        cout << "  Modo directo:    " << argv[0] << " noisy.png <lambda> <beta> <k>" << endl;
        return -1;
    }

    cout << endl << "Inicia procesamiento (" << (modoDirecto ? "modo directo" : "modo autotuning") << ")..." << endl;

    // Carga de imagen
    Mat IMAGEN_Noisy = imread(imgnameNoisy, IMREAD_GRAYSCALE);
    if (!IMAGEN_Noisy.data) {
        cout << "Error en la lectura de la imagen..." << endl;
        return -1;
    }
    renglones = IMAGEN_Noisy.rows;
    columnas  = IMAGEN_Noisy.cols;
    cout << "Imagen cargada: " << renglones << "x" << columnas << endl;

    #pragma omp parallel
    {
        #pragma omp master
        cout << "OpenMP usando " << omp_get_num_threads() << " hilos." << endl;
    }

    //autotuning
    auto start = std::chrono::high_resolution_clock::now();

    Mat filtrada;
    if (modoDirecto) {
        cout << "Ejecutando filtro directo con LAMBDA=" << lamArg
             << ", BETA=" << betArg << ", K=" << kArg << "...\n";
        filtrada = ejecutarFiltroRB(IMAGEN_Noisy, lamArg, betArg, kArg);
    } else {
        ResultadoTuning mejor = autotuning(IMAGEN_Noisy);
        filtrada = mejor.filtrada;
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> ms = end - start;
    cout << "\nTiempo total de procesamiento: " << ms.count() << " ms" << endl;

    // Guardado de imagen filtrada y residual
    imwrite("estimacionFinal_autotuning.png", filtrada);
    cout << "Imagen filtrada guardada: estimacionFinal_autotuning.png" << endl;

    Mat diff, diffVis;
    absdiff(IMAGEN_Noisy, filtrada, diff);
    normalize(diff, diffVis, 0, 255, NORM_MINMAX, CV_8U);
    imwrite("residual_normalizado.png", diffVis);
    cout << "Residual guardado: residual_normalizado.png" << endl;

    // Calculo de metricas finales
    double snr = calcularSNR_denoising(IMAGEN_Noisy, filtrada);
    double rB  = ratioBordes(IMAGEN_Noisy, filtrada);
    double rV  = reduccionVarianza(IMAGEN_Noisy, filtrada);
    double cR  = densidadBordesCanny(IMAGEN_Noisy);
    double cF  = densidadBordesCanny(filtrada);
    double rC  = (cR > 1e-6) ? (cF / cR) : 1.0;

    cout << "\nMetricas finales:\n";
    cout << "  SNR reduccion de ruido: " << snr << " dB\n";
    cout << "  Ratio de bordes:        " << rB  << "\n";
    cout << "  Reduccion de varianza:  " << rV  << " %\n";
    cout << "  Ratio Canny:            " << rC  << "\n";

    return 0;
}

// Condiciones de frontera de Neumann
void boundaryCond1(double* T, int renglones, int columnas)
{
    try {
        for (int c = 0; c < columnas; c++) {
            long int idx_0_c = c;
            long int idx_1_c = columnas + c;
            long int idx_rm1_c = (renglones - 1) * columnas + c;
            long int idx_rm2_c = (renglones - 2) * columnas + c;
            T[idx_0_c] = T[idx_1_c];
            T[idx_rm1_c] = T[idx_rm2_c];
        }
        for (int r = 0; r < renglones; r++) {
            long int idx_r_0 = r * columnas;
            long int idx_r_1 = r * columnas + 1;
            long int idx_r_cm1 = r * columnas + columnas - 1;
            long int idx_r_cm2 = r * columnas + columnas - 2;
            T[idx_r_0] = T[idx_r_1];
            T[idx_r_cm1] = T[idx_r_cm2];
        }
        T[0] = T[columnas + 1];
        T[columnas - 1] = T[columnas + columnas - 2];
        T[(renglones - 1) * columnas] = T[(renglones - 2) * columnas + 1];
        T[(renglones - 1) * columnas + columnas - 1] = T[(renglones - 2) * columnas + columnas - 2];
    }
    catch (const std::exception& e) {
        cout << "[boundaryCond1] EXCEPCION: " << e.what() << endl;
    }
    catch (...) {
        cout << "[boundaryCond1] EXCEPCION DESCONOCIDA" << endl;
    }
}

// Error relativo
void error_relativo(double* errorRe, double* Re, double* Reo)
{
    double sum_pow2difRRo = 0.0, sum_pow2Reo = 0.0;
    long int SizeImage = renglones * columnas;

    #pragma omp parallel for reduction(+:sum_pow2difRRo,sum_pow2Reo) schedule(static)
    for (long int idx_r_c = 0; idx_r_c < SizeImage; idx_r_c++)
    {
        double vRe = Re[idx_r_c];
        double vReo = Reo[idx_r_c];
        double difRe = vRe - vReo;
        sum_pow2difRRo += difRe * difRe;
        sum_pow2Reo += vReo * vReo;
    }

    *errorRe = sqrt(sum_pow2difRRo) / sqrt(sum_pow2Reo);
}

// Funcional variacional
double Funcional(double* P, double* Phase0)
{
    double lambda = LAMBDA;
    double hx = 1.0 / (double(renglones) - 1.0);
    double hy = 1.0 / (double(columnas) - 1.0);
    double suma = 0.0;

    #pragma omp parallel for reduction(+:suma) schedule(static)
    for (long int r = 0; r < renglones; r++)
    {
        for (long int c = 0; c < columnas; c++)
        {
            long int idx_r_c = r * columnas + c;
            long int idx_rp1_c = (r + 1) * columnas + c;
            long int idx_rm1_c = (r - 1) * columnas + c;
            long int idx_r_cp1 = r * columnas + c + 1;
            long int idx_r_cm1 = r * columnas + c - 1;

            double dx, dy, v1;

            if (r == renglones - 1) dx = P[idx_r_c] - P[idx_rm1_c];
            else if (r == 0)         dx = P[idx_rp1_c] - P[idx_r_c];
            else                     dx = 0.5 * (P[idx_rp1_c] - P[idx_rm1_c]);

            if (c == columnas - 1)   dy = P[idx_r_c] - P[idx_r_cm1];
            else if (c == 0)         dy = P[idx_r_cp1] - P[idx_r_c];
            else                     dy = 0.5 * (P[idx_r_cp1] - P[idx_r_cm1]);

            v1 = P[idx_r_c] - Phase0[idx_r_c];
            suma += 0.5 * lambda * (v1 * v1) + sqrt(dx * dx + dy * dy);
        }
    }

    return suma * hx * hy;
}

// Iteracion Gauss-Seidel Red-Black
void iteracion_Gauss_Seidel_RB(double* U_h, double* U0, double* Uaux_h, int R_B)
{
    long int SizeImage = renglones * columnas;
    double beta = BETA, lambda = LAMBDA;

    for (long int idx = 0; idx < SizeImage; idx++)
        Uaux_h[idx] = U_h[idx];

    #pragma omp parallel for schedule(static)
    for (long int r = 0; r < renglones; r++)
    {
        for (long int c = 0; c < columnas; c++)
        {
            if (((r + c) & 1) != R_B) continue;

            long int idx_r_c = r * columnas + c;

            long int idx_rp1_c = (r < renglones - 1) ? (r + 1) * columnas + c : idx_r_c;
            long int idx_rm1_c = (r > 0)             ? (r - 1) * columnas + c : idx_r_c;
            long int idx_r_cp1 = (c < columnas - 1)  ? r * columnas + c + 1   : idx_r_c;
            long int idx_r_cm1 = (c > 0)             ? r * columnas + c - 1   : idx_r_c;
            long int idx_rm1_cp1 = (r > 0 && c < columnas - 1)
                                    ? (r - 1) * columnas + c + 1 : idx_r_c;
            long int idx_rp1_cm1 = (r < renglones - 1 && c > 0)
                                    ? (r + 1) * columnas + c - 1 : idx_r_c;

            double Ux, Uy, A, B, D;

            Ux = Uaux_h[idx_rp1_c] - Uaux_h[idx_r_c];
            Uy = Uaux_h[idx_r_cp1] - Uaux_h[idx_r_c];
            double d1 = sqrt(Ux * Ux + Uy * Uy + BETA);
            A = (d1 > 1e-12) ? 1.0 / d1 : 1.0 / sqrt(BETA);

            Ux = Uaux_h[idx_r_c] - Uaux_h[idx_rm1_c];
            Uy = Uaux_h[idx_rm1_cp1] - Uaux_h[idx_rm1_c];
            double d2 = sqrt(Ux * Ux + Uy * Uy + BETA);
            B = (d2 > 1e-12) ? 1.0 / d2 : 1.0 / sqrt(BETA);

            Ux = Uaux_h[idx_rp1_cm1] - Uaux_h[idx_r_cm1];
            Uy = Uaux_h[idx_r_c] - Uaux_r_cm1;
            double d3 = sqrt(Ux * Ux + Uy * Uy + BETA);
            D = (d3 > 1e-12) ? 1.0 / d3 : 1.0 / sqrt(BETA);

            double num = A * Uaux_h[idx_rp1_c] + B * U_h[idx_rm1_c]
                       + A * Uaux_h[idx_r_cp1] + D * U_h[idx_r_cm1]
                       + lambda * U0[idx_r_c];
            double den = 2.0 * A + B + D + lambda;

            if (fabs(den) > 1e-12)
                U_h[idx_r_c] = num / den;
            else
                U_h[idx_r_c] = U0[idx_r_c];
        }
    }
}

// K pasos de Gauss-Seidel Red-Black
void punto_fijo(double* U_h, double* U0, double* Uaux_h)
{
    boundaryCond1(U_h, renglones, columnas);

    for (int k = 0; k < K; k++)
    {
        iteracion_Gauss_Seidel_RB(U_h, U0, Uaux_h, 0);
        iteracion_Gauss_Seidel_RB(U_h, U0, Uaux_h, 1);
    }
}

// Ciclo de punto fijo
void call_punto_fijo(double* U_h, double* U0, double* Uaux_h)
{
    long int SizeImage = renglones * columnas;
    double errp, Fx0, Fx = Funcional(U_h, U0);
    double epsilon = EPSILON;
    unsigned iter = 0;

    bool flag = true;
    while (flag)
    {
        #pragma omp parallel for schedule(static)
        for (long int idx_r_c = 0; idx_r_c < SizeImage; idx_r_c++)
        {
            Uaux_h[idx_r_c] = U_h[idx_r_c];
        }

        punto_fijo(U_h, U0, Uaux_h);
        Fx0 = Fx;

        Fx = Funcional(U_h, U0);
        double difF = fabs(Fx0 - Fx);

        error_relativo(&errp, U_h, Uaux_h);

        if ((iter % 100) == 0)
        {
            cout << "iteracion : " << iter << " Fx= " << Fx << " ||d_p||= " << errp << endl;
        }

        if ((iter >= MAXITER) || (errp < epsilon) || (difF < epsilon * errp))
        {
            cout << "iteracion : " << iter << " Fx= " << Fx << " ||d_p||= " << errp << endl;
            flag = false;
        }

        iter++;
    }
}