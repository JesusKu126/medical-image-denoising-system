//*************************************************************************
////     * CODIGO SECUENCIAL *
//    Programa que resuelve el modelo para filtrado utilizando punto fijo
//    realiza K iteraciones de Gauss-Seidel con Red & Black
//    Funciones implementadas para arreglos de blitz y tipo double*
//
//
// Author       : Iván de Jesús May-Cen
// Language     : C++
// Compiler     : g++
// Environment  :
// Revisions
//   Initial    : 2023-05-04 17:36:44
//   Last       :
//
//
//  para compilar
//    g++ -O2 filtradoANMNsecuencial.cpp -o test_sec -lrt `pkg-config --cflags opencv4` `pkg-config --libs opencv4`
//  para ejecutar
//    ./test_sec wp240x320-ANMN-02.png
//
//*************************************************************************

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <sys/time.h>
#include <cmath>
#include <float.h>
#include <iostream>
#include <fstream>
#include <cstring>

using namespace std;
using namespace cv;

// Variables globales
int renglones, columnas;
double *sn0, *cs0;
char imgname[512];

// Parametros del funcional
const double LAMBDA1 = 1.0;
const double LAMBDA2 = 1.0;
const double LAMBDA3 = 1.0;
const double LAMBDA4 = 0.1;
const double LAMBDA5 = 0.1;
const double LAMBDA = 1.0;
const int TIPO = 9, K = 3;
const double BETA = 1.0e-3;

// Criterios de paro
const double EPSILON1 = 1.0e-6;
const double EPSILON2 = 1.0e-6;
const unsigned ITER_MAX1 = 200000;

// Declaracion de funciones
double funcionPhase(double, double);
double gradientWrap(double, double);
double minMod(double, double);

void error_relativo(double* errorRe, double* errorIm, double* Re, double* Reo, double* Im, double* Imo);
double Funcional(double* Is_h, double* Ic_h);
void iteracion_Gauss_Seidel_RB(double* Is_h, double* Ic_h, double* Is1_h, double* Ic1_h, int R_B);
void punto_Fijo_TV_ANMN(double* Is_h, double* Ic_h, double* Is1_h, double* Ic1_h);
void boundaryCond1(double* T1, double* T2, int renglones, int columnas);

int main(int argc, char **argv)
{
  // Argumentos de entrada
  if (argc >= 2)
  {
    strncpy(imgname, argv[1], sizeof(imgname) - 1);
    imgname[sizeof(imgname) - 1] = '\0';
  }
  else
  {
    cerr << "Uso: " << argv[0] << " <ruta_imagen>" << endl;
    return 1;
  }

  cout << endl << "Inicia procesamiento..." << endl << endl;

  // Carga de imagen
  Mat IMAGEN = imread(imgname, IMREAD_GRAYSCALE);
  if (IMAGEN.empty())
  {
    cerr << "Error al leer la imagen: " << imgname << endl;
    return 1;
  }
  renglones = IMAGEN.rows, columnas = IMAGEN.cols;

  // Tabla de fase
  int tonos = 256;
  double omega = 2.0 * M_PI / double(tonos);
  double LUT[tonos];
  for (int x = 0; x < tonos; x++)
  {
    double fase = omega * double(x + 1) - M_PI;
    LUT[x] = atan2(sin(fase), cos(fase));
  }

  // Reserva de memoria
  double *Is_h, *Ic_h, *Is0_h, *Ic0_h, *Is1_h, *Ic1_h;
  long int size_matrix = renglones * columnas;
  size_t size_matrix_bytes = size_matrix * sizeof(double);
  Is_h = (double*)malloc(size_matrix_bytes);
  Ic_h = (double*)malloc(size_matrix_bytes);
  Is0_h = (double*)malloc(size_matrix_bytes);
  Ic0_h = (double*)malloc(size_matrix_bytes);
  Is1_h = (double*)malloc(size_matrix_bytes);
  Ic1_h = (double*)malloc(size_matrix_bytes);
  sn0 = (double*)malloc(size_matrix_bytes);
  cs0 = (double*)malloc(size_matrix_bytes);

  // Inicializacion de arreglos
  for (int r = 0; r < renglones; r++)
    for (int c = 0; c < columnas; c++)
    {
      double Phase = LUT[IMAGEN.at<unsigned char>(r, c)];
      long int idx_r_c = r * columnas + c;

      sn0[idx_r_c] = sin(Phase);
      cs0[idx_r_c] = cos(Phase);

      Is0_h[idx_r_c] = sn0[idx_r_c];
      Ic0_h[idx_r_c] = cs0[idx_r_c];

      Is_h[idx_r_c] = Is0_h[idx_r_c];
      Ic_h[idx_r_c] = Ic0_h[idx_r_c];
    }

  // Ciclo principal
  double start_time, end_time;
  start_time = (double)cv::getTickCount();

  double epsilon1 = EPSILON1;
  double epsilon2 = EPSILON2;
  double errIs, errIc;
  unsigned ITER1 = ITER_MAX1;
  unsigned iter = 0;
  bool flag = true;
  long int SizeImage = renglones * columnas;

  double Fx0 = Funcional(Is_h, Ic_h);

  while (flag)
  {
    for (long int idx_r_c = 0; idx_r_c < SizeImage; idx_r_c++)
    {
      Is0_h[idx_r_c] = Is_h[idx_r_c];
      Ic0_h[idx_r_c] = Ic_h[idx_r_c];
    }

    punto_Fijo_TV_ANMN(Is_h, Ic_h, Is1_h, Ic1_h);

    double Fx = Funcional(Is_h, Ic_h);
    double difF = fabs(Fx0 - Fx);
    Fx0 = Fx;

    error_relativo(&errIc, &errIs, Ic_h, Ic0_h, Is_h, Is0_h);
    if ((iter % 50) == 0)
    {
      cout << "iteracion : " << iter << " Fx= " << Fx << " ||Is||= " << errIs << " ||Ic||= " << errIc << endl;
    }

    if ((iter >= ITER1) || (errIs < epsilon1) || (errIc < epsilon2))
    {
      cout << "iteracion : " << iter << " Fx = " << Fx << " ||Is||= " << errIs << " ||Ic||= " << errIc << endl;
      flag = false;
    }

    iter++;
  }

  end_time = (double)cv::getTickCount();
  cout << endl << "Tiempo empleado : " << (end_time - start_time) / cv::getTickFrequency() << endl;

  // Reconstruccion y guardado de imagen filtrada
  Mat ImagenFiltrada(renglones, columnas, CV_8U);
  for (int r = 0; r < renglones; r++) {
    for (int c = 0; c < columnas; c++) {
      long int idx = r * columnas + c;

      double fase = atan2(Is_h[idx], Ic_h[idx]);

      ImagenFiltrada.at<uchar>(r, c) = saturate_cast<uchar>((fase + M_PI) / (2.0 * M_PI) * 255.0);
    }
  }

  imwrite("imagenFiltrada.png", ImagenFiltrada);
  cout << "Imagen guardada exitosamente como 'imagenFiltrada.png'" << endl;

  // Calculo y guardado del residual
  Mat ResidualAbs;
  absdiff(IMAGEN, ImagenFiltrada, ResidualAbs);
  imwrite("residualANMN.png", ResidualAbs);

  double suma_res = 0.0, suma_res2 = 0.0;
  for (int r = 0; r < renglones; r++) {
    for (int c = 0; c < columnas; c++) {
      double diff = double(IMAGEN.at<uchar>(r, c)) - double(ImagenFiltrada.at<uchar>(r, c));
      suma_res += fabs(diff);
      suma_res2 += diff * diff;
    }
  }
  double mae_res = suma_res / double(SizeImage);
  double rmse_res = sqrt(suma_res2 / double(SizeImage));
  cout << "Residual guardado exitosamente como 'residualANMN.png'" << endl;
  cout << "Residual |orig - filt| medio (MAE): " << mae_res << " | RMSE: " << rmse_res << endl;

  // Liberacion de memoria
  free(Is_h);
  free(Ic_h);
  free(Is0_h);
  free(Ic0_h);
  free(Is1_h);
  free(Ic1_h);
  free(sn0);
  free(cs0);

  return 0;
}

// Fase sintetica
double funcionPhase(double x, double y)
{
  int tipo = TIPO;
  double phase;

  switch (tipo)
  {
    case 0:
      phase = 0.25 * M_PI * (x * x + y * y) / 0.2;
      break;
    case 1:
      phase = 5.0 * (3.0 * (1.0 - x) * (1.0 - x) * exp(-x * x - (y + 1.0) * (y + 1.0)) - 10.0 * ((x / 5.0) - x * x * x - y * y * y * y * y)
              * exp(-x * x - y * y) - (1.0 / 3.0) * exp(-(x + 1.0) * (x + 1.0) - y * y));
      break;
    case 2:
      phase = 0.5 * (2.6 - 3.9 * x
                - 2.6 * (1.0 - 6.0 * y * y - 6.0 * x * x + 6.0 * y * y * y * y + 12.0 * x * x * y * y + 6.0 * x * x * x * x)
                + 6.93 * (5.0 * x * y * y * y * y - 10.0 * x * x * x * y * y + x * x * x * x * x)
                + 0.86 * (3.0 * x - 12.0 * x * y * y - 12.0 * x * x * x + 10.0 * x * y * y * y * y + 20.0 * x * x * x * y * y + 10.0 * x * x * x * x * x)
                + 5.2 * (-4.0 * y * y * y + 12.0 * x * x * y + 5.0 * y * y * y * y * y - 10.0 * x * x * y * y * y - 15.0 * x * x * x * x * y));
      break;
    case 3:
      phase = 5.0 - 5.0 * (1.0 - 6.0 * y * y - 6.0 * x * x + 6.0 * y * y * y * y + 12.0 * x * x * y * y + 6.0 * x * x * x * x)
                + (3.0 * x - 12.0 * x * y * y - 12.0 * x * x * x + 10.0 * x * y * y * y * y + 20.0 * x * x * x * y * y + 10.0 * x * x * x * x * x);
      break;
    case 4:
      phase = 3.0 - 4.5 * x - 3.0 * (1.0 - 6.0 * y * y - 6.0 * x * x + 6.0 * y * y * y * y + 12.0 * x * x * y * y + 6.0 * x * x * x * x)
                + 8.0 * (5.0 * x * y * y * y * y - 10.0 * x * x * x * y * y + x * x * x * x * x)
                + (3.0 * x - 12.0 * x * y * y - 12.0 * x * x * x + 10.0 * x * y * y * y * y + 20.0 * x * x * x * y * y + 10.0 * x * x * x * x * x)
                + 6.0 * (-4.0 * y * y * y + 12.0 * x * x * y + 5.0 * y * y * y * y * y - 10.0 * x * x * y * y * y - 15.0 * x * x * x * x * y);
      break;
    case 5:
      x *= 2.0; y *= 2.0;
      phase = 2.0 * x * y + 4.0 * (2.0 * (x * x + y * y) - 1.0) + 2.0 * (3.0 * (x * x + y * y) * y - 2.0 * y);
      break;
    case 6:
      x -= 0.5;
      phase = 45.0 * (2.0 * x * y + 8.0 * (x * x + y * y) + 6.0 * (x * x * x * x + y * y * y * y) * y - 4.0 * (y + 1));
      break;
    case 7:
      x -= 0.1; y -= 0.05;
      phase = 5.0 * (30.0 * (x * x + y * y - x * x * x * x - y * y * y * y) - 60.0 * x * x * y * y + 3.0 * x - 12.0 * (x * y * y + x * x * x)
              + 10.0 * x * y * y * y * y + 20 * x * x * x * y * y + 10 * x * x * x * x * x);
      break;
    case 8:
      x += 0.2; y += 0.2;
      phase = 13.75 * (-1.5 * x + 18.0 * (x * x + y * y) - 12.0 * y * y * y * y - 36.0 * x * x * y * y - 18.0 * x * x * x * x
              + 50.0 * x * y * y * y * y - 60.0 * x * x * x * y * y + 8.0 * x * x * x * x * x - 12.0 * (x * y * y + x * x * x)
              + 10.0 * x * x * x * x * x - 24.0 * y * y * y + 72.0 * x * x * y + 30.0 * y * y * y * y * y - 60.0 * x * x * y * y * y
              + 90.0 * x * x * x * x * y);
      break;
    case 9:
      phase = 4.0 * M_PI * x;
      if (y < 0.0) phase = -1.0 * phase - 0.0;
      break;
    case 10:
      phase = 2.0 * M_PI * x;
      break;
    case 11:
      phase = 2.0 * 2.0 * M_PI * (x * x + y * y) / 0.2;
      if (x < 0.0) phase *= -1.0;
      break;
  }

  return phase;
}

// Punto fijo con Gauss-Seidel Red-Black
void punto_Fijo_TV_ANMN(double* Is_h, double* Ic_h, double* Is1_h, double* Ic1_h)
{
  long int SizeImage = renglones * columnas;

  boundaryCond1(Ic_h, Is_h, renglones, columnas);
  for (long int idx_r_c = 0; idx_r_c < SizeImage; idx_r_c++)
  {
    Is1_h[idx_r_c] = Is_h[idx_r_c];
    Ic1_h[idx_r_c] = Ic_h[idx_r_c];
  }

  for (int k = 0; k < K; k++)
  {
    iteracion_Gauss_Seidel_RB(Ic_h, Is_h, Ic1_h, Is1_h, 0);
    iteracion_Gauss_Seidel_RB(Ic_h, Is_h, Ic1_h, Is1_h, 1);

    iteracion_Gauss_Seidel_RB(Ic1_h, Is1_h, Ic_h, Is_h, 0);
    iteracion_Gauss_Seidel_RB(Ic1_h, Is1_h, Ic_h, Is_h, 1);
  }
}

// Iteracion Gauss-Seidel Red-Black
void iteracion_Gauss_Seidel_RB(double* Ic_h, double* Is_h, double* Ic1_h, double* Is1_h, int R_B)
{
  double lambda1 = LAMBDA1, lambda2 = LAMBDA2, lambda3 = LAMBDA3, lambda4 = LAMBDA4, lambda5 = LAMBDA5, lambda = LAMBDA;
  double beta = BETA;
  double V1x, V2x, V1y, V2y, Ux, Uy;
  double AIs, BIs, DIs, numIs, denIs;
  double AIc, BIc, DIc, numIc, denIc;
  double residuo, aux;

  for (int r = 1; r < renglones - 1; r++)
    for (int c = 1; c < columnas - 1; c++)
    {
      if ((r + c) % 2 == R_B)
      {
        long int idx_r_c = r * columnas + c;
        long int idx_rp1_c = (r + 1) * columnas + c;
        long int idx_rm1_c = (r - 1) * columnas + c;
        long int idx_r_cp1 = r * columnas + c + 1;
        long int idx_r_cm1 = r * columnas + c - 1;
        long int idx_rm1_cp1 = (r - 1) * columnas + c + 1;
        long int idx_rp1_cm1 = (r + 1) * columnas + c - 1;

        Ux = Is_h[idx_rp1_c] - Is_h[idx_r_c];
        Uy = Is_h[idx_r_cp1] - Is_h[idx_r_c];
        AIs = 1.0 / sqrt(Ux * Ux + Uy * Uy + beta);
        Ux = Ic_h[idx_rp1_c] - Ic_h[idx_r_c];
        Uy = Ic_h[idx_r_cp1] - Ic_h[idx_r_c];
        AIc = 1.0 / sqrt(Ux * Ux + Uy * Uy + beta);

        Ux = Is_h[idx_r_c] - Is_h[idx_rm1_c];
        Uy = Is_h[idx_rm1_cp1] - Is_h[idx_rm1_c];
        BIs = 1.0 / sqrt(Ux * Ux + Uy * Uy + beta);
        Ux = Ic_h[idx_r_c] - Ic_h[idx_rm1_c];
        Uy = Ic_h[idx_rm1_cp1] - Ic_h[idx_rm1_c];
        BIc = 1.0 / sqrt(Ux * Ux + Uy * Uy + beta);

        Ux = Is_h[idx_rp1_cm1] - Is_h[idx_r_cm1];
        Uy = Is_h[idx_r_c] - Is_h[idx_r_cm1];
        DIs = 1.0 / sqrt(Ux * Ux + Uy * Uy + beta);
        Ux = Ic_h[idx_rp1_cm1] - Ic_h[idx_r_cm1];
        Uy = Ic_h[idx_r_c] - Ic_h[idx_r_cm1];
        DIc = 1.0 / sqrt(Ux * Ux + Uy * Uy + beta);

        numIs = lambda2 * sn0[idx_r_c] + 2.0 * lambda3 * Is_h[idx_r_c] + lambda * (AIs * Is_h[idx_rp1_c] + BIs * Is1_h[idx_rm1_c] + AIs * Is_h[idx_r_cp1] + DIs * Is1_h[idx_r_cm1]) - lambda5 * (1.0 - sn0[idx_r_c]);
        numIc = lambda1 * cs0[idx_r_c] + 2.0 * lambda3 * Ic_h[idx_r_c] + lambda * (AIc * Ic_h[idx_rp1_c] + BIc * Ic1_h[idx_rm1_c] + AIc * Ic_h[idx_r_cp1] + DIc * Ic1_h[idx_r_cm1]) - lambda4 * (1.0 - cs0[idx_r_c]);

        aux = 2.0 * lambda3 * (Is_h[idx_r_c] * Is_h[idx_r_c] + Ic_h[idx_r_c] * Ic_h[idx_r_c]);

        denIs = lambda5 * sn0[idx_r_c] + lambda2 + aux + lambda * (2.0 * AIs + BIs + DIs);
        denIc = lambda4 * cs0[idx_r_c] + lambda1 + aux + lambda * (2.0 * AIc + BIc + DIc);
        Is1_h[idx_r_c] = numIs / denIs;
        Ic1_h[idx_r_c] = numIc / denIc;
      }
    }
}

// Condiciones de frontera de Neumann
void boundaryCond1(double* T1, double* T2, int renglones, int columnas)
{
  for (int c = 0; c < columnas; c++) {
    long int idx_0_c = c;
    long int idx_1_c = columnas + c;
    long int idx_rm1_c = (renglones - 1) * columnas + c;
    long int idx_rm2_c = (renglones - 2) * columnas + c;

    T1[idx_0_c] = T1[idx_1_c];
    T1[idx_rm1_c] = T1[idx_rm2_c];
    T2[idx_0_c] = T2[idx_1_c];
    T2[idx_rm1_c] = T2[idx_rm2_c];
  }

  for (int r = 0; r < renglones; r++) {
    long int idx_r_0 = r * columnas;
    long int idx_r_1 = r * columnas + 1;
    long int idx_r_cm1 = r * columnas + columnas - 1;
    long int idx_r_cm2 = r * columnas + columnas - 2;

    T1[idx_r_0] = T1[idx_r_1];
    T1[idx_r_cm1] = T1[idx_r_cm2];
    T2[idx_r_0] = T2[idx_r_1];
    T2[idx_r_cm1] = T2[idx_r_cm2];
  }

  T1[0] = T1[columnas + 1];
  T1[columnas - 1] = T1[columnas + columnas - 2];
  T1[(renglones - 1) * columnas] = T1[(renglones - 2) * columnas + 1];
  T1[(renglones - 1) * columnas + columnas - 1] = T1[(renglones - 2) * columnas + columnas - 2];

  T2[0] = T2[columnas + 1];
  T2[columnas - 1] = T2[columnas + columnas - 2];
  T2[(renglones - 1) * columnas] = T2[(renglones - 2) * columnas + 1];
  T2[(renglones - 1) * columnas + columnas - 1] = T2[(renglones - 2) * columnas + columnas - 2];
}

// Operador min-mod
double minMod(double a, double b)
{
  double signa = (a > 0.0) ? 1.0 : ((a < 0.0) ? -1.0 : 0.0);
  double signb = (b > 0.0) ? 1.0 : ((b < 0.0) ? -1.0 : 0.0);
  double minim = (fabs(a) <= fabs(b)) ? fabs(a) : fabs(b);
  return ((signa + signb) * minim / 2.0);
}

// Funcional variacional
double Funcional(double* Is_h, double* Ic_h)
{
  double lambda1 = LAMBDA1, lambda2 = LAMBDA2, lambda3 = LAMBDA3, lambda4 = LAMBDA4, lambda5 = LAMBDA5, lambda = LAMBDA, val = 0.0, v0, v1, v2, v3, a1, a2, a3;
  double t1, t2, v4;
  double dxIs, dyIs, dxIc, dyIc;
  double hx = 1.0 / (double(renglones) - 1.0);
  double hy = 1.0 / (double(columnas) - 1.0);

  for (int r = 0; r < renglones; r++)
    for (int c = 0; c < columnas; c++)
    {
      if (c == 0)
      {
        long int idx_r_c = r * columnas + c;
        long int idx_r_cp1 = r * columnas + c + 1;
        dyIs = Is_h[idx_r_cp1] - Is_h[idx_r_c];
        dyIc = Ic_h[idx_r_cp1] - Ic_h[idx_r_c];
      }
      else if (c == columnas - 1)
      {
        long int idx_r_c = r * columnas + c;
        long int idx_r_cm1 = r * columnas + c - 1;
        dyIs = Is_h[idx_r_c] - Is_h[idx_r_cm1];
        dyIc = Ic_h[idx_r_c] - Ic_h[idx_r_cm1];
      }
      else
      {
        long int idx_r_c = r * columnas + c;
        long int idx_r_cp1 = r * columnas + c + 1;
        dyIs = Is_h[idx_r_cp1] - Is_h[idx_r_c];
        dyIc = Ic_h[idx_r_cp1] - Ic_h[idx_r_c];
      }

      if (r == 0)
      {
        long int idx_r_c = r * columnas + c;
        long int idx_rp1_c = (r + 1) * columnas + c;
        dxIs = Is_h[idx_rp1_c] - Is_h[idx_r_c];
        dxIc = Ic_h[idx_rp1_c] - Ic_h[idx_r_c];
      }
      else if (r == renglones - 1)
      {
        long int idx_r_c = r * columnas + c;
        long int idx_rm1_c = (r - 1) * columnas + c;
        dxIs = Is_h[idx_r_c] - Is_h[idx_rm1_c];
        dxIc = Ic_h[idx_r_c] - Ic_h[idx_rm1_c];
      }
      else
      {
        long int idx_r_c = r * columnas + c;
        long int idx_rp1_c = (r + 1) * columnas + c;
        dxIs = Is_h[idx_rp1_c] - Is_h[idx_r_c];
        dxIc = Ic_h[idx_rp1_c] - Ic_h[idx_r_c];
      }

      long int idx_r_c = r * columnas + c;
      a1 = Is_h[idx_r_c] - sn0[idx_r_c];
      a2 = Ic_h[idx_r_c] - cs0[idx_r_c];
      a3 = Is_h[idx_r_c] * Is_h[idx_r_c] + Ic_h[idx_r_c] * Ic_h[idx_r_c] - 1.0;
      t1 = Is_h[idx_r_c] + sn0[idx_r_c] * (exp(-Is_h[idx_r_c]));
      t2 = Ic_h[idx_r_c] + cs0[idx_r_c] * (exp(-Ic_h[idx_r_c]));

      v0 = 0.5 * lambda3 * a3 * a3;
      v1 = 0.5 * lambda2 * a1 * a1 + 0.5 * lambda1 * a2 * a2;
      v2 = lambda * sqrt(dxIs * dxIs + dyIs * dyIs);
      v3 = lambda * sqrt(dxIc * dxIc + dyIc * dyIc);
      v4 = lambda5 * t1 + lambda4 * t2;

      val += v0 + v1 + v2 + v3 + v4;
    }

  return val * hx * hy;
}

// Gradiente fase envuelta
double gradientWrap(double p1, double p2)
{
  double r = p1 - p2;
  return atan2(sin(r), cos(r));
}

// Error relativo
void error_relativo(double* errorRe, double* errorIm, double* Re, double* Reo, double* Im, double* Imo)
{
  double sum_pow2difRRo = 0.0, sum_pow2Reo = 0.0, sum_pow2difIIo = 0.0, sum_pow2Imo = 0.0;
  long int SizeImage = renglones * columnas;

  for (long int idx_r_c = 0; idx_r_c < SizeImage; idx_r_c++)
  {
    double vRe = Re[idx_r_c];
    double vReo = Reo[idx_r_c];
    double difRe = vRe - vReo;
    sum_pow2difRRo += difRe * difRe;
    sum_pow2Reo += vReo * vReo;
    double vIm = Im[idx_r_c];
    double vImo = Imo[idx_r_c];
    double difIm = vIm - vImo;
    sum_pow2difIIo += difIm * difIm;
    sum_pow2Imo += vImo * vImo;
  }

  *errorRe = sqrt(sum_pow2difRRo) / sqrt(sum_pow2Reo);
  *errorIm = sqrt(sum_pow2difIIo) / sqrt(sum_pow2Imo);
}

