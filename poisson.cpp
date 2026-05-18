#include "poisson.h"
#include <gsl/gsl_sf_trig.h>
#include <omp.h>
#include <cmath>
#include <iostream>
#include <algorithm>

PoissonSolver::PoissonSolver(int N): N_(N) {
    h_ = 1.0 / N_;
    totalPoints_ = (N_ + 1) * (N_ + 1);
    u_.assign(totalPoints_, 0.0);
    u_new_.assign(totalPoints_, 0.0);
    f_.assign(totalPoints_, 0.0);
    u_exact_.assign(totalPoints_, 0.0);
    iterations_ = 0;
    residual_ = 0.0;
    elapsedTime_ = 0.0;
}

void PoissonSolver::initRHS() {
    const double pi = M_PI;
    for (int i = 0; i <= N_; ++i) {
        double x = i * h_;
        for (int j = 0; j <= N_; ++j) {
            double y = j * h_;
            int idx = i * (N_ + 1) + j;

            double sin_px = gsl_sf_sin(pi * x);
            double sin_py = gsl_sf_sin(pi * y);

            f_[idx] = -2.0 * pi * pi * sin_px * sin_py;
            u_exact_[idx] = sin_px * sin_py;
        }
    }
}

void PoissonSolver::solveJacobi(double tolerance, int maxIter) {
    double start_time = omp_get_wtime();
    iterations_ = 0;

    bool converged = false;
    double diff = tolerance + 1.0;

    // Единая параллельная область на весь метод
    #pragma omp parallel shared(converged, diff, u_, u_new_, f_, N_, h_, iterations_)
    {
        for (int iter = 0; iter < maxIter; ++iter) {
            // Если решение уже сошлось, все потоки выходят из цикла
            if (converged)
                break;

            // 1. Обновление u_new
            #pragma omp for collapse(2) schedule(static)
            for (int i = 1; i < N_; ++i) {
                for (int j = 1; j < N_; ++j) {
                    int idx = i * (N_ + 1) + j;
                    double sum_neighbors = u_[idx - (N_ + 1)] + u_[idx + (N_ + 1)]
                                         + u_[idx - 1] + u_[idx + 1];
                    u_new_[idx] = 0.25 * (sum_neighbors - h_ * h_ * f_[idx]);
                }
            }

            // 2. Вычисление максимальной невязки - критерий остановки
            #pragma omp single
            diff = 0.0;   // сброс перед редукцией

            #pragma omp for reduction(max:diff) collapse(2) schedule(static)
            for (int i = 1; i < N_; ++i) {
                for (int j = 1; j < N_; ++j) {
                    int idx = i * (N_ + 1) + j;
                    double d = std::abs(u_new_[idx] - u_[idx]);
                    if (d > diff) diff = d;
                }
            }

            // 3. Проверка сходимости и подготовка следующей итерации
            #pragma omp single
            {
                if (diff <= tolerance) {
                    converged = true;
                } else {
                    std::swap(u_, u_new_);
                    iterations_ = iter + 1;
                }
            }
        }
    }

    elapsedTime_ = omp_get_wtime() - start_time;
    residual_ = diff;
}
