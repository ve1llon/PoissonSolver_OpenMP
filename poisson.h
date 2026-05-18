#ifndef POISSON_H
#define POISSON_H

#include <vector>

class PoissonSolver {
public:
    explicit PoissonSolver(int N);

    // Заполнение правой части f(x,y) с использованием GSL (gsl_sf_sin)
    void initRHS();

    // Решение уравнения методом Якоби
    void solveJacobi(double tolerance, int maxIter);

    // Кол-во итераций, выполненных методом Якоби до достижения заданной точности
    int getIterations() const { return iterations_; }

    // Финальная невязка
    double getFinalResidual() const { return residual_; }

    // Время работы метода solveJacobi() в секундах
    double getElapsedTime() const { return elapsedTime_; }

private:
    int N_;                     
    double h_;                  
    int totalPoints_;
    std::vector<double> u_;
    std::vector<double> u_new_;
    std::vector<double> f_;
    std::vector<double> u_exact_;

    int iterations_;
    double residual_;
    double elapsedTime_;
};

#endif