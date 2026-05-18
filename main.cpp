#include <iostream>
#include <iomanip>
#include <omp.h>
#include "poisson.h"

int main() {
    int N = 600;
    double tolerance = 1e-5;
    int maxIter = 100000;

    int thread_counts[] = {1, 2, 4, 8};
    int num_tests = sizeof(thread_counts) / sizeof(thread_counts[0]);

    std::cout << "Jacobi solver for Poisson equation, grid N = " << N
              << ", tolerance = " << tolerance << "\n\n";
    std::cout << std::setw(8) << "Threads"
              << std::setw(12) << "Time(s)"
              << std::setw(10) << "Speedup"
              << std::setw(12) << "Efficiency"
              << std::setw(15) << "Iterations\n";
    std::cout << std::string(57, '-') << "\n";

    double base_time = 0.0;

    for (int t : thread_counts) {
        omp_set_num_threads(t);

        PoissonSolver solver(N);
        solver.initRHS();
        solver.solveJacobi(tolerance, maxIter);

        double time = solver.getElapsedTime();
        int iter = solver.getIterations();

        if (t == 1) 
            base_time = time;

        double speedup = base_time / time;
        double efficiency = (speedup / t) * 100.0;

        std::cout << std::setw(8) << t
                  << std::setw(12) << std::fixed << std::setprecision(4) << time
                  << std::setw(10) << std::fixed << std::setprecision(2) << speedup
                  << std::setw(11) << std::fixed << std::setprecision(1) << efficiency << "%"
                  << std::setw(15) << iter << "\n";
    }

    return 0;
}
