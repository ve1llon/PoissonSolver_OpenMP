cmake_minimum_required(VERSION 3.10)
project(PoissonJacobiOpenMP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

find_package(GSL REQUIRED)

add_executable(poisson_jacobi main.cpp poisson.cpp poisson.h)

target_include_directories(poisson_jacobi PRIVATE ${GSL_INCLUDE_DIRS})
target_link_libraries(poisson_jacobi PRIVATE OpenMP::OpenMP_CXX ${GSL_LIBRARIES})