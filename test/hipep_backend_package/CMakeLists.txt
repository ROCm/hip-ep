##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

cmake_minimum_required(VERSION 3.20)
project(hipep_package_check LANGUAGES C)

find_package(hipep_backend CONFIG REQUIRED)
add_executable(check-hipep-package check.c)
target_link_libraries(check-hipep-package PRIVATE hipep_backend::hipep_backend)
