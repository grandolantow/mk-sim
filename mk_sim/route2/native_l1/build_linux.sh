#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec "${CXX:-g++}" -std=c++17 -O3 -fopenmp -fno-fast-math -fPIC -shared -ffp-contract=off -Werror -Wall -Wextra route2_l1.cpp -o libroute2_l1.so
