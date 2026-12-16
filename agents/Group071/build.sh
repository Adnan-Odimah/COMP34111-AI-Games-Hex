#!/bin/bash
# Run from the repository root:  bash agents/Group071/build.sh
set -e
g++ -O3 -march=x86-64-v3 -fopenmp -std=c++17 -ffast-math -o agents/Group071/engine agents/Group071/engine.cpp
