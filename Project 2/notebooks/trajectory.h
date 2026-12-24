#pragma once

#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

template<typename T>
T positive(const char* arg) {
    std::istringstream input(arg);
    T value;
    if (!(input >> value) || !input.eof() || !(value > 0))
        throw std::invalid_argument(std::string("Invalid positive value: ") + arg);
    return value;
}

std::ofstream trajectory(const char* name, int steps, int particles, double box) {
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(name);
    file << std::setprecision(std::numeric_limits<double>::max_digits10);
    file << "# " << steps << ' ' << particles << ' ' << box << '\n';
    return file;
}

void writeFrame(std::ostream& file, int particles, double** r, double** v,
                double** a, double energy, double virial, double temperature) {
    for (int j = 0; j < particles; ++j)
        for (auto field : {r, v, a})
            for (int k = 0; k < 3; ++k)
                file << field[j][k] << '\t';
    file << energy << '\t' << virial << '\t' << temperature << '\n';
}
