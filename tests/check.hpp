#pragma once

// Shared checks for the test_* executables: a failed check throws, and the
// test's main() reports the message and exits non-zero.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

inline void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

// |actual - expected| <= abs_tol + rel_tol * max(1, |expected|).
inline void expect_near(double actual, double expected, const std::string& name,
                       double rel_tol = 1.0e-9, double abs_tol = 1.0e-12)
{
    const double scale = std::max(1.0, std::abs(expected));
    const double error = std::abs(actual - expected);
    if (error > abs_tol + rel_tol * scale)
    {
        std::cerr << "FAILED: " << name << "\n"
                  << "  actual   = " << actual << "\n"
                  << "  expected = " << expected << "\n"
                  << "  error    = " << error << "\n";
        throw std::runtime_error("expect_near failed: " + name);
    }
}
