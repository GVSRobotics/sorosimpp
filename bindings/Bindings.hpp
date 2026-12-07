// The parts of the module _sorosimpp, one function per file, and helpers they share.
#ifndef SOROSIMPP_BINDINGS_HPP
#define SOROSIMPP_BINDINGS_HPP

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Eigen/Dense>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sorosimpp
{
    class Simulation;

    void bind_linkage(nanobind::module_& m);    // bindings.cpp: Linkage, LinkageData, dynamics, rollout
    void bind_simulation(nanobind::module_& m); // SimulationBindings.cpp
    void bind_viewer(nanobind::module_& m);     // ViewerBindings.cpp, built with SOROSIMPP_HAVE_VIEWER

    // For other files, the engine's Simulation in a Python Simulation (TypeError for another object):
    // calls f with it, locked against a run in another thread; and the folders given as package_dirs.
    void with_simulation(nanobind::handle simulation, const std::function<void(Simulation&)>& f);
    const std::vector<std::filesystem::path>& package_dirs(nanobind::handle simulation);

    using ArrayView = nanobind::ndarray<nanobind::numpy, double, nanobind::ndim<1>, nanobind::c_contig>;
    using ConstArrayView = nanobind::ndarray<nanobind::numpy, const double, nanobind::ndim<1>, nanobind::c_contig>;

    // A NumPy array on v's own memory; it keeps `owner` alive.
    inline ArrayView array_view(Eigen::VectorXd& v, nanobind::handle owner)
    {
        static double none = 0.0; // an empty vector has no memory
        return ArrayView(v.size() ? v.data() : &none, {static_cast<size_t>(v.size())}, owner);
    }
    inline ConstArrayView const_array_view(const Eigen::VectorXd& v, nanobind::handle owner)
    {
        static const double none = 0.0;
        return ConstArrayView(v.size() ? v.data() : &none, {static_cast<size_t>(v.size())}, owner);
    }

    // Throws ValueError unless size is the expected one.
    inline void require_size(Eigen::Index size, Eigen::Index expected, const char* name)
    {
        if (size != expected)
            throw std::invalid_argument(std::string(name) + " has " + std::to_string(size) + " entries, expected "
                                        + std::to_string(expected));
    }

    // Throws FileNotFoundError unless the file exists.
    inline void require_file(const std::filesystem::path& path)
    {
        if (std::filesystem::is_regular_file(path)) return;
        PyErr_SetString(PyExc_FileNotFoundError, ("no such file: " + path.string()).c_str());
        throw nanobind::python_error();
    }
}

#endif // SOROSIMPP_BINDINGS_HPP
