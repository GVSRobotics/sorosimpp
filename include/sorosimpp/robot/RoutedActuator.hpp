#pragma once

// Routed actuators: a tendon, a cable or a pressure channel that runs inside a soft rod
// along a path fixed in its cross-section, d(s) = (0, y(s), z(s)), s = the abscissa along the rod axis (m). Its
// input u is the axial force (N) along the path: u < 0 pulls (tendon), u > 0 pushes
// (pressure channel). Give the actuators of a rod to its constructor (RoutedActuation).

#include "sorosimpp/math/types.hpp"
#include <functional>
#include <string>
#include <vector>

#include <Eigen/Eigen>
#include <Eigen/StdVector>

#include "sorosimpp/math/LieBrary.hpp"

namespace sorosimpp
{
    // Path families; CUSTOM takes the functions d(s) and d'(s).
    enum class RoutedActuatorPathType { EMPTY, CONSTANT, LINEAR, HELICOIDAL, CUSTOM };

    // Degrees to radians.
    double deg2rad(double deg);

    using RoutedActuatorPathFn = std::function<Vector3d(double)>; // physical abscissa s -> path value

    struct RoutedActuatorPathFns
    {
        RoutedActuatorPathFn dc;
        RoutedActuatorPathFn dcp;
    };

    // Paths of each family: radius R_act (m) and angle `phase` (rad, from y towards z) about the
    // rod axis; linear from d0 (s = 0) to d1 (s = length); helix pitch (m per turn).
    RoutedActuatorPathFns constant_routed_path(double R_act, double phase);
    // From d0 (s = 0) to d1 (s = length), m.
    RoutedActuatorPathFns linear_routed_path(const Vector3d& d0, const Vector3d& d1, double length);
    // A helix, handedness "left" or "right".
    RoutedActuatorPathFns helical_routed_path(double R_act, double phase, double pitch, const std::string& handedness = "right");
    // Any path from its functions.
    RoutedActuatorPathFns custom_routed_path(const RoutedActuatorPathFn& dc, const RoutedActuatorPathFn& dcp);

    class RoutedActuator
    {
        protected:
            RoutedActuatorPathType path_type_;

            RoutedActuator(RoutedActuatorPathType path_type) : path_type_(path_type) {}

        public:
            RoutedActuator() {}
            virtual ~RoutedActuator() = default;

            virtual Vector3d actuation_path(double s) const = 0;      // d(s), m, in the section frame
            virtual Vector3d prime_actuation_path(double s) const = 0; // dd/ds
            RoutedActuatorPathType path_type() const; // path family
    };

    // At a constant offset from the axis.
    class ConstantRoutedActuator : public RoutedActuator
    {
        private:
            double R_act;
            double phase;
            Vector3d precomputed_path;

        public:
            ConstantRoutedActuator(double R_act, double phase); // m, rad

            Vector3d actuation_path(double s) const override;
            Vector3d prime_actuation_path(double s) const override;
    };

    // Cross-section offset changing linearly from d0
    // (base, s = 0) to d1 (tip, s = length); d0/d1 = (0, y, z) like dc.
    class LinearRoutedActuator : public RoutedActuator
    {
        private:
            Vector3d d0;
            Vector3d dcp; // (d1 - d0) / length, constant

        public:
            LinearRoutedActuator(const Vector3d& d0, const Vector3d& d1, double length); // m

            Vector3d actuation_path(double s) const override;
            Vector3d prime_actuation_path(double s) const override;
    };

    // A helix about the axis.
    class HelicoidalRoutedActuator : public RoutedActuator
    {
        private:
            double R_act;
            double phase;
            double pitch;
            double omega_space;
            double sign;

        public:
            // Radius (m), angle (rad), pitch (m per turn), "left" or "right".
            HelicoidalRoutedActuator(double R_act, double phase, double pitch, const std::string& handedness = "right");

            Vector3d actuation_path(double s) const override;
            Vector3d prime_actuation_path(double s) const override;
    };

    // Any path, given by d(s) and dd/ds.
    class CustomRoutedActuator : public RoutedActuator
    {
        private:
            std::function<Vector3d(double)> custom_path;
            std::function<Vector3d(double)> prime_custom_path;

        public:
            // d(s) (m) and dd/ds, s in m.
            CustomRoutedActuator(const std::function<Vector3d(double)>& custom_path,
                                  const std::function<Vector3d(double)>& prime_custom_path)
                : RoutedActuator(RoutedActuatorPathType::CUSTOM),
                  custom_path(custom_path),
                  prime_custom_path(prime_custom_path)
            {
            }

            Vector3d actuation_path(double s) const override;
            Vector3d prime_actuation_path(double s) const override;
    };

    // The routed actuators of one rod (not owned: keep them alive with the Rod).
    class RoutedActuation
    {
        public:
            struct LocalWrenchBasisJacobian
            {
                MatrixXd Phi_a;
                std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> PHI_A;
            };

        private:
            std::vector<RoutedActuator*> actuators;
            int n_act;
            std::vector<RoutedActuatorPathType> path_types;

        public:
            RoutedActuation(const std::vector<RoutedActuator*>& actuators); // not owned

            int num_actuators() const; // number of actuators
            Vector3d actuation_path(int i, double s) const;      // d(s) of actuator i (m)
            Vector3d prime_actuation_path(int i, double s) const; // its dd/ds

            // The section wrench of unit axial forces, one column per actuator, at strain xi.
            // lengths (optional, n_act): lengths[i] += weight * |omega x d_i + v + d_i'|.
            void local_wrench_basis(const Vector6d& xi,
                                  const std::vector<Vector3d>& d,
                                  const std::vector<Vector3d>& d_prime,
                                  Eigen::Ref<MatrixXd> Phi_a,
                                  double* lengths = nullptr, double weight = 1.0) const;
            // Also its derivatives with respect to xi, one 6 x 6 matrix per actuator.
            void local_wrench_basis_jacobian(const Vector6d& xi,
                                          const std::vector<Vector3d>& d,
                                          const std::vector<Vector3d>& d_prime,
                                          Eigen::Ref<MatrixXd> Phi_a,
                                          std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& PHI_A,
                                          double* lengths = nullptr, double weight = 1.0) const;
            void local_wrench_basis_jacobian(const Vector6d& xi,
                                          const std::vector<Vector3d>& d,
                                          const std::vector<Vector3d>& d_prime,
                                          std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& PHI_A) const;
            LocalWrenchBasisJacobian local_wrench_basis_jacobian(const Vector6d& xi,
                                                              const std::vector<Vector3d>& d,
                                                              const std::vector<Vector3d>& d_prime) const;
    };
} // namespace sorosimpp
