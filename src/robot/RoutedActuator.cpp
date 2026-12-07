#include "sorosimpp/robot/RoutedActuator.hpp"

#include <cassert>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    RoutedActuatorPathFns constant_routed_path(double R_act, double phase)
    {
        const Vector3d d = R_act * Vector3d(0.0, cos(phase), sin(phase));
        return {
            [d](double) -> Vector3d { return d; },
            [](double) -> Vector3d { return Vector3d::Zero(); }
        };
    }

    RoutedActuatorPathFns linear_routed_path(const Vector3d& d0, const Vector3d& d1, double length)
    {
        if(!(length > 0.0))
            throw std::invalid_argument("linear_routed_path length must be positive.");

        const Vector3d delta = d1 - d0;
        const Vector3d dcp = delta / length;
        return {
            [d0, dcp](double s) -> Vector3d { return d0 + s*dcp; },
            [dcp](double) -> Vector3d { return dcp; }
        };
    }

    RoutedActuatorPathFns helical_routed_path(double R_act, double phase, double pitch, const string& handedness)
    {
        if(!(pitch > 0.0))
            throw std::invalid_argument("helical_routed_path pitch must be positive.");
        if((handedness != "right") && (handedness != "left"))
            throw std::invalid_argument("helical_routed_path handedness must be \"right\" or \"left\".");

        const double direction = (handedness == "right") ? 1.0 : -1.0;
        const double omega_space = direction * (2.0*M_PI / pitch);
        return {
            [R_act, phase, omega_space](double s) -> Vector3d
            {
                const double theta = omega_space*s + phase;
                return R_act * Vector3d(0.0, cos(theta), sin(theta));
            },
            [R_act, omega_space, phase](double s) -> Vector3d
            {
                const double theta = omega_space*s + phase;
                return omega_space * R_act * Vector3d(0.0, -sin(theta), cos(theta));
            }
        };
    }

    RoutedActuatorPathFns custom_routed_path(const RoutedActuatorPathFn& dc, const RoutedActuatorPathFn& dcp)
    {
        if(!dc || !dcp)
            throw std::invalid_argument("custom_routed_path requires both dc and dcp functions.");
        return {dc, dcp};
    }

    RoutedActuatorPathType RoutedActuator::path_type() const
    {
        return path_type_;
    }

    ConstantRoutedActuator::ConstantRoutedActuator(double R_act, double phase)
        : RoutedActuator(RoutedActuatorPathType::CONSTANT),
          R_act(R_act),
          phase(phase)
    {
        precomputed_path = R_act * Vector3d(0.0, cos(phase), sin(phase));
    }

    Vector3d ConstantRoutedActuator::actuation_path(double s) const
    {
        return precomputed_path;
    }

    Vector3d ConstantRoutedActuator::prime_actuation_path(double s) const
    {
        return Vector3d::Zero();
    }

    LinearRoutedActuator::LinearRoutedActuator(const Vector3d& d0, const Vector3d& d1, double length)
        : RoutedActuator(RoutedActuatorPathType::LINEAR),
          d0(d0)
    {
        if(!(length > 0.0))
            throw std::invalid_argument("LinearRoutedActuator length must be positive.");
        dcp = (d1 - d0) / length;
    }

    Vector3d LinearRoutedActuator::actuation_path(double s) const
    {
        return d0 + s*dcp;
    }

    Vector3d LinearRoutedActuator::prime_actuation_path(double s) const
    {
        return dcp;
    }

    HelicoidalRoutedActuator::HelicoidalRoutedActuator(double R_act,
                                                         double phase,
                                                         double pitch,
                                                         const string& handedness)
        : RoutedActuator(RoutedActuatorPathType::HELICOIDAL),
          R_act(R_act),
          phase(phase),
          pitch(pitch)
    {
        if (handedness != "right" && handedness != "left")
            throw std::invalid_argument("HelicoidalRoutedActuator: handedness must be \"right\" or \"left\".");

        if(handedness == "right")
            this->sign = 1.0;
        else if(handedness == "left")
            this->sign = -1.0;

        this->omega_space = this->sign*(2.0*M_PI/this->pitch);
    }

    Vector3d HelicoidalRoutedActuator::actuation_path(double s) const
    {
        return R_act * Vector3d(0.0, cos(omega_space*s + phase), sin(omega_space*s + phase));
    }

    Vector3d HelicoidalRoutedActuator::prime_actuation_path(double s) const
    {
        return omega_space * R_act * Vector3d(0.0, -sin(omega_space*s + phase), cos(omega_space*s + phase));
    }

    Vector3d CustomRoutedActuator::actuation_path(double s) const
    {
        return custom_path(s);
    }

    Vector3d CustomRoutedActuator::prime_actuation_path(double s) const
    {
        return prime_custom_path(s);
    }

    RoutedActuation::RoutedActuation(const vector<RoutedActuator*>& actuators)
        : actuators(actuators),
          n_act(static_cast<int>(actuators.size()))
    {
        path_types.reserve(n_act);
        for(int i = 0; i < this->n_act; i++)
            path_types.push_back(this->actuators[i]->path_type());
    }

    int RoutedActuation::num_actuators() const
    {
        return this->n_act;
    }

    Vector3d RoutedActuation::actuation_path(int i, double s) const
    {
        return this->actuators[i]->actuation_path(s);
    }

    Vector3d RoutedActuation::prime_actuation_path(int i, double s) const
    {
        return this->actuators[i]->prime_actuation_path(s);
    }

    void RoutedActuation::local_wrench_basis(const Vector6d& xi,
                                           const vector<Vector3d>& d,
                                           const vector<Vector3d>& d_prime,
                                           Eigen::Ref<MatrixXd> Phi_a,
                                           double* lengths, double weight) const
    {
        if(static_cast<int>(d.size()) != n_act || static_cast<int>(d_prime.size()) != n_act)
            throw std::invalid_argument("local_wrench_basis expects d and d_prime for every routed actuator.");

        const auto& omega = xi.head<3>();
        const auto& v = xi.tail<3>();

        for(int i = 0; i < n_act; i++)
        {
            Vector3d t = omega.cross(d[i]) + v + d_prime[i];
            const double ntang = t.norm();
            if(lengths) lengths[i] += weight * ntang; // l_i, nearly free: ntang is needed for t anyway
            if(ntang < 1e-12)
            {
                Phi_a.col(i).setZero();
                continue;
            }
            t /= ntang;

            Phi_a.col(i).head<3>() = d[i].cross(t);
            Phi_a.col(i).tail<3>() = t;
        }
    }

    void RoutedActuation::local_wrench_basis_jacobian(
        const Vector6d& xi,
        const vector<Vector3d>& d,
        const vector<Vector3d>& d_prime,
        Eigen::Ref<MatrixXd> Phi_a,
        vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& PHI_A,
        double* lengths, double weight) const
    {
        if(static_cast<int>(d.size()) != n_act || static_cast<int>(d_prime.size()) != n_act)
            throw std::invalid_argument("local_wrench_basis_jacobian expects d and d_prime for every routed actuator.");

        const auto& omega = xi.head<3>();
        const auto& v = xi.tail<3>();

        if(static_cast<int>(PHI_A.size()) != n_act)
            PHI_A.resize(n_act);

        for(int i = 0; i < n_act; i++)
        {
            PHI_A[i].setZero();

            Vector3d t = omega.cross(d[i]) + v + d_prime[i];
            const double ntang = t.norm();
            if(lengths) lengths[i] += weight * ntang; // l_i, nearly free: ntang is needed for t anyway
            if(ntang < 1e-12)
            {
                Phi_a.col(i).setZero();
                continue;
            }
            t /= ntang;

            Phi_a.col(i).head<3>() = d[i].cross(t);
            Phi_a.col(i).tail<3>() = t;

            const Matrix3d dtilde = skew(d[i]);
            const Matrix3d ttilde = skew(t);
            const Matrix3d T2 = ttilde * ttilde;
            const Matrix3d T2d = T2 * dtilde;
            const double scale = 1.0 / ntang;

            Matrix6d& PHI_A_i = PHI_A[i];
            PHI_A_i.topLeftCorner<3,3>()     = scale * (dtilde * T2d);
            PHI_A_i.topRightCorner<3,3>()    = scale *  T2d.transpose();
            PHI_A_i.bottomLeftCorner<3,3>()  = scale *  T2d;
            PHI_A_i.bottomRightCorner<3,3>() = scale * (-T2);
        }
    }

    void RoutedActuation::local_wrench_basis_jacobian(
        const Vector6d& xi,
        const vector<Vector3d>& d,
        const vector<Vector3d>& d_prime,
        vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& PHI_A) const
    {
        if(static_cast<int>(d.size()) != n_act || static_cast<int>(d_prime.size()) != n_act)
            throw std::invalid_argument("local_wrench_basis_jacobian expects d and d_prime for every routed actuator.");

        const auto& omega = xi.head<3>();
        const auto& v = xi.tail<3>();

        if(static_cast<int>(PHI_A.size()) != n_act)
            PHI_A.resize(n_act);

        for(int i = 0; i < n_act; i++)
        {
            PHI_A[i].setZero();

            Vector3d t = omega.cross(d[i]) + v + d_prime[i];
            const double ntang = t.norm();
            if(ntang < 1e-12) continue;
            t /= ntang;

            const Matrix3d dtilde = skew(d[i]);
            const Matrix3d ttilde = skew(t);
            const Matrix3d T2 = ttilde * ttilde;
            const Matrix3d T2d = T2 * dtilde;
            const double scale = 1.0 / ntang;

            Matrix6d& PHI_A_i = PHI_A[i];
            PHI_A_i.topLeftCorner<3,3>()     = scale * (dtilde * T2d);
            PHI_A_i.topRightCorner<3,3>()    = scale *  T2d.transpose();
            PHI_A_i.bottomLeftCorner<3,3>()  = scale *  T2d;
            PHI_A_i.bottomRightCorner<3,3>() = scale * (-T2);
        }
    }

    RoutedActuation::LocalWrenchBasisJacobian
    RoutedActuation::local_wrench_basis_jacobian(const Vector6d& xi,
                                              const vector<Vector3d>& d,
                                              const vector<Vector3d>& d_prime) const
    {
        LocalWrenchBasisJacobian out;
        out.Phi_a.resize(6, n_act);
        local_wrench_basis_jacobian(xi, d, d_prime, out.Phi_a, out.PHI_A);
        return out;
    }

    double deg2rad(double deg)
    {
        return deg*(M_PI/180.0);
    }
} // namespace sorosimpp
