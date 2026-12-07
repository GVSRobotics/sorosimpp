#include "sorosimpp/robot/Joint.hpp"

#include <cassert>
#include <stdexcept>
#include <cmath>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{

namespace
{
    const double SQRT_3_BY_12 = 1.7320508075688772/12.0;

    void adjoint_powers(const Vector6d& Omega, Matrix6d ad_power[5])
    {
        ad_power[0].setIdentity();
        ad_power[1] = adjoint_se3(Omega);
        ad_power[2].noalias() = ad_power[1]*ad_power[1];
        ad_power[3].noalias() = ad_power[2]*ad_power[1];
        ad_power[4].noalias() = ad_power[3]*ad_power[1];
    }

    void adjoint_powers_d(const Matrix6d ad_power[5],
                            const Matrix6d& ad_Omegad,
                            Matrix6d ad_power_d[5])
    {
        ad_power_d[0].setZero();
        ad_power_d[1] = ad_Omegad;
        ad_power_d[2].noalias() = ad_power_d[1]*ad_power[1]
                                    + ad_power[1]*ad_power_d[1];
        ad_power_d[3].noalias() = ad_power_d[2]*ad_power[1]
                                    + ad_power[2]*ad_power_d[1];
        ad_power_d[4].noalias() = ad_power_d[3]*ad_power[1]
                                    + ad_power[3]*ad_power_d[1];
    }

    // theta-dependent scalars shared by rodrigues_g/tangent_f/tangent_fd/
    // tangent_fdd below (valid only for theta > THETA_THRESHOLD). Callers
    // fill only the fields needed by the helpers they call.
    struct ThetaTrig
    {
        double cos_theta, sin_theta, theta_sin_theta, theta_cos_theta;
        double theta_p2, theta_p3, theta_p4, theta_p5, theta_p6, theta_p7;
        double fd_even_num, fd_odd_num, fd_even_num_d, fd_odd_num_d;
    };

    enum class ThetaTrigLevel
    {
        Rodrigues,
        TangentF,
        TangentFd,
        TangentFdd
    };

    void update_theta_trig(double theta, ThetaTrigLevel level, ThetaTrig& tt)
    {
        tt.cos_theta = std::cos(theta);
        tt.sin_theta = std::sin(theta);
        tt.theta_p2 = theta*theta;
        tt.theta_p3 = tt.theta_p2*theta;
        if(level == ThetaTrigLevel::Rodrigues)
            return;

        tt.theta_sin_theta = theta*tt.sin_theta;
        tt.theta_cos_theta = theta*tt.cos_theta;
        tt.theta_p4 = tt.theta_p3*theta;
        tt.theta_p5 = tt.theta_p4*theta;
        if(level == ThetaTrigLevel::TangentF)
            return;

        tt.theta_p6 = tt.theta_p5*theta;
        tt.fd_even_num = -8.0 + (8.0 - tt.theta_p2)*tt.cos_theta + 5.0*tt.theta_sin_theta;
        tt.fd_odd_num = -8.0*theta + (15.0 - tt.theta_p2)*tt.sin_theta - 7.0*tt.theta_cos_theta;
        if(level == ThetaTrigLevel::TangentFd)
            return;

        tt.theta_p7 = tt.theta_p6*theta;
        tt.fd_even_num_d = (tt.theta_p2 - 3.0)*tt.sin_theta + 3.0*theta*tt.cos_theta;
        tt.fd_odd_num_d = -8.0 + (8.0 - tt.theta_p2)*tt.cos_theta + 5.0*tt.theta_sin_theta;
    }

    // Rodrigues rotation matrix. tt is only read (for cos_theta/sin_theta)
    // in the theta > THETA_THRESHOLD branch, so callers taking the other
    // branch may leave it (default-constructed to zero) untouched --
    // theta_p2/theta_p3 below are computed locally instead of via tt, since
    // callers only populate tt when theta > THETA_THRESHOLD (see the
    // small-theta branch's own comment for why that matters).
    void rodrigues_g(const Vector6d& Omega, double theta, const ThetaTrig& tt, Matrix4d& g)
    {
        const Matrix4d Omega_hat = hat(Omega);
        Matrix4d Omega_hat_p2;
        Matrix4d Omega_hat_p3;
        Omega_hat_p2.noalias() = Omega_hat*Omega_hat;
        Omega_hat_p3.noalias() = Omega_hat_p2*Omega_hat;

        // Small-theta limit: 3rd-order (one order below tangent_T's
        // 4th-order branch). Error ~theta^4/24 (~4e-10 at
        // THETA_THRESHOLD) -- accepted, under the 1e-9 baseline tolerance.
        // theta_p2/theta_p3 computed locally (not read from tt): callers only
        // call update_theta_trig() when theta > THETA_THRESHOLD, so tt is
        // still zero-initialized here -- reading tt.theta_p2/tt.theta_p3 would
        // silently fall back to constant coefficients (0.5, 1/6),
        // a ~4e-6 error at THETA_THRESHOLD instead of the claimed ~4e-10.
        if(theta <= THETA_THRESHOLD)
        {
            const double theta_p2 = theta*theta;
            const double theta_p3 = theta_p2*theta;
            g = Matrix4d::Identity() + Omega_hat + (0.5 - theta_p2/24.0)*Omega_hat_p2 + (ONE_6TH - theta_p3/120.0)*Omega_hat_p3;
        }
        else
        {
            g = Matrix4d::Identity() + Omega_hat
                + ((1.0 - tt.cos_theta)/tt.theta_p2)*Omega_hat_p2
                + ((theta - tt.sin_theta)/tt.theta_p3)*Omega_hat_p3;
        }
    }

    // Tangent-operator coefficients.
    void tangent_f(double theta, const ThetaTrig& tt, Vector4d& f)
    {
        f(0) = (4.0 - 4.0*tt.cos_theta - tt.theta_sin_theta)/(2.0*tt.theta_p2);
        f(1) = (4.0*theta - 5.0*tt.sin_theta + tt.theta_cos_theta)/(2.0*tt.theta_p3);
        f(2) = (2.0 - 2.0*tt.cos_theta - tt.theta_sin_theta)/(2.0*tt.theta_p4);
        f(3) = (2.0*theta - 3.0*tt.sin_theta + tt.theta_cos_theta)/(2.0*tt.theta_p5);
    }

    // d(tangent_f)/d(theta). Valid only for theta > THETA_THRESHOLD --
    void tangent_fd(double theta, const ThetaTrig& tt, Vector4d& df_dtheta)
    {
        df_dtheta(0) = tt.fd_even_num/(2.0*tt.theta_p3);
        df_dtheta(1) = tt.fd_odd_num/(2.0*tt.theta_p4);
        df_dtheta(2) = tt.fd_even_num/(2.0*tt.theta_p5);
        df_dtheta(3) = tt.fd_odd_num/(2.0*tt.theta_p6);
    }

    // d(tangent_fd)/d(theta). Valid only for theta > THETA_THRESHOLD --
    void tangent_fdd(double theta, const ThetaTrig& tt, Vector4d& d2f_dtheta2)
    {
        d2f_dtheta2(0) = (theta*tt.fd_even_num_d - 3.0*tt.fd_even_num)/(2.0*tt.theta_p4);
        d2f_dtheta2(1) = (theta*tt.fd_odd_num_d - 4.0*tt.fd_odd_num)/(2.0*tt.theta_p5);
        d2f_dtheta2(2) = (theta*tt.fd_even_num_d - 5.0*tt.fd_even_num)/(2.0*tt.theta_p6);
        d2f_dtheta2(3) = (theta*tt.fd_odd_num_d - 6.0*tt.fd_odd_num)/(2.0*tt.theta_p7);
    }

    void tangent_T(const Vector4d& f, const Matrix6d ad_power[5], Matrix6d& T)
    {
        T = Matrix6d::Identity() + f(0)*ad_power[1] + f(1)*ad_power[2] + f(2)*ad_power[3] + f(3)*ad_power[4];
    }

    void tangent_Td(const Vector4d& f, const Vector4d& df_dtheta, double theta_d,
                    const Matrix6d ad_power[5], const Matrix6d ad_power_d[5],
                    Matrix6d& Td, Matrix6d& T_theta_coeff)
    {
        T_theta_coeff = df_dtheta(0)*ad_power[1] + df_dtheta(1)*ad_power[2] + df_dtheta(2)*ad_power[3] + df_dtheta(3)*ad_power[4];
        Td = T_theta_coeff*theta_d
             + f(0)*ad_power_d[1] + f(1)*ad_power_d[2] + f(2)*ad_power_d[3] + f(3)*ad_power_d[4];
    }
}

Joint::Joint()
        : is_rigid(false),
        is_euclidean_(false),
        euclidean_kind(EuclideanKind::None),
        euclidean_axis(-1),
        xi_star(Vector6d::Zero()),
        xi_star_Z(Vector6d::Unit(3)),
        xi_star_Z1(Vector6d::Unit(3)),
        xi_star_Z2(Vector6d::Unit(3)),
        Delta_X(0.0),
        half_Delta_X(0.0),
        zanna_coeff(0.0),
        dof(0),
        zanna_order(0)
{
}

Joint::Joint(bool is_rigid,
                double Delta_X,
                int dof,
                const Matrix6Xd& Phi_Z,
                const Vector6d& xi_star_Z
                )
                : is_rigid(false),
                is_euclidean_(false),
                euclidean_kind(EuclideanKind::None),
                euclidean_axis(-1),
                Phi_Z(Phi_Z),
                xi_star(Vector6d::Zero()),
                xi_star_Z(xi_star_Z),
                xi_star_Z1(Vector6d::Zero()),
                xi_star_Z2(Vector6d::Zero()),
                Delta_X(0.0),
                half_Delta_X(0.0),
                zanna_coeff(0.0),
                dof(dof),
                zanna_order(2)
{
    if (is_rigid || dof < 0 || Phi_Z.size() == 0 || Phi_Z.rows() != DOF || Phi_Z.cols() != dof)
        throw std::invalid_argument("Joint: a strain joint needs a 6 x dof basis Phi_Z");

    set_length(Delta_X);
}

Joint::Joint(bool is_rigid,
                double Delta_X,
                int dof,
                const Matrix6Xd& Phi_Z1,
                const Matrix6Xd& Phi_Z2,
                const Vector6d& xi_star_Z1,
                const Vector6d& xi_star_Z2
                )
                : is_rigid(false),
                is_euclidean_(false),
                euclidean_kind(EuclideanKind::None),
                euclidean_axis(-1),
                Phi_Z1(Phi_Z1),
                Phi_Z2(Phi_Z2),
                xi_star(Vector6d::Zero()),
                xi_star_Z(Vector6d::Zero()),
                xi_star_Z1(xi_star_Z1),
                xi_star_Z2(xi_star_Z2),
                Delta_X(0.0),
                half_Delta_X(0.0),
                zanna_coeff(0.0),
                dof(dof),
                zanna_order(4)
{
    if (is_rigid || dof < 0 || Phi_Z1.size() == 0 || Phi_Z2.size() == 0 || Phi_Z1.rows() != DOF
        || Phi_Z1.cols() != dof || Phi_Z2.rows() != DOF || Phi_Z2.cols() != dof)
        throw std::invalid_argument("Joint: a strain joint needs 6 x dof bases Phi_Z1 and Phi_Z2");

    set_length(Delta_X);
}

Joint::Joint(bool is_rigid,
                const Matrix6Xd& Phi,
                int dof,
                const Vector6d& xi_star,
                EuclideanKind euclidean_kind,
                int euclidean_axis)
                : is_rigid(true),
                is_euclidean_(euclidean_kind != EuclideanKind::None),
                euclidean_kind(euclidean_kind),
                euclidean_axis(euclidean_axis),
                Phi(Phi),
                xi_star(xi_star),
                xi_star_Z(Vector6d::Zero()),
                xi_star_Z1(Vector6d::Zero()),
                xi_star_Z2(Vector6d::Zero()),
                Delta_X(0.0),
                half_Delta_X(0.0),
                zanna_coeff(0.0),
                dof(dof),
                zanna_order(0) // Zanna bases are not used for rigid joints
{
    if (!is_rigid || dof < 0 || Phi.rows() != DOF || Phi.cols() != dof)
        throw std::invalid_argument("Joint: a rigid joint needs a 6 x dof basis Phi");
    if (euclidean_kind == EuclideanKind::Axis && (euclidean_axis < 0 || euclidean_axis > 2))
        throw std::invalid_argument("Joint: euclidean_axis must be 0, 1 or 2");
    set_length(1.0); // Delta_X = 1 for rigid joints
}

void Joint::set_length(double Delta_X)
{
    if (!(Delta_X >= 0.0))
        throw std::invalid_argument("Joint::set_length: Delta_X must be >= 0");

    this->Delta_X = Delta_X;
    this->half_Delta_X = 0.5*Delta_X;
    this->zanna_coeff = SQRT_3_BY_12*Delta_X*Delta_X;
}

// ===== compute_g / compute_gT / compute_gT_cache / compute_gTTd / compute_gT_jac / compute_gTTd_jac ===== //

void Joint::compute_g(const Vector6d& Omega, Matrix4d& g)
{
    const double theta = Omega.head<3>().norm();
    ThetaTrig tt{};
    if(theta > THETA_THRESHOLD)
        update_theta_trig(theta, ThetaTrigLevel::Rodrigues, tt);
    rodrigues_g(Omega, theta, tt, g);
}

void Joint::euclidean_g(const Vector6d& Omega, Matrix4d& g) const
{
    if(euclidean_kind == EuclideanKind::Translation)
    {
        g.setIdentity();
        g.topRightCorner<3, 1>() = Omega.tail<3>();
    }
    else // Axis
    {
        const int k = euclidean_axis, i = (k + 1) % 3, j = (k + 2) % 3;
        const double c = std::cos(Omega(k)), s = std::sin(Omega(k));
        g.setIdentity();
        g(i, i) = c;  g(i, j) = -s;
        g(j, i) = s;  g(j, j) = c;
        g(k, 3) = Omega(3 + k);
    }
}

void Joint::compute_gT(const Vector6d& Omega, Matrix4d& g, Matrix6d& T)
{
    const double theta = Omega.head<3>().norm();
    Matrix6d ad_power[5];
    adjoint_powers(Omega, ad_power);

    Vector4d f;
    ThetaTrig tt{};
    if(theta <= THETA_THRESHOLD)
    {
        f << 0.5, ONE_6TH, ONE_24TH, ONE_120TH;
    }
    else
    {
        update_theta_trig(theta, ThetaTrigLevel::TangentF, tt);
        tangent_f(theta, tt, f);
    }
    rodrigues_g(Omega, theta, tt, g);
    tangent_T(f, ad_power, T);
}

void Joint::compute_T(const Vector6d& Omega, Matrix6d& T)
{
    const double theta = Omega.head<3>().norm();
    Matrix6d ad_power[5];
    adjoint_powers(Omega, ad_power);

    Vector4d f;
    ThetaTrig tt{};
    if(theta <= THETA_THRESHOLD)
    {
        f << 0.5, ONE_6TH, ONE_24TH, ONE_120TH;
    }
    else
    {
        update_theta_trig(theta, ThetaTrigLevel::TangentF, tt);
        tangent_f(theta, tt, f);
    }
    tangent_T(f, ad_power, T);
}

// Same as compute_gT(), plus ad_power/f/theta/T_theta_coeff.
void Joint::compute_gT_cache(const Vector6d& Omega,
                Matrix4d& g, Matrix6d& T, Matrix6d ad_power[5],
                Vector4d& f, double& theta, Matrix6d& T_theta_coeff)
{
    theta = Omega.head<3>().norm();
    adjoint_powers(Omega, ad_power);

    Vector4d df_dtheta;
    ThetaTrig tt{};
    T_theta_coeff.setZero();
    if(theta <= THETA_THRESHOLD)
    {
        f << 0.5, ONE_6TH, ONE_24TH, ONE_120TH;
    }
    else
    {
        update_theta_trig(theta, ThetaTrigLevel::TangentFd, tt);
        tangent_f(theta, tt, f);
        tangent_fd(theta, tt, df_dtheta);
        T_theta_coeff = df_dtheta(0)*ad_power[1] + df_dtheta(1)*ad_power[2] + df_dtheta(2)*ad_power[3] + df_dtheta(3)*ad_power[4];
    }
    rodrigues_g(Omega, theta, tt, g);
    tangent_T(f, ad_power, T);
}

void Joint::compute_gTTd(const Vector6d& Omega, const Vector6d& Omegad,
                Matrix4d& g, Matrix6d& T, Matrix6d& Td)
{
    const double theta = Omega.head<3>().norm();
    Matrix6d ad_power[5];
    Matrix6d ad_power_d[5];
    adjoint_powers(Omega, ad_power);
    adjoint_powers_d(ad_power, adjoint_se3(Omegad), ad_power_d);

    Vector4d f;
    Vector4d df_dtheta;
    double theta_d = 0.0;
    ThetaTrig tt{};
    if(theta <= THETA_THRESHOLD)
    {
        f << 0.5, ONE_6TH, ONE_24TH, ONE_120TH;
        df_dtheta.setZero();
    }
    else
    {
        theta_d = Omegad.head<3>().dot(Omega.head<3>())/theta;
        update_theta_trig(theta, ThetaTrigLevel::TangentFd, tt);
        tangent_f(theta, tt, f);
        tangent_fd(theta, tt, df_dtheta);
    }
    rodrigues_g(Omega, theta, tt, g);
    tangent_T(f, ad_power, T);
    Matrix6d T_theta_coeff;
    tangent_Td(f, df_dtheta, theta_d, ad_power, ad_power_d, Td, T_theta_coeff);
}

// Same as compute_gT_cache(), plus deta_dOmega.
void Joint::compute_gT_jac(const Vector6d& Omega, const Vector6d& Omegad,
                Matrix4d& g, Matrix6d& T, Matrix6d ad_power[5],
                Vector4d& f, double& theta,
                Matrix6d& T_theta_coeff, Matrix6d& deta_dOmega)
{
    Vector4d df_dtheta;
    theta = Omega.head<3>().norm();
    adjoint_powers(Omega, ad_power);

    ThetaTrig tt{};
    if(theta <= THETA_THRESHOLD)
    {
        f << 0.5, ONE_6TH, ONE_24TH, ONE_120TH;
        df_dtheta.setZero();
    }
    else
    {
        update_theta_trig(theta, ThetaTrigLevel::TangentFd, tt);
        tangent_f(theta, tt, f);
        tangent_fd(theta, tt, df_dtheta);
    }
    rodrigues_g(Omega, theta, tt, g);
    tangent_T(f, ad_power, T);

    deta_dOmega.setZero();
    T_theta_coeff.setZero();
    for(int r = 1; r <= 4; r++)
    {
        for(int u = 1; u <= r; u++)
        {
            const Vector6d inner = ad_power[r - u]*Omegad;
            if(u == 1)
                deta_dOmega.noalias() -= f(r - 1)*adjoint_se3(inner);
            else
                deta_dOmega.noalias() -= f(r - 1)*ad_power[u - 1]*adjoint_se3(inner);
        }
    }

    if(theta > THETA_THRESHOLD)
    {
        T_theta_coeff = df_dtheta(0)*ad_power[1] + df_dtheta(1)*ad_power[2] + df_dtheta(2)*ad_power[3] + df_dtheta(3)*ad_power[4];

        Vector6d Omega_Itheta = Omega;
        Omega_Itheta.tail<3>().setZero();

        deta_dOmega.noalias() += (T_theta_coeff*(Omegad/theta))*Omega_Itheta.transpose();
    }
}

// Same as compute_gT_jac(), plus Td/detad_dOmega/detad_dOmegad.
void Joint::compute_gTTd_jac(const Vector6d& Omega, const Vector6d& Omegad, const Vector6d& Omegadd,
                Matrix4d& g, Matrix6d& T, Matrix6d& Td, Matrix6d ad_power[5],
                Vector4d& f, double& theta, Matrix6d& T_theta_coeff,
                Matrix6d& deta_dOmega, Matrix6d& detad_dOmega, Matrix6d& detad_dOmegad)
{
    Matrix6d ad_power_d[5];
    Vector4d df_dtheta, d2f_dtheta2;
    double theta_d;

    theta = Omega.head<3>().norm();
    adjoint_powers(Omega, ad_power);
    adjoint_powers_d(ad_power, adjoint_se3(Omegad), ad_power_d);

    theta_d = 0.0;
    ThetaTrig tt{};
    if(theta <= THETA_THRESHOLD)
    {
        f << 0.5, ONE_6TH, ONE_24TH, ONE_120TH;
        df_dtheta.setZero();
        d2f_dtheta2.setZero();
    }
    else
    {
        theta_d = Omegad.head<3>().dot(Omega.head<3>())/theta;
        update_theta_trig(theta, ThetaTrigLevel::TangentFdd, tt);
        tangent_f(theta, tt, f);
        tangent_fd(theta, tt, df_dtheta);
        tangent_fdd(theta, tt, d2f_dtheta2);
    }
    rodrigues_g(Omega, theta, tt, g);
    tangent_T(f, ad_power, T);
    tangent_Td(f, df_dtheta, theta_d, ad_power, ad_power_d, Td, T_theta_coeff);

    deta_dOmega.setZero();
    detad_dOmega.setZero();
    Matrix6d p_summation;

    if(theta <= THETA_THRESHOLD)
    {
        for(int r = 1; r <= 4; r++)
        {
            for(int u = 1; u <= r; u++)
            {
                const Vector6d inner = ad_power[r - u]*Omegad;
                const Vector6d inner2 = ad_power[r - u]*Omegadd;
                if(u == 1)
                {
                    deta_dOmega.noalias() -= f(r - 1)*adjoint_se3(inner);
                    detad_dOmega.noalias() -= f(r - 1)*adjoint_se3(inner2);
                }
                else
                {
                    deta_dOmega.noalias() -= f(r - 1)*ad_power[u - 1]*adjoint_se3(inner);
                    detad_dOmega.noalias() -= f(r - 1)*ad_power[u - 1]*adjoint_se3(inner2);
                }
                p_summation.setZero();
                for(int p = 1; p <= u - 1; p++)
                {
                    if(p == 1)
                        p_summation.noalias() += adjoint_se3(ad_power[u - p - 1]*(ad_power_d[1]*inner));
                    else
                        p_summation.noalias() += ad_power[p - 1]*(adjoint_se3(ad_power[u - p - 1]*(ad_power_d[1]*inner)));
                }

                detad_dOmega.noalias() -= f(r - 1)*p_summation;
                p_summation.setZero();
                for(int p = 1; p <= r - u; p++)
                {
                    const Vector6d right_inner = ad_power[r - u - p]*Omegad;
                    if(p == 1)
                        p_summation.noalias() += adjoint_se3(right_inner);
                    else
                        p_summation.noalias() += ad_power[p - 1]*adjoint_se3(right_inner);
                }

                detad_dOmega.noalias() -= f(r - 1)*ad_power[u - 1]*ad_power_d[1]*p_summation;
            }
        }
    }
    else
    {
        const double inv_theta = 1.0/theta;
        Vector6d Omega_Itheta = Omega;
        Omega_Itheta.tail<3>().setZero();
        Vector6d Omegad_Itheta = Omegad;
        Omegad_Itheta.tail<3>().setZero();

        deta_dOmega.noalias() += inv_theta*(T_theta_coeff*Omegad)*Omega_Itheta.transpose();
        detad_dOmega.noalias() += inv_theta*T_theta_coeff*((Omegadd - Omegad*theta_d*inv_theta)*Omega_Itheta.transpose()
                                  + Omegad*Omegad_Itheta.transpose());

        Matrix6d first_term_coeffs;
        first_term_coeffs.setZero();

        for(int r = 1; r <= 4; r++)
        {
            first_term_coeffs.noalias() += d2f_dtheta2(r - 1)*theta_d*ad_power[r]
                                        + df_dtheta(r - 1)*ad_power_d[r];

            for(int u = 1; u <= r; u++)
            {
                const Vector6d inner = ad_power[r - u]*Omegad;
                const Vector6d inner2 = ad_power[r - u]*Omegadd;
                if(u == 1)
                {
                    deta_dOmega.noalias() -= f(r - 1)*adjoint_se3(inner);
                    detad_dOmega.noalias() -= f(r - 1)*adjoint_se3(inner2);
                    detad_dOmega.noalias() -= df_dtheta(r - 1)*theta_d*adjoint_se3(inner);
                }
                else
                {
                    deta_dOmega.noalias() -= f(r - 1)*ad_power[u - 1]*adjoint_se3(inner);
                    detad_dOmega.noalias() -= f(r - 1)*ad_power[u - 1]*adjoint_se3(inner2);
                    detad_dOmega.noalias() -= df_dtheta(r - 1)*theta_d*ad_power[u - 1]*adjoint_se3(inner);
                }
                p_summation.setZero();
                for(int p = 1; p <= u - 1; p++)
                {
                    if(p == 1)
                        p_summation.noalias() += adjoint_se3(ad_power[u - p - 1]*(ad_power_d[1]*inner));
                    else
                        p_summation.noalias() += ad_power[p - 1]*(adjoint_se3(ad_power[u - p - 1]*(ad_power_d[1]*inner)));
                }

                detad_dOmega.noalias() -= f(r - 1)*p_summation;
                p_summation.setZero();
                for(int p = 1; p <= r - u; p++)
                {
                    const Vector6d right_inner = ad_power[r - u - p]*Omegad;
                    if(p == 1)
                        p_summation.noalias() += adjoint_se3(right_inner);
                    else
                        p_summation.noalias() += ad_power[p - 1]*adjoint_se3(right_inner);
                }

                detad_dOmega.noalias() -= f(r - 1)*ad_power[u - 1]*ad_power_d[1]*p_summation;
            }
        }
        detad_dOmega.noalias() += (inv_theta*(first_term_coeffs*Omegad))*Omega_Itheta.transpose();
    }

    detad_dOmegad.noalias() = deta_dOmega + Td;
}

// ===== twist / twist_with_jacobians: Omega = Z*q, its time derivatives and Jacobians ===== //
void Joint::twist(const VectorXd& q, Vector6d& Omega) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
    }
    else
    {
        const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
        const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
        const Matrix6d ad_xi1 = adjoint_se3(xi1);
        Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;
    }
}

void Joint::twist(const VectorXd& q, Vector6d& Omega, Vector6d& xi1, Vector6d& xi2) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        return;
    }
    if(zanna_order == 2)
    {
        xi1.noalias() = Phi_Z*q + xi_star_Z;
        Omega.noalias() = Delta_X*xi1;
    }
    else
    {
        xi1.noalias() = xi_star_Z1 + Phi_Z1*q;
        xi2.noalias() = xi_star_Z2 + Phi_Z2*q;
        Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*adjoint_se3(xi1)*xi2;
    }
}

void Joint::twist(const VectorXd& q, const VectorXd& qd,
                        Vector6d& Omega, Vector6d& Omegad) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        Omegad.noalias() = Phi*qd;
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
        Omegad.noalias() = Delta_X*(Phi_Z*qd);
    }
    else
    {
        const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
        const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
        const Vector6d xi1d = Phi_Z1*qd;
        const Vector6d xi2d = Phi_Z2*qd;
        const Matrix6d ad_xi1 = adjoint_se3(xi1);
        const Matrix6d ad_xi2 = adjoint_se3(xi2);

        Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;
        Omegad.noalias() = half_Delta_X*(xi1d + xi2d) + zanna_coeff*ad_xi1*xi2d - zanna_coeff*ad_xi2*xi1d;
    }
}

void Joint::twist_bias(const VectorXd& q, const VectorXd& qd,
                        Vector6d& Omega, Vector6d& Omegad,
                        Vector6d& Omegadd_bias) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        Omegad.noalias() = Phi*qd;
        Omegadd_bias.setZero();
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
        Omegad.noalias() = Delta_X*(Phi_Z*qd);
        Omegadd_bias.setZero();
    }
    else
    {
        const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
        const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
        const Vector6d xi1d = Phi_Z1*qd;
        const Vector6d xi2d = Phi_Z2*qd;
        const Matrix6d ad_xi1 = adjoint_se3(xi1);
        const Matrix6d ad_xi2 = adjoint_se3(xi2);
        const Matrix6d ad_xi1d = adjoint_se3(xi1d);

        Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;
        Omegad.noalias() = half_Delta_X*(xi1d + xi2d) + zanna_coeff*ad_xi1*xi2d - zanna_coeff*ad_xi2*xi1d;
        Omegadd_bias.noalias() = 2.0*zanna_coeff*ad_xi1d*xi2d;
    }
}

void Joint::twist(const VectorXd& q, const VectorXd& qd, const VectorXd& qdd,
                        Vector6d& Omega, Vector6d& Omegad, Vector6d& Omegadd) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        Omegad.noalias() = Phi*qd;
        Omegadd.noalias() = Phi*qdd; // Phi constant => Zd=0, so total Omegadd = partial Z*qdd
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
        Omegad.noalias() = Delta_X*(Phi_Z*qd);
        Omegadd.noalias() = Delta_X*(Phi_Z*qdd); // Zd = 0 for zanna_order 2, so no bias term
    }
    else
    {
        const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
        const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
        const Vector6d xi1d = Phi_Z1*qd;
        const Vector6d xi2d = Phi_Z2*qd;
        const Vector6d xi1dd = Phi_Z1*qdd;
        const Vector6d xi2dd = Phi_Z2*qdd;
        const Matrix6d ad_xi1 = adjoint_se3(xi1);
        const Matrix6d ad_xi2 = adjoint_se3(xi2);
        const Matrix6d ad_xi1d = adjoint_se3(xi1d);

        Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;
        Omegad.noalias() = half_Delta_X*(xi1d + xi2d) + zanna_coeff*ad_xi1*xi2d - zanna_coeff*ad_xi2*xi1d;
        Omegadd.noalias() = half_Delta_X*(xi1dd + xi2dd) + zanna_coeff*ad_xi1*xi2dd - zanna_coeff*ad_xi2*xi1dd
                            + 2.0*zanna_coeff*ad_xi1d*xi2d;
    }
}

void Joint::twist_with_jacobians(const VectorXd& q, Vector6d& Omega, Matrix6Xd& Z) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        Z.noalias() = Phi;
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
        Z.noalias() = Delta_X*Phi_Z;
    }
    else
    {
        const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
        const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
        const Matrix6d ad_xi1 = adjoint_se3(xi1);
        const Matrix6d ad_xi2 = adjoint_se3(xi2);
        Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;

        Z.noalias() = half_Delta_X*Phi_Z1;
        Z.noalias() -= zanna_coeff*ad_xi2*Phi_Z1;
        Z.noalias() += half_Delta_X*Phi_Z2;
        Z.noalias() += zanna_coeff*ad_xi1*Phi_Z2;
    }
}

void Joint::twist_with_jacobians(const VectorXd& q, const VectorXd& qd,
                        Vector6d& Omega, Vector6d& Omegad,
                        Matrix6Xd& Z, Matrix6Xd& Zd) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        Z.noalias() = Phi;
        Zd.setZero();
        Omegad.noalias() = Phi*qd;
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
        Z.noalias() = Delta_X*Phi_Z;
        Zd.setZero();
    }
    else
    {
        const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
        const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
        const Matrix6d ad_xi1 = adjoint_se3(xi1);
        const Matrix6d ad_xi2 = adjoint_se3(xi2);
        Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;

        Z.noalias() = half_Delta_X*Phi_Z1;
        Z.noalias() -= zanna_coeff*ad_xi2*Phi_Z1;
        Z.noalias() += half_Delta_X*Phi_Z2;
        Z.noalias() += zanna_coeff*ad_xi1*Phi_Z2;

        const Vector6d xi1d = Phi_Z1*qd;
        const Vector6d xi2d = Phi_Z2*qd;
        const Matrix6d ad_xi1d = adjoint_se3(xi1d);
        const Matrix6d ad_xi2d = adjoint_se3(xi2d);
        Zd.noalias() = zanna_coeff*ad_xi1d*Phi_Z2;
        Zd.noalias() -= zanna_coeff*ad_xi2d*Phi_Z1;
    }
    Omegad.noalias() = Z*qd;
}

void Joint::twist_with_jacobians(const VectorXd& q, const VectorXd& qd, const VectorXd& qdd,
                        Vector6d& Omega, Vector6d& Omegad, Vector6d& Omegadd,
                        Matrix6Xd& Z, Matrix6Xd& Zd, Matrix6Xd& Zdd) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        Z.noalias() = Phi;
        Zd.setZero();
        Zdd.setZero();
        Omegad.noalias() = Phi*qd;
        Omegadd.noalias() = Phi*qdd;
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
        Z.noalias() = Delta_X*Phi_Z;
        Zd.setZero();
        Zdd.setZero();
    }
    else
    {
        const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
        const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
        const Matrix6d ad_xi1 = adjoint_se3(xi1);
        const Matrix6d ad_xi2 = adjoint_se3(xi2);
        Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;

        Z.noalias() = half_Delta_X*Phi_Z1;
        Z.noalias() -= zanna_coeff*ad_xi2*Phi_Z1;
        Z.noalias() += half_Delta_X*Phi_Z2;
        Z.noalias() += zanna_coeff*ad_xi1*Phi_Z2;

        {
            const Vector6d xi1d = Phi_Z1*qd;
            const Vector6d xi2d = Phi_Z2*qd;
            const Matrix6d ad_xi1d = adjoint_se3(xi1d);
            const Matrix6d ad_xi2d = adjoint_se3(xi2d);
            Zd.noalias() = zanna_coeff*ad_xi1d*Phi_Z2;
            Zd.noalias() -= zanna_coeff*ad_xi2d*Phi_Z1;
        }
        {
            const Vector6d xi1dd = Phi_Z1*qdd;
            const Vector6d xi2dd = Phi_Z2*qdd;
            const Matrix6d ad_xi1dd = adjoint_se3(xi1dd);
            const Matrix6d ad_xi2dd = adjoint_se3(xi2dd);
            Zdd.noalias() = zanna_coeff*ad_xi1dd*Phi_Z2;
            Zdd.noalias() -= zanna_coeff*ad_xi2dd*Phi_Z1;
        }
    }
    Omegad.noalias() = Z*qd;
    Omegadd.noalias() = Z*qdd;
    Omegadd.noalias() += Zd*qd; // total d(Omegad)/dt, not just the partial Z*qdd
}

// Omega/Omegad/Omegadd via the Z-free expansion plus Z formed once for S = T*Z. Zd/Zdd are never touched.
void Joint::twist_with_jacobian(const VectorXd& q, const VectorXd& qd, const VectorXd& qdd,
                        Vector6d& Omega, Vector6d& Omegad, Vector6d& Omegadd,
                        Matrix6Xd& Z) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        Omegad.noalias() = Phi*qd;
        Omegadd.noalias() = Phi*qdd;
        Z.noalias() = Phi;
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
        Omegad.noalias() = Delta_X*(Phi_Z*qd);
        Omegadd.noalias() = Delta_X*(Phi_Z*qdd);
        Z.noalias() = Delta_X*Phi_Z;
        return;
    }

    const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
    const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
    const Vector6d xi1d = Phi_Z1*qd;
    const Vector6d xi2d = Phi_Z2*qd;
    const Vector6d xi1dd = Phi_Z1*qdd;
    const Vector6d xi2dd = Phi_Z2*qdd;
    const Matrix6d ad_xi1 = adjoint_se3(xi1);
    const Matrix6d ad_xi2 = adjoint_se3(xi2);
    const Matrix6d ad_xi1d = adjoint_se3(xi1d);

    Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;
    Omegad.noalias() = half_Delta_X*(xi1d + xi2d) + zanna_coeff*ad_xi1*xi2d - zanna_coeff*ad_xi2*xi1d;
    Omegadd.noalias() = half_Delta_X*(xi1dd + xi2dd) + zanna_coeff*ad_xi1*xi2dd - zanna_coeff*ad_xi2*xi1dd
                        + 2.0*zanna_coeff*ad_xi1d*xi2d;

    Z.noalias() = half_Delta_X*Phi_Z1;
    Z.noalias() -= zanna_coeff*ad_xi2*Phi_Z1;
    Z.noalias() += half_Delta_X*Phi_Z2;
    Z.noalias() += zanna_coeff*ad_xi1*Phi_Z2;
}

// Omega/Omegad/Omegadd_bias via the Z-free expansion (same as twist_bias)
void Joint::twist_bias_with_jacobian(const VectorXd& q, const VectorXd& qd,
                        Vector6d& Omega, Vector6d& Omegad, Vector6d& Omegadd_bias,
                        Matrix6Xd& Z) const
{
    if(is_rigid)
    {
        Omega.noalias() = xi_star + Phi*q;
        Omegad.noalias() = Phi*qd;
        Omegadd_bias.setZero();
        Z.noalias() = Phi;
        return;
    }
    if(zanna_order == 2)
    {
        Omega.noalias() = Delta_X*(Phi_Z*q + xi_star_Z);
        Omegad.noalias() = Delta_X*(Phi_Z*qd);
        Omegadd_bias.setZero();
        Z.noalias() = Delta_X*Phi_Z;
        return;
    }

    const Vector6d xi1 = xi_star_Z1 + Phi_Z1*q;
    const Vector6d xi2 = xi_star_Z2 + Phi_Z2*q;
    const Vector6d xi1d = Phi_Z1*qd;
    const Vector6d xi2d = Phi_Z2*qd;
    const Matrix6d ad_xi1 = adjoint_se3(xi1);
    const Matrix6d ad_xi2 = adjoint_se3(xi2);
    const Matrix6d ad_xi1d = adjoint_se3(xi1d);

    Omega.noalias() = half_Delta_X*(xi1 + xi2) + zanna_coeff*ad_xi1*xi2;
    Omegad.noalias() = half_Delta_X*(xi1d + xi2d) + zanna_coeff*ad_xi1*xi2d - zanna_coeff*ad_xi2*xi1d;
    Omegadd_bias.noalias() = 2.0*zanna_coeff*ad_xi1d*xi2d;

    Z.noalias() = half_Delta_X*Phi_Z1;
    Z.noalias() -= zanna_coeff*ad_xi2*Phi_Z1;
    Z.noalias() += half_Delta_X*Phi_Z2;
    Z.noalias() += zanna_coeff*ad_xi1*Phi_Z2;
}

// ===== Kinematics, differential kinematics ===== //

// Pose only. is_rigid is handled inside twist.
void Joint::kinematics(const VectorXd& q, Matrix4d& g) const
{
    assert(q.size() == dof);

    Vector6d Omega;
    twist(q, Omega);

    if(is_euclidean_)
        euclidean_g(Omega, g);
    else
        compute_g(Omega, g);
}

// Pose + velocity twist.
void Joint::kinematics(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta) const
{
    assert(q.size() == dof);
    assert(qd.size() == dof);

    if(is_euclidean_) // S = Phi
    {
        const Vector6d Omega = xi_star + Phi*q;
        euclidean_g(Omega, g);
        eta.noalias() = Phi*qd;
        return;
    }

    Vector6d Omega;
    Vector6d Omegad;
    twist(q, qd, Omega, Omegad);

    Matrix6d T;
    compute_gT(Omega, g, T); // computes theta, ad_power, f, g, T together

    eta.noalias() = T*Omegad; // eta = S*qd
}

// Pose + velocity twist + acceleration bias
void Joint::kinematics(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad_bias) const
{
    assert(q.size() == dof);
    assert(qd.size() == dof);

    if(is_euclidean_) // S = Phi, Sd = 0
    {
        const Vector6d Omega = xi_star + Phi*q;
        euclidean_g(Omega, g);
        eta.noalias() = Phi*qd;
        etad_bias.setZero();
        return;
    }

    Vector6d Omega;
    Vector6d Omegad;
    Vector6d Omegadd_bias;
    twist_bias(q, qd, Omega, Omegad, Omegadd_bias);

    Matrix6d T;
    Matrix6d Td;
    compute_gTTd(Omega, Omegad, g, T, Td);

    eta.noalias() = T*Omegad;
    etad_bias.noalias() = T*Omegadd_bias;
    etad_bias.noalias() += Td*Omegad;
}

// Pose + velocity twist + acceleration twist
void Joint::kinematics(const VectorXd& q, const VectorXd& qd,
                            const VectorXd& qdd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad) const
{
    assert(q.size() == dof);
    assert(qd.size() == dof);
    assert(qdd.size() == dof);

    if(is_euclidean_) // S = Phi, Sd = 0
    {
        const Vector6d Omega = xi_star + Phi*q;
        euclidean_g(Omega, g);
        eta.noalias() = Phi*qd;
        etad.noalias() = Phi*qdd;
        return;
    }

    Vector6d Omega;
    Vector6d Omegad;
    Vector6d Omegadd;
    twist(q, qd, qdd, Omega, Omegad, Omegadd);

    Matrix6d T;
    Matrix6d Td;
    compute_gTTd(Omega, Omegad, g, T, Td); // computes theta, theta_d, ad_power, ad_power_d, f, df_dtheta, g, T, Td together

    eta.noalias() = T*Omegad; // eta = S*qd
    etad.noalias() = T*Omegadd;
    etad.noalias() += Td*Omegad; // etad = S*qdd+Sd*qd
}

// Same as above, plus S
void Joint::kinematics_subspace(const VectorXd& q, Matrix4d& g,
                              Matrix6Xd& Z, Matrix6Xd& S) const
{
    assert(q.size() == dof);
    Vector6d Omega;
    Matrix6d T;
    twist_with_jacobians(q, Omega, Z);
    compute_gT(Omega, g, T);
    S.noalias() = T * Z;
}

void Joint::kinematics(const VectorXd& q, Matrix4d& g,
                       Vector6d& Omega, Vector6d& xi1, Vector6d& xi2) const
{
    assert(q.size() == dof);
    twist(q, Omega, xi1, xi2);
    if(is_euclidean_)
        euclidean_g(Omega, g);
    else
        compute_g(Omega, g);
}

void Joint::subspace(const Vector6d& Omega, const Vector6d& xi1, const Vector6d& xi2,
                     Matrix6Xd& Z, Matrix6Xd& S) const
{
    if(is_rigid)
    {
        Z = Phi;
        if(is_euclidean_) // T*Phi = Phi
        {
            S = Phi;
            return;
        }
    }
    else if(zanna_order == 2)
    {
        Z.noalias() = Delta_X*Phi_Z;
    }
    else
    {
        const Matrix6d ad_xi1 = adjoint_se3(xi1);
        const Matrix6d ad_xi2 = adjoint_se3(xi2);
        Z.noalias() = half_Delta_X*Phi_Z1;
        Z.noalias() -= zanna_coeff*ad_xi2*Phi_Z1;
        Z.noalias() += half_Delta_X*Phi_Z2;
        Z.noalias() += zanna_coeff*ad_xi1*Phi_Z2;
    }
    Matrix6d T;
    compute_T(Omega, T);
    S.noalias() = T * Z;
}

void Joint::kinematics_subspace(const VectorXd& q, const VectorXd& qd,
                            const VectorXd& qdd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad,
                            Matrix6Xd& Z, Matrix6Xd& S) const
{
    assert(q.size() == dof);
    assert(qd.size() == dof);
    assert(qdd.size() == dof);

    if(is_euclidean_) // S = Z = Phi, Sd = 0
    {
        const Vector6d Omega = xi_star + Phi*q;
        euclidean_g(Omega, g);
        Z = Phi;
        S = Phi;
        eta.noalias() = Phi*qd;
        etad.noalias() = Phi*qdd;
        return;
    }

    Vector6d Omega;
    Vector6d Omegad;
    Vector6d Omegadd;
    twist_with_jacobian(q, qd, qdd, Omega, Omegad, Omegadd, Z);

    Matrix6d T;
    Matrix6d Td;
    compute_gTTd(Omega, Omegad, g, T, Td); // computes theta, theta_d, ad_power, ad_power_d, f, df_dtheta, g, T, Td together

    S.noalias() = T*Z;

    if(dof <= DOF)
        eta.noalias() = S*qd;
    else
        eta.noalias() = T*Omegad;
    etad.noalias() = T*Omegadd;
    etad.noalias() += Td*Omegad;
}

// Pose + velocity twist + acceleration bias + S
void Joint::kinematics_subspace(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad_bias,
                            Matrix6Xd& Z, Matrix6Xd& S) const
{
    assert(q.size() == dof);
    assert(qd.size() == dof);

    if(is_euclidean_) // S = Z = Phi, Sd = 0
    {
        const Vector6d Omega = xi_star + Phi*q;
        euclidean_g(Omega, g);
        Z = Phi;
        S = Phi;
        eta.noalias() = Phi*qd;
        etad_bias.setZero();
        return;
    }

    Vector6d Omega;
    Vector6d Omegad;
    Vector6d Omegadd_bias;
    twist_bias_with_jacobian(q, qd, Omega, Omegad, Omegadd_bias, Z);

    Matrix6d T;
    Matrix6d Td;
    compute_gTTd(Omega, Omegad, g, T, Td);

    S.noalias() = T*Z;
    if(dof <= DOF)
        eta.noalias() = S*qd;
    else
        eta.noalias() = T*Omegad;
    etad_bias.noalias() = T*Omegadd_bias;
    etad_bias.noalias() += Td*Omegad;
}

// ===== kinematics_jacobians ===== //

// Pose + joint motion subspace (S = T*Z; Z = Phi for rigid joints, handled
// inside twist_with_jacobians).
void Joint::kinematics_jacobians(const VectorXd& q,
                          Matrix4d& g, Matrix6Xd& Z, Matrix6Xd& S) const
{
    Vector6d Omega;
    Matrix6d T;
    Matrix6d ad_power[5];
    Vector4d f;
    double theta;
    Matrix6d T_theta_coeff;
    kinematics_jacobians(q, g, Z, S, Omega, T, ad_power, f, theta, T_theta_coeff);
}

void Joint::kinematics_jacobians(const VectorXd& q,
                          Matrix4d& g, Matrix6Xd& Z, Matrix6Xd& S,
                          Vector6d& Omega, Matrix6d& T, Matrix6d ad_power[5],
                          Vector4d& f, double& theta,
                          Matrix6d& T_theta_coeff) const
{
    assert(q.size() == dof);

    if(is_euclidean_) // S = Z = Phi
    {
        Omega.noalias() = xi_star + Phi*q;
        euclidean_g(Omega, g);
        Z = Phi;
        S = Phi;
        return;
    }

    twist_with_jacobians(q, Omega, Z);

    compute_gT_cache(Omega, g, T, ad_power, f, theta, T_theta_coeff);

    S.noalias() = T*Z;
}

// Pose + eta + S + deta_dq
void Joint::kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                          Matrix4d& g, Vector6d& eta,
                          Matrix6Xd& Z, Matrix6Xd& Zd,
                          Matrix6Xd& S, Matrix6Xd& deta_dq) const
{
    Vector6d Omega;
    Matrix6d T;
    Matrix6d ad_power[5];
    Vector4d f;
    double theta;
    Matrix6d T_theta_coeff;
    kinematics_jacobians(q, qd, g, eta, Z, Zd, S, deta_dq,
                        Omega, T, ad_power, f, theta, T_theta_coeff);
}

void Joint::kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                          Matrix4d& g, Vector6d& eta,
                          Matrix6Xd& Z, Matrix6Xd& Zd,
                          Matrix6Xd& S, Matrix6Xd& deta_dq,
                          Vector6d& Omega, Matrix6d& T, Matrix6d ad_power[5],
                          Vector4d& f, double& theta,
                          Matrix6d& T_theta_coeff) const
{
    assert(q.size() == dof);
    assert(qd.size() == dof);

    if(is_euclidean_) // S = Z = Phi, eta independent of q
    {
        Omega.noalias() = xi_star + Phi*q;
        euclidean_g(Omega, g);
        Z = Phi;
        S = Phi;
        Zd.setZero();
        deta_dq.setZero();
        eta.noalias() = Phi*qd;
        return;
    }

    Vector6d Omegad;
    twist_with_jacobians(q, qd, Omega, Omegad, Z, Zd);

    Matrix6d deta_dOmega;
    compute_gT_jac(Omega, Omegad, g, T, ad_power, f, theta, T_theta_coeff, deta_dOmega);

    S.noalias() = T*Z;

    if(dof <= DOF)
        eta.noalias() = S*qd;
    else
        eta.noalias() = T*Omegad;

    if(zanna_order == 4)
        deta_dq.noalias() = T*Zd;
    else
        deta_dq.setZero();
    deta_dq.noalias() += deta_dOmega*Z;
}

// Pose + eta + acceleration bias + S + Sd + bias Jacobians.
void Joint::kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                          Matrix4d& g, Vector6d& eta, Vector6d& etad_bias,
                          Matrix6Xd& Z, Matrix6Xd& Zd,
                          Matrix6Xd& S, Matrix6Xd& Sd,
                          Matrix6Xd& deta_dq, Matrix6Xd& detad_bias_dq) const
{
    Vector6d Omega;
    Matrix6d T;
    Matrix6d ad_power[5];
    Vector4d f;
    double theta;
    Matrix6d T_theta_coeff;
    kinematics_jacobians(q, qd, g, eta, etad_bias, Z, Zd, S, Sd,
                        deta_dq, detad_bias_dq,
                        Omega, T, ad_power, f, theta, T_theta_coeff);
}

void Joint::kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                          Matrix4d& g, Vector6d& eta, Vector6d& etad_bias,
                          Matrix6Xd& Z, Matrix6Xd& Zd,
                          Matrix6Xd& S, Matrix6Xd& Sd,
                          Matrix6Xd& deta_dq, Matrix6Xd& detad_bias_dq,
                          Vector6d& Omega, Matrix6d& T, Matrix6d ad_power[5],
                          Vector4d& f, double& theta,
                          Matrix6d& T_theta_coeff) const
{
    assert(q.size() == dof);
    assert(qd.size() == dof);

    if(is_euclidean_) // S = Z = Phi, Sd = 0, eta/etad_bias independent of q
    {
        Omega.noalias() = xi_star + Phi*q;
        euclidean_g(Omega, g);
        Z = Phi;
        S = Phi;
        Zd.setZero();
        Sd.setZero();
        deta_dq.setZero();
        detad_bias_dq.setZero();
        eta.noalias() = Phi*qd;
        etad_bias.setZero();
        return;
    }

    Vector6d Omegad;
    twist_with_jacobians(q, qd, Omega, Omegad, Z, Zd);

    Vector6d Omegadd_bias;
    if(zanna_order == 4)
    {
        const Vector6d xi1d = Phi_Z1*qd;
        const Vector6d xi2d = Phi_Z2*qd;
        Omegadd_bias.noalias() = 2.0*zanna_coeff*adjoint_se3(xi1d)*xi2d;
    }
    else
    {
        Omegadd_bias.setZero();
    }

    Matrix6d Td, deta_dOmega, detad_dOmega, detad_dOmegad;
    compute_gTTd_jac(Omega, Omegad, Omegadd_bias, g, T, Td, ad_power, f, theta, T_theta_coeff,
                     deta_dOmega, detad_dOmega, detad_dOmegad);

    S.noalias() = T*Z;
    Sd.noalias() = Td*Z;

    if(zanna_order == 4)
    {
        Sd.noalias() += T*Zd;
        deta_dq.noalias() = T*Zd;
    }
    else
    {
        deta_dq.setZero();
    }

    if(dof <= DOF)
    {
        eta.noalias() = S*qd;
        etad_bias.noalias() = Sd*qd;
    }
    else
    {
        eta.noalias() = T*Omegad;
        etad_bias.noalias() = T*Omegadd_bias;
        etad_bias.noalias() += Td*Omegad;
    }

    deta_dq.noalias() += deta_dOmega*Z;
    detad_bias_dq.noalias() = detad_dOmega*Z;
    if(zanna_order == 4)
        detad_bias_dq.noalias() += detad_dOmegad*Zd;
}

// deta_dqd = detad_dqdd = S, detad_dqd = Sd+deta_dq.
void Joint::kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                          const VectorXd& qdd,
                          Matrix4d& g, Vector6d& eta, Vector6d& etad,
                          Matrix6Xd& Z, Matrix6Xd& Zd, Matrix6Xd& Zdd,
                          Matrix6Xd& S, Matrix6Xd& Sd,
                          Matrix6Xd& deta_dq, Matrix6Xd& detad_dq) const
{
    Vector6d Omega;
    Matrix6d T;
    Matrix6d ad_power[5];
    Vector4d f;
    double theta;
    Matrix6d T_theta_coeff;
    kinematics_jacobians(q, qd, qdd, g, eta, etad, Z, Zd, Zdd,
                        S, Sd, deta_dq, detad_dq,
                        Omega, T, ad_power, f, theta, T_theta_coeff);
}

void Joint::kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                          const VectorXd& qdd,
                          Matrix4d& g, Vector6d& eta, Vector6d& etad,
                          Matrix6Xd& Z, Matrix6Xd& Zd, Matrix6Xd& Zdd,
                          Matrix6Xd& S, Matrix6Xd& Sd,
                          Matrix6Xd& deta_dq, Matrix6Xd& detad_dq,
                          Vector6d& Omega, Matrix6d& T, Matrix6d ad_power[5],
                          Vector4d& f, double& theta,
                          Matrix6d& T_theta_coeff) const
{
    assert(q.size() == dof);
    assert(qd.size() == dof);
    assert(qdd.size() == dof);

    if(is_euclidean_) // S = Z = Phi, Sd = 0, eta/etad independent of q
    {
        Omega.noalias() = xi_star + Phi*q;
        euclidean_g(Omega, g);
        Z = Phi;
        S = Phi;
        Zd.setZero();
        Zdd.setZero();
        Sd.setZero();
        deta_dq.setZero();
        detad_dq.setZero();
        eta.noalias() = Phi*qd;
        etad.noalias() = Phi*qdd;
        return;
    }

    Vector6d Omegad;
    Vector6d Omegadd; // total d(Omegad)/dt = Z*qdd + Zd*qd
    twist_with_jacobians(q, qd, qdd, Omega, Omegad, Omegadd, Z, Zd, Zdd);

    Matrix6d Td, deta_dOmega, detad_dOmega, detad_dOmegad;
    compute_gTTd_jac(Omega, Omegad, Omegadd, g, T, Td, ad_power, f, theta, T_theta_coeff,
                     deta_dOmega, detad_dOmega, detad_dOmegad);

    S.noalias() = T*Z;
    Sd.noalias() = Td*Z;

    if(zanna_order == 4)
    {
        Sd.noalias() += T*Zd;
        deta_dq.noalias() = T*Zd;
        detad_dq.noalias() = T*Zdd;
    }
    else
    {
        deta_dq.setZero();
        detad_dq.setZero();
    }

    if(dof <= DOF)
    {
        eta.noalias() = S*qd;
        etad.noalias() = S*qdd;
        etad.noalias() += Sd*qd;
    }
    else
    {
        eta.noalias() = T*Omegad;
        etad.noalias() = T*Omegadd;
        etad.noalias() += Td*Omegad;
    }

    deta_dq.noalias() += deta_dOmega*Z;
    detad_dq.noalias() += detad_dOmega*Z;
    if(zanna_order == 4)
        detad_dq.noalias() += detad_dOmegad*Zd;
}

// d(S^T * F_C)/dq, for backward force pass
void Joint::generalized_force_jacobian(const Vector6d& F_C,
                    const Vector6d& Omega, const Matrix6d& T,
                    const Matrix6d ad_power[5], const Vector4d& f,
                    double theta, const Matrix6d& T_theta_coeff,
                    const Matrix6Xd& Z,
                    MatrixXd& dSTFC_dq,
                    Matrix6Xd& scratch) const
{
    assert(dSTFC_dq.rows() == dof);
    assert(dSTFC_dq.cols() == dof);
    assert(scratch.rows() == 6 && scratch.cols() >= dof);

    if(is_euclidean_) // S = Phi is constant
    {
        dSTFC_dq.setZero();
        return;
    }

    auto BZ = scratch.leftCols(dof); // (6 x dof) view, reused below

    Matrix6d B;
    B.setZero();
    for(int r = 1; r <= 4; r++)
    {
        for(int u = 1; u <= r; u++)
        {
            const Vector6d inner = ad_power[r - u].transpose()*F_C;
            B.noalias() -= f(r - 1)*ad_power[u - 1].transpose()*coadjointbar_se3(inner);
        }
    }

    if(theta > THETA_THRESHOLD)
    {
        const Vector6d v2 = T_theta_coeff.transpose()*F_C;

        Vector6d Omega_Itheta = Omega;
        Omega_Itheta.tail<3>().setZero(); // I_theta*Omega, without ever forming I_theta

        B.noalias() += ((1.0/theta)*v2)*Omega_Itheta.transpose();
    }

    // Z^T*(B*Z) -- grouped so the dynamic-size intermediate is (6 x dof), i.e.
    // BZ's own shape, instead of (dof x 6) from the other grouping; chaining
    // Z.transpose()*B*Z directly would materialize a hidden heap temporary
    // for whichever intermediate Eigen picks.
    BZ.noalias() = B*Z;
    dSTFC_dq.noalias() = Z.transpose()*BZ;

    // Only zanna_order 4 has a nonzero d^2(Omega)/dq^2
    if(zanna_order == 4)
    {
        const Vector6d v1 = T.transpose()*F_C;
        const Matrix6d CBv1 = coadjointbar_se3(v1);
        BZ.noalias() = CBv1*Phi_Z2;
        dSTFC_dq.noalias() += (zanna_coeff*Phi_Z1.transpose())*BZ;
        BZ.noalias() = CBv1*Phi_Z1;
        dSTFC_dq.noalias() -= (zanna_coeff*Phi_Z2.transpose())*BZ;
    }
}

} // namespace sorosimpp
