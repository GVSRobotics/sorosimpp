#include "sorosimpp/math/LieBrary.hpp"

#include <cassert>

using namespace std;
using namespace Eigen;

namespace sorosimpp {

Vector4d to_homogeneous(const Vector3d& v)
{
    // Direct constructor is faster than comma initialization
    return Vector4d(v.x(), v.y(), v.z(), 1.0);
}

Matrix4d inverse_SE3(const Matrix4d& SE3_m)
{
    Matrix4d inv_m = Matrix4d::Identity();
    
    // Extract Rotation, transpose, and assign directly to the block
    inv_m.topLeftCorner<3, 3>() = SE3_m.topLeftCorner<3, 3>().transpose();
    
    // Compute translation directly into the target block. 
    // Using .noalias() avoids temporary creation during the matrix-vector multiplication.
    inv_m.topRightCorner<3, 1>().noalias() = -inv_m.topLeftCorner<3, 3>() * SE3_m.topRightCorner<3, 1>();
    
    return inv_m;
}

Matrix3d skew(const Vector3d& v)
{
    // Direct assignment bypasses the internal iterator used by the comma initializer.
    // It sacrifices a tiny bit of readability for raw speed.
    Matrix3d v_tilde;
    v_tilde(0,0) = 0.0;    v_tilde(0,1) = -v.z(); v_tilde(0,2) = v.y();
    v_tilde(1,0) = v.z();  v_tilde(1,1) = 0.0;    v_tilde(1,2) = -v.x();
    v_tilde(2,0) = -v.y(); v_tilde(2,1) = v.x();  v_tilde(2,2) = 0.0;
    return v_tilde;
}

Matrix4d hat(const Vector6d& v)
{
    // Matrix4d::Zero() allows us to skip assigning the bottom row
    Matrix4d v_hat = Matrix4d::Zero();
    
    // .head<3>() and .tail<3>() resolve dimensions at compile-time, 
    // whereas .segment(0, 3) resolves at runtime.
    v_hat.topLeftCorner<3, 3>() = skew(v.head<3>());
    v_hat.topRightCorner<3, 1>() = v.tail<3>();
    
    return v_hat;
}

Vector6d vee(const Matrix4d& g)
{
    Vector6d vec;
    
    // Direct assignment bypasses comma-initializer iterators and avoids 
    // block expression evaluation overhead. 
    vec(0) = g(2, 1); // w_x
    vec(1) = g(0, 2); // w_y
    vec(2) = g(1, 0); // w_z
    vec(3) = g(0, 3); // v_x
    vec(4) = g(1, 3); // v_y
    vec(5) = g(2, 3); // v_z

    return vec;
}

Matrix6d Adjoint_SE3(const Matrix4d& SE3_m)
{
    Matrix6d Ad_m = Matrix6d::Zero();
    
    // Cache the rotation block to avoid calling topLeftCorner multiple times
    Matrix3d R = SE3_m.topLeftCorner<3, 3>();
    Vector3d r = SE3_m.topRightCorner<3, 1>();

    Ad_m.topLeftCorner<3, 3>() = R;
    Ad_m.bottomRightCorner<3, 3>() = R;
    
    // .noalias() prevents a temporary 3x3 allocation here
    Ad_m.bottomLeftCorner<3, 3>().noalias() = skew(r) * R;
    
    return Ad_m;
}

Matrix6d co_Adjoint_SE3(const Matrix4d& SE3_m)
{
    // Initialize to zero to automatically handle the bottom-left 3x3 zero block
    Matrix6d co_Ad_m = Matrix6d::Zero();
    
    // Cache the rotation block and translation vector to avoid multiple evaluations
    Matrix3d R = SE3_m.topLeftCorner<3, 3>();
    Vector3d r = SE3_m.topRightCorner<3, 1>();

    // Assign rotation matrices to the main diagonal blocks
    co_Ad_m.topLeftCorner<3, 3>() = R;
    co_Ad_m.bottomRightCorner<3, 3>() = R;
    
    // Compute the off-diagonal term directly into the top-right block
    // .noalias() strictly prevents a temporary 3x3 allocation during the multiplication
    co_Ad_m.topRightCorner<3, 3>().noalias() = skew(r) * R;
    
    return co_Ad_m;
}

Matrix6d adjoint_se3(const Vector6d& v)
{
    Matrix6d ad_v = Matrix6d::Zero();
    
    // Use compile-time sub-vectors
    Matrix3d tilde_angular = skew(v.head<3>());

    ad_v.topLeftCorner<3, 3>() = tilde_angular;
    ad_v.bottomRightCorner<3, 3>() = tilde_angular;
    ad_v.bottomLeftCorner<3, 3>() = skew(v.tail<3>());
    
    return ad_v;
}

Matrix6d coadjoint_se3(const Vector6d& v)
{
    Matrix6d coad_v = Matrix6d::Zero();
    
    Matrix3d tilde_angular = skew(v.head<3>());

    coad_v.topLeftCorner<3, 3>() = tilde_angular;
    coad_v.bottomRightCorner<3, 3>() = tilde_angular;
    coad_v.topRightCorner<3, 3>() = skew(v.tail<3>());
    
    return coad_v;
}

Matrix6d coadjointbar_se3(const Vector6d& v)
{
    // Initialize to zero to automatically handle the bottom-right 3x3 zero block
    Matrix6d coadbar_v = Matrix6d::Zero();
    
    // Evaluate the tilde operators for angular and linear components once
    Matrix3d tilde_w = skew(v.head<3>());
    Matrix3d tilde_v = skew(v.tail<3>());

    // Assign blocks with the negative sign according to Appendix A, IJRR 2025
    coadbar_v.topLeftCorner<3, 3>() = -tilde_w;
    coadbar_v.topRightCorner<3, 3>() = -tilde_v;
    coadbar_v.bottomLeftCorner<3, 3>() = -tilde_v;
    
    return coadbar_v;
}

void exp_SE3(const Vector6d& v, Matrix4d& g)
{
    // Use compile-time head sizing for norm calculation
    double theta = v.head<3>().norm();
    Matrix4d v_hat = hat(v);

    // .noalias() skips hidden temporary matrix allocation
    Matrix4d v2_hat;
    v2_hat.noalias() = v_hat * v_hat;

    Matrix4d v3_hat;
    v3_hat.noalias() = v2_hat * v_hat;

    // Small-theta limit: 3rd-order (one order below tangent_SE3's 4th-order
    // branch). Error ~theta^4/24 (~4e-10 at THETA_THRESHOLD) -- accepted,
    // under the 1e-9 baseline tolerance. Deliberately the same plain
    // constant-coefficient truncation as exp_tangent_dot_SE3/tangent_series's
    // small-theta branches (not the "improved" theta_p2/24-corrected one) --
    // the derivative functions use this exp_SE3 and the Joint kinematics use
    // exp_tangent_dot_SE3, so both must truncate the same way.
    if(theta <= THETA_THRESHOLD)
    {
        g = Matrix4d::Identity() + v_hat + 0.5 * v2_hat + ONE_6TH * v3_hat;
        return;
    }

    double theta_p2 = theta * theta;
    double theta_p3 = theta_p2 * theta;

    // Using std::cos and std::sin strictly matches precision
    g = Matrix4d::Identity() + v_hat +
        ((1.0 - std::cos(theta)) / theta_p2) * v2_hat +
        ((theta - std::sin(theta)) / theta_p3) * v3_hat;
}

Matrix4d exp_SE3(const Vector6d& v)
{
    Matrix4d g;
    exp_SE3(v, g);
    return g;
}

Vector6d log_SE3(const Matrix4d& g)
{
    double tr = g.trace();
    double arg = 0.5 * tr - 1.0;
    arg = (arg > 1.0) ? 1.0 : ((arg < -1.0) ? -1.0 : arg);
    
    double theta = std::acos(arg);

    Matrix4d g_p2;
    g_p2.noalias() = g * g;

    Matrix4d g_p3;
    g_p3.noalias() = g_p2 * g;

    if (theta < THETA_THRESHOLD)
    {
        // Cubic logarithm series about the identity for theta tending to zero.
        Matrix4d log_g = (-11.0 / 6.0) * Matrix4d::Identity()
                       + 3.0 * g
                       - 1.5 * g_p2
                       + (1.0 / 3.0) * g_p3;
        return vee(log_g);
    }
    else
    {
        double cos_theta = std::cos(theta);
        double sin_theta = std::sin(theta);
        
        double cos2theta = 2.0 * cos_theta * cos_theta - 1.0;
        double sin2theta = 2.0 * sin_theta * cos_theta;

        double common_term = 1.0 / (2.0 * (1.0 - cos_theta) * sin_theta);

        double term0 = theta * cos2theta - sin_theta;
        double term1 = theta * cos_theta + 2.0 * theta * cos2theta - sin_theta - sin2theta;
        double term2 = 2.0 * theta * cos_theta + theta * cos2theta - sin_theta - sin2theta;
        double term3 = theta * cos_theta - sin_theta;

        Matrix4d log_g = common_term * (term0 * Matrix4d::Identity() 
                                        - term1 * g 
                                        + term2 * g_p2 
                                        - term3 * g_p3);

        return vee(log_g);
    }
}

Matrix6d tangent_SE3(const Vector6d& v)
{
    double theta = v.head<3>().norm();
    Matrix6d adjoint_v = adjoint_se3(v);

    Matrix6d adjoint_v_p2;
    adjoint_v_p2.noalias() = adjoint_v * adjoint_v;
    
    Matrix6d adjoint_v_p3;
    adjoint_v_p3.noalias() = adjoint_v_p2 * adjoint_v;
    
    Matrix6d adjoint_v_p4;
    adjoint_v_p4.noalias() = adjoint_v_p3 * adjoint_v; 

    if(theta <= THETA_THRESHOLD)
        return Matrix6d::Identity() + 0.5 * adjoint_v + 
               ONE_6TH * adjoint_v_p2 + 
               ONE_24TH * adjoint_v_p3 + 
               ONE_120TH * adjoint_v_p4;
    else
    {
        double cos_theta = std::cos(theta);
        double sin_theta = std::sin(theta);
        
        double theta_p2 = theta * theta;
        double theta_p3 = theta_p2 * theta;
        double theta_p4 = theta_p3 * theta;
        double theta_p5 = theta_p4 * theta;

        double theta_sin_theta = theta * sin_theta;
        double theta_cos_theta = theta * cos_theta;

        return Matrix6d::Identity() 
               + ((4.0 - 4.0 * cos_theta - theta_sin_theta) / (2.0 * theta_p2)) * adjoint_v
               + ((4.0 * theta - 5.0 * sin_theta + theta_cos_theta) / (2.0 * theta_p3)) * adjoint_v_p2
               + ((2.0 - 2.0 * cos_theta - theta_sin_theta) / (2.0 * theta_p4)) * adjoint_v_p3
               + ((2.0 * theta - 3.0 * sin_theta + theta_cos_theta) / (2.0 * theta_p5)) * adjoint_v_p4;
    }
}

Matrix6d tangent_dot_SE3(const Vector6d& v, const Vector6d& v_dot)
{
    assert((v.size() == 6) && (v_dot.size() == 6));

    Vector3d angular_v = v.head<3>();
    double theta = angular_v.norm();

    Matrix6d ad_v = adjoint_se3(v);
    Matrix6d ad_v_dot = adjoint_se3(v_dot);

    Matrix6d ad_v_p2;
    ad_v_p2.noalias() = ad_v * ad_v;
    
    Matrix6d ad_v_p3;
    ad_v_p3.noalias() = ad_v_p2 * ad_v;
    
    Matrix6d ad_v_p4;
    ad_v_p4.noalias() = ad_v_p3 * ad_v;

    Matrix6d ad_v_p2_dot;
    ad_v_p2_dot.noalias() = ad_v_dot * ad_v + ad_v * ad_v_dot;
    
    Matrix6d ad_v_p3_dot;
    ad_v_p3_dot.noalias() = ad_v_p2_dot * ad_v + ad_v_p2 * ad_v_dot;
    
    Matrix6d ad_v_p4_dot;
    ad_v_p4_dot.noalias() = ad_v_p3_dot * ad_v + ad_v_p3 * ad_v_dot;

    if(theta <= THETA_THRESHOLD)
        return 0.5 * ad_v_dot + ONE_6TH * ad_v_p2_dot + 
               ONE_24TH * ad_v_p3_dot + ONE_120TH * ad_v_p4_dot;
    else
    {
        double theta_dot = v_dot.head<3>().dot(angular_v) / theta;

        double theta_p2 = theta * theta;
        double cos_theta = std::cos(theta);
        double sin_theta = std::sin(theta);
        double theta_sin_theta = theta * sin_theta;
        double theta_cos_theta = theta * cos_theta;

        double term1 = (-8.0 + (8.0 - theta_p2) * cos_theta + 5.0 * theta_sin_theta);
        double term2 = (4.0 - 4.0 * cos_theta - theta_sin_theta);
        double term3 = (-8.0 * theta + (15.0 - theta_p2) * sin_theta - 7.0 * theta_cos_theta);
        double term4 = (4.0 * theta - 5.0 * sin_theta + theta_cos_theta);
        double term5 = (2.0 - 2.0 * cos_theta - theta_sin_theta);
        double term6 = (2.0 * theta - 3.0 * sin_theta + theta_cos_theta);

        double inv_theta_p2 = 0.5 / theta_p2;
        double inv_theta_p3 = inv_theta_p2 / theta;
        double inv_theta_p4 = inv_theta_p3 / theta;
        double inv_theta_p5 = inv_theta_p4 / theta;
        double inv_theta_p6 = inv_theta_p5 / theta;

        return theta_dot * inv_theta_p3 * term1 * ad_v       + inv_theta_p2 * term2 * ad_v_dot
               + theta_dot * inv_theta_p4 * term3 * ad_v_p2    + inv_theta_p3 * term4 * ad_v_p2_dot
               + theta_dot * inv_theta_p5 * term1 * ad_v_p3    + inv_theta_p4 * term5 * ad_v_p3_dot
               + theta_dot * inv_theta_p6 * term3 * ad_v_p4    + inv_theta_p5 * term6 * ad_v_p4_dot;
    }
}

void exp_tangent_SE3(const Vector6d& v, Matrix4d& g, Matrix6d& T)
{
    Vector3d angular_v = v.head<3>();
    double theta = angular_v.norm();

    Matrix4d v_hat = hat(v);
    Matrix6d ad_v = adjoint_se3(v);

    Matrix4d v2_hat;
    v2_hat.noalias() = v_hat * v_hat;
    
    Matrix4d v3_hat;
    v3_hat.noalias() = v2_hat * v_hat;
    
    Matrix6d ad_v_p2;
    ad_v_p2.noalias() = ad_v * ad_v;
    
    Matrix6d ad_v_p3;
    ad_v_p3.noalias() = ad_v_p2 * ad_v;
    
    Matrix6d ad_v_p4;
    ad_v_p4.noalias() = ad_v_p3 * ad_v;

    // g: same 3rd-order limit as exp_SE3 -- see its comment.
    if(theta <= THETA_THRESHOLD)
    {
        g = Matrix4d::Identity() + v_hat + 0.5 * v2_hat + ONE_6TH * v3_hat;
        T = Matrix6d::Identity() + 0.5 * ad_v + ONE_6TH * ad_v_p2 + ONE_24TH * ad_v_p3 + ONE_120TH * ad_v_p4;
    }
    else
    {
        double cos_theta = std::cos(theta);
        double sin_theta = std::sin(theta);

        double theta_p2 = theta * theta;
        double theta_p3 = theta_p2 * theta;
        double theta_p4 = theta_p3 * theta;
        double theta_p5 = theta_p4 * theta;

        double theta_sin_theta = theta * sin_theta;
        double theta_cos_theta = theta * cos_theta;

        double term2 = (4.0 - 4.0 * cos_theta - theta_sin_theta);
        double term4 = (4.0 * theta - 5.0 * sin_theta + theta_cos_theta);
        double term5 = (2.0 - 2.0 * cos_theta - theta_sin_theta);
        double term6 = (2.0 * theta - 3.0 * sin_theta + theta_cos_theta);

        g = Matrix4d::Identity() + v_hat + 
            ((1.0 - cos_theta) / theta_p2) * v2_hat + 
            ((theta - sin_theta) / theta_p3) * v3_hat;

        T = Matrix6d::Identity() 
            + (term2 / (2.0 * theta_p2)) * ad_v
            + (term4 / (2.0 * theta_p3)) * ad_v_p2
            + (term5 / (2.0 * theta_p4)) * ad_v_p3
            + (term6 / (2.0 * theta_p5)) * ad_v_p4;
    }
}

void exp_tangent_dot_SE3(const Vector6d& v, const Vector6d& v_dot, 
                   Matrix4d& g, Matrix6d& T, Matrix6d& Tdot)
{
    Vector3d angular_v = v.head<3>();
    double theta = angular_v.norm();

    Matrix4d v_hat = hat(v);
    Matrix6d ad_v = adjoint_se3(v);
    Matrix6d ad_v_dot = adjoint_se3(v_dot);

    Matrix4d v2_hat;
    v2_hat.noalias() = v_hat * v_hat;
    
    Matrix4d v3_hat;
    v3_hat.noalias() = v2_hat * v_hat;
    
    Matrix6d ad_v_p2;
    ad_v_p2.noalias() = ad_v * ad_v;
    
    Matrix6d ad_v_p3;
    ad_v_p3.noalias() = ad_v_p2 * ad_v;
    
    Matrix6d ad_v_p4;
    ad_v_p4.noalias() = ad_v_p3 * ad_v;

    Matrix6d ad_v_p2_dot;
    ad_v_p2_dot.noalias() = ad_v_dot * ad_v + ad_v * ad_v_dot;
    
    Matrix6d ad_v_p3_dot;
    ad_v_p3_dot.noalias() = ad_v_p2_dot * ad_v + ad_v_p2 * ad_v_dot;
    
    Matrix6d ad_v_p4_dot;
    ad_v_p4_dot.noalias() = ad_v_p3_dot * ad_v + ad_v_p3 * ad_v_dot;

    // g: same 3rd-order limit as exp_SE3 -- see its comment.
    if(theta <= THETA_THRESHOLD)
    {
        g = Matrix4d::Identity() + v_hat + 0.5 * v2_hat + ONE_6TH * v3_hat;
        T = Matrix6d::Identity() + 0.5 * ad_v + ONE_6TH * ad_v_p2 + ONE_24TH * ad_v_p3 + ONE_120TH * ad_v_p4;
        Tdot = 0.5 * ad_v_dot + ONE_6TH * ad_v_p2_dot + ONE_24TH * ad_v_p3_dot + ONE_120TH * ad_v_p4_dot;
    }
    else
    {
        double theta_dot = v_dot.head<3>().dot(angular_v) / theta;

        double cos_theta = std::cos(theta);
        double sin_theta = std::sin(theta);

        double theta_p2 = theta * theta;
        double theta_p3 = theta_p2 * theta;
        double theta_p4 = theta_p3 * theta;
        double theta_p5 = theta_p4 * theta;
        double theta_p6 = theta_p5 * theta;

        double theta_sin_theta = theta * sin_theta;
        double theta_cos_theta = theta * cos_theta;

        double term1 = (-8.0 + (8.0 - theta_p2) * cos_theta + 5.0 * theta_sin_theta);
        double term2 = (4.0 - 4.0 * cos_theta - theta_sin_theta);
        double term3 = (-8.0 * theta + (15.0 - theta_p2) * sin_theta - 7.0 * theta_cos_theta);
        double term4 = (4.0 * theta - 5.0 * sin_theta + theta_cos_theta);
        double term5 = (2.0 - 2.0 * cos_theta - theta_sin_theta);
        double term6 = (2.0 * theta - 3.0 * sin_theta + theta_cos_theta);

        g = Matrix4d::Identity() + v_hat + 
            ((1.0 - cos_theta) / theta_p2) * v2_hat + 
            ((theta - sin_theta) / theta_p3) * v3_hat;

        T = Matrix6d::Identity() 
            + (term2 / (2.0 * theta_p2)) * ad_v
            + (term4 / (2.0 * theta_p3)) * ad_v_p2
            + (term5 / (2.0 * theta_p4)) * ad_v_p3
            + (term6 / (2.0 * theta_p5)) * ad_v_p4;

        Tdot = theta_dot * (0.5 / theta_p3) * term1 * ad_v       + (0.5 / theta_p2) * term2 * ad_v_dot
             + theta_dot * (0.5 / theta_p4) * term3 * ad_v_p2      + (0.5 / theta_p3) * term4 * ad_v_p2_dot
             + theta_dot * (0.5 / theta_p5) * term1 * ad_v_p3      + (0.5 / theta_p4) * term5 * ad_v_p3_dot
             + theta_dot * (0.5 / theta_p6) * term3 * ad_v_p4      + (0.5 / theta_p5) * term6 * ad_v_p4_dot;
    }
}

void adjoint_product(const Vector6d& v, const Matrix6Xd& M, Ref<Matrix6Xd> result)
{
    const auto w = v.head<3>();
    const auto u = v.tail<3>();

    for (Index j = 0; j < M.cols(); ++j)
    {
        result.template topRows<3>().col(j) = w.cross(M.template topRows<3>().col(j));
        result.template bottomRows<3>().col(j) = u.cross(M.template topRows<3>().col(j))
                                                + w.cross(M.template bottomRows<3>().col(j));
    }
}

Matrix6Xd adjoint_product(const Vector6d& v, const Matrix6Xd& M)
{
    Matrix6Xd result(6, M.cols());
    adjoint_product(v, M, result);
    return result;
}

void coadjoint_product(const Vector6d& v, const Matrix6Xd& M, Ref<Matrix6Xd> result)
{
    // coadjoint_se3(v) = [tilde(w), tilde(u); 0, tilde(w)] (w: angular, u: linear).
    const auto w = v.head<3>();
    const auto u = v.tail<3>();

    for (Index j = 0; j < M.cols(); ++j)
    {
        result.template topRows<3>().col(j) = w.cross(M.template topRows<3>().col(j))
                                             + u.cross(M.template bottomRows<3>().col(j));
        result.template bottomRows<3>().col(j) = w.cross(M.template bottomRows<3>().col(j));
    }
}

Matrix6Xd coadjoint_product(const Vector6d& v, const Matrix6Xd& M)
{
    Matrix6Xd result(6, M.cols());
    coadjoint_product(v, M, result);
    return result;
}

void coadjointbar_product(const Vector6d& v, const Matrix6Xd& M, Ref<Matrix6Xd> result)
{
    // coadjointbar_se3(v) = [-tilde(w), -tilde(u); -tilde(u), 0] (w: angular, u: linear).
    const auto w = v.head<3>();
    const auto u = v.tail<3>();

    for (Index j = 0; j < M.cols(); ++j)
    {
        result.template topRows<3>().col(j) = -(w.cross(M.template topRows<3>().col(j))
                                                + u.cross(M.template bottomRows<3>().col(j)));
        result.template bottomRows<3>().col(j) = -u.cross(M.template topRows<3>().col(j));
    }
}

Matrix6Xd coadjointbar_product(const Vector6d& v, const Matrix6Xd& M)
{
    Matrix6Xd result(6, M.cols());
    coadjointbar_product(v, M, result);
    return result;
}

// ---------------------------------------------------------------------- //
// Analytical-derivative primitives (Mathew et al., IJRR 2026).
// See the doc comments in LieBrary.hpp for the derivations.
// ---------------------------------------------------------------------- //

void tangent_series(const Vector6d& Omega, TangentSeries& series)
{
    const double theta = Omega.head<3>().norm();
    series.theta = theta;
    series.small_theta = (theta <= THETA_THRESHOLD);

    series.ad[0].setIdentity();
    series.ad[1] = adjoint_se3(Omega);
    series.ad[2].noalias() = series.ad[1] * series.ad[1];
    series.ad[3].noalias() = series.ad[2] * series.ad[1];
    series.ad[4].noalias() = series.ad[3] * series.ad[1];

    // ad^0 always carries coefficient 1 and no theta dependence
    series.f[0]  = 1.0;
    series.fd[0] = 0.0;

    if(series.small_theta)
    {
        // Truncated series: constant coefficients => zero theta-derivative.
        series.f[1] = 0.5;
        series.f[2] = ONE_6TH;
        series.f[3] = ONE_24TH;
        series.f[4] = ONE_120TH;

        series.fd[1] = 0.0;
        series.fd[2] = 0.0;
        series.fd[3] = 0.0;
        series.fd[4] = 0.0;
    }
    else
    {
        const double cos_theta = std::cos(theta);
        const double sin_theta = std::sin(theta);

        const double theta_p2 = theta * theta;
        const double theta_p3 = theta_p2 * theta;
        const double theta_p4 = theta_p3 * theta;
        const double theta_p5 = theta_p4 * theta;
        const double theta_p6 = theta_p5 * theta;

        const double theta_sin_theta = theta * sin_theta;
        const double theta_cos_theta = theta * cos_theta;

        // term1/term3 are tangent_dot_SE3's term1/term3; term2/term4/term5/term6
        // are the numerators of T's coefficients there.
        const double term1 = (-8.0 + (8.0 - theta_p2) * cos_theta + 5.0 * theta_sin_theta);
        const double term2 = (4.0 - 4.0 * cos_theta - theta_sin_theta);
        const double term3 = (-8.0 * theta + (15.0 - theta_p2) * sin_theta - 7.0 * theta_cos_theta);
        const double term4 = (4.0 * theta - 5.0 * sin_theta + theta_cos_theta);
        const double term5 = (2.0 - 2.0 * cos_theta - theta_sin_theta);
        const double term6 = (2.0 * theta - 3.0 * sin_theta + theta_cos_theta);

        series.f[1] = term2 / (2.0 * theta_p2);
        series.f[2] = term4 / (2.0 * theta_p3);
        series.f[3] = term5 / (2.0 * theta_p4);
        series.f[4] = term6 / (2.0 * theta_p5);

        series.fd[1] = term1 / (2.0 * theta_p3);
        series.fd[2] = term3 / (2.0 * theta_p4);
        series.fd[3] = term1 / (2.0 * theta_p5);
        series.fd[4] = term3 / (2.0 * theta_p6);
    }
}

Matrix6d tangent_SE3(const TangentSeries& series)
{
    Matrix6d T = Matrix6d::Identity();
    for(int r = 1; r <= 4; r++)
        T.noalias() += series.f[r] * series.ad[r];
    return T;
}

void tangent_series_dot(const Vector6d& Omega, const Vector6d& Omega_dot,
                      const TangentSeries& series, TangentSeriesDot& series_dot)
{
    // d(ad^r)/dt.
    series_dot.add[0].setZero();
    series_dot.add[1] = adjoint_se3(Omega_dot);
    series_dot.add[2].noalias() = series_dot.add[1] * series.ad[1];
    series_dot.add[2].noalias() += series.ad[1] * series_dot.add[1];
    series_dot.add[3].noalias() = series_dot.add[2] * series.ad[1];
    series_dot.add[3].noalias() += series.ad[2] * series_dot.add[1];
    series_dot.add[4].noalias() = series_dot.add[3] * series.ad[1];
    series_dot.add[4].noalias() += series.ad[3] * series_dot.add[1];

    series_dot.fdd[0] = 0.0;

    if(series.small_theta)
    {
        // Truncated series: f_r constant => fd == fdd == 0. thetad is forced to
        // zero as well (it only ever multiplies fd/fdd, and theta may be 0 here).
        series_dot.thetad = 0.0;
        series_dot.fdd[1] = 0.0;
        series_dot.fdd[2] = 0.0;
        series_dot.fdd[3] = 0.0;
        series_dot.fdd[4] = 0.0;
        return;
    }

    const double theta = series.theta;
    series_dot.thetad = Omega_dot.head<3>().dot(Omega.head<3>()) / theta;

    const double cos_theta = std::cos(theta);
    const double sin_theta = std::sin(theta);

    const double theta_p2 = theta * theta;
    const double theta_p3 = theta_p2 * theta;
    const double theta_p4 = theta_p3 * theta;
    const double theta_p5 = theta_p4 * theta;
    const double theta_p6 = theta_p5 * theta;
    const double theta_p7 = theta_p6 * theta;

    const double theta_sin_theta = theta * sin_theta;
    const double theta_cos_theta = theta * cos_theta;

    // term1/term3 are tangent_series()'s term1/term3: the
    // numerators of fd[1..4], recomputed here rather than stored in TangentSeries:
    // the cost is one sin/cos pair per Zanna step.
    const double term1 = (-8.0 + (8.0 - theta_p2) * cos_theta + 5.0 * theta_sin_theta);
    const double term3 = (-8.0 * theta + (15.0 - theta_p2) * sin_theta - 7.0 * theta_cos_theta);

    // d term1 / d theta and d term3 / d theta.
    const double term1d = 5.0 * sin_theta + sin_theta * (theta_p2 - 8.0) + 3.0 * theta_cos_theta;
    const double term3d = -8.0 + 5.0 * theta_sin_theta + (15.0 - theta_p2) * cos_theta - 7.0 * cos_theta;

    // fdd[r] = d/dtheta ( numerator_r / (2 theta^{r+2}) ).
    series_dot.fdd[1] = (theta * term1d - 3.0 * term1) / (2.0 * theta_p4);
    series_dot.fdd[2] = (theta * term3d - 4.0 * term3) / (2.0 * theta_p5);
    series_dot.fdd[3] = (theta * term1d - 5.0 * term1) / (2.0 * theta_p6);
    series_dot.fdd[4] = (theta * term3d - 6.0 * term3) / (2.0 * theta_p7);
}

Matrix6d tangent_dot_SE3(const TangentSeries& series, const TangentSeriesDot& series_dot)
{
    Matrix6d Td = Matrix6d::Zero();
    for(int r = 1; r <= 4; r++)
    {
        // fd == 0 (and thetad == 0) in the truncated-series branch, so the first
        // product drops out exactly there -- one code path for both branches.
        Td.noalias() += (series.fd[r] * series_dot.thetad) * series.ad[r];
        Td.noalias() += series.f[r] * series_dot.add[r];
    }
    return Td;
}

Matrix6d d_Adjoint_exp_SE3(const Matrix6d& Ad_exp_Omega, const Matrix6d& T_Omega,
                        const Vector6d& dOmega)
{
    // Right-trivialised increment: dg * g^-1 = ( T(Omega) dOmega )^
    Vector6d xi;
    xi.noalias() = T_Omega * dOmega;

    Matrix6d dAd;
    dAd.noalias() = adjoint_se3(xi) * Ad_exp_Omega;
    return dAd;
}

Matrix6d d_Adjoint_exp_SE3(const Vector6d& Omega, const Vector6d& dOmega)
{
    const Matrix4d exp_Omega = exp_SE3(Omega);
    return d_Adjoint_exp_SE3(Adjoint_SE3(exp_Omega), tangent_SE3(Omega), dOmega);
}

Matrix6d d_Adjoint_exp_inv_SE3(const Matrix6d& Ad_exp_Omega_inv, const Matrix6d& T_Omega,
                           const Vector6d& dOmega)
{
    // -Ad(exp(-Omega)) * ad(T dOmega) == Ad(exp(-Omega)) * ad(-T dOmega),
    // because ad(.) is linear; folding the sign into xi keeps the product
    // aliasing-free (single .noalias() matrix product, no temporary).
    Vector6d xi;
    xi.noalias() = -(T_Omega * dOmega);

    Matrix6d dAd;
    dAd.noalias() = Ad_exp_Omega_inv * adjoint_se3(xi);
    return dAd;
}

Matrix6d d_Adjoint_exp_inv_SE3(const Vector6d& Omega, const Vector6d& dOmega)
{
    const Matrix4d exp_Omega = exp_SE3(Omega);
    return d_Adjoint_exp_inv_SE3(Adjoint_SE3(inverse_SE3(exp_Omega)), tangent_SE3(Omega), dOmega);
}

} // namespace sorosimpp
