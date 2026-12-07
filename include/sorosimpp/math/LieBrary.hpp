#pragma once

// LieBrary: SO(3), SE(3) and their algebras. 6-vectors are ordered [angular; linear];
// g is a 4x4 homogeneous transform (m); angles in rad.

// Eigen for Lin. Algebra
#include "sorosimpp/math/types.hpp"
#include <Eigen/Eigen>

// Spatial Degrees of Freedom
#define DOF 6   // 3 Transl. + 3 Rot. DoFs

// Threshold on theta
#define THETA_THRESHOLD 1.0e-2

// Precomputed Fractions
#define ONE_6TH     1.0/6.0
#define ONE_24TH    1.0/24.0
#define ONE_120TH   1.0/120.0

namespace sorosimpp 
{

    Vector4d to_homogeneous(const Vector3d& v);              // [v; 1]
    Matrix3d skew(const Vector3d& v);                       // v~, v~ w = v x w
    Matrix4d hat(const Vector6d& v);                        // se(3) matrix of a twist
    Vector6d vee(const Matrix4d& g);                        // its inverse
    Matrix4d inverse_SE3(const Matrix4d& SE3_m);             // g^-1
    Matrix6d Adjoint_SE3(const Matrix4d& SE3_m);             // Ad(g): moves a twist
    Matrix6d co_Adjoint_SE3(const Matrix4d& SE3_m);           // Ad(g^-1)': moves a wrench or momentum
    Matrix6d adjoint_se3(const Vector6d& v);                // ad(v)
    Matrix6d coadjoint_se3(const Vector6d& v);              // -ad(v)'
    Matrix6d coadjointbar_se3(const Vector6d& v);           // coadjoint with the wrench as the fixed argument
    Matrix4d exp_SE3(const Vector6d& v);                     // exp of a twist
    void exp_SE3(const Vector6d& v, Matrix4d& g); // writes into g directly, avoiding the by-value return's copy
    Vector6d log_SE3(const Matrix4d& g);                     // the twist of g (rotation angle <= pi)
    Matrix6d tangent_SE3(const Vector6d& v);                // tangent operator T(v) of exp (below)
    Matrix6d tangent_dot_SE3(const Vector6d& v, const Vector6d& v_dot); // its rate along v_dot
    void exp_tangent_SE3(const Vector6d& v, Matrix4d& g, Matrix6d& T); // exp and T together
    // exp, T and its rate Tdot along v_dot together.
    void exp_tangent_dot_SE3(const Vector6d& v, const Vector6d& v_dot,
                        Matrix4d& g, Matrix6d& T, Matrix6d& Tdot);

    // ------------------------------------------------------------------ //
    // Analytical-derivative primitives (Mathew et al., IJRR 2026).
    //
    // Convention used throughout:
    //
    //   T(Omega) = (exp(ad_Omega) - I) / ad_Omega
    //            = I + sum_{r=1..4} f_r(theta) ad_Omega^r,   theta = |Omega_w|
    //
    // is the left Jacobian of SE(3), i.e. the right- (spatially-) trivialised
    // differential of exp: for a curve Omega(e),
    //
    //   d/de exp(Omega^) * exp(Omega^)^-1 = ( T(Omega) dOmega )^ .
    //
    // (Consistency check: Ad(exp(-Omega)) T(Omega) = (I - exp(-ad))/ad is the
    //  left- (body-) trivialised differential (the right Jacobian), which is
    //  exactly why the body-Jacobian recursion reads
    //  J_{k+1} = Ad(exp(-Omega)) * (J_k + T(Omega) B_Omega).)
    // ------------------------------------------------------------------ //

    /**
     * @brief Series data of the se(3) tangent operator at a fixed Omega.
     *
     * What every derivative through T(Omega) needs: the powers ad_Omega^r, the
     * coefficients f_r(theta) and their derivatives f_r'(theta), computed once and
     * used for all directions.
     *
     *   T(Omega) = sum_{r=0..4} f_r(theta) ad_Omega^r,  f_0 = 1, ad^0 = I.
     *
     * The index r is the power, so f[0] = 1 and fd[0] = 0 are stored.
     *
     * Below THETA_THRESHOLD the f_r are the constants of the truncated series
     * (1/2, 1/6, 1/24, 1/120) and fd is exactly zero, as in tangent_SE3 /
     * tangent_dot_SE3: a value and its derivative come from the same truncation.
     */
    struct TangentSeries
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Matrix6d ad[5];     // ad[0] = I, ad[r] = ad_Omega^r for r = 1..4
        double   f[5]  = {0.0, 0.0, 0.0, 0.0, 0.0};  // f[0] = 1, f[r] = coefficient of ad_Omega^r in T(Omega)
        double   fd[5] = {0.0, 0.0, 0.0, 0.0, 0.0};  // fd[0] = 0, fd[r] = d f_r / d theta (identically 0 if small_theta)
        double   theta = 0.0;         // |Omega_w| = Omega.head<3>().norm()
        bool     small_theta = false; // theta <= THETA_THRESHOLD -> truncated-series branch
    };

    /**
     * @brief Fills a TangentSeries for the given Omega (no heap allocation).
     *
     * The coefficients are those of tangent_SE3 / tangent_dot_SE3; change them together.
     */
    void tangent_series(const Vector6d& Omega, TangentSeries& series);

    /// T(Omega) rebuilt from a filled TangentSeries (== tangent_SE3(Omega)).
    Matrix6d tangent_SE3(const TangentSeries& series);

    /**
     * @brief Second-order companion of TangentSeries: everything needed to
     *        differentiate T(Omega) TWICE (once along Omega_dot, once along an
     *        arbitrary dOmega direction).
     *
     * The inverse-dynamics Jacobian needs d/dq of the acceleration recursion, which
     * contains Td = D_{Omega_dot} T(Omega): a second derivative of T. On top of the
     * first-order TangentSeries it needs:
     *
     *   thetad  = d theta / dt          = (Omega_w . Omega_dot_w) / theta
     *   fdd[r]  = d^2 f_r / d theta^2
     *   add[r]  = d (ad_Omega^r) / dt   = sum_{u=1..r} ad^{u-1} ad_Omegadot ad^{r-u}
     *
     * Separate from TangentSeries, so first-order callers do not pay for it. The index
     * is the power, so add[0] = 0 and fdd[0] = 0 are stored.
     *
     * Below THETA_THRESHOLD (truncated-series branch) fdd is exactly zero and
     * thetad is zero: theta may be 0 there, and thetad only multiplies fd or fdd, both zero.
     */
    struct TangentSeriesDot
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Matrix6d add[5];               // add[0] = 0, add[r] = d(ad_Omega^r)/dt along Omega_dot
        double   fdd[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; // fdd[0] = 0, fdd[r] = d^2 f_r / d theta^2 (0 if small_theta)
        double   thetad = 0.0;         // d theta / dt (0 if small_theta, see note above)
    };

    /**
     * @brief Fills a TangentSeriesDot given Omega, Omega_dot and the already
     *        filled first-order TangentSeries (no heap allocation).
     *
     * `series` must have been filled by tangent_series with the same Omega.
     */
    void tangent_series_dot(const Vector6d& Omega, const Vector6d& Omega_dot,
                          const TangentSeries& series, TangentSeriesDot& series_dot);

    /**
     * @brief Td = dT(Omega)/dt rebuilt from the two series
     *        (== tangent_dot_SE3(Omega, Omega_dot) to round-off).
     *
     *   Td = sum_{r=1..4} ( f_r'(theta) thetad ad_Omega^r + f_r(theta) add[r] )
     *
     * as in tangent_dot_SE3; for a small theta it is sum_r f_r add[r], because fd == 0.
     */
    Matrix6d tangent_dot_SE3(const TangentSeries& series, const TangentSeriesDot& series_dot);

    /**
     * @brief Directional derivative of the se(3) tangent operator,
     *        D_dOmega T(Omega) := d/de T(Omega + e*dOmega) |_{e=0}   (6x6).
     *
     * Differentiating T = I + sum_r f_r(theta) ad_Omega^r gives
     *
     *   D_dOmega T = sum_r [ f_r'(theta) * (dtheta . dOmega) * ad_Omega^r
     *                        + f_r(theta) * sum_{u=1..r} ad_Omega^{u-1} ad_dOmega ad_Omega^{r-u} ]
     *
     * with dtheta . dOmega = (Omega_w . dOmega_w)/theta. This is tangent_dot_SE3(Omega,
     * Omega_dot) with the direction in place of Omega_dot, so it is an alias of it.
     *
     * @param Omega  se(3) element (angular part first: Omega.head<3>()).
     * @param dOmega direction of differentiation.
     * @return       D_dOmega T(Omega), 6x6.
     */
    inline Matrix6d d_tangent_SE3(const Vector6d& Omega, const Vector6d& dOmega)
    { return tangent_dot_SE3(Omega, dOmega); }

    /**
     * @brief Directional derivative of Ad(exp(Omega)):
     *        D_dOmega Ad(exp(Omega)) = ad( T(Omega) dOmega ) * Ad(exp(Omega)).
     *
     * Overload taking the already-available Ad(exp(Omega)) and T(Omega) (both
     * are computed by exp_tangent_dot_SE3 on the kinematics sweep -- reuse them, do
     * not recompute).
     *
     * Derivation: d/de exp(Omega+e dOmega) = (T dOmega)^ exp(Omega), and Ad is a
     * group homomorphism, so D Ad(g) = ad_{dg g^-1} Ad(g).
     *
     * @param Ad_exp_Omega  Ad(exp(Omega)), 6x6.
     * @param T_Omega      T(Omega) = tangent_SE3(Omega), 6x6.
     * @param dOmega       direction of differentiation.
     */
    Matrix6d d_Adjoint_exp_SE3(const Matrix6d& Ad_exp_Omega, const Matrix6d& T_Omega,
                            const Vector6d& dOmega);

    /// Self-contained overload: computes exp(Omega), Ad and T internally.
    Matrix6d d_Adjoint_exp_SE3(const Vector6d& Omega, const Vector6d& dOmega);

    /**
     * @brief Directional derivative of Ad(exp(-Omega)) = Ad(exp(Omega))^-1:
     *        D_dOmega Ad(exp(-Omega)) = -Ad(exp(-Omega)) * ad( T(Omega) dOmega ).
     *
     * From B = A^-1  =>  dB = -A^-1 (dA) A^-1 with dA = ad_{T dOmega} A.
     * NOTE the argument is still T(Omega), NOT T(-Omega): this is the derivative
     * with respect to Omega of the map Omega |-> Ad(exp(-Omega)).
     *
     * This is the form the GVS recursion actually needs, since
     * Joint kinematics propagates with Ad_Omega = Ad(exp(-Omega)).
     *
     * @param Ad_exp_Omega_inv Ad(exp(-Omega)) = Ad(inverse_SE3(exp_SE3(Omega))).
     * @param T_Omega         T(Omega) = tangent_SE3(Omega), 6x6.
     * @param dOmega          direction of differentiation.
     */
    Matrix6d d_Adjoint_exp_inv_SE3(const Matrix6d& Ad_exp_Omega_inv, const Matrix6d& T_Omega,
                               const Vector6d& dOmega);

    /// Self-contained overload: computes exp(Omega), its inverse Adjoint and T internally.
    Matrix6d d_Adjoint_exp_inv_SE3(const Vector6d& Omega, const Vector6d& dOmega);

    // ---- Products with the 6x6 operators, using their zero blocks. M: 6 x N. ----
    Matrix6Xd adjoint_product(const Vector6d& v, const Matrix6Xd& M); // adjoint_se3(v) * M, exploiting zero top-right 3x3 block. M: 6xN.
    void adjoint_product(const Vector6d& v, const Matrix6Xd& M, Ref<Matrix6Xd> result); // in-place variant: writes into a caller-provided buffer, no allocation.
    Matrix6Xd coadjoint_product(const Vector6d& v, const Matrix6Xd& M); // coadjoint_se3(v) * M, exploiting zero bottom-left 3x3 block. M: 6xN.
    void coadjoint_product(const Vector6d& v, const Matrix6Xd& M, Ref<Matrix6Xd> result); // in-place variant: writes into a caller-provided buffer, no allocation.
    Matrix6Xd coadjointbar_product(const Vector6d& v, const Matrix6Xd& M); // coadjointbar_se3(v) * M, exploiting zero bottom-right 3x3 block. M: 6xN.
    void coadjointbar_product(const Vector6d& v, const Matrix6Xd& M, Ref<Matrix6Xd> result); // in-place variant: writes into a caller-provided buffer, no allocation.
} // namespace sorosimpp
