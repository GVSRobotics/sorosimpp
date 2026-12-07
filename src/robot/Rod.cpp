#include "sorosimpp/robot/Rod.hpp"
#include "sorosimpp/robot/SectionTensors.hpp"
#include "sorosimpp/math/GaussLegendre.hpp"

#include <cmath>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    // C++14: a constexpr static data member ODR-used anywhere (build_joints()
    // binds Z1/Z2 by value into arithmetic, which some compilers still treat
    // as a use requiring a definition) needs this out-of-class definition.
    constexpr double Rod::Z1;
    constexpr double Rod::Z2;

    namespace
    {
        void compute_rigid_actuation_kinematics(const Vector6d& Omega,
                                                Matrix4d& g,
                                                Matrix6d& T,
                                                Matrix6d ad_power[5],
                                                Vector4d& f,
                                                Vector4d& df_dtheta,
                                                double& theta,
                                                Matrix6d& T_theta_coeff)
        {
            theta = Omega.head<3>().norm();
            ad_power[0].setIdentity();
            ad_power[1] = adjoint_se3(Omega);
            ad_power[2].noalias() = ad_power[1] * ad_power[1];
            ad_power[3].noalias() = ad_power[2] * ad_power[1];
            ad_power[4].noalias() = ad_power[3] * ad_power[1];

            const Matrix4d Omega_hat = hat(Omega);
            Matrix4d Omega_hat_p2;
            Matrix4d Omega_hat_p3;
            Omega_hat_p2.noalias() = Omega_hat * Omega_hat;
            Omega_hat_p3.noalias() = Omega_hat_p2 * Omega_hat;

            if (theta <= THETA_THRESHOLD)
            {
                g = Matrix4d::Identity() + Omega_hat + 0.5 * Omega_hat_p2 + ONE_6TH * Omega_hat_p3;
                f << 0.5, ONE_6TH, ONE_24TH, ONE_120TH;
                df_dtheta.setZero();
                T_theta_coeff.setZero();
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
                const double theta_sin = theta * sin_theta;
                const double theta_cos = theta * cos_theta;

                g = Matrix4d::Identity() + Omega_hat
                  + ((1.0 - cos_theta) / theta_p2) * Omega_hat_p2
                  + ((theta - sin_theta) / theta_p3) * Omega_hat_p3;

                f(0) = (4.0 - 4.0 * cos_theta - theta_sin) / (2.0 * theta_p2);
                f(1) = (4.0 * theta - 5.0 * sin_theta + theta_cos) / (2.0 * theta_p3);
                f(2) = (2.0 - 2.0 * cos_theta - theta_sin) / (2.0 * theta_p4);
                f(3) = (2.0 * theta - 3.0 * sin_theta + theta_cos) / (2.0 * theta_p5);

                df_dtheta(0) = (-8.0 + (8.0 - theta_p2) * cos_theta + 5.0 * theta_sin) / (2.0 * theta_p3);
                df_dtheta(1) = (-8.0 * theta + (15.0 - theta_p2) * sin_theta - 7.0 * theta_cos) / (2.0 * theta_p4);
                df_dtheta(2) = df_dtheta(0) / (theta_p2);
                df_dtheta(3) = df_dtheta(1) / (theta_p2);
                T_theta_coeff = df_dtheta(0) * ad_power[1] + df_dtheta(1) * ad_power[2]
                              + df_dtheta(2) * ad_power[3] + df_dtheta(3) * ad_power[4];
            }

            T = Matrix6d::Identity() + f(0) * ad_power[1] + f(1) * ad_power[2]
              + f(2) * ad_power[3] + f(3) * ad_power[4];
        }
    }

    /*==================================================================
     *  CONSTRUCTORS
     *=================================================================*/

    // --- Rigid joint ---------------------------------------------------
    Rod::Rod(const vector<int>& active_strains,
             const Vector6d&    xi_star,
             const MatrixXd&    joint_stiffness,
             const MatrixXd&    joint_damping,
             JointControl       control)
        : is_rigid_joint(true),
          active_strains(active_strains),
          control(control),
          joint_stiffness(joint_stiffness),
          joint_damping(joint_damping),
          basis_type(BasisType::Monomial),
          n_ele(0), n_G_ele(0), n_G(0),
          basis_class(BasisClass::Global),
          n_ip(0), is_euclidean_(false), L(1.0), routed_actuation({})
    {
        this->xi_star_.assign(1, xi_star);
        rebuild_rigid();
    }

    // --- Elastic rod ---------------------------------------------------
    Rod::Rod(const Link& link)
        : Rod(link,
              BasisType::LegendrePolynomial,
              vector<int>(6, 1),
              vector<int>(6, 2),
              5,
              default_rest_strain_fn(),
              RoutedActuation({}))
    {
    }

    Rod::Rod(const Link& link,
             BasisType           basis_type,
             const vector<int>&  active_strains,
             const vector<int>&  xi_order,
             int                 n_G,
             const RestStrainFn&     rest_strain_fn,
             const RoutedActuation&    routed_actuation)
        : is_rigid_joint(false),
          active_strains(active_strains),
          link(link),
          rest_strain_fn(rest_strain_fn),
          basis_type(basis_type),
          n_ele(0),
          xi_order(xi_order),
          n_G_ele(0),
          n_G(0),
          n_act(routed_actuation.num_actuators()),
          is_euclidean_(false),
          L(link.length()),
          routed_actuation(routed_actuation)
    {
        if(!link.is_soft)
            throw std::invalid_argument("Rod elastic constructor requires a soft Link.");
        this->link.validate(); // member copy, not the (possibly const) ctor param -- see Link::validate() doc

        if (!is_global_basis(basis_type))
            throw std::invalid_argument("Rod global constructor requires Monomial or LegendrePolynomial basis.");

        if (n_G <= 0)
            throw std::invalid_argument("Rod global constructor requires n_G > 0.");

        basis_class = BasisClass::Global;
        this->n_G = n_G;

        rebuild_elastic();
    }

    Rod::Rod(const Link& link,
             BasisType           basis_type,
             const vector<int>&  active_strains,
             int                 n_ele,
             int                 n_G_ele,
             const RestStrainFn&     rest_strain_fn,
             const RoutedActuation&    routed_actuation)
        : is_rigid_joint(false),
          active_strains(active_strains),
          link(link),
          rest_strain_fn(rest_strain_fn),
          basis_type(basis_type),
          n_ele(n_ele),
          xi_order(vector<int>()),
          n_G_ele(n_G_ele == 0 ? default_gauss_points_per_element(basis_type) : n_G_ele),
          n_G(0),
          n_act(routed_actuation.num_actuators()),
          is_euclidean_(false),
          L(link.length()),
          routed_actuation(routed_actuation)
    {
        if(!link.is_soft)
            throw std::invalid_argument("Rod elastic constructor requires a soft Link.");
        this->link.validate(); // member copy, not the (possibly const) ctor param -- see Link::validate() doc
        if (is_global_basis(basis_type))
            throw std::invalid_argument("Rod nodal constructor requires FEM or Hermite basis.");
        if (n_ele <= 0)
            throw std::invalid_argument("Rod nodal basis requires n_ele > 0.");
        if (this->n_G_ele <= 0)
            throw std::invalid_argument("Rod nodal basis requires n_G_ele > 0, or 0 for the basis default.");

        basis_class = BasisClass::Nodal;

        rebuild_elastic();
    }

    /*==================================================================
     *  PRIVATE HELPERS
     *=================================================================*/

    void Rod::rebuild()
    {
        if (is_rigid_joint) rebuild_rigid();
        else              rebuild_elastic();
    }

    void Rod::rebuild_rigid()
    {
        n_dof = 0;
        for (int i = 0; i < 6; ++i) n_dof += (this->active_strains[i] != 0);

        n_act = control != JointControl::Passive ? n_dof : 0;
        int euclidean_axis;
        is_euclidean_ = classify_euclidean(active_strains, euclidean_axis) != Joint::EuclideanKind::None;
        length_scaler = Matrix6d::Identity();

        if (xi_star_.empty())
            xi_star_.assign(1, Vector6d::Zero());
        else
            xi_star_.resize(1);

        Phi_.assign(1, MatrixXd::Zero(6, n_dof));
        StrainBasis::evaluate(this->active_strains, Phi_[0]);

        // A rigid joint's reference twist is rest_strain = Phi*q_star: it may only
        // have components on the joint's own (active) axes.
        for (int i = 0; i < 6; ++i)
            if (this->active_strains[i] == 0 && xi_star_[0](i) != 0.0)
                throw std::invalid_argument(
                    "Rigid Rod rest_strain must be zero on inactive active_strains components.");

        K = (joint_stiffness.rows() == n_dof && joint_stiffness.cols() == n_dof)
                    ? joint_stiffness : MatrixXd::Zero(n_dof, n_dof);
        D = (joint_damping.rows() == n_dof && joint_damping.cols() == n_dof)
                    ? joint_damping : MatrixXd::Zero(n_dof, n_dof);

        Mbar_.clear();
        Sigma_.clear();
        Upsilon_.clear();
        dc.clear();
        dcp.clear();
        dc_fn.clear();
        dcp_fn.clear();
    }

    void Rod::rebuild_elastic()
    {
        if(!link.is_soft)
            throw std::invalid_argument("Rod elastic rebuild requires a soft Link.");
        link.validate();

        basis_class = is_global_basis(basis_type) ? BasisClass::Global : BasisClass::Nodal;
        L = link.length();

        if (basis_class == BasisClass::Global)
        {
            if (n_G <= 0)
                throw std::invalid_argument("Rod global basis requires n_G > 0.");
            n_ele = 0;
            n_G_ele = 0;
        }
        else
        {
            if (n_ele <= 0)
                throw std::invalid_argument("Rod nodal basis requires n_ele > 0.");
            if (n_G_ele <= 0)
                n_G_ele = default_gauss_points_per_element(basis_type);
            n_G = 0;
            xi_order.clear();
        }

        n_act = routed_actuation.num_actuators();

        double inv_L = 1.0 / L;
        length_scaler = (Vector6d() << inv_L, inv_L, inv_L, 1.0, 1.0, 1.0).finished().asDiagonal();

        n_dof = compute_dof();
        build_quadrature();
        precompute_basis();
        precompute_elastic_damping();
        precompute_routing(routed_actuation);
    }

    int Rod::compute_dof() const
    {
        int dof = 0;
        for (int i = 0; i < 6; ++i)
        {
            if (!active_strains[i]) continue;
            switch (basis_type)
            {
                case BasisType::Monomial:
                case BasisType::LegendrePolynomial: dof += xi_order[i] + 1; break;
                case BasisType::FEMLinear:          dof += n_ele + 1;        break;
                case BasisType::FEMQuadratic:       dof += 2 * n_ele + 1;    break;
                case BasisType::FEMCubic:           dof += 3 * n_ele + 1;    break;
                case BasisType::HermiteSpline:      dof += 2 * n_ele + 2;    break;
            }
        }
        return dof;
    }

    bool Rod::is_global_basis(BasisType basis_type)
    {
        return basis_type == BasisType::Monomial ||
               basis_type == BasisType::LegendrePolynomial;
    }

    int Rod::default_gauss_points_per_element(BasisType basis_type)
    {
        switch (basis_type)
        {
            case BasisType::FEMLinear:     return 2;
            case BasisType::FEMQuadratic:  return 3;
            case BasisType::FEMCubic:
            case BasisType::HermiteSpline: return 4;
            case BasisType::Monomial:
            case BasisType::LegendrePolynomial:
                throw std::invalid_argument("default_gauss_points_per_element requires a nodal basis.");
        }
        throw std::invalid_argument("Unsupported basis type.");
    }

    Joint::EuclideanKind Rod::classify_euclidean(const vector<int>& active_strains, int& axis)
    {
        if (active_strains.size() != 6)
            throw std::invalid_argument("Rigid Rod active_strains must have size 6.");
        axis = -1;

        int n_rot = 0;
        int rot_axis = -1;
        for (int i = 0; i < 3; ++i)
        {
            if (active_strains[i] == 0) continue;
            ++n_rot;
            rot_axis = i;
        }

        if (n_rot == 0) return Joint::EuclideanKind::Translation; // pure prismatic coordinates commute
        if (n_rot > 1)  return Joint::EuclideanKind::None;        // rotations about different axes do not commute

        for (int i = 0; i < 3; ++i)
        {
            if (active_strains[3 + i] == 0) continue;
            if (i != rot_axis) return Joint::EuclideanKind::None;
        }

        axis = rot_axis;
        return Joint::EuclideanKind::Axis;
    }

    // Raw basis evaluation at normalized X in [0,1], length-scaled. (6 x dof)
    void Rod::evaluate_basis_raw(double Xnorm, Eigen::Ref<MatrixXd> Phi_out) const
    {
        Phi_out.setZero();
        if (basis_class == BasisClass::Global)
            StrainBasis::evaluate(active_strains, xi_order, Xnorm, basis_type, Phi_out);
        else
            StrainBasis::evaluate(active_strains, n_ele, Xnorm, basis_type, Phi_out);

        // Apply diag(1/L,1/L,1/L,1,1,1) to the rows (SIMD colwise scaling).
        Phi_out.array().colwise() *= length_scaler.diagonal().array();
    }

    void Rod::build_quadrature()
    {
        vector<double> abscissa, weight;   // in [0,1]

        if (basis_class == BasisClass::Global)
        {
            const GaussLegendre gl(n_G, 0.0, 1.0);
            abscissa = gl.points;   // size n_G + 2
            weight = gl.weights;
        }
        else
        {
            // Per-element Gauss quadrature over [e/n_ele, (e+1)/n_ele], sharing
            // element boundary nodes (which carry zero weight).
            const double inv_n_ele = 1.0 / static_cast<double>(n_ele);
            for (int e = 0; e < n_ele; ++e)
            {
                const GaussLegendre gl(n_G_ele, e * inv_n_ele, (e + 1) * inv_n_ele);   // n_G_ele + 2 points

                // First element: keep all points; later elements: skip the
                // duplicated left boundary node.
                const size_t start = (e == 0) ? 0 : 1;
                for (size_t k = start; k < gl.points.size(); ++k)
                {
                    abscissa.push_back(gl.points[k]);
                    weight.push_back(gl.weights[k]);
                }
            }
        }

        n_ip = static_cast<int>(abscissa.size());
        Xs.resize(n_ip);
        Ws.resize(n_ip);
        for (int k = 0; k < n_ip; ++k)
        {
            Xs[k] = abscissa[k];
            Ws[k] = L * weight[k];   // physical weight (m)
        }
    }

    void Rod::precompute_basis()
    {
        Phi_.assign(n_ip, MatrixXd::Zero(6, n_dof));
        xi_star_.resize(n_ip);

        for (int k = 0; k < n_ip; ++k)
        {
            evaluate_basis_raw(Xs[k], Phi_[k]);
            xi_star_[k] = rest_strain_fn(Xs[k]);
        }
    }

    void Rod::precompute_elastic_damping()
    {
        K = MatrixXd::Zero(n_dof, n_dof);
        D = MatrixXd::Zero(n_dof, n_dof);
        Mbar_.resize(n_ip);
        Sigma_.resize(n_ip);
        Upsilon_.resize(n_ip);

        for (int k = 0; k < n_ip; ++k)
        {
            const SectionTensors cs(link, Xs[k]);
            Mbar_[k]    = cs.Mbar;
            Sigma_[k]   = cs.Sigma;
            Upsilon_[k] = cs.Upsilon;

            K.noalias() += Ws[k] * (Phi_[k].transpose() * (Sigma_[k]   * Phi_[k]));
            D.noalias() += Ws[k] * (Phi_[k].transpose() * (Upsilon_[k] * Phi_[k]));
        }
    }

    void Rod::precompute_routing(const RoutedActuation& routed_actuation)
    {
        // Precompute routed positions / tangents at every integration point.
        // Layout is integration-point-major: dc[k][i] holds route i at Xs[k].
        dc.assign(n_ip, vector<Vector3d>(n_act));
        dcp.assign(n_ip, vector<Vector3d>(n_act));
        for (int k = 0; k < n_ip; ++k)
        {
            const double s = Xs[k] * L;   // actuators are parameterized in physical s
            for (int i = 0; i < n_act; ++i)
            {
                dc[k][i]  = routed_actuation.actuation_path(i, s);
                dcp[k][i] = routed_actuation.prime_actuation_path(i, s);
            }
        }

        // Public function handles: dc_fn[i](X) and dcp_fn[i](X) return the
        // ith routed actuator path/tangent at normalized abscissa X in [0,1].
        const double rod_length = L;
        dc_fn.resize(n_act);
        dcp_fn.resize(n_act);
        for (int i = 0; i < n_act; ++i)
        {
            dc_fn[i] = [act = routed_actuation, rod_length, i](double X) -> Vector3d
            {
                return act.actuation_path(i, X * rod_length);
            };
            dcp_fn[i] = [act = routed_actuation, rod_length, i](double X) -> Vector3d
            {
                return act.prime_actuation_path(i, X * rod_length);
            };
        }
    }

    /*==================================================================
     *  PUBLIC METHODS
     *=================================================================*/

    void Rod::strain_basis(double X, Eigen::Ref<MatrixXd> Phi_out) const
    {
        if (is_rigid_joint) { Phi_out = Phi_[0]; return; }   // constant selection basis
        evaluate_basis_raw(X, Phi_out);
    }

    MatrixXd Rod::strain_basis(double X) const
    {
        MatrixXd out(6, n_dof);
        strain_basis(X, out);
        return out;
    }

    void Rod::rest_strain(double X, Eigen::Ref<Vector6d> xi_out) const
    {
        xi_out = is_rigid_joint ? xi_star_[0] : rest_strain_fn(X);
    }

    Vector6d Rod::rest_strain(double X) const
    {
        Vector6d out;
        rest_strain(X, out);
        return out;
    }

    vector<RodJoint, Eigen::aligned_allocator<RodJoint>> Rod::build_joints(int zanna_order) const
    {
        vector<RodJoint, Eigen::aligned_allocator<RodJoint>> joints;

        if (is_rigid_joint)
        {
            RodJoint rj;
            int euclidean_axis;
            const Joint::EuclideanKind euclidean_kind = classify_euclidean(active_strains, euclidean_axis);
            rj.joint = Joint(true, Phi_[0], n_dof, xi_star_[0], euclidean_kind, euclidean_axis);
            rj.M = Matrix6d::Zero();   // Linkage::precompute_joints() fills this in
                                       // from RodNode::child_link, if any.
            joints.push_back(rj);
            return joints;
        }

        joints.reserve(n_ip - 1);
        for (int k = 0; k + 1 < n_ip; ++k)
        {
            RodJoint rj;
            rj.joint = segment_joint(Xs[k], Xs[k + 1], zanna_order);

            // Auto-derived from this rod's own precomputed tensors
            rj.M = Mbar_[k + 1] * Ws[k + 1];
            joints.push_back(rj);
        }
        return joints;
    }

    Joint Rod::segment_joint(double X0, double X1, int zanna_order) const
    {
        if (is_rigid_joint)
            throw std::logic_error("Rod::segment_joint: only for elastic rods.");
        if (!(X0 < X1))
            throw std::invalid_argument("Rod::segment_joint: X0 must be below X1.");
        const double Delta_X = (X1 - X0) * L;
        if (zanna_order == 2)
        {
            const double Xm = 0.5 * (X0 + X1);
            Matrix6Xd Phi_Z(6, n_dof);
            strain_basis(Xm, Phi_Z);
            return Joint(false, Delta_X, n_dof, Phi_Z, rest_strain(Xm));
        }
        if (zanna_order == 4)
        {
            const double Xz1 = X0 + Z1 * (X1 - X0);
            const double Xz2 = X0 + Z2 * (X1 - X0);
            Matrix6Xd Phi_Z1(6, n_dof), Phi_Z2(6, n_dof);
            strain_basis(Xz1, Phi_Z1);
            strain_basis(Xz2, Phi_Z2);
            return Joint(false, Delta_X, n_dof, Phi_Z1, Phi_Z2, rest_strain(Xz1), rest_strain(Xz2));
        }
        throw std::runtime_error("Rod::segment_joint supports only zanna_order 2 or 4.");
    }

    // --- Actuation matrix: (dof x n_act) ------------------------------
    void Rod::actuation_matrix(const VectorXd& q, Eigen::Ref<MatrixXd> B) const
    {
        if (is_rigid_joint)
        {
            B.setZero();
            if (!is_active()) return;

            if (!is_euclidean_)
            {
                const Vector6d Omega = xi_star_[0] + Phi_[0] * q;
                Matrix6d T;
                Matrix6d Adginv;
                Matrix4d g;
                exp_tangent_SE3(Omega, g, T);
                Adginv = Adjoint_SE3(inverse_SE3(g));
                Matrix6Xd S(6, n_dof);
                S.noalias() = T * Phi_[0];
                actuation_matrix(S, Adginv, B);
                return;
            }
            B.setIdentity();
            return;
        }

        // Elastic rod: allocate the scratch and forward.
        MatrixXd Phi_a(6, n_act);
        VectorXd lengths(n_act);
        actuation_matrix(q, B, Phi_a, lengths);
    }

    // Elastic rod (rigid joints: the overload above), at each point k:
    // B += W_k Phi_k^T Phi_a(xi_k),  l_i += W_k |omega_k x d_i + v_k + d_i'|.
    // Cost of length
    void Rod::actuation_matrix(const VectorXd& q, Ref<MatrixXd> B, Ref<MatrixXd> Phi_a,
                              Ref<VectorXd> lengths) const
    {
        lengths.setZero();
        if (is_rigid_joint) { actuation_matrix(q, B); return; }
        B.setZero();
        if (n_act == 0) return;

        for (int k = 0; k < n_ip; ++k)
        {
            const MatrixXd& Phi_k = Phi_[k];
            const Vector6d xi_k = xi_star_[k] + Phi_k * q;
            routed_actuation.local_wrench_basis(xi_k, dc[k], dcp[k], Phi_a, lengths.data(), Ws[k]);
            B.noalias() += Ws[k] * (Phi_k.transpose() * Phi_a);
        }
    }

    // Elastic rod (rigid joints: the overload without scratch), at each point k:
    // B += W_k Phi_k^T Phi_a,  dtau_a/dq += W_k Phi_k^T (sum_i u_i dPhi_a,i/dxi) Phi_k,
    // l_i += W_k |t_i|;  tau_a = B u.
    void Rod::actuation_jacobian(const VectorXd& q, const VectorXd& u, Ref<VectorXd> tau_a,
                                Ref<MatrixXd> dtau_a_dq, Ref<MatrixXd> B,
                                Ref<MatrixXd> Phi_a, Ref<MatrixXd> tmp,
                                vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& PHI_A,
                                Ref<VectorXd> lengths) const
    {
        lengths.setZero();
        if (is_rigid_joint) { actuation_jacobian(q, u, tau_a, dtau_a_dq, B); return; }
        tau_a.setZero();
        dtau_a_dq.setZero();
        B.setZero();
        if (n_act == 0) return;

        for (int k = 0; k < n_ip; ++k)
        {
            const MatrixXd& Phi_k = Phi_[k];
            const Vector6d xi_k = xi_star_[k] + Phi_k * q;
            routed_actuation.local_wrench_basis_jacobian(xi_k, dc[k], dcp[k], Phi_a, PHI_A, lengths.data(), Ws[k]);

            B.noalias() += Ws[k] * (Phi_k.transpose() * Phi_a);

            Matrix6d PHI_AU = Matrix6d::Zero();   // sum_i u_i * dPhi_a/dxi
            for (int i = 0; i < n_act; ++i)
                PHI_AU.noalias() += u[i] * PHI_A[i];

            tmp.noalias() = PHI_AU * Phi_k;
            dtau_a_dq.noalias() += Ws[k] * (Phi_k.transpose() * tmp);
        }

        tau_a.noalias() = B * u;
    }

    void Rod::actuator_lengths(const VectorXd& q, Ref<VectorXd> lengths) const
    {
        lengths.setZero();
        if (is_rigid_joint) return;
        for (int k = 0; k < n_ip; ++k)
        {
            const Vector6d xi = xi_star_[k] + Phi_[k] * q;
            for (int i = 0; i < n_act; ++i)
                lengths(i) += Ws(k) * (xi.head<3>().cross(dc[k][i]) + xi.tail<3>() + dcp[k][i]).norm();
        }
    }

    MatrixXd Rod::actuation_matrix(const VectorXd& q) const
    {
        MatrixXd out(n_dof, n_act);
        actuation_matrix(q, out);
        return out;
    }

    void Rod::actuation_matrix(const Matrix6Xd& S,
                              const Matrix6d& Adginv,
                              Eigen::Ref<MatrixXd> B) const
    {
        B.setZero();
        if (!is_rigid_joint || !is_active()) return;

        if (is_euclidean_)
        {
            B.setIdentity();
            return;
        }

        B.noalias() = S.transpose() * Adginv.transpose() * Phi_[0];
    }

    MatrixXd Rod::actuation_matrix(const Matrix6Xd& S, const Matrix6d& Adginv) const
    {
        MatrixXd out(n_dof, n_act);
        actuation_matrix(S, Adginv, out);
        return out;
    }

    // --- Actuation force Jacobian
    void Rod::actuation_jacobian(const VectorXd& q,
                                const VectorXd& u,
                                Eigen::Ref<MatrixXd> dtau_a_dq,
                                Eigen::Ref<MatrixXd> B) const
    {
        if (is_rigid_joint)
        {
            dtau_a_dq.setZero();
            B.setZero();
            if (!is_active()) return;
            if (!is_euclidean_)
            {
                const Vector6d Omega = xi_star_[0] + Phi_[0] * q;
                Matrix4d g;
                Matrix6d T;
                Matrix6d ad_power[5];
                Vector4d f;
                Vector4d df_dtheta;
                double theta;
                Matrix6d T_theta_coeff;
                compute_rigid_actuation_kinematics(Omega, g, T, ad_power, f, df_dtheta, theta, T_theta_coeff);

                Matrix6Xd S(6, n_dof);
                S.noalias() = T * Phi_[0];
                const Matrix6d Adginv = Adjoint_SE3(inverse_SE3(g));
                const Vector6d F0 = Adginv.transpose() * (Phi_[0] * u);
                actuation_jacobian(S, Adginv, theta, f, df_dtheta, ad_power, T_theta_coeff, F0, dtau_a_dq, B);
                return;
            }
            B.setIdentity();
            return;
        }

        // Elastic rod: allocate the scratch and forward.
        VectorXd tau_a(n_dof);
        MatrixXd Phi_a(6, n_act), tmp(6, n_dof);
        VectorXd lengths(n_act);
        vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> PHI_A(n_act);
        actuation_jacobian(q, u, tau_a, dtau_a_dq, B, Phi_a, tmp, PHI_A, lengths);
    }

    void Rod::actuation_jacobian(const Matrix6Xd& S,
                                const Matrix6d& Adginv,
                                double theta,
                                const Vector4d& f,
                                const Vector4d& df_dtheta,
                                const Matrix6d ad_power[5],
                                const Matrix6d& T_theta_coeff,
                                const Vector6d& F0,
                                Eigen::Ref<MatrixXd> dtau_a_dq,
                                Eigen::Ref<MatrixXd> B) const
    {
        dtau_a_dq.setZero();
        B.setZero();
        if (!is_rigid_joint || !is_active() || is_euclidean_) return;

        Matrix6d dTtF0_dOmega; // d(T^T F0)/dOmega
        dTtF0_dOmega.setZero();
        for (int r = 1; r <= 4; ++r)
        {
            for (int j = 1; j <= r; ++j)
            {
                const Vector6d inner = ad_power[r - j].transpose() * F0;
                dTtF0_dOmega.noalias() -= f(r - 1) * ad_power[j - 1].transpose() * coadjointbar_se3(inner);
            }
        }

        if (theta > THETA_THRESHOLD)
        {
            const Vector6d v_theta = T_theta_coeff.transpose() * F0;
            Vector6d Omega_Itheta;
            Omega_Itheta << ad_power[1](2, 1), ad_power[1](0, 2), ad_power[1](1, 0), 0.0, 0.0, 0.0;
            dTtF0_dOmega.noalias() += (v_theta / theta) * Omega_Itheta.transpose();
        }

        dtau_a_dq.noalias() = Phi_[0].transpose() * dTtF0_dOmega * Phi_[0];
        // d(Adginv^T F0)/dq's own-transform correction -- same closed form as
        // BackwardPass's id_jacobian_joint own-columns term
        // (coadjointbar_se3(F_C_after_transform)*S, F0 here playing the role
        // of that already-transported F_C): coadjointbar_se3, not
        // coadjoint_se3 -- the two are genuinely different operators (see
        // LieBrary.hpp), and using the plain co-adjoint here silently drops
        // this correction's antisymmetric structure (caught by FD on the
        // demo's non-Euclidean spherical joint).
        dtau_a_dq.noalias() += S.transpose() * coadjointbar_se3(F0) * S;

        // Same formula as actuation_matrix(S, Adginv, B) -- S/Adginv already
        // in hand here, so no extra SE(3) work to get it.
        B.noalias() = S.transpose() * Adginv.transpose() * Phi_[0];
    }

    void Rod::actuation_jacobian(const VectorXd& q,
                                const VectorXd& u,
                                Eigen::Ref<VectorXd> tau_a,
                                Eigen::Ref<MatrixXd> dtau_a_dq,
                                Eigen::Ref<MatrixXd> B) const
    {
        tau_a.setZero();
        dtau_a_dq.setZero();
        B.setZero();

        if (is_rigid_joint)
        {
            if (!is_active()) return;

            if (!is_euclidean_)
            {
                const Vector6d Omega = xi_star_[0] + Phi_[0] * q;
                Matrix4d g;
                Matrix6d T;
                Matrix6d ad_power[5];
                Vector4d f;
                Vector4d df_dtheta;
                double theta;
                Matrix6d T_theta_coeff;
                compute_rigid_actuation_kinematics(Omega, g, T, ad_power, f, df_dtheta, theta, T_theta_coeff);

                const Matrix6d Adginv = Adjoint_SE3(inverse_SE3(g));
                Matrix6Xd S(6, n_dof);
                S.noalias() = T * Phi_[0];
                const Vector6d F0 = Adginv.transpose() * (Phi_[0] * u);
                tau_a.noalias() = S.transpose() * F0;
                actuation_jacobian(S, Adginv, theta, f, df_dtheta, ad_power, T_theta_coeff, F0, dtau_a_dq, B);
                return;
            }
            tau_a = u;
            B.setIdentity();
            return;
        }

        // Elastic rod: allocate the scratch and forward.
        MatrixXd Phi_a(6, n_act), tmp(6, n_dof);
        VectorXd lengths(n_act);
        vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> PHI_A(n_act);
        actuation_jacobian(q, u, tau_a, dtau_a_dq, B, Phi_a, tmp, PHI_A, lengths);
    }

    Rod::ActuationResult Rod::actuation_jacobian(const VectorXd& q, const VectorXd& u) const
    {
        ActuationResult out;
        out.tau_a.resize(n_dof);
        out.dtau_a_dq.resize(n_dof, n_dof);
        out.B.resize(n_dof, n_act);
        actuation_jacobian(q, u, out.tau_a, out.dtau_a_dq, out.B);
        return out;
    }

} // namespace sorosimpp
