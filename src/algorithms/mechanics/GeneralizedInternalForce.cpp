#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    void assemble_tau_from_actuation(const Linkage& model, LinkageData& data)
    {
        data.tau.noalias() = data.tau_a;
        data.tau.noalias() -= model.K * data.q;
        if (model.is_damped)
            data.tau.noalias() -= model.D * data.qd;
    }

    void compute_tau(const Linkage& model, LinkageData& data)
    {
        compute_actuation_force(model, data); // tau_a (pure actuation, no K/D)
        assemble_tau_from_actuation(model, data);
    }

    void compute_tau_jacobians(const Linkage& model, LinkageData& data)
    {
        compute_actuation_force_jacobians(model, data); // dtau_a_dq (no K/D); also fills tau_a

        data.dtau_dq = data.dtau_a_dq;
        data.dtau_dq -= model.K;

        assemble_tau_from_actuation(model, data); // tau = tau_a - K*q - D*qd, symmetric with compute_tau
    }

} // namespace sorosimpp
