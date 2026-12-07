#include "LinkageRollout.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::size_t linkage_rollout_num_rows(double dt, double T_total)
    {
        const double steps = std::round(T_total / dt);
        if (!(dt > 0.0) || !(T_total >= 0.0) || steps > 1e9)
            throw std::invalid_argument("rollout: dt must be positive and T_total not negative");
        return static_cast<std::size_t>(steps) + 1;
    }

    Integrator rollout_integrator(const Linkage& model, const std::string& name)
    {
        if (name == "implicit") return Integrator::ImplicitEuler;
        if (name == "imex") return Integrator::Imex;
        if (name == "auto")
            return can_have_inequality_rows(model, nullptr) ? Integrator::Imex : Integrator::ImplicitEuler;
        throw std::invalid_argument("integrator must be 'auto', 'implicit' or 'imex', not '" + name + "'");
    }

    std::size_t rollout_linkage_into(const Linkage& model, LinkageData& data,
                                    double dt, double T_total,
                                    const VectorXd& u_const,
                                    Eigen::Ref<RowMatrixXd> q_out,
                                    Eigen::Ref<RowMatrixXd> qd_out,
                                    Eigen::Ref<RowMatrixXd> qdd_out,
                                    Eigen::Ref<RowMatrixXd> u_out,
                                    Eigen::Ref<VectorXd> t_out,
                                    const StepOptions& options)
    {
        const std::size_t total_rows = linkage_rollout_num_rows(dt, T_total);
        const std::size_t cap = std::min({total_rows,
                                          static_cast<std::size_t>(q_out.rows()),
                                          static_cast<std::size_t>(qd_out.rows()),
                                          static_cast<std::size_t>(qdd_out.rows()),
                                          static_cast<std::size_t>(u_out.rows()),
                                          static_cast<std::size_t>(t_out.size())});

        StepOptions opt = options;
        opt.dt = dt;
        StepWorkspace ws(model, nullptr, opt);

        const std::vector<int>& given = model.dof_partition.given_inputs;
        StepInputs in;
        in.inputs = [&](double, GeneralizedData& g)
        {
            for (int i : given)
                g.u(i) = u_const(i);
        };

        auto write_row = [&](std::size_t row, double t)
        {
            if (row >= cap) return;
            t_out(static_cast<Index>(row)) = t;
            q_out.row(static_cast<Index>(row)) = data.q.transpose();
            qd_out.row(static_cast<Index>(row)) = data.qd.transpose();
            qdd_out.row(static_cast<Index>(row)) = data.qdd.transpose();
            u_out.row(static_cast<Index>(row)) = data.u.transpose();
        };
        write_row(0, 0.0);

        StepDiagnostics diag;
        double t = 0.0;
        for (std::size_t k = 1; k < total_rows; ++k)
        {
            if (!step(model, nullptr, data, ws, t, in, opt, &diag))
                throw std::runtime_error("rollout: " + diag.error + " at t = " + std::to_string(t + dt));
            t += dt;
            write_row(k, t);
        }

        return cap;
    }
}
