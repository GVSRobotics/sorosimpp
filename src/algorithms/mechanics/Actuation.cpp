#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

#include <stdexcept>
#include <cmath>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        // Gathers this rod's own q/u slice into its pre-sized RodData
        void gather_local(const Linkage::RodNode& node,
                         const GeneralizedData& g,
                         LinkageData::RodData& rd)
        {
            rd.q_local = g.q.segment(node.q_start, node.n_dof);
            for (int k = 0; k < node.n_act; ++k)
                rd.u_local(k) = g.u(node.input_indices[k]);
        }
    }

    void compute_actuator_lengths(const Linkage& model, LinkageData& data)
    {
        data.actuator_lengths.setZero();
        for (size_t i = 0; i < model.rods.size(); ++i)
        {
            const auto& node = model.rods[i];
            if (node.rod.is_rigid_joint || node.n_act == 0) continue;
            auto& rd = data.rods[i];
            // Reuse the actuation pass's lengths at this q.
            const auto q = data.q.segment(node.q_start, node.n_dof);
            if (!rd.routed_actuator_lengths_valid || rd.q_local != q)
            {
                rd.q_local = q;
                node.rod.actuator_lengths(rd.q_local, rd.routed_actuator_lengths);
                rd.routed_actuator_lengths_valid = true;
            }
            for (int k = 0; k < node.n_act; ++k)
                data.actuator_lengths(node.input_indices[k]) += rd.routed_actuator_lengths(k);
        }
        compute_straight_actuator_geometry(model, data);
        for (size_t i = 0; i < model.straight_actuators.size(); ++i)
            if (model.straight_actuators[i].input_index >= 0)
                data.actuator_lengths(model.straight_actuators[i].input_index) += data.straight.length(i);
    }

    void compute_length_reference(const Linkage& model, LinkageData& data)
    {
        // q0 = 0 in a separate workspace (data untouched; allocates, setup only).
        LinkageData reference(model);
        reference.q.setZero();
        if (!model.straight_actuators.empty()) forward_pose(model, reference); // routed lengths need only q, straight ones g
        compute_actuator_lengths(model, reference);
        data.actuator_reference_lengths = reference.actuator_lengths;
        data.actuator_reference_lengths_valid = true;
    }

    void set_displacement_command(const Linkage& model, LinkageData& data, const VectorXd* displacement_command)
    {
        if (model.num_length_actuators() == 0) return;
        if (!data.actuator_reference_lengths_valid) compute_length_reference(model, data);
        if (displacement_command && displacement_command->size() != model.num_actuators())
            throw std::invalid_argument("cable displacement command must be a full-input vector");
        for (int u : model.dof_partition.length_inputs) // displacement_command is indexed by input: Force slots are ignored
        {
            if (displacement_command) data.actuator_displacement_command(u) = (*displacement_command)(u);
            const double y = data.actuator_displacement_command(u);
            data.actuator_length_command(u) = data.actuator_reference_lengths(u) - y;
            if (!(std::isfinite(y) && data.actuator_length_command(u) > 0.0))
                throw std::invalid_argument("cable displacement must be finite and less than the "
                                            "cable's reference length");
        }
    }

    void compute_actuation_matrix(const Linkage& model, LinkageData& data)
    {
        if (data.q.size() != model.dof() || data.u.size() != model.num_actuators())
            throw std::invalid_argument("compute_actuation_matrix: data is not sized for model -- "
                                        "call LinkageData::resize(model) (or construct with it) first.");

        data.B.setZero();

        for (size_t i = 0; i < model.rods.size(); ++i)
        {
            const Linkage::RodNode& node = model.rods[i];
            LinkageData::RodData& rd = data.rods[i];

            if (node.n_act == 0)
                continue;

            gather_local(node, data, rd);
            node.rod.actuation_matrix(rd.q_local, rd.B, rd.Phi_a, rd.routed_actuator_lengths);
            rd.routed_actuator_lengths_valid = true; // routed_actuator_lengths at rd.q_local

            // Rows: this rod's q (q_start..). Columns: each cable's global input input_indices[k]; += as an input may span rods.
            for (int k = 0; k < node.n_act; ++k)
                data.B.block(node.q_start, node.input_indices[k], node.n_dof, 1) += rd.B.col(k);
        }

        add_straight_actuation_matrix(model, data); // straight-line cables' columns
    }

    void compute_actuation_force(const Linkage& model, LinkageData& data)
    {
        compute_actuation_matrix(model, data); // B -- also fills rd.q_local/u_local.

        // tau_a: each rod's own actuation force. Straight-line cables have columns
        // in B but no force here: theirs enters ID (compute_straight_actuator_wrenches).
        data.tau_a.setZero();
        for (size_t i = 0; i < model.rods.size(); ++i)
        {
            const Linkage::RodNode& node = model.rods[i];
            LinkageData::RodData& rd = data.rods[i];

            if (node.n_act == 0)
            {
                rd.tau_act.setZero();
                continue;
            }
            rd.tau_act.noalias() = rd.B * rd.u_local;
            data.tau_a.segment(node.q_start, node.n_dof) += rd.tau_act;
        }
    }

    void compute_actuation_force_jacobians(const Linkage& model, LinkageData& data)
    {
        if (data.q.size() != model.dof() || data.u.size() != model.num_actuators())
            throw std::invalid_argument("compute_actuation_force_jacobians: data is not sized for model -- "
                                        "call LinkageData::resize(model) (or construct with it) first.");

        data.B.setZero();
        data.tau_a.setZero();
        data.dtau_a_dq.setZero();

        for (size_t i = 0; i < model.rods.size(); ++i)
        {
            const Linkage::RodNode& node = model.rods[i];
            LinkageData::RodData& rd = data.rods[i];

            if (node.n_act == 0)
            {
                rd.tau_act.setZero();
                rd.dtau_act_dq.setZero();
                continue;
            }

            gather_local(node, data, rd);
            node.rod.actuation_jacobian(rd.q_local, rd.u_local, rd.tau_act, rd.dtau_act_dq, rd.B,
                                       rd.Phi_a, rd.actuation_scratch, rd.PHI_A, rd.routed_actuator_lengths);
            rd.routed_actuator_lengths_valid = true; // routed_actuator_lengths at rd.q_local

            data.tau_a.segment(node.q_start, node.n_dof) = rd.tau_act;
            data.dtau_a_dq.block(node.q_start, node.q_start, node.n_dof, node.n_dof) = rd.dtau_act_dq;

            // B's columns scatter to node.input_indices[k], not node.q_start + k
            // -- see compute_actuation_matrix's own doc.
            for (int k = 0; k < node.n_act; ++k)
                data.B.block(node.q_start, node.input_indices[k], node.n_dof, 1) += rd.B.col(k);
        }

        // Straight-line cables: their columns of B only. Their forces and force
        // Jacobians enter ID as applied wrenches (compute_straight_actuator_wrenches).
        add_straight_actuation_matrix(model, data);
    }

} // namespace sorosimpp
