"""The model-level rollout and the lie functions."""

import numpy as np
import pytest

import sorosimpp as srs


@pytest.mark.parametrize("name", srs.models.names())
def test_rollout_runs_on_every_sample_robot(name):
    model = srs.load_linkage(srs.models.path(name))
    data = srs.LinkageData(model)
    # Start inside the joint limits: q = 0 is outside some (FR3 joint 4, the gantry's z slide).
    for i, lower, upper in model.joint_limits:
        data.q[i] = min(max(0.0, lower), upper)
    q, qd, qdd, u, t = srs.rollout_linkage(model, data, 1e-3, 0.02, np.zeros(model.n_inputs))
    assert q.shape == qd.shape == qdd.shape == (21, model.dof)
    assert np.all(np.isfinite(q)) and np.array_equal(q[-1], data.q)
    assert np.allclose(t, np.arange(21) * 1e-3)


def test_joint_limits_in_the_rollout():
    path = srs.models.path("limited_pendulum")
    model = srs.load_linkage(path)
    shoulder = 0
    q, *_ = srs.rollout_linkage(model, srs.LinkageData(model), 1e-3, 1.0, np.zeros(0))
    assert q[:, shoulder].max() < 0.61
    with pytest.raises(ValueError, match="implicit Euler"):
        srs.rollout_linkage(model, srs.LinkageData(model), 1e-3, 0.1, np.zeros(0), integrator="implicit")
    free = srs.load_linkage(path, joint_limits=False)
    q, *_ = srs.rollout_linkage(free, srs.LinkageData(free), 1e-3, 1.0, np.zeros(0))
    assert q[:, shoulder].max() > 0.7
    with pytest.raises(ValueError, match="integrator"):
        srs.rollout_linkage(free, srs.LinkageData(free), 1e-3, 0.1, np.zeros(0), integrator="other")


def test_loop_closure_in_the_rollout():
    model = srs.load_linkage(srs.models.path("four_bar"))
    assert model.n_loop_closures == 1 and model.n_joint_limits == 3
    data = srs.LinkageData(model)
    data.qd[0] = 0.0
    q, *_ = srs.rollout_linkage(model, data, 1e-3, 0.2, np.zeros(0))
    assert np.all(np.isfinite(q))


def test_integrators_agree():
    model = srs.load_linkage(srs.models.path("cable_arm"))
    u = np.zeros(model.n_inputs)
    u[0] = -0.5
    ends = [
        srs.rollout_linkage(model, srs.LinkageData(model), 2e-4, 0.1, u, integrator=name)[0][-1]
        for name in ("implicit", "imex")
    ]
    assert np.linalg.norm(ends[0] - ends[1]) < 0.02 * np.linalg.norm(ends[0])


def test_buffers_and_sizes_are_checked():
    model = srs.load_linkage(srs.models.path("cable_arm"))
    other = srs.load_linkage(srs.models.path("soft_pendulum"))
    data = srs.LinkageData(model)
    n, m = model.dof, model.n_inputs
    u = np.zeros(m)
    rows = srs.linkage_rollout_num_rows(1e-3, 0.01)
    good = [np.zeros((rows, n)), np.zeros((rows, n)), np.zeros((rows, n)), np.zeros((rows, m)), np.zeros(rows)]
    assert srs.rollout_linkage_into(model, data, 1e-3, 0.01, u, *good) == rows == 11
    bad = [np.zeros((rows, n - 1))] + good[1:]
    with pytest.raises(ValueError, match="q_out"):
        srs.rollout_linkage_into(model, data, 1e-3, 0.01, u, *bad)
    with pytest.raises(TypeError):
        srs.rollout_linkage_into(model, data, 1e-3, 0.01, u, good[0].astype(np.float32), *good[1:])
    with pytest.raises(ValueError, match="u has"):
        srs.rollout_linkage(model, data, 1e-3, 0.01, np.zeros(m + 1))
    with pytest.raises(ValueError, match="another model"):
        srs.rollout_linkage(other, data, 1e-3, 0.01, np.zeros(0))
    with pytest.raises(ValueError, match="another model"):
        srs.mass_matrix(other, data)
    with pytest.raises(ValueError):
        srs.rollout_linkage(model, data, 0.0, 0.01, u)


def test_lie():
    v = np.array([0.1, -0.2, 0.3, 0.4, 0.5, -0.6])
    g = srs.lie.exp_SE3(v)
    assert np.allclose(srs.lie.log_SE3(g), v)
    assert np.allclose(srs.lie.vee(srs.lie.hat(v)), v)
    assert np.allclose(g @ srs.lie.inverse_SE3(g), np.eye(4))
    assert np.allclose(srs.lie.Adjoint_SE3(g) @ srs.lie.Adjoint_SE3(srs.lie.inverse_SE3(g)), np.eye(6))
