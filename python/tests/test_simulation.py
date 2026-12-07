"""Simulation: physics facts, state handling, views, errors and threads."""

import threading
import time

import numpy as np
import pytest

import sorosimpp as srs

G = 9.81


def world(name):
    return srs.Simulation(srs.models.world_path(name))


def robot(name, **options):
    return srs.Simulation(srs.models.path(name), **options)


def inverse(g):
    return srs.lie.inverse_SE3(g)


@pytest.fixture
def pendulum(tmp_path):
    """A rigid pendulum (1.5 kg, centre at 0.4 m) hinged about world y, horizontal at q = 0."""
    file = tmp_path / "pendulum.urdf"
    file.write_text(
        """<robot name="pendulum"><link name="base"/>
        <joint name="hinge" type="continuous"><parent link="base"/><child link="bob"/><axis xyz="0 1 0"/></joint>
        <link name="bob"><inertial><origin xyz="0.4 0 0"/><mass value="1.5"/>
        <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial></link></robot>"""
    )
    return srs.Simulation(file)


# ---- Physics


def test_free_fall():
    sim = world("cube_drop")
    n = 400
    sim.step(n)
    T = n * sim.dt
    assert sim.time == pytest.approx(T)
    # Semi-implicit Euler: v = -g T exactly, the drop is g dt^2 (1 + ... + n).
    assert np.allclose(sim.link_velocity("cube"), [0, 0, 0, 0, 0, -G * T], atol=1e-10)
    z = sim.link_pose("cube")[2, 3]
    assert z == pytest.approx(0.75 - G * sim.dt**2 * n * (n + 1) / 2, abs=1e-10)
    assert np.allclose(sim.momentum()[3:], [0, 0, -1.0 * G * T], atol=1e-10)
    e = sim.energy()
    assert e.kinetic == pytest.approx(0.5 * (G * T) ** 2)
    assert e.gravitational == pytest.approx(G * z)
    assert e.total == pytest.approx(e.kinetic + e.potential)
    assert len(sim.contacts()) == 0


def test_resting_contact():
    sim = world("cube_drop")
    sim.run(3.0)
    assert np.allclose(sim.contact_wrench("cube/cube")[3:], [0, 0, G], atol=1e-3)
    assert np.allclose(sim.contact_wrench("floor"), -sim.contact_wrench("cube"), atol=1e-12)
    c = sim.contacts()
    assert len(c) == 4
    assert c.name_A == ["floor"] * 4 and c.name_B == ["cube/cube"] * 4
    assert [sim.geometry_names[i] for i in c.geometry_B] == c.name_B
    assert c.force.shape == c.position.shape == c.normal.shape == c.moment.shape == (4, 3)
    assert np.allclose(c.force.sum(axis=0), [0, 0, G], atol=1e-3)  # on B, the cube
    assert np.allclose(c.normal, [0, 0, 1])
    assert np.allclose(c.depth, G / 4 / 6.0e5, rtol=1e-3)  # spring force m g / 4 per corner
    assert np.allclose(np.abs(c.position[:, :2]), 0.05, atol=1e-3)


def test_pendulum_energy_and_period(pendulum):
    inertia = 0.02 + 1.5 * 0.4**2
    q0 = np.pi / 2 + 0.05  # straight down at pi / 2
    drifts = []
    for dt in (2e-4, 1e-4):
        pendulum.dt = dt
        pendulum.set_initial_state(np.array([q0]), np.array([0.0]))
        e0 = pendulum.energy()
        assert e0.kinetic == 0.0
        assert e0.gravitational == pytest.approx(-1.5 * G * 0.4 * np.sin(q0))
        swing = e0.total + 1.5 * G * 0.4  # above the lowest point
        pendulum.run(0.3)
        qd = pendulum.qd[0]
        assert pendulum.energy().kinetic == pytest.approx(0.5 * inertia * qd**2)
        drifts.append(abs(pendulum.energy().total - e0.total) / swing)
    assert drifts[1] < 1e-3
    assert drifts[1] < 0.6 * drifts[0] + 1e-12  # first order in dt

    period = 2 * np.pi * np.sqrt(inertia / (1.5 * G * 0.4))  # small swings
    pendulum.reset()
    n = round(period / pendulum.dt)
    pendulum.step(n)
    assert pendulum.q[0] == pytest.approx(q0, abs=2e-4)


def test_external_wrench_changes_momentum(tmp_path):
    file = tmp_path / "ball.urdf"
    file.write_text(
        """<robot name="ball"><link name="ball"><inertial><mass value="2"/>
        <inertia ixx="0.03" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.03"/></inertial></link></robot>"""
    )
    sim = srs.Simulation(file, floating_base=True, gravity=(0, 0, 0))
    force, moment = np.array([2.0, -1.0, 3.0]), np.array([0.0, 0.0, 0.1])
    sim.set_external_wrench("ball", force, moment)
    sim.run(0.1)
    assert np.allclose(sim.momentum()[3:], force * 0.1, rtol=1e-3)
    spin = sim.link_velocity("ball")[:3]
    assert np.allclose(0.03 * spin, moment * 0.1, atol=1e-5)
    before = sim.momentum()[3:].copy()
    sim.clear_external_wrench()
    sim.run(0.1)
    assert np.allclose(sim.momentum()[3:], before, rtol=1e-3)
    # At a point off the centre the force has a moment too.
    sim.reset()
    sim.set_external_wrench("ball", [0, 0, 1.0], point=[0.1, 0, 0])
    sim.step()
    assert np.allclose(sim.link_velocity("ball")[:3], [0, -0.1 / 0.03 * sim.dt, 0], atol=1e-9)


@pytest.mark.parametrize("X", [None, 0.0, 0.073, 0.15])
def test_jacobian_by_finite_difference(X):
    sim = robot("limited_pendulum")
    rng = np.random.default_rng(1)
    q = 0.3 * rng.standard_normal(sim.n_dof)
    qd = rng.standard_normal(sim.n_dof)
    sim.set_state(q, qd)
    J = sim.link_jacobian("tip", X)
    assert J.shape == (6, sim.n_dof)
    assert np.allclose(J @ qd, sim.link_velocity("tip", X), atol=1e-12)
    h = 1e-6
    fd = np.empty_like(J)
    for i in range(sim.n_dof):
        dq = np.zeros(sim.n_dof)
        dq[i] = h
        sim.set_state(q + dq, qd)
        plus = sim.link_pose("tip", X)
        sim.set_state(q - dq, qd)
        minus = sim.link_pose("tip", X)
        fd[:, i] = srs.lie.log_SE3(inverse(minus) @ plus) / (2 * h)
    assert np.allclose(J, fd, atol=1e-7)


def test_dynamics_functions():
    sim = robot("cable_arm")
    rng = np.random.default_rng(2)
    n, m = sim.n_dof, sim.n_inputs
    q, qd, u = 0.1 * rng.standard_normal(n), rng.standard_normal(n), -rng.random(m)
    sim.set_state(q, qd)
    sim.u[:] = u
    M = sim.mass_matrix()
    assert np.allclose(M, M.T, atol=1e-12)
    assert sim.energy().kinetic == pytest.approx(0.5 * qd @ M @ qd)
    K, D = sim.model.stiffness, sim.model.damping
    assert sim.energy().elastic == pytest.approx(0.5 * q @ K @ q)

    # Inverse dynamics of the forward dynamics gives back the input force.
    qdd = sim.forward_dynamics()
    tau = sim.inverse_dynamics(qdd) + K @ q + D @ qd
    assert np.allclose(tau, sim.actuation_matrix() @ u, atol=1e-8)
    # qdd is affine in u, and inverse dynamics in qdd.
    assert np.allclose(sim.inverse_dynamics(qdd) - sim.inverse_dynamics(np.zeros(n)), M @ qdd, rtol=1e-6)
    zero = sim.forward_dynamics(np.zeros(m))
    assert np.allclose(M @ (qdd - zero), sim.actuation_matrix() @ u, atol=1e-8)

    # G is the gradient of the gravity energy.
    h = 1e-6
    fd = np.empty(n)
    for i in range(n):
        dq = np.zeros(n)
        dq[i] = h
        sim.set_state(q + dq, qd)
        plus = sim.energy().gravitational
        sim.set_state(q - dq, qd)
        fd[i] = (plus - sim.energy().gravitational) / (2 * h)
    assert np.allclose(sim.gravity_forces(q), fd, atol=1e-7)

    # The module functions on a model and its data agree.
    sim.set_state(q, qd)
    model = srs.load_linkage(srs.models.path("cable_arm"))
    data = srs.LinkageData(model)
    data.q[:], data.qd[:], data.u[:] = q, qd, u
    assert np.allclose(srs.mass_matrix(model, data), M, atol=1e-14)
    assert np.allclose(srs.gravity_forces(model, data), sim.gravity_forces(), atol=1e-14)
    assert np.allclose(srs.forward_dynamics(model, data), qdd, rtol=1e-10)
    assert np.allclose(srs.inverse_dynamics(model, data), sim.inverse_dynamics(qdd), atol=1e-8)
    assert np.allclose(srs.actuation_matrix(model, data), sim.actuation_matrix(), atol=1e-14)


def test_dynamics_functions_leave_the_simulation_unchanged():
    a, b = robot("cable_arm"), robot("cable_arm")
    for sim in (a, b):
        sim.u[:] = -0.5
        sim.run(0.02)
    a.forward_dynamics()
    a.inverse_dynamics(np.ones(a.n_dof))
    a.mass_matrix()
    a.gravity_forces()
    a.equilibrium()
    for sim in (a, b):
        sim.run(0.02)
    assert np.array_equal(a.q, b.q)


def test_equilibrium():
    sim = robot("cable_arm")
    u = np.zeros(sim.n_inputs)
    u[0] = -0.5
    r = sim.equilibrium(u=u)
    assert r.converged and r.status == "converged" and r.force_norm < 1e-9
    assert np.all(sim.q == 0)
    B = sim.actuation_matrix(r.q)
    assert np.allclose(sim.gravity_forces(r.q) + sim.model.stiffness @ r.q, B @ u, atol=1e-8)
    # At rest there: the simulation stays.
    sim.set_state(r.q, np.zeros(sim.n_dof))
    sim.u[:] = u
    sim.run(0.1)
    assert np.allclose(sim.q, r.q, atol=1e-8)


def test_equilibrium_unsupported_models():
    with pytest.raises(ValueError, match="contact"):
        world("cube_drop").equilibrium()
    with pytest.raises(ValueError, match="joint limits"):
        robot("limited_pendulum").equilibrium()
    with pytest.raises(ValueError, match="unilateral"):
        robot("length_tendon").equilibrium()
    with pytest.raises(ValueError, match="method"):
        robot("cable_arm").equilibrium(method="other")
    beam = robot("soft_cantilever")
    r = beam.equilibrium(ignore_contact=True, method="dogleg", max_iterations=200)
    assert r.converged
    assert beam.link_pose("rod", 0.5)[2, 3] == pytest.approx(0.0)  # the simulation did not move


def test_joint_limit_holds():
    sim = robot("limited_pendulum")
    assert sim.model.n_joint_limits == 2 and sim.integrator == "imex"
    sim.run(2.0)
    shoulder = sim.q[sim.coordinates("shoulder")]
    assert shoulder.shape == (1,) and shoulder[0] == pytest.approx(0.6, abs=5e-3)
    with pytest.raises(ValueError, match="implicit"):
        sim.integrator = "implicit"
    free = robot("limited_pendulum", joint_limits=False)
    free.integrator = "implicit"
    free.run(0.1)


# ---- Commands and inputs


def test_motion_commands():
    sim = robot("serial_soft_arm")
    driven = sim.model.dof_partition.driven_dofs
    assert driven
    command = np.zeros(sim.n_dof)
    command[driven[0]] = 0.2
    sim.set_velocity_command(command)
    sim.run(0.1)
    assert sim.q[driven[0]] == pytest.approx(0.02, abs=1e-9)
    assert np.any(sim.u[sim.model.dof_partition.solved_inputs] != 0)  # holding efforts
    sim.set_position_command(command * 0.1)
    sim.step()
    assert np.allclose(sim.q[driven], command[driven] * 0.1, atol=1e-12)
    sim.set_position_command(None)
    sim.set_velocity_command(None)
    with pytest.raises(ValueError):
        sim.set_velocity_command(np.zeros(2))
    sim.reset()
    sim.step()
    assert np.all(sim.q[driven] == 0)


def test_length_control():
    sim = robot("length_tendon", gravity=(0, 0, 0))
    assert sim.model.dof_partition.length_inputs == [0]
    sim.displacement_command[0] = 0.01  # reels in 10 mm
    sim.run(1.0)
    assert sim.link_pose("backbone", 0.3)[0, 3] == pytest.approx(0.29, abs=1e-5)
    assert sim.u[0] < 0


def test_input_moves_the_arm():
    sim = robot("cable_arm")
    assert len(sim.input_names) == sim.n_inputs
    sim.u[0] = -1.0
    sim.run(0.2)
    assert np.linalg.norm(sim.q) > 1e-3
    assert sim.u[0] == -1.0


# ---- State, views


def test_save_load_is_deterministic():
    sim = world("cube_drop")
    sim.set_state(np.array([0.1, 0.2, 0.0, 0, 0, 0.0]), np.array([0.5, 0, 0, 0.2, 0, 0.0]))
    sim.run(0.45)  # in contact
    state = sim.save_state()
    assert state.time == sim.time and np.array_equal(state.q, sim.q)
    runs = []
    for _ in range(2):
        sim.load_state(state)
        assert sim.time == state.time
        sim.run(0.2)
        runs.append((sim.q.copy(), sim.qd.copy(), sim.time))
    assert np.array_equal(runs[0][0], runs[1][0])
    assert np.array_equal(runs[0][1], runs[1][1])
    assert runs[0][2] == runs[1][2]
    with pytest.raises(ValueError):
        robot("cable_arm").load_state(state)


def test_reset_is_deterministic():
    sim = world("cube_drop")
    q0 = np.array([0.3, 0.2, 0.1, 0, 0, 0.0])
    sim.set_initial_state(q0, np.zeros(6))
    sim.run(0.5)
    first = sim.q.copy()
    sim.reset()
    assert sim.time == 0 and np.array_equal(sim.q, q0)
    sim.run(0.5)
    assert np.array_equal(sim.q, first)


def test_views_are_zero_copy():
    sim = robot("cable_arm")
    q, u = sim.q, sim.u
    assert np.shares_memory(q, sim.q) and np.shares_memory(u, sim.u)
    u[:] = -0.2
    assert np.all(sim.u == -0.2)
    sim.run(0.05)
    assert np.array_equal(q, sim.q) and np.any(q != 0)
    sim.reset()
    assert np.all(q == 0) and np.all(u == 0)  # the memory stays the same
    with pytest.raises(ValueError):
        q[0] = 1.0
    expected = sim.q.copy()
    del sim
    assert np.array_equal(q, expected)  # the view keeps the simulation alive
    K = srs.load_linkage(srs.models.path("cable_arm")).stiffness
    assert K.shape == (21, 21) and np.trace(K) > 0


def test_rollout_matches_stepping():
    a, b = robot("cable_arm"), robot("cable_arm")
    rng = np.random.default_rng(3)
    U = -rng.random((20, a.n_inputs))
    q, qd, u, t = a.rollout(U, substeps=3)
    assert q.shape == qd.shape == (21, a.n_dof) and u.shape == (21, a.n_inputs) and t.shape == (21,)
    for k in range(20):
        b.u[:] = U[k]
        b.step(3)
        assert np.array_equal(q[k + 1], b.q) and np.array_equal(qd[k + 1], b.qd)
        assert np.array_equal(u[k + 1], U[k])
        assert t[k + 1] == pytest.approx(b.time)
    assert np.all(q[0] == 0)
    assert np.array_equal(a.q, b.q)


def test_rollout_into_buffers():
    sim = world("cube_drop")
    N = 1500
    q_out = np.zeros((N + 1, sim.n_dof))
    q, qd, u, t = sim.rollout(np.zeros((N, 0)), q_out=q_out)
    assert np.shares_memory(q, q_out) and np.array_equal(q_out[-1], sim.q)
    assert np.allclose(qd[100], [0, 0, 0, 0, 0, -G * t[100]], atol=1e-9)
    assert len(sim.contacts()) > 0 or q_out[-1, 5] > -0.75  # reached the floor
    with pytest.raises(ValueError, match="q_out"):
        sim.rollout(np.zeros((N, 0)), q_out=np.zeros((N, sim.n_dof)))
    with pytest.raises(TypeError):
        sim.rollout(np.zeros((N, 0)), q_out=np.zeros((N + 1, sim.n_dof), dtype=np.float32))
    with pytest.raises(TypeError):
        sim.rollout(np.zeros((N, 0)), q_out=np.zeros((N + 1, sim.n_dof), order="F"))
    with pytest.raises(ValueError, match="u must"):
        sim.rollout(np.zeros((N, 3)))


def test_rollout_commands():
    arm = robot("serial_soft_arm")
    driven = arm.model.dof_partition.driven_dofs
    velocity = np.zeros((50, arm.n_dof))
    velocity[:, driven[0]] = 0.1
    q, *_ = arm.rollout(np.zeros((50, arm.n_inputs)), velocity=velocity)
    assert q[-1, driven[0]] == pytest.approx(0.1 * 50 * arm.dt)
    tendon = robot("length_tendon", gravity=(0, 0, 0))
    displacement = np.zeros((1000, 2))
    displacement[:, 0] = 0.005
    _, _, u, _ = tendon.rollout(np.zeros((1000, 2)), displacement=displacement)
    assert u[-1, 0] < 0
    assert tendon.link_pose("backbone", 0.3)[0, 3] == pytest.approx(0.295, abs=1e-5)


# ---- Errors


def test_failed_step_raises():
    sim = world("cube_drop")
    state = sim.save_state()
    sim.set_state(sim.q, np.full(6, np.nan))
    with pytest.raises(RuntimeError, match="non-finite"):
        sim.step()
    with pytest.raises(RuntimeError, match="non-finite"):
        sim.run(0.1)
    sim.load_state(state)
    sim.step(10)
    assert np.all(np.isfinite(sim.q))


def test_argument_errors():
    sim = world("cube_drop")
    for call in (sim.link_pose, sim.link_jacobian, sim.contact_wrench, sim.coordinates):
        with pytest.raises(ValueError, match="nothing"):
            call("nothing")
    with pytest.raises(ValueError):
        sim.link_pose("cube", 0.1)  # not a soft link
    with pytest.raises(ValueError):
        sim.set_external_wrench("nothing", [0, 0, 1])
    with pytest.raises(ValueError):
        sim.set_state(np.zeros(5), np.zeros(6))
    with pytest.raises(ValueError):
        sim.dt = 0.0
    with pytest.raises(ValueError):
        sim.formulation = "other"
    with pytest.raises(ValueError):
        sim.integrator = "implicit"
    with pytest.raises(FileNotFoundError):
        srs.Simulation("missing.urdf")
    with pytest.raises(FileNotFoundError):
        srs.load_linkage("missing.urdf")
    with pytest.raises(ValueError, match="world file"):
        srs.Simulation(srs.models.world_path("cube_drop"), floating_base=True)
    with pytest.raises(ValueError, match="poses"):
        srs.Simulation(srs.models.path("cable_arm"), poses={"a": np.eye(4)})
    with pytest.raises(ValueError, match="control"):
        srs.Simulation(srs.models.path("cable_arm"), control={"a": "b"})


def test_world_poses_option():
    pose = np.eye(4)
    pose[:3, 3] = [1.0, 2.0, 3.0]
    sim = srs.Simulation(srs.models.world_path("cube_drop"), poses={"cube": pose})
    assert np.allclose(sim.link_pose("cube"), pose)


# ---- Threads


def test_run_releases_the_gil():
    sim = world("soft_rod_drop")
    thread = threading.Thread(target=lambda: sim.run(2.0))
    start = time.perf_counter()
    thread.start()
    ticks, last, longest = 0, time.perf_counter(), 0.0
    while thread.is_alive():
        time.sleep(0.001)
        ticks += 1
        now = time.perf_counter()
        longest, last = max(longest, now - last), now
    thread.join()
    total = time.perf_counter() - start
    assert sim.time == pytest.approx(2.0)
    if total < 0.1:
        pytest.skip("the run is too short to tell")
    assert ticks > 5 and longest < 0.5 * total


def test_one_simulation_is_not_shared_between_running_threads():
    sim = world("soft_rod_drop")
    thread = threading.Thread(target=lambda: sim.run(1.0))
    thread.start()
    raised = False
    while thread.is_alive() and not raised:
        try:
            sim.energy()
        except RuntimeError as error:
            raised = "another thread" in str(error)
    thread.join()
    assert raised
    sim.energy()


def test_simulations_in_parallel_threads():
    sims = [world("cube_drop") for _ in range(4)]
    threads = [threading.Thread(target=lambda s=s: s.run(0.6)) for s in sims]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for s in sims[1:]:
        assert np.array_equal(s.q, sims[0].q)


# ---- Samples


@pytest.mark.parametrize("name", srs.models.world_names())
def test_sample_worlds(name):
    sim = world(name)
    sim.step(20)
    assert np.all(np.isfinite(sim.q))
    assert all(sim.geometry_names) and len(set(sim.link_names)) == len(sim.link_names)
    for link in sim.link_names:
        assert np.allclose(sim.link_pose(link)[3], [0, 0, 0, 1])


def test_world_names():
    assert "cube_drop" in srs.models.world_names()
    with pytest.raises(ValueError):
        srs.models.world_path("missing")
