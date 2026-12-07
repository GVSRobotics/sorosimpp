"""The Gymnasium environment."""

import numpy as np
import pytest

import sorosimpp as srs

pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from sorosimpp.gym_env import SoRoSimEnv  # noqa: E402


def test_robot_env():
    env = SoRoSimEnv(srs.models.path("cable_arm"), dt=1e-3, n_substeps=10, max_steps=3, action_scale=0.5,
                     reward_fn=lambda obs, u: -float(u @ u))
    assert env.sim.integrator == "implicit"
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape and np.all(obs == 0)
    action = -np.ones(env.n_act)
    for k in range(3):
        obs, reward, terminated, truncated, info = env.step(action)
        assert reward == pytest.approx(-0.25 * env.n_act)
        assert not terminated and truncated == (k == 2) and info["substeps"] == 10
    assert env.sim.time == pytest.approx(0.03)
    assert np.any(obs != 0)


def test_world_env():
    env = SoRoSimEnv(srs.models.world_path("cube_drop"), n_substeps=20)
    assert env.dt == 0.0005 and env.sim.has_contact
    env.reset()
    for _ in range(100):
        obs, *_ = env.step(env.action_space.sample())
    assert len(env.sim.contacts()) > 0 or obs[5] > -0.75


def test_initial_state_option():
    env = SoRoSimEnv(srs.models.path("cable_arm"))
    y0 = np.full(2 * env.dof, 0.01)
    obs, _ = env.reset(options={"y0": y0})
    assert np.array_equal(obs, y0)
    obs, _ = env.reset()
    assert np.all(obs == 0)
    with pytest.raises(ValueError):
        env.reset(options={"y0": np.zeros(3)})


def test_failed_step_terminates():
    env = SoRoSimEnv(srs.models.path("cable_arm"), action_scale=1e30)
    start, _ = env.reset()
    obs, reward, terminated, truncated, info = env.step(np.ones(env.n_act))
    assert terminated and "error" in info and np.array_equal(obs, start)
    obs, _ = env.reset()
    assert np.all(obs == 0)


@pytest.mark.filterwarnings("ignore")
def test_gymnasium_checker():
    check_env(SoRoSimEnv(srs.models.path("cable_arm"), n_substeps=2), skip_render_check=True)
