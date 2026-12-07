"""Gymnasium environment on :class:`sorosimpp.Simulation`.

Each step() holds the action for n_substeps engine steps, in one C++ call.

Observation: [q; qd], length 2 * n_dof (SI units).
Action: u / action_scale in [-1, 1], length n_inputs; the given inputs are used.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gym_env requires gymnasium. Install with: pip install 'sorosimpp[gym]'"
    ) from exc

from . import Simulation


class SoRoSimEnv(gym.Env):
    """A control environment on a robot or world file.

    path: robot (.urdf) or world (.world) file.
    dt: engine step (s); None keeps the file's (0.001 for a robot file).
    n_substeps: engine steps per env step.
    max_steps: env steps until truncation.
    action_scale: u (N m, N) at action 1; a number, or one per input.
    reward_fn: reward_fn(obs, u) -> float; None gives 0.
    integrator: 'imex' or 'implicit'; None keeps the file's for a world, and for a robot
        picks implicit Euler when the model has no contact, joint limits or unilateral
        length-controlled actuators, else IMEX.
    sim_options: options of Simulation (package_dirs, control, floating_base, ...).

    The simulation is `env.sim`. An episode terminates when a step fails or the state is
    not finite; the last valid observation is returned, with the message in info["error"].
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        path,
        dt: float | None = None,
        n_substeps: int = 20,
        max_steps: int = 500,
        action_scale=1.0,
        reward_fn=None,
        integrator: str | None = None,
        **sim_options,
    ):
        super().__init__()
        self.sim = Simulation(path, **sim_options)
        self.model = self.sim.model
        self.dof = self.sim.n_dof
        self.n_act = self.sim.n_inputs

        if dt is not None:
            self.sim.dt = float(dt)
        self.dt = self.sim.dt
        if integrator is not None:
            self.sim.integrator = integrator
        elif not str(path).endswith(".world"):
            try:
                self.sim.integrator = "implicit"
            except ValueError:  # the model can have inequality rows
                self.sim.integrator = "imex"

        self.n_substeps = int(n_substeps)
        self.horizon = self.dt * self.n_substeps
        self.max_steps = int(max_steps)
        self.action_scale = action_scale
        self._reward_fn = reward_fn

        self.observation_space = spaces.Box(-np.inf, np.inf, (2 * self.dof,), np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, (self.n_act,), np.float64)
        self._u = np.zeros(self.n_act)
        self._last_obs = self._obs()
        self._step_count = 0

    def _obs(self):
        return np.concatenate([self.sim.q, self.sim.qd])

    def reset(self, *, seed=None, options=None):
        """Reset to [q; qd] = options["y0"], else to the simulation's initial state."""
        super().reset(seed=seed)
        self.sim.reset()
        if options and "y0" in options:
            y0 = np.asarray(options["y0"], dtype=np.float64)
            if y0.shape != (2 * self.dof,):
                raise ValueError(f"y0 must have {2 * self.dof} entries")
            self.sim.set_state(y0[: self.dof], y0[self.dof :])
        self._step_count = 0
        self._last_obs = self._obs()
        return self._last_obs.copy(), {}

    def step(self, action):
        """Hold `action` for n_substeps engine steps."""
        self._u[:] = np.asarray(action, dtype=np.float64).reshape(-1) * self.action_scale
        self.sim.u[:] = self._u
        info = {"substeps": self.n_substeps}
        terminated = False
        try:
            self.sim.step(self.n_substeps)  # all substeps in C++
        except RuntimeError as error:
            terminated = True
            info["error"] = str(error)
        obs = self._obs()
        if terminated or not np.all(np.isfinite(obs)):
            terminated = True
            obs = self._last_obs.copy()
        else:
            self._last_obs = obs.copy()

        self._step_count += 1
        reward = 0.0 if self._reward_fn is None else float(self._reward_fn(obs, self._u))
        return obs, reward, terminated, self._step_count >= self.max_steps, info
