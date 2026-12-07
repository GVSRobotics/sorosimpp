"""SoRoSim++: simulation of rigid-soft robots.

:class:`Simulation` loads a robot or world file and steps it, with contact, joint limits,
cables and loop closures; :mod:`sorosimpp.models` has sample files.

>>> sim = sorosimpp.Simulation(sorosimpp.models.world_path("cube_drop"))
>>> sim.run(1.0)

:class:`Viewer` shows a simulation in a window, when the package was built with the viewer.

:func:`load_linkage` and :func:`rollout_linkage` work on a model alone, without contact.
SI units; twists and wrenches are ordered [angular; linear].
"""

from importlib.metadata import PackageNotFoundError, version

from . import models
from ._sorosimpp import (
    Contacts,
    DofPartition,
    Energy,
    EquilibriumResult,
    Linkage,
    LinkageData,
    Simulation,
    SimulationState,
    actuation_matrix,
    forward_dynamics,
    gravity_forces,
    inverse_dynamics,
    lie,
    linkage_rollout_num_rows,
    load_linkage,
    mass_matrix,
    rollout_linkage,
    rollout_linkage_into,
)

__all__ = [
    "Contacts",
    "DofPartition",
    "Energy",
    "EquilibriumResult",
    "Linkage",
    "LinkageData",
    "Simulation",
    "SimulationState",
    "actuation_matrix",
    "forward_dynamics",
    "gravity_forces",
    "inverse_dynamics",
    "lie",
    "linkage_rollout_num_rows",
    "load_linkage",
    "mass_matrix",
    "models",
    "rollout_linkage",
    "rollout_linkage_into",
]

try:
    from ._sorosimpp import Viewer
except ImportError:  # built without GLFW, glad or Dear ImGui

    def __getattr__(name):
        if name == "Viewer":
            raise AttributeError(
                "this sorosimpp was built without the viewer; see 'Viewer' in python/README.md"
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

else:
    __all__.append("Viewer")

try:
    __version__ = version("sorosimpp")
except PackageNotFoundError:
    __version__ = "unknown"
