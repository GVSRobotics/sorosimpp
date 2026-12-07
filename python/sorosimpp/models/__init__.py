"""Sample robots and worlds shipped with the package.

>>> sorosimpp.Simulation(sorosimpp.models.world_path("cube_drop"))
>>> sorosimpp.Simulation(sorosimpp.models.path("cable_arm"))
"""

from pathlib import Path

_PACKAGED = Path(__file__).resolve().parent
_REPOSITORY = Path(__file__).resolve().parents[3] / "models"  # editable install


def _root() -> Path:
    return _PACKAGED if (_PACKAGED / "robots").is_dir() else _REPOSITORY


def names() -> list[str]:
    """The available robots."""
    robots = _root() / "robots"
    return sorted(d.name for d in robots.iterdir() if (d / f"{d.name}.urdf").is_file())


def path(name: str) -> str:
    """The robot file of `name`."""
    file = _root() / "robots" / name / f"{name}.urdf"
    if not file.is_file():
        raise ValueError(f"no sample robot '{name}'; available: {', '.join(names())}")
    return str(file)


def world_names() -> list[str]:
    """The available worlds."""
    return sorted(f.stem for f in (_root() / "worlds").glob("*.world"))


def world_path(name: str) -> str:
    """The world file of `name`."""
    file = _root() / "worlds" / f"{name}.world"
    if not file.is_file():
        raise ValueError(f"no sample world '{name}'; available: {', '.join(world_names())}")
    return str(file)
