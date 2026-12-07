"""The viewer, where the package has it and a window can open."""

import numpy as np
import pytest

import sorosimpp as srs

if not hasattr(srs, "Viewer"):
    pytest.skip("built without the viewer", allow_module_level=True)


def open_viewer(sim):
    try:
        return srs.Viewer(sim, width=640, height=480)
    except RuntimeError as e:
        if "glfw" in str(e) or "gladLoad" in str(e):
            pytest.skip(f"no display: {e}")
        raise


def test_update_and_screenshot(tmp_path):
    sim = srs.Simulation(srs.models.path("cable_arm"))
    with open_viewer(sim) as viewer:
        viewer.screenshot(tmp_path / "rest.png")
        sim.u[0] = -300.0
        for _ in range(5):
            sim.run(0.05)
            assert viewer.update()
        viewer.screenshot(tmp_path / "pulled.png")
    rest, pulled = ((tmp_path / f).read_bytes() for f in ("rest.png", "pulled.png"))
    assert rest.startswith(b"\x89PNG")
    assert rest != pulled
    assert not viewer.is_open
    assert not viewer.update()


def test_contact_world():
    sim = srs.Simulation(srs.models.world_path("cube_drop"))
    with open_viewer(sim) as viewer:
        sim.run(1.0)
        assert len(sim.contacts()) > 0
        assert viewer.update()


def test_the_simulation_is_not_changed():
    sim = srs.Simulation(srs.models.path("cable_arm"))
    sim.step(10)
    q = np.array(sim.q)
    with open_viewer(sim) as viewer:
        viewer.update()
    assert np.array_equal(sim.q, q)


def test_errors(tmp_path):
    sim = srs.Simulation(srs.models.path("cable_arm"))
    with pytest.raises(TypeError):
        srs.Viewer("cable_arm")
    with open_viewer(sim) as viewer:
        with pytest.raises(RuntimeError, match="another Viewer"):
            srs.Viewer(sim)
        with pytest.raises(ValueError):
            viewer.play(np.zeros((3, sim.n_dof + 1)), np.arange(3.0))
        with pytest.raises(ValueError):
            viewer.screenshot(tmp_path / "missing" / "a.png")
    with pytest.raises(RuntimeError, match="closed"):
        viewer.show()
