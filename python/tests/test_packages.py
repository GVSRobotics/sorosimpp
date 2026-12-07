"""package:// files of a URDF: found in its own package without package_dirs."""

import pytest

import sorosimpp as srs

# A tetrahedron.
MESH = """v 0 0 0
v 0.1 0 0
v 0 0.1 0
v 0 0 0.1
f 1 3 2
f 1 2 4
f 1 4 3
f 2 3 4
"""


def make_package(folder, name, mesh_package=None, package_xml=True):
    """A one-link robot package whose collision mesh is package://<mesh_package>/meshes/a.obj."""
    (folder / "urdf").mkdir(parents=True)
    (folder / "meshes").mkdir()
    (folder / "meshes" / "a.obj").write_text(MESH)
    if package_xml:
        (folder / "package.xml").write_text(f"<package format='2'>\n  <name> {name} </name>\n</package>")
    mesh = f"<geometry><mesh filename='package://{mesh_package or name}/meshes/a.obj'/></geometry>"
    urdf = folder / "urdf" / "robot.urdf"
    urdf.write_text(
        "<robot name='r'><link name='base'/><link name='arm'><inertial><mass value='1'/>"
        "<inertia ixx='1' ixy='0' ixz='0' iyy='1' iyz='0' izz='1'/></inertial>"
        f"<visual>{mesh}</visual><collision>{mesh}</collision></link>"
        "<joint name='j' type='continuous'><parent link='base'/><child link='arm'/><axis xyz='0 0 1'/></joint></robot>"
    )
    return urdf


def test_folder_with_another_name(tmp_path):
    urdf = make_package(tmp_path / "my_arm-main", "my_arm")
    assert "r/arm" in srs.Simulation(urdf).geometry_names


def test_relative_path(tmp_path, monkeypatch):
    make_package(tmp_path / "my_arm-main", "my_arm")
    monkeypatch.chdir(tmp_path / "my_arm-main" / "urdf")
    assert "r/arm" in srs.Simulation("robot.urdf").geometry_names


def test_folder_with_the_packages_name(tmp_path):
    urdf = make_package(tmp_path / "my_arm", "my_arm", package_xml=False)
    assert "r/arm" in srs.Simulation(urdf).geometry_names


def test_package_next_to_it(tmp_path):
    make_package(tmp_path / "meshes_pkg", "meshes_pkg")
    urdf = make_package(tmp_path / "my_arm-main", "my_arm", mesh_package="meshes_pkg")
    assert "r/arm" in srs.Simulation(urdf).geometry_names


def test_package_dirs_go_first(tmp_path):
    urdf = make_package(tmp_path / "a" / "my_arm-main", "my_arm")
    make_package(tmp_path / "b" / "my_arm", "my_arm")
    (tmp_path / "b" / "my_arm" / "meshes" / "a.obj").write_text("not a mesh")
    with pytest.raises(Exception):
        srs.Simulation(urdf, package_dirs=[tmp_path / "b"])


def test_another_package_is_not_taken(tmp_path):
    urdf = make_package(tmp_path / "my_arm-main", "my_arm", mesh_package="other")
    with pytest.raises(RuntimeError, match="package://other/meshes/a.obj"):
        srs.Simulation(urdf)


def test_viewer_warns_about_missing_meshes(tmp_path):
    if not hasattr(srs, "Viewer"):
        pytest.skip("built without the viewer")
    sim = srs.Simulation(make_package(tmp_path / "x", "my_arm", mesh_package="other"), collision=False)
    with pytest.warns(UserWarning, match="1 visual mesh"):
        try:
            srs.Viewer(sim, width=320, height=240).close()
        except RuntimeError:
            pass  # no display
