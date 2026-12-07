"""Generates gantry_gripper.urdf: the soft-rigid gripper (../soft_rigid_gripper/soft_rigid_gripper.urdf, used as is) on
an industrial pick-and-place gantry. Chain: fixed frame -> prismatic X (carriage on the overhead beam) -> prismatic Z
(vertical ram) -> revolute about the vertical (wrist) -> palm, upside down, fingers hanging. The three gantry joints
are motion-controlled (the world file's <actuator> block); the tendon input closes the fingers.

The gantry's own links have visuals and inertia only (no collision shapes): only the palm, the phalanges and the
object touch. The frame link also draws fine floor registration marks for the pick and place stations, visual only.

    python models/robots/gantry_gripper/make_gantry_gripper.py
"""
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'soft_rigid_gripper' / 'soft_rigid_gripper.urdf'
# Flexure material damping [Pa s]. The source gripper's 2e3 leaves the finger's first mode (~7 Hz) at ~1 % damping, so
# it rings after every jolt; 1.5e5 gives one ~40 % overshoot and settles in ~0.3 s (damping ratio ~0.3).
FLEX_DAMPING = '1.5e5'
# Phalanx colour: a neutral mid grey instead of the source's orange, which sits inside the jet
# colormap and hid the flexures' strain colours (strain=epsxx).
PHALANX_RGBA = '0.60 0.62 0.65 1'

BEAM_Z = 0.80          # overhead beam axis height [m]
POST_X = 0.42          # posts at x = +-POST_X
PICK, PLACE = (-0.20, 0.0), (0.20, 0.0)   # station centres on the floor (the scene's defaults)

ALU, DARK, STEEL, BLUE = '0.76 0.79 0.82 1', '0.17 0.20 0.24 1', '0.47 0.53 0.59 1', '0.19 0.32 0.44 1'
SLOT, PICK_MARK, PLACE_MARK = '0.28 0.32 0.36 1', '0.66 0.48 0.18 1', '0.20 0.47 0.49 1'


def box(name, xyz, size, rgba, rpy='0 0 0'):
    return (f'    <visual name="{name}"><origin xyz="{xyz}" rpy="{rpy}"/><geometry><box size="{size}"/></geometry>'
            f'<material name="{name}"><color rgba="{rgba}"/></material></visual>\n')


def cyl(name, xyz, r, L, rgba, rpy='0 0 0'):
    return (f'    <visual name="{name}"><origin xyz="{xyz}" rpy="{rpy}"/><geometry><cylinder radius="{r}" length="{L}"/>'
            f'</geometry><material name="{name}"><color rgba="{rgba}"/></material></visual>\n')


def inertial(m, xyz='0 0 0', i=1e-3):
    return (f'    <inertial><origin xyz="{xyz}"/><mass value="{m}"/>'
            f'<inertia ixx="{i}" iyy="{i}" izz="{i}" ixy="0" ixz="0" iyz="0"/></inertial>\n')


def station(name, centre, yaw, colour):
    """Eight slim L-corner strokes leave the receiving area and fingers unobstructed."""
    x, y = centre
    angle = math.radians(yaw)
    co, si = math.cos(angle), math.sin(angle)
    out = ''
    for sx in (-1, 1):
        for sy in (-1, 1):
            for axis, (u, v, w, h) in enumerate(((sx * .046, sy * .055, .020, .002),
                                                (sx * .055, sy * .046, .002, .020))):
                out += box(f'{name}_{sx}_{sy}_{axis}',
                           f'{x + co * u - si * v:.7f} {y + si * u + co * v:.7f} .00035',
                           f'{w} {h} .0007', colour, f'0 0 {angle:.9f}')
    # A double index at the +x edge makes the requested orientation unambiguous.
    for side in (-1, 1):
        u, v = .065, side * .006
        out += box(f'{name}_index_{side}', f'{x + co*u - si*v:.7f} {y + si*u + co*v:.7f} .00035',
                   '.008 .002 .0007', colour, f'0 0 {angle:.9f}')
    return out


def main():
    g = SRC.read_text(encoding='utf-8')
    body = g[g.index('<link name="palm">'):g.index('</robot>')]
    body = body.replace('filename="meshes/', 'filename="../soft_rigid_gripper/meshes/')
    body = re.sub(r'damping="[^"]*"', f'damping="{FLEX_DAMPING}"', body)        # the flexures (only damped bodies)
    body = body.replace('<material name="phalanx"><color rgba="0.85 0.55 0.20 1"/>',
                        f'<material name="phalanx"><color rgba="{PHALANX_RGBA}"/>')

    frame = '  <link name="frame">\n' + inertial(50.0, i=1.0)
    for s in (-1, 1):                                       # extrusions, anchored feet, end plates
        x = s * POST_X
        frame += box(f'post{s:+d}', f'{x} 0 {BEAM_Z / 2}', f'0.06 0.06 {BEAM_Z + 0.06}', ALU)
        for dx in (-.017, .017):
            frame += box(f'post_slot{s}_{dx}', f'{x+dx} -.0304 {BEAM_Z/2}', '.003 .001 .76', SLOT)
        frame += box(f'foot{s:+d}', f'{x} 0 0.009', '0.15 0.19 0.018', DARK)
        for dx in (-.052, .052):
            for dy in (-.068, .068):
                frame += cyl(f'anchor_{s}_{dx}_{dy}', f'{x+dx} {dy} .020', .005, .004, STEEL)
        frame += box(f'cap{s:+d}', f'{x} 0 {BEAM_Z + 0.045}', '0.09 0.09 0.012', DARK)
        frame += box(f'beam_bracket{s}', f'{x} -.047 {BEAM_Z-.015}', '.085 .012 .12', BLUE)
        for dx in (-.025, .025):
            for dz in (-.047, .027):
                frame += cyl(f'beam_bolt_{s}_{dx}_{dz}', f'{x+dx} -.055 {BEAM_Z+dz}',
                             .0035, .004, STEEL, f'{math.pi/2} 0 0')
    frame += box('beam', f'0 0 {BEAM_Z}', f'{2 * POST_X + 0.056} 0.08 0.08', ALU)   # 2 mm short of the posts' outer faces (no z-fighting)
    for dz in (-.024, .024):
        frame += box(f'rail_{dz}', f'0 -.045 {BEAM_Z+dz}', f'{2*POST_X-.07} .010 .010', STEEL)
    frame += cyl('x_drive_screw', f'0 -.052 {BEAM_Z}', .004, 2*POST_X-.08, DARK, f'0 {math.pi/2} 0')
    frame += box('x_motor', f'{-POST_X-.050} -.050 {BEAM_Z}', '.070 .056 .056', DARK)
    frame += box('x_motor_cap', f'{-POST_X-.090} -.050 {BEAM_Z}', '.010 .048 .048', STEEL)
    for x in (-.34, .34):
        frame += box(f'x_limit_{x}', f'{x} -.053 {BEAM_Z+.035}', '.015 .017 .012', DARK)
    frame += station('pick', PICK, 20, PICK_MARK)
    frame += station('place', PLACE, 65, PLACE_MARK)
    frame += '  </link>\n'

    carriage = ('  <link name="carriage">\n' + inertial(1.5, f'0 -0.07 {BEAM_Z}', 5e-3)
                + box('carriage_plate', f'0 -.070 {BEAM_Z}', '.14 .022 .13', BLUE))
    for x in (-.046, .046):
        for dz in (-.024, .024):
            carriage += box(f'bearing_{x}_{dz}', f'{x} -.053 {BEAM_Z+dz}', '.034 .018 .023', DARK)
        for dz in (-.047, .047):
            carriage += cyl(f'carriage_bolt_{x}_{dz}', f'{x} -.083 {BEAM_Z+dz}',
                            .0035, .004, STEEL, f'{math.pi/2} 0 0')
    carriage += box('ram_guide', f'0 -.108 {BEAM_Z}', '.071 .060 .18', DARK)
    for dz in (-.084, .084):
        carriage += box(f'ram_wiper_{dz}', f'0 -.108 {BEAM_Z+dz}', '.074 .063 .010', STEEL)
    carriage += (box('z_drive_motor', f'.053 -.108 {BEAM_Z+.025}', '.040 .052 .074', BLUE)
                 + box('z_drive_cap', f'.053 -.108 {BEAM_Z+.067}', '.036 .046 .010', DARK)
                 + '  </link>\n')
    ram = ('  <link name="ram">\n' + inertial(1.0, '0 -0.105 0.45', 5e-3)
           + box('ram_column', '0 -.108 .50', '.040 .040 .90', ALU)
           + box('ram_runner', '0 -.129 .50', '.017 .002 .86', STEEL)
           + box('ram_top_cap', '0 -.108 .953', '.044 .044 .008', DARK)
           + box('ram_arm', '0 -.053 .105', '.060 .146 .030', ALU)   # back face 2 mm inside the column's
           + box('ram_arm_backplate', '0 -.108 .140', '.062 .012 .080', BLUE)   # 2 mm wider than the arm: no coplanar faces
           + box('rotary_mount', '0 0 .088', '.070 .070 .012', BLUE)
           + '  </link>\n')
    wrist = ('  <link name="wrist">\n' + inertial(0.6, '0 0 0.05', 1e-3)
             + cyl('wrist_motor', '0 0 .055', .028, .062, DARK)
             + cyl('wrist_flange', '0 0 .017', .040, .010, STEEL)
             + cyl('wrist_adapter', '0 0 .008', .025, .008, DARK)
             + box('wrist_index', '.034 0 .0225', '.008 .004 .001', PICK_MARK))
    for k in range(6):
        a = k*math.pi/3
        wrist += cyl(f'flange_bolt{k}', f'{.031*math.cos(a):.7f} {.031*math.sin(a):.7f} .023', .002, .002, DARK)
    wrist += '  </link>\n'
    joints = f"""  <joint name="x_slide" type="prismatic"><parent link="frame"/><child link="carriage"/>
    <origin xyz="0 0 0"/><axis xyz="1 0 0"/><limit lower="-0.32" upper="0.32" effort="200" velocity="1"/></joint>
  <joint name="z_slide" type="prismatic"><parent link="carriage"/><child link="ram"/>
    <origin xyz="0 0 0"/><axis xyz="0 0 1"/><limit lower="0.10" upper="0.45" effort="200" velocity="1"/></joint>
  <joint name="wrist" type="revolute"><parent link="ram"/><child link="wrist"/>
    <origin xyz="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3.2" upper="3.2" effort="20" velocity="3"/></joint>
  <joint name="palm_mount" type="fixed"><parent link="wrist"/><child link="palm"/>
    <origin xyz="0 0 0" rpy="3.141592653589793 0 0"/></joint>
"""
    head = f"""<?xml version="1.0"?>
<!--
  GENERATED by make_gantry_gripper.py; edit that script, not this file.
  Pick-and-place gantry carrying the soft-rigid gripper (../soft_rigid_gripper/soft_rigid_gripper.urdf, unchanged):
  overhead beam at z = {BEAM_Z} m, prismatic X carriage, prismatic Z ram (q = height of the wrist flange, the palm's
  face), revolute wrist about the vertical, palm upside down so the fingers hang. Gantry links: visual only.
-->
<robot name="gantry_gripper">
"""
    out = head + frame + carriage + ram + wrist + joints + '  ' + body.strip() + '\n</robot>\n'
    (HERE / 'gantry_gripper.urdf').write_text(out, encoding='utf-8')
    print(HERE / 'gantry_gripper.urdf')


if __name__ == '__main__':
    main()
