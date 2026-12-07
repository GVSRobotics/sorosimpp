# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com), and the version numbers
[Semantic Versioning](https://semver.org). Before 1.0, a minor version may change the API.

## 0.1.0

First release.

- Rigid-soft robots as trees of rigid joints and Cosserat rods (GVS model): Monomial,
  Legendre, FEM and Hermite strain bases.
- Inverse and forward dynamics with analytical derivatives, mass matrix, energy, momentum,
  static equilibrium.
- Implicit Euler and IMEX time integration.
- Loop closures, motion- and effort-controlled joints, joint limits.
- Routed and straight cables, with force or length control.
- Contact: compliant (ICF) and complementarity (NCP) solvers, friction, rolling and
  torsional friction.
- HURDF 1.0 robot files and SDFormat-based world files.
- `Simulation` class, viewer (`sorosimulate`), Python bindings, CMake package.
