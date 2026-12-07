# Contributing

Questions, bug reports and proposals: open a
[GitHub issue](https://github.com/GVSRobotics/sorosimpp/issues). For a bug, please add the
smallest robot or world file that shows it, the commands, the output, the platform and the
version.

## Changes

1. Open an issue first for anything larger than a fix.
2. Fork, branch from `main`, and build with the tests
   ([Getting started](docs/getting-started.md)).
3. Add or extend a test. A new derivative is compared with finite differences
   (`tests/fd_harness.hpp`).
4. Run `ctest --preset <preset>`.
5. Open a pull request with a short description of what changes and why.

## Code

- C++20, formatted with the repository's `.clang-format`.
- No `using namespace` in headers; Eigen names come from `math/types.hpp`.
- Names: types and enum values in PascalCase (`Linkage`, `BasisType::LegendrePolynomial`);
  everything else (functions, fields, parameters, local variables) in snake_case
  (`rest_strain`, `newton_tol`, `set_external_wrench`). A math symbol keeps its own case, as
  in the papers (`q`, `qd`, `Phi`, `Omega`, `J`, `dR`, `xi_star`, `Phi_Z1`, `dID_dq`,
  `Omega_hat_p2`, `theta_p2` for theta squared, `Adjoint_SE3`, `co_Adjoint_SE3`), and may be glued to its
  decorations (`compute_gTTd`, `Omegad`, `Jdot`). An acronym keeps its capitals
  (`compute_ID_jacobians`). A count is `n_` and a name (`n_dof`, not `ndof` or `dof_count`),
  and its accessor `num_` (`num_joints()`); constants and macros are ALL_CAPS
  (`CONE_SEGMENTS`); a private field may end in `_` (it must when it clashes with its
  accessor). Python names, command-line keys and file elements are the same snake_case names.
  `python tools/check_naming.py` checks it, and so does `ctest` (`check_naming`).
- Code that runs every step allocates nothing: results go into the preallocated members of
  `LinkageData` or a workspace, with `.noalias()`. `test_no_malloc` checks it.
- A class with fixed-size Eigen members declares `EIGEN_MAKE_ALIGNED_OPERATOR_NEW`; a
  `std::vector` of such objects uses `Eigen::aligned_allocator`.
- Public functions have a one-line purpose with units and frames
  ([conventions](docs/conventions.md)).
- Comments describe the code as it is, briefly.
- A new element of robot or world files goes into the loader, `docs/hurdf_spec.md`, and the
  schema (`docs/hurdf.xsd` or `docs/world.xsd`); check with `python tools/check_models.py`.
- A new public header gets an entry in `docs/api`.

By contributing you agree that your contribution is licensed under the BSD 3-Clause License
of this project. By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md).
