#!/usr/bin/env python3
"""Smoke-test the Linkage engine's Python bindings.

Loads the sample robot cable_arm via load_linkage(), runs a short constant-
action rollout both ways (rollout_linkage / rollout_linkage_into), and checks:
  * shapes are (n_rows, dof) / (n_rows, n_inputs) / (n_rows,) as documented
  * output is finite (no NaN/Inf -- a real, converged Newton solve every step)
  * the ergonomic and zero-copy entry points agree exactly (same C++ path)

Usage:
    python python/verify_linkage_rollout.py [--config PATH]
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]

import numpy as np

import sorosimpp as srs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=srs.models.path("cable_arm"))
    args = ap.parse_args()

    dt, T_total = 1.0e-3, 0.02

    linkage = srs.load_linkage(args.config)
    ok = linkage.dof > 0 and linkage.n_inputs >= 0
    print(f"[{'PASS' if ok else 'FAIL'}] load_linkage: dof={linkage.dof} "
          f"n_inputs={linkage.n_inputs} n_links={linkage.n_links}")

    ku = linkage.dof_partition
    print(f"[info] dof_partition: n_driven={ku.n_driven} |given_inputs|={len(ku.given_inputs)}")

    n_rows_expected = round(T_total / dt) + 1
    n_rows = srs.linkage_rollout_num_rows(dt, T_total)
    ok = ok and (n_rows == n_rows_expected)
    print(f"[{'PASS' if n_rows == n_rows_expected else 'FAIL'}] linkage_rollout_num_rows = {n_rows} "
          f"(expected {n_rows_expected})")

    u = np.zeros(linkage.n_inputs)

    # Ergonomic path.
    data_a = srs.LinkageData(linkage)
    data_a.q[:] = 0.0
    data_a.qd[:] = 0.0
    data_a.u[:] = 0.0
    Q, Qd, Qdd, U, T = srs.rollout_linkage(linkage, data_a, dt, T_total, u)

    shape_ok = (Q.shape == (n_rows, linkage.dof) and Qd.shape == (n_rows, linkage.dof)
                and Qdd.shape == (n_rows, linkage.dof) and U.shape == (n_rows, linkage.n_inputs)
                and T.shape == (n_rows,))
    ok = ok and shape_ok
    print(f"[{'PASS' if shape_ok else 'FAIL'}] rollout_linkage shapes: "
          f"Q={Q.shape} Qd={Qd.shape} Qdd={Qdd.shape} U={U.shape} T={T.shape}")

    finite_ok = np.isfinite(Q).all() and np.isfinite(Qd).all() and np.isfinite(Qdd).all()
    ok = ok and finite_ok
    print(f"[{'PASS' if finite_ok else 'FAIL'}] rollout_linkage output finite")

    t_ok = np.allclose(T, np.arange(n_rows) * dt, atol=1e-12)
    ok = ok and t_ok
    print(f"[{'PASS' if t_ok else 'FAIL'}] rollout_linkage T matches j*dt")

    # Zero-copy path: buffers pre-allocated by the caller, must match exactly
    # (same C++ implicit-Euler rollout, deterministic).
    data_b = srs.LinkageData(linkage)
    data_b.q[:] = 0.0
    data_b.qd[:] = 0.0
    data_b.u[:] = 0.0
    Qb = np.zeros((n_rows, linkage.dof))
    Qdb = np.zeros((n_rows, linkage.dof))
    Qddb = np.zeros((n_rows, linkage.dof))
    Ub = np.zeros((n_rows, linkage.n_inputs))
    Tb = np.zeros(n_rows)
    rows = srs.rollout_linkage_into(linkage, data_b, dt, T_total, u, Qb, Qdb, Qddb, Ub, Tb)

    into_ok = (rows == n_rows and np.array_equal(Q, Qb) and np.array_equal(Qd, Qdb)
               and np.array_equal(Qdd, Qddb) and np.array_equal(T, Tb))
    ok = ok and into_ok
    print(f"[{'PASS' if into_ok else 'FAIL'}] rollout_linkage_into agrees with rollout_linkage "
          f"(rows={rows})")

    # data.q at the end of the rollout must equal the final trajectory row
    # (both rollout wrappers leave `data` holding the final state).
    final_ok = np.allclose(data_a.q, Q[-1]) and np.allclose(data_b.q, Qb[-1])
    ok = ok and final_ok
    print(f"[{'PASS' if final_ok else 'FAIL'}] LinkageData left holding the final rollout state")

    print("=" * 48)
    print("[RESULT] ALL PASS" if ok else "[RESULT] FAILURE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
