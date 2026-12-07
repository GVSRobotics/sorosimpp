# Theory and algorithms

SoRoSim++ solves the equations of motion of rigid and deformable linkages
in generalized coordinates. This page develops the equations evaluated by
`include/sorosimpp/algorithms/` and `src/algorithms/`, then connects them
to the functions that implement each stage.

## Coordinates and force balance

Let $\boldsymbol{q}\in\mathbb{R}^n$ contain the rigid-joint coordinates and
deformable strain coefficients, and let $\boldsymbol{u}\in\mathbb{R}^{n_a}$
contain the actuator inputs. These variables and their time derivatives
are stored in `data.q`, `.qd`, `.qdd`, and `.u`.

For a deformable rod, the strain field is parameterized by

$$
\boldsymbol{\xi}(X,\boldsymbol{q}_r)=\boldsymbol{\xi}^*(X)+\boldsymbol{\Phi}(X)\boldsymbol{q}_r,\qquad X\in[0,1],
$$

where $\boldsymbol{\xi}^*$ is the reference strain and $\boldsymbol{\Phi}$ is the
strain basis. Discretization produces a tree of virtual joints and
inertia contributions; rigid and virtual joints share the recursive
algorithms below. See [Conventions](conventions.md) for rods and joints.

The generalized applied force combines actuation, elasticity, and damping:

$$
\boldsymbol{\tau}_a(\boldsymbol{q},\boldsymbol{u})=\boldsymbol{B}(\boldsymbol{q})\boldsymbol{u},\qquad
\boldsymbol{\tau}(\boldsymbol{q},\dot{\boldsymbol{q}},\boldsymbol{u})=\boldsymbol{B}(\boldsymbol{q})\boldsymbol{u}-\boldsymbol{K}\boldsymbol{q}-\boldsymbol{D}\dot{\boldsymbol{q}}.
$$

Here $\boldsymbol{K}$ and $\boldsymbol{D}$ are the precomputed generalized stiffness
and damping matrices. Inverse dynamics returns the force required for
a specified motion:

$$
\mathbf{ID}(\boldsymbol{q},\dot{\boldsymbol{q}},\ddot{\boldsymbol{q}})=\boldsymbol{M}(\boldsymbol{q})\ddot{\boldsymbol{q}}+\boldsymbol{b}(\boldsymbol{q},\dot{\boldsymbol{q}}),\qquad
\boldsymbol{b}(\boldsymbol{q},\dot{\boldsymbol{q}})=\mathbf{ID}(\boldsymbol{q},\dot{\boldsymbol{q}},\boldsymbol{0}).
$$

The bias $\boldsymbol{b}$ contains velocity-dependent inertial and gravity
terms. An open-tree linkage therefore satisfies

$$
\boxed{\boldsymbol{M}(\boldsymbol{q})\ddot{\boldsymbol{q}}+\boldsymbol{b}(\boldsymbol{q},\dot{\boldsymbol{q}})=\boldsymbol{B}(\boldsymbol{q})\boldsymbol{u}-\boldsymbol{K}\boldsymbol{q}-\boldsymbol{D}\dot{\boldsymbol{q}}.}
$$

Some source comments use $\boldsymbol{F}=-\boldsymbol{b}$, so that
$\mathbf{ID}=\boldsymbol{M}\ddot{\boldsymbol{q}}-\boldsymbol{F}$. Applied wrenches (point and external wrenches,
straight-cable forces and loop-closure reactions) are added to
$\mathbf{ID}$ by the backward pass; the equations below write the closure
reaction $-\boldsymbol{A}^T\boldsymbol{\lambda}$ separately.

## ForwardPass

Header: `include/sorosimpp/algorithms/kinematics/ForwardPass.hpp`.

### Kinematic recursion

For joint $i$, let $p(i)$ be its parent, $\boldsymbol{o}_i$ its
constant parent-tip-to-base offset, and $\boldsymbol{h}_i(\boldsymbol{q}_i)$ its local
base-to-tip transform. Its world pose is

$$
\boldsymbol{g}_i=\boldsymbol{g}_{p(i)}\boldsymbol{o}_i \boldsymbol{h}_i(\boldsymbol{q}_i).
$$

The ground parent has identity pose and zero velocity and acceleration.
Twists use angular-then-linear ordering,
$\boldsymbol{\eta}=[\boldsymbol{\omega}^T\;\boldsymbol{v}^T]^T$. Define
$\boldsymbol{X}_i=\operatorname{Ad}_{\boldsymbol{h}_i^{-1}}$ and
$\boldsymbol{O}_i=\operatorname{Ad}_{\boldsymbol{o}_i^{-1}}$. The local kinematics provide
the relative twist $\boldsymbol{\eta}_i^r$ and derivative $\dot{\boldsymbol{\eta}}_i^r$
in the joint-base frame. The forward recursion is

$$
\begin{aligned}
\boldsymbol{\eta}_i^b&=\boldsymbol{O}_i\boldsymbol{\eta}_{p(i)}, & \dot{\boldsymbol{\eta}}_i^b&=\boldsymbol{O}_i\dot{\boldsymbol{\eta}}_{p(i)},\\
\boldsymbol{\eta}_i&=\boldsymbol{X}_i(\boldsymbol{\eta}_i^b+\boldsymbol{\eta}_i^r),\\
\dot{\boldsymbol{\eta}}_i&=\boldsymbol{X}_i\left(\dot{\boldsymbol{\eta}}_i^b+\dot{\boldsymbol{\eta}}_i^r
                    +\operatorname{ad}_{\boldsymbol{\eta}_i^b}\boldsymbol{\eta}_i^r\right).
\end{aligned}
$$

The local motion subspace satisfies $\boldsymbol{\eta}_i^r=\boldsymbol{S}_i\dot{\boldsymbol{q}}_i$.
If $\boldsymbol{E}_i\boldsymbol{q}=\boldsymbol{q}_i$ selects the local coordinates, the body-frame tip
Jacobian follows

$$
\boldsymbol{J}_i=\boldsymbol{X}_i(\boldsymbol{O}_i\boldsymbol{J}_{p(i)}+\boldsymbol{S}_i\boldsymbol{E}_i),\qquad
\boldsymbol{\eta}_i=\boldsymbol{J}_i\dot{\boldsymbol{q}},\qquad
\dot{\boldsymbol{\eta}}_i=\boldsymbol{J}_i\ddot{\boldsymbol{q}}+\dot{\boldsymbol{J}}_i\dot{\boldsymbol{q}}.
$$

### Derivatives and evaluation tiers

The full derivative pass also propagates

$$
\boldsymbol{R}_i=\frac{\partial\boldsymbol{\eta}_i}{\partial \boldsymbol{q}},\qquad
\boldsymbol{A}_i=\frac{\partial\dot{\boldsymbol{\eta}}_i}{\partial \boldsymbol{q}},\qquad
\boldsymbol{Y}_i=\frac{\partial\dot{\boldsymbol{\eta}}_i}{\partial\dot{\boldsymbol{q}}}=\boldsymbol{R}_i+\dot{\boldsymbol{J}}_i,\qquad
\frac{\partial\dot{\boldsymbol{\eta}}_i}{\partial\ddot{\boldsymbol{q}}}=\boldsymbol{J}_i.
$$

Partial derivatives hold the other generalized variables fixed.
The field `global.R` is this velocity derivative, not a force residual.

| Function | Computed quantities |
|---|---|
| `forward_pose` | Poses from configuration alone |
| `forward_pose_jacobian` | Poses and tip Jacobians from configuration alone |
| `forward_equilibrium_jacobian` | Poses, tip Jacobians, and the local tangent caches the static Jacobians use |
| `inverse_dynamics_forward` | Poses, twists, accelerations, and local motion subspaces |
| `inverse_dynamics_forward_mass` | The preceding quantities plus tip Jacobians |
| `inverse_dynamics_forward_jacobian` | Also the velocity and acceleration derivatives above |

The two derivative tiers (`inverse_dynamics_forward_jacobian`, `forward_equilibrium_jacobian`) can evaluate independent local joint kinematics
in parallel before propagating global quantities through the tree.

## BackwardPass

Header: `include/sorosimpp/algorithms/mechanics/BackwardPass.hpp`.

### Wrench recursion

Let $\boldsymbol{\mathcal M}_i$ be the inertia contribution at joint $i$
and $\boldsymbol{\gamma}$ be `model.gravity_twist()` in the world frame. The
required local wrench is

$$
\boldsymbol{f}_i=\boldsymbol{\mathcal M}_i\dot{\boldsymbol{\eta}}_i
  +\operatorname{ad}_{\boldsymbol{\eta}_i}^{*}\boldsymbol{\mathcal M}_i\boldsymbol{\eta}_i
  -\boldsymbol{\mathcal M}_i\operatorname{Ad}_{\boldsymbol{g}_i^{-1}}\boldsymbol{\gamma},
\qquad \operatorname{ad}_{\boldsymbol{\eta}}^{*}=-\operatorname{ad}_{\boldsymbol{\eta}}^{T}.
$$

Processing children before parents, the backward pass sums subtree
wrenches, transports them to the joint base, and projects them onto
generalized coordinates:

$$
\begin{aligned}
\boldsymbol{f}_i^C&=\boldsymbol{f}_i+\sum_{c:\,p(c)=i}\boldsymbol{O}_c^T\bar{\boldsymbol{f}}_c,\\
\bar{\boldsymbol{f}}_i&=\boldsymbol{X}_i^T \boldsymbol{f}_i^C,\\
\mathbf{ID}&\mathrel{+}=\boldsymbol{E}_i^T \boldsymbol{S}_i^T\bar{\boldsymbol{f}}_i.
\end{aligned}
$$

The transpose transformations preserve virtual power.

### Force derivatives and mass matrix

Differentiating the recursion yields

$$
\boldsymbol{I}_q=\frac{\partial\mathbf{ID}}{\partial \boldsymbol{q}},\qquad
\boldsymbol{I}_v=\frac{\partial\mathbf{ID}}{\partial\dot{\boldsymbol{q}}},\qquad
\boldsymbol{I}_a=\frac{\partial\mathbf{ID}}{\partial\ddot{\boldsymbol{q}}}=\boldsymbol{M}(\boldsymbol{q}).
$$

Configuration derivatives include both the changing wrench and the
changing motion subspace:

$$
\frac{\partial(\boldsymbol{S}_i^T\bar{\boldsymbol{f}}_i)}{\partial \boldsymbol{q}_k}
=\frac{\partial \boldsymbol{S}_i^T}{\partial \boldsymbol{q}_k}\bar{\boldsymbol{f}}_i
 +\boldsymbol{S}_i^T\frac{\partial\bar{\boldsymbol{f}}_i}{\partial \boldsymbol{q}_k}.
$$

`Joint::generalized_force_jacobian` supplies the first term. It is unnecessary
for acceleration derivatives because $\boldsymbol{S}_i$ is independent of
$\ddot{\boldsymbol{q}}$.

| Backward function | Matching forward function | Result |
|---|---|---|
| `inverse_dynamics_backward` | `inverse_dynamics_forward` | `ID` |
| `inverse_dynamics_backward_mass` | `inverse_dynamics_forward_mass` | `ID`, `M = dID_dqdd` |
| `inverse_dynamics_backward_jacobian` | `inverse_dynamics_forward_jacobian` | `ID`, `dID_dq`, `dID_dqd`, `M = dID_dqdd` |
| `backward_mass` | `forward_pose_jacobian` | `M = dID_dqdd` only |

A joint's tip Jacobian is nonzero only on its own and its ancestors' columns,
$[0,c_j)$ with $c_j$ = `JointNode::col_end`. The forward pass
carries $\boldsymbol{J}$ on that range, and the two mass passes recurse
$\partial \boldsymbol{F}^C/\partial\ddot{\boldsymbol{q}}$ on it too; each joint's rows of $\boldsymbol{M}$
on $[0,c_j)$ contain its part of the lower triangle, which is copied up
($\boldsymbol{M}$ is exactly symmetric).

The tree passes include inertia and gravity, plus the pending applied
wrenches (loop-closure reactions, point wrenches and straight-cable forces)
that the closure step, `compute_point_wrenches` and
`compute_straight_actuator_wrenches` fill in before the backward pass. Frame
joints (`JointNode::is_frame`, massless) carry only those wrenches.

## Actuation

Header: `include/sorosimpp/algorithms/mechanics/Actuation.hpp`.

The actuation force and its derivatives are

$$
\boldsymbol{\tau}_a=\boldsymbol{B}(\boldsymbol{q})\boldsymbol{u},\qquad
\frac{\partial\boldsymbol{\tau}_a}{\partial \boldsymbol{u}}=\boldsymbol{B}(\boldsymbol{q}),\qquad
\left[\frac{\partial\boldsymbol{\tau}_a}{\partial \boldsymbol{q}}\right]_{:,k}
=\frac{\partial \boldsymbol{B}}{\partial \boldsymbol{q}_k}\boldsymbol{u},\qquad
\frac{\partial\boldsymbol{\tau}_a}{\partial\dot{\boldsymbol{q}}}=\boldsymbol{0}.
$$

`compute_actuation_matrix` assembles rod matrices into the global actuator
columns selected by `RodNode::input_indices`. `compute_actuation_force` also
evaluates $\boldsymbol{B}(\boldsymbol{q})\boldsymbol{u}$. `compute_actuation_force_jacobians` obtains the
force, its configuration derivative, and $\boldsymbol{B}$ through each rod's
actuation derivative routine. Straight-line cables add their columns to
$\boldsymbol{B}$, but their forces enter $\mathbf{ID}$ (below).

`compute_actuator_lengths` fills the cable lengths $\boldsymbol{l}(\boldsymbol{q})$ (summed over
the cables of a shared input), with $\partial \boldsymbol{l}/\partial \boldsymbol{q} = \boldsymbol{B}^T$.
A length-controlled cable follows a commanded displacement
$\boldsymbol{y} = \boldsymbol{l}(\boldsymbol{q}_0) - \boldsymbol{l}(\boldsymbol{q})$ and solves for its input
as a constraint multiplier; see
[Length-Controlled Actuators](length_control.md).

### Straight-line cables

Header: `include/sorosimpp/algorithms/mechanics/StraightActuation.hpp`.

A straight-line cable runs through an ordered list of routing points, each
fixed to a frame of the tree: a rigid body (a joint's $X=0$ side, moving
with the parent, or its $X=1$ side, moving with the child), a section of
an elastic rod ($0\le X\le L$, a spacer disk), or the ground. A cable
may stay on one body (a tendon across a joint, or through one rod's disks) or
run between any bodies (across several joints, from the ground, between
branches); `Linkage::add_straight_actuator` takes either the body and its points,
or points that each name their own body. The routing points are frictionless
and the cable is straight between them.

**Stations and frame joints.** Every routing point sits on a *station*: a
joint's tip frame times a fixed offset. Points at a rigid joint's ends, at a
rod's integration points and at its ends use the joints the tree already has.
A disk strictly between integration points $X_k$ and $X_{k+1}$
gets its own *frame joint*: the rod's strain sub-segment over $[X_k,X]$
with its own Zanna collocation (`Rod::segment_joint`), hanging off the joint
that ends at $X_k$ and sharing the rod's coordinates. Frame joints are
massless and have no children (`JointNode::is_frame`): the forward pass
computes only their pose, $\boldsymbol{S}$, $\boldsymbol{J}$ and tangent caches, and the
backward pass only projects the wrenches applied to them. They follow the
tree's own joints in `joints`, so the tree's indices do not change.
`Linkage::attachment_at(rod, X)` returns where any point of a body attaches,
adding the frame joint when needed.

**Geometry.** With $\boldsymbol{g}_i=(\boldsymbol{R}_i,\boldsymbol{p}_i)$ the world pose of point
$i$'s station and $\boldsymbol{d}_i$ its offset (the routed cables'
$\boldsymbol{d}$):

$$
\boldsymbol{r}_i=\boldsymbol{p}_i+\boldsymbol{R}_i\boldsymbol{d}_i,\qquad
\ell_i=\lVert \boldsymbol{r}_{i+1}-\boldsymbol{r}_i\rVert,\qquad
\boldsymbol{e}_i=\frac{\boldsymbol{r}_{i+1}-\boldsymbol{r}_i}{\ell_i},\qquad
\ell=\textstyle\sum_i\ell_i,\qquad
\boldsymbol{f}_i=\boldsymbol{e}_{i-1}-\boldsymbol{e}_i\quad(\boldsymbol{e}_{-1}=\boldsymbol{e}_{n-1}=\boldsymbol{0}).
$$

**Forces.** The input $u$ is the axial force with the routed cables'
sign (tension is $u<0$); an elastic cable adds a tension-only spring,
so the axial force is

$$
u_a=u+f_{el},\qquad f_{el}=-\max\big(0,\,k(\ell-\ell_0)\big),
$$

and point $i$ carries the force $u_a\boldsymbol{f}_i$: equal and opposite
pairs along each segment. At station $s$ the point forces form the
body wrench

$$
\boldsymbol{\mathcal F}_s=\sum_{i\in s}\begin{bmatrix}\tilde{\boldsymbol{d}}_i\boldsymbol{f}_i^b\\ \boldsymbol{f}_i^b\end{bmatrix},
\qquad \boldsymbol{f}_i^b=\boldsymbol{R}_s^T(u_a\boldsymbol{f}_i),
$$

an applied wrench (`LinkageData::applied_wrenches`, one slot per station) that
the backward pass carries and projects like a point wrench or a closure
reaction. The cables' generalized force is therefore part of
$\mathbf{ID}$, as an external load:
$\mathbf{ID}\mathrel{+}=-\boldsymbol{B}\,u_a$. It is not in $\boldsymbol{\tau}_a$;
$\boldsymbol{B}$ still holds the cables' columns, so
$\partial \boldsymbol{R}/\partial \boldsymbol{u}=-\boldsymbol{B}$ is unchanged. Passive cables (no input) and
elastic actuated cables are treated alike.

**Jacobian.** The wrench's full sensitivity goes with it, and the backward
pass's Jacobian recursion ([BackwardPass](#force-derivatives-and-mass-matrix))
turns it into the cables' share of $\partial\mathbf{ID}/\partial \boldsymbol{q}$.
With $\boldsymbol{J}_s=[\boldsymbol{J}_{\omega,s};\boldsymbol{J}_{v,s}]$ the station's body Jacobian:

$$
\frac{\partial\boldsymbol{\mathcal F}_s}{\partial \boldsymbol{q}}=\sum_{i\in s}
\begin{bmatrix}\tilde{\boldsymbol{d}}_i\\ \boldsymbol{I}\end{bmatrix}
\Big(\boldsymbol{R}_s^T\frac{\partial \boldsymbol{F}_i}{\partial \boldsymbol{q}}+\tilde{\boldsymbol{f}}_i^b\,\boldsymbol{J}_{\omega,s}\Big),
\qquad
\frac{\partial \boldsymbol{F}_i}{\partial \boldsymbol{q}}=u_a\Big(\frac{\partial \boldsymbol{e}_{i-1}}{\partial \boldsymbol{q}}-\frac{\partial \boldsymbol{e}_i}{\partial \boldsymbol{q}}\Big)
+\boldsymbol{f}_i\frac{\partial u_a}{\partial \boldsymbol{q}},
$$

$$
\frac{\partial \boldsymbol{e}_j}{\partial \boldsymbol{q}}=\frac{\boldsymbol{I}-\boldsymbol{e}_j\boldsymbol{e}_j^T}{\ell_j}\big(\boldsymbol{J}^r_{j+1}-\boldsymbol{J}^r_j\big),\qquad
\boldsymbol{J}^r_i=\frac{\partial \boldsymbol{r}_i}{\partial \boldsymbol{q}}=\boldsymbol{R}_i\big(\boldsymbol{J}_{v,i}-\tilde{\boldsymbol{d}}_i\boldsymbol{J}_{\omega,i}\big),\qquad
\frac{\partial u_a}{\partial \boldsymbol{q}}=-k\,\boldsymbol{b}^T\ (\ell>\ell_0),\ \text{else }\boldsymbol{0} .
$$

The three parts are the rotation of the station frame under a fixed force
(from $\partial(\boldsymbol{R}^T\boldsymbol{F})/\partial \boldsymbol{q}=\tilde{\boldsymbol{f}}^b\boldsymbol{J}_\omega$), the turning of
the segment directions, and the spring. Everything else (the transport of
the wrenches, the $\overline{\mathrm{ad}}^*$ correction for the moving
joint frames, $\partial \boldsymbol{S}^T/\partial \boldsymbol{q}$ by
`Joint::generalized_force_jacobian`) is the backward pass's own recursion.

**Actuation column.** The input's column is the cable's length gradient,
$\boldsymbol{b}=(\partial\ell/\partial \boldsymbol{q})^T=\sum_i\boldsymbol{J}_i^{rT}\boldsymbol{f}_i$, the generalized force
of unit point forces. It is computed without Jacobians, by projecting those
forces through the joints between the stations and their common ancestor
joint, children first:

$$
\boldsymbol{C}_\alpha\leftarrow\sum_{s\ \text{at}\ \alpha}\mathrm{Ad}^*_{\boldsymbol{g}_{\mathrm{off},s}}\boldsymbol{\mathcal F}_s^{(1)}
+\sum_{c\in\mathrm{ch}(\alpha)}\mathrm{Ad}^*_{\boldsymbol{g}_{\mathrm{off},c}}\boldsymbol{W}_c,\qquad
\boldsymbol{W}_\alpha=\mathrm{Ad}^*_{\boldsymbol{g}_\alpha}\boldsymbol{C}_\alpha,\qquad
\boldsymbol{b}_\alpha=\boldsymbol{S}_\alpha^T\boldsymbol{W}_\alpha .
$$

Beyond the common ancestor the forces cancel (their sum and their moment are
zero), so $\boldsymbol{b}$ is zero there and the sweep stops. Its rows are the
coordinates of the swept joints (`StraightActuator::blocks`). This form
equals the segment form of Hussain et al. (RA-L 2018),
$\sum_i\boldsymbol{K}_i^T\boldsymbol{R}_{i+1}^T\boldsymbol{e}_i$, whose extra rotation term is normal to
$\boldsymbol{e}_i$, at less cost. No quadrature weights enter: these are discrete
point forces.

**IMEX.** The spring stiffness is made implicit like $\boldsymbol{K}$: linearizing
$u_a\boldsymbol{b}$ about $\boldsymbol{q}_n$ gives
$\boldsymbol{H}=\boldsymbol{M}+h\boldsymbol{D}+h^2\big(\boldsymbol{K}+\sum_{\text{taut}}k\,\boldsymbol{b}\boldsymbol{b}^T\big)$, which stays SPD; the
force at $\boldsymbol{q}_n$ is in the right-hand side through $\mathbf{ID}$.
There is no viscous cable damping (the residual's
$\partial\boldsymbol{\tau}/\partial\dot{\boldsymbol{q}}=-\boldsymbol{D}$ is constant); the rods' material
damping dissipates.

**Evaluation.** `compute_straight_actuator_wrenches(model, data, jacobians)` runs
between the forward and backward passes, wherever `compute_point_wrenches`
runs (the dynamics and equilibrium residuals, forward dynamics, IMEX); the
cheap tiers need only the station poses, the Jacobian tiers also the
stations' $\boldsymbol{J}$. `compute_actuation_matrix`, `compute_actuation_force` and
`compute_actuation_force_jacobians` add the cables' columns to $\boldsymbol{B}$ by the
projection sweep. A shared input index (`input_index`) sums several cables into
one column, for example one tendon written as one cable per body.
Validation: `test_straight_actuator`.

## GeneralizedInternalForce

Header: `include/sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp`.

The complete applied force and derivatives are

$$
\boldsymbol{\tau}=\boldsymbol{\tau}_a-\boldsymbol{K}\boldsymbol{q}-\boldsymbol{D}\dot{\boldsymbol{q}},\qquad
\boldsymbol{\tau}_q=\frac{\partial(\boldsymbol{B}\boldsymbol{u})}{\partial \boldsymbol{q}}-\boldsymbol{K},\qquad
\boldsymbol{\tau}_v=-\boldsymbol{D},\qquad \boldsymbol{\tau}_u=\boldsymbol{B}.
$$

`compute_tau` evaluates the force; `assemble_tau_from_actuation` reuses an
existing `tau_a`. `compute_tau_jacobians` calls
`compute_actuation_force_jacobians` once, assembles `tau`, and stores
$\boldsymbol{\tau}_q$ in `dtau_dq`. The other derivatives are already available
as `-model.D` and `data.B`.

## ForwardDynamics

Header: `include/sorosimpp/algorithms/mechanics/ForwardDynamics.hpp`.

For an open tree with specified inputs, `compute_forward_dynamics` solves

$$
\boldsymbol{M}(\boldsymbol{q})\ddot{\boldsymbol{q}}=\boldsymbol{\tau}(\boldsymbol{q},\dot{\boldsymbol{q}},\boldsymbol{u})-\boldsymbol{b}(\boldsymbol{q},\dot{\boldsymbol{q}}).
$$

It sets `qdd` to zero to obtain the bias and mass matrix with the mass-tier
passes, then solves for `qdd` using a Cholesky factorization stored in
`ForwardDynamicsWorkspace::llt`. After this call, `ID` still holds the bias.

Differentiation of $\mathbf{ID}-\boldsymbol{\tau}=\boldsymbol{0}$ gives the sensitivities
of the solved acceleration:

$$
\begin{aligned}
\boldsymbol{M}\frac{\partial\ddot{\boldsymbol{q}}}{\partial \boldsymbol{q}}&=\boldsymbol{\tau}_q-\boldsymbol{I}_q,\\
\boldsymbol{M}\frac{\partial\ddot{\boldsymbol{q}}}{\partial\dot{\boldsymbol{q}}}&=-\boldsymbol{D}-\boldsymbol{I}_v,\\
\boldsymbol{M}\frac{\partial\ddot{\boldsymbol{q}}}{\partial \boldsymbol{u}}&=\boldsymbol{B}.
\end{aligned}
$$

The inverse-dynamics derivatives must be evaluated at the **solved
acceleration**, since

$$
\frac{\partial\mathbf{ID}}{\partial \boldsymbol{q}_k}
=\frac{\partial \boldsymbol{M}}{\partial \boldsymbol{q}_k}\ddot{\boldsymbol{q}}+\frac{\partial \boldsymbol{b}}{\partial \boldsymbol{q}_k}.
$$

Evaluating at zero acceleration loses the first term.
`compute_forward_dynamics_jacobians` therefore performs the acceleration
solve, a full derivative sweep at that acceleration, and three solves
using the existing mass factorization. Outputs are caller-provided matrices:

```cpp
compute_forward_dynamics_jacobians(model, data, ws,
                               dqdd_dq, dqdd_dqd, dqdd_du);
```

For $\boldsymbol{x}=[\boldsymbol{q}^T\;\dot{\boldsymbol{q}}^T]^T$, the complete state linearization is

$$
\frac{\partial\dot{\boldsymbol{x}}}{\partial \boldsymbol{x}}
=\begin{bmatrix}\boldsymbol{0}&\boldsymbol{I}\\\ddot{\boldsymbol{q}}_q&\ddot{\boldsymbol{q}}_v\end{bmatrix},\qquad
\frac{\partial\dot{\boldsymbol{x}}}{\partial \boldsymbol{u}}
=\begin{bmatrix}\boldsymbol{0}\\\ddot{\boldsymbol{q}}_u\end{bmatrix}.
$$

With loop closures the same functions solve for $\ddot{\boldsymbol{q}}$ and $\boldsymbol{\lambda}$
together, by a Schur complement on the factor of $\boldsymbol{M}$ (the closure rows must be
independent). They do not solve for the holding inputs of motion-controlled joints.

## LoopClosure

Header: `include/sorosimpp/algorithms/constraints/LoopClosure.hpp`.

### Endpoint geometry

A closure connects frames attached to two joints: A is the reference, and B is
constrained relative to A in A's closure frame. With the constant offsets
$\boldsymbol{o}_A$ and $\boldsymbol{o}_B$ (`LoopClosure::g_A_cl` and `g_B_cl`), define

$$
\boldsymbol{G}_A=\boldsymbol{g}_{j_A}(\boldsymbol{q})\boldsymbol{o}_A,\qquad \boldsymbol{G}_B=\boldsymbol{g}_{j_B}(\boldsymbol{q})\boldsymbol{o}_B,\qquad
\boldsymbol{g}_{AB}=\boldsymbol{G}_A^{-1}\boldsymbol{G}_B,\qquad \boldsymbol{\Omega}=\log(\boldsymbol{g}_{AB})^\vee.
$$

A fully fixed closure is satisfied when $\boldsymbol{G}_A=\boldsymbol{G}_B$; a soft-link endpoint
follows its deformed tip pose. $\boldsymbol{P}=\boldsymbol{\Phi}_\lambda\in\mathbb{R}^{6\times m_c}$
selects the constrained components (a fixed closure has $\boldsymbol{P}=\boldsymbol{I}_6$). The
closures are stacked to $m=\sum_c m_c$ constraint equations and multipliers.

Transport the endpoint Jacobians and twists through their offsets:

$$
\boldsymbol{J}_A=\operatorname{Ad}_{\boldsymbol{o}_A^{-1}}\boldsymbol{J}_{j_A},\quad
\boldsymbol{J}_B=\operatorname{Ad}_{\boldsymbol{o}_B^{-1}}\boldsymbol{J}_{j_B},\quad
\boldsymbol{\eta}_A=\boldsymbol{J}_A\dot{\boldsymbol{q}},\quad\boldsymbol{\eta}_B=\boldsymbol{J}_B\dot{\boldsymbol{q}}.
$$

The velocity of B relative to A, in A's closure frame, and its Jacobian are

$$
\boldsymbol{J}_{\mathrm{rel}}=\operatorname{Ad}_{\boldsymbol{g}_{AB}}\boldsymbol{J}_B-\boldsymbol{J}_A,\qquad
\boldsymbol{\eta}_{\mathrm{rel}}=\operatorname{Ad}_{\boldsymbol{g}_{AB}}\boldsymbol{\eta}_B-\boldsymbol{\eta}_A=\boldsymbol{J}_{\mathrm{rel}}\dot{\boldsymbol{q}}.
$$

### Dynamic acceleration constraint

The dynamics use a Baumgarte-stabilized acceleration residual with the time
constant $T_{BS}$ (`model.T_BS`, default 0.01 s):

$$
\begin{aligned}
\boldsymbol{e}_c(\boldsymbol{q},\dot{\boldsymbol{q}},\ddot{\boldsymbol{q}})&=\boldsymbol{P}^T\Big(\operatorname{Ad}_{\boldsymbol{g}_{AB}}\dot{\boldsymbol{\eta}}_B-\dot{\boldsymbol{\eta}}_A
 -\operatorname{ad}_{\boldsymbol{\eta}_A}\operatorname{Ad}_{\boldsymbol{g}_{AB}}\boldsymbol{\eta}_B
 +\frac{2}{T_{BS}}\boldsymbol{\eta}_{\mathrm{rel}}+\frac{1}{T_{BS}^2}\boldsymbol{\Omega}\Big)=\boldsymbol{0},\\
\boldsymbol{A}_c(\boldsymbol{q})&=\frac{\partial \boldsymbol{e}_c}{\partial\ddot{\boldsymbol{q}}}=\boldsymbol{P}^T\boldsymbol{J}_{\mathrm{rel}}.
\end{aligned}
$$

`closure_constraints` stacks $\boldsymbol{e}_c$ into `constraint_residual` (and
$\boldsymbol{A}_c$ into `constraint_jacobian` on request); `closure_jacobians` adds the
derivatives. The reaction $\boldsymbol{A}^T\boldsymbol{\lambda}$ is the wrench $\boldsymbol{P}\boldsymbol{\lambda}$ on B, in
A's closure frame, and its opposite on A.

### Static position constraint

Equilibrium uses the position constraint and its configuration derivative:

$$
\boldsymbol{c}_c(\boldsymbol{q})=\boldsymbol{P}^T\boldsymbol{\Omega}=\boldsymbol{0},\qquad
\frac{\partial \boldsymbol{c}_c}{\partial \boldsymbol{q}}=\boldsymbol{P}^T\boldsymbol{T}(\boldsymbol{\Omega})^{-1}\boldsymbol{J}_{\mathrm{rel}},
$$

with the SE(3) tangent operator $\boldsymbol{T}$. At a fully fixed, exactly closed
connection $\boldsymbol{\Omega}=\boldsymbol{0}$ and $\boldsymbol{T}(\boldsymbol{0})=\boldsymbol{I}$, so this is $\boldsymbol{A}_c$
(`closure_constraints_equilibrium`, `closure_jacobians_equilibrium`).

## DynamicsResidual

Header: `include/sorosimpp/algorithms/mechanics/DynamicsResidual.hpp`.

The constrained equations of motion are

$$
\boxed{\boldsymbol{R}_{\mathrm{dyn}}(\boldsymbol{q},\dot{\boldsymbol{q}},\ddot{\boldsymbol{q}},\boldsymbol{u},\boldsymbol{\lambda})=
\begin{bmatrix}
\mathbf{ID}(\boldsymbol{q},\dot{\boldsymbol{q}},\ddot{\boldsymbol{q}})-\boldsymbol{\tau}(\boldsymbol{q},\dot{\boldsymbol{q}},\boldsymbol{u})-\boldsymbol{A}(\boldsymbol{q})^T\boldsymbol{\lambda}\\
\boldsymbol{e}(\boldsymbol{q},\dot{\boldsymbol{q}},\ddot{\boldsymbol{q}})
\end{bmatrix}=\boldsymbol{0}.}
$$

There are $n$ force-balance equations and $m$ constraint
equations. The lower block and multipliers disappear for an open tree.
`compute_dynamics_residual` evaluates this vector in
`ImplicitEulerWorkspace::R` without imposing a time discretization.

Let $\boldsymbol{H}_A=\partial(\boldsymbol{A}^T\boldsymbol{\lambda})/\partial \boldsymbol{q}$, holding multipliers fixed.
`compute_dynamics_residual_jacobians` assembles

$$
\begin{aligned}
\boldsymbol{R}_q&=\begin{bmatrix}\boldsymbol{I}_q-\boldsymbol{\tau}_q-\boldsymbol{H}_A\\\boldsymbol{e}_q\end{bmatrix},&
\boldsymbol{R}_v&=\begin{bmatrix}\boldsymbol{I}_v+\boldsymbol{D}\\\boldsymbol{e}_v\end{bmatrix},&
\boldsymbol{R}_a&=\begin{bmatrix}\boldsymbol{M}\\\boldsymbol{A}\end{bmatrix},\\
\boldsymbol{R}_u&=\begin{bmatrix}-\boldsymbol{B}\\\boldsymbol{0}\end{bmatrix},&
\boldsymbol{R}_\lambda&=\begin{bmatrix}-\boldsymbol{A}^T\\\boldsymbol{0}\end{bmatrix}.
\end{aligned}
$$

The loop derivative routine includes the configuration dependence of the
reaction wrench and its generalized-force projection through the tree.

## TimeStepping

Header: `include/sorosimpp/algorithms/integrators/TimeStepping.hpp`. The one entry point
for advancing a linkage in time:

```cpp
StepOptions opt;            // dt, integrator, Newton and contact settings
StepWorkspace ws(model, cm, opt);
step(model, cm, data, ws, t, inputs, opt);              // one step, t -> t + dt
rollout(model, cm, data, T_total, inputs, opt, trajectory); // and record a run
```

`StepOptions::integrator` picks the scheme:

| `integrator` | Runs | Header | Models |
|---|---|---|---|
| `ImplicitEuler` | `compute_implicit_euler_step` | `ImplicitStepping.hpp` | equality rows only |
| `Imex` | `imex_step` | `ImexStepping.hpp` | any |

A model that can have an inequality row (a collision model, a unilateral cable,
a joint limit) steps with `Imex` only: `ImplicitEuler` throws
`std::invalid_argument` (`can_have_inequality_rows`). `imex_step` solves the
equality rows directly on a step with no active inequality row, and all rows
with NCP or ICF otherwise.

`StepInputs` drives the step: `inputs` sets the
actuator inputs and the velocity of the motion-controlled joints;
optionally `known` gives their exact position and acceleration, or `q_cmd`
their exact position. `displacement_command` gives the commanded displacements
`y = l(q0) - l(q)` of length-controlled cables ([Length-Controlled Actuators](length_control.md)). `StepWorkspace` holds every buffer, sized once, so
stepping does not allocate (`test_no_malloc`). `step` returns false (with
`StepDiagnostics::error`) when a step fails; `rollout` throws.

Between steps the workspace carries warm starts and solver history: contact and
row impulses, the NCP penalty and polish budget, the ICF Hessian-reuse factor,
the collision warm starts and the implicit-Euler Newton Jacobian. They make
consecutive steps faster and depend only on the run so far.
`StepWorkspace::restart()` clears them, keeping the allocations, so that a run
restarted from a new state on the same workspace gives the same steps as a
freshly sized one (`test_contact_dynamics`, restart).

## ImplicitStepping

Header: `include/sorosimpp/algorithms/integrators/ImplicitStepping.hpp`. Implicit Euler
with the equality rows (closures, bilateral cables, motion control).

For step size $h$, implicit Euler expresses configuration and
acceleration in terms of the next velocity:

$$
\boldsymbol{q}_{k+1}=\boldsymbol{q}_k+h \boldsymbol{v}_{k+1},\qquad
\ddot{\boldsymbol{q}}_{k+1}=\frac{\boldsymbol{v}_{k+1}-\boldsymbol{v}_k}{h}.
$$

The nonlinear equation solved at each step is

$$
\boldsymbol{\mathcal R}(\boldsymbol{v}_{k+1},\boldsymbol{u}_{k+1},\boldsymbol{\lambda}_{k+1})=
\boldsymbol{R}_{\mathrm{dyn}}\left(\boldsymbol{q}_k+h \boldsymbol{v}_{k+1},\boldsymbol{v}_{k+1},
\frac{\boldsymbol{v}_{k+1}-\boldsymbol{v}_k}{h},\boldsymbol{u}_{k+1},\boldsymbol{\lambda}_{k+1}\right)=\boldsymbol{0}.
$$

By the chain rule, its effective velocity Jacobian is

$$
\boldsymbol{\mathcal R}_v=h\boldsymbol{R}_q+\boldsymbol{R}_v+\frac{1}{h}\boldsymbol{R}_a.
$$

`model.dof_partition` partitions prescribed and unknown coordinates and
inputs. Let $\mathcal Q_u$ and $\mathcal U_u$ be the unknown
index sets. Newton solves

$$
\boldsymbol{z}=\begin{bmatrix}\boldsymbol{v}_{\mathcal Q_u}\\\boldsymbol{u}_{\mathcal U_u}\\\boldsymbol{\lambda}\end{bmatrix},
\qquad
\begin{bmatrix}
(\boldsymbol{\mathcal R}_v)_{:,\mathcal Q_u}&(\boldsymbol{R}_u)_{:,\mathcal U_u}&\boldsymbol{R}_\lambda
\end{bmatrix}\Delta \boldsymbol{z}=-\boldsymbol{\mathcal R}.
$$

The square formulation requires $|\mathcal Q_u|+|\mathcal U_u|=n$.
Prescribed coordinates remove velocity unknowns; unknown actuator inputs
can supply their required holding forces. All multipliers remain unknown.
Optional prescribed positions and accelerations override the Euler
formulas on known coordinates only.

`compute_implicit_euler_step` calls
`implicit_euler_DAE_solve`, which uses LU solves,
step limiting, and backtracking when a Newton step increases the residual.
Convergence requires $\|\boldsymbol{\mathcal R}\|_2<\texttt{tol}$.
`chord_tol > 0` permits reuse of a cached factorization while the residual
is sufficiently small and decreasing; zero disables reuse.

`rollout()` repeats the step at fixed step size, recording
`Trajectory::Q`, `Qd`, `Qdd`, `U`, `Lambda`, and `T`; it throws if a step
fails to converge.

## ImexStepping

Header: `include/sorosimpp/algorithms/integrators/ImexStepping.hpp`. IMEX Euler freezes
mass, bias, and actuation geometry at the start of the step while treating linear
stiffness and damping implicitly:

$$
\left[\boldsymbol{M}(\boldsymbol{q}_k)+h\boldsymbol{D}+h^2\boldsymbol{K}\right]\boldsymbol{v}_{k+1}
=\boldsymbol{M}(\boldsymbol{q}_k)\boldsymbol{v}_k+h\left[\boldsymbol{B}(\boldsymbol{q}_k)\boldsymbol{u}_{k+1}-\boldsymbol{K}\boldsymbol{q}_k-\boldsymbol{b}(\boldsymbol{q}_k,\boldsymbol{v}_k)\right]+\boldsymbol{J}^T\boldsymbol{\gamma},
$$

with $\boldsymbol{\gamma}$ the impulses of the step's constraint rows, stacked as

$$
\underbrace{[\,\text{closures}\mid\text{bilateral cables}\,]}_{\text{equality}}\;
\underbrace{[\,\text{joint limits}\mid\text{unilateral cables}\mid\text{contacts}\,]}_{\text{inequality}}.
$$

Every row but the contacts keeps a fixed index; contacts vary per step and
come last. Damping is included when `model.is_damped` is true.

| Stage | Function | Does |
|---|---|---|
| constraint-free | `imex_free_velocity` | $\boldsymbol{v}_f=\boldsymbol{H}^{-1}\boldsymbol{r}$, $\boldsymbol{H}=\boldsymbol{M}+h\boldsymbol{D}+h^2\boldsymbol{K}$ (Cholesky, prescribed velocity columns eliminated) |
| equality only | `imex_equality_rows` | direct Schur solve of the equality rows on $\boldsymbol{H}$'s factor |
| any inequality | `solve_constraints` | NCP or ICF over all rows, from $\boldsymbol{v}_f$ |
| commit | `imex_commit` | $\boldsymbol{q}_{k+1}=\boldsymbol{q}_k+h\boldsymbol{v}_{k+1}$, prescribed $\boldsymbol{q}$ pinned |

`compute_imex_step` is the equality-only step (free, Schur, commit);
`imex_step` runs the free stage, collision, then one of the two solves.

### Equality rows

The rows $\boldsymbol{A}\boldsymbol{v}_{k+1}=\boldsymbol{b}$: closures $\boldsymbol{b}=-\boldsymbol{e}(\boldsymbol{q}_k)/\max(T_{BS},h)$ with
$\boldsymbol{e}=\boldsymbol{P}^T\log(\boldsymbol{g}_{AB})$ (`closure_velocity`); bilateral cables
$\boldsymbol{A}=\boldsymbol{B}^T$, $\boldsymbol{b}=(\boldsymbol{l}_{cmd}-\boldsymbol{l}(\boldsymbol{q}_k))/h$. The KKT system

$$
\begin{bmatrix}\boldsymbol{H}&-\boldsymbol{A}^T\\\boldsymbol{A}&\boldsymbol{0}\end{bmatrix}
\begin{bmatrix}\boldsymbol{v}_{k+1}\\h\boldsymbol{\lambda}\end{bmatrix}
=\begin{bmatrix}\boldsymbol{r}\\\boldsymbol{b}\end{bmatrix}
$$

is solved by a Schur complement on $\boldsymbol{H}$'s factor:
$\boldsymbol{W}=\boldsymbol{H}^{-1}\boldsymbol{A}^T$, $\boldsymbol{S}=\boldsymbol{A}\boldsymbol{W}$, $h\boldsymbol{\lambda}=\boldsymbol{S}^{-1}(\boldsymbol{b}-\boldsymbol{A}\boldsymbol{v}_f)$,
$\boldsymbol{v}_{k+1}=\boldsymbol{v}_f+\boldsymbol{W}h\boldsymbol{\lambda}$. The $\boldsymbol{e}$ term pulls position drift back
with time constant $\max(T_{BS},h)$. $\boldsymbol{A}$ must have full row rank.

### Inequality rows

A step with a contact, a unilateral cable
([Length-Controlled Actuators](length_control.md)) or a joint near its limit
([Joint Limits](joint_limits.md)) solves every row together, at the start
configuration $\boldsymbol{q}_n$:

1. **Free velocity** $\boldsymbol{v}_f=\boldsymbol{H}^{-1}\boldsymbol{r}$. Point wrenches are applied wrenches,
   so they enter $\boldsymbol{r}$ and reach the solve through $\boldsymbol{v}_f$.
2. **Collision.** Broadphase and narrowphase give the active contacts and
   their Jacobians $\boldsymbol{J}_c$ (only with a collision model; see
   [below](#collision-broadphase-and-narrowphase)).
3. **Constraint solve** (`solve_constraints`, `ConstraintSolver.hpp`) over the
   rows $\boldsymbol{J}_r\boldsymbol{v}=\boldsymbol{b}$ and the contacts.
4. **Commit.** $\boldsymbol{q}_{n+1}=\boldsymbol{q}_n+h\boldsymbol{v}_{n+1}$; $\boldsymbol{\lambda}$, the cable
   inputs and the limit forces from the row impulses.

By formulation, NCP-ADMM is the complementarity solver (it solves the rows'
complementarity conditions, hard or soft) and ICF the compliant one (every row
is a force law, with no complementarity condition). Both minimize over the
post-step velocity, with $\boldsymbol{A}_c=\boldsymbol{M}+h\boldsymbol{D}+h^2\boldsymbol{K}$:

- **ICF** (lagged friction, Newton with exact line search) solves the
  unconstrained convex problem
  $$
  \min_{\boldsymbol{v}}\ \tfrac12(\boldsymbol{v}-\boldsymbol{v}_f)^T\boldsymbol{A}_c(\boldsymbol{v}-\boldsymbol{v}_f)+\sum_i\ell_i(\boldsymbol{J}_i\boldsymbol{v})
  +\tfrac12(\boldsymbol{J}_r\boldsymbol{v}-\boldsymbol{b})^T\boldsymbol{R}^{-1}(\boldsymbol{J}_r\boldsymbol{v}-\boldsymbol{b}),
  $$
  one-sided rows with $\max(\boldsymbol{J}_r\boldsymbol{v}-\boldsymbol{b},\boldsymbol{0})^2$.
  Friction and rolling/spin resistance use the fixed start-state load
  $\gamma_{n,0}=h f_n(\phi_n,v_{n,n})$, including the selected normal
  law's damping (Castro et al., *Irrotational Contact Fields*, Sec. V-B,
  Eq. 18). Assembly records the normal velocity from the full pre-step state,
  before coordinate elimination. The load is recomputed each step. The normal
  impulse is implicit in the post-step velocity.
  The row term is the near-rigid regularization of SAP (Castro et al.,
  "An Unconstrained Convex Formulation of Compliant Contact"): $\boldsymbol{R}=\tfrac{\beta^2}{4\pi^2}\operatorname{diag}(\boldsymbol{J}_r\boldsymbol{A}_c^{-1}\boldsymbol{J}_r^T)$,
  $\beta=1$ for equality rows and $0.1$ for one-sided rows. The row
  impulse is $-\boldsymbol{R}^{-1}(\boldsymbol{J}_r\boldsymbol{v}-\boldsymbol{b})$.
  Each Newton step is taken either with a dense Cholesky of the Hessian or by
  a low-rank update of $\boldsymbol{A}_c$'s factor, whichever costs less
  ([below](#icf-low-rank-newton-step)).
- **NCP-ADMM** (proximal ADMM, after Carpentier, Le Lidec and Montaut, RSS 2024) works on the
  Delassus matrix of the stacked rows $[\boldsymbol{J}_r;\boldsymbol{J}_c]$. Contact blocks are
  projected onto their friction cones; equality rows are free
  (multipliers in $\mathbb{R}^m$) and one-sided rows are projected onto
  $(-\infty,0]$, so the problem is a mixed complementarity problem.
  With $\boldsymbol{A}_c=\boldsymbol{S}\boldsymbol{L}\boldsymbol{L}^T\boldsymbol{S}$ (the free solve's factor, $\boldsymbol{S}$ its diagonal
  scaling) and $\boldsymbol{X}=\boldsymbol{L}^{-1}\boldsymbol{S}^{-1}\boldsymbol{J}^T$, the Delassus matrix is the
  symmetric product $\boldsymbol{G}=\boldsymbol{J}\boldsymbol{A}_c^{-1}\boldsymbol{J}^T=\boldsymbol{X}^T\boldsymbol{X}$, and the velocity update reuses
  $\boldsymbol{X}$: $\boldsymbol{v}=\boldsymbol{v}_f+\boldsymbol{S}^{-1}\boldsymbol{L}^{-T}\boldsymbol{X}\boldsymbol{y}$. Each contact point starts from the
  impulse of the nearest unused point of the same pair in the previous step
  (one previous point seeds at most one current point), else from zero. Once
  the contact modes settle, the solve finishes by active-set polishing
  ([below](#ncp-admm-active-set-polishing)).

Motion-controlled joints are handled by projecting onto the free
dof; the rows are projected with them, the known velocities moving
into $\boldsymbol{b}$. Redundant rows are tolerated by both solvers
(regularization in ICF, the proximal term in NCP-ADMM).

Elimination does not solve for the holding inputs $\boldsymbol{u}_u$ of the
commanded joints. `ImexStepOptions::recover_inputs` recovers them from
the unused known rows,
$h\,\boldsymbol{B}_{ku}\,\Delta \boldsymbol{u}_u=[\boldsymbol{A}_c\boldsymbol{v}-\boldsymbol{r}]_k-\boldsymbol{p}_k$, with $\boldsymbol{p}_k$ the row and
contact impulse on those rows (`recover_imex_inputs`).

Both are holonomic constraints, treated differently by structure. A
prescribed coordinate has a constant selection-matrix Jacobian, so it is
eliminated exactly (hybrid dynamics; its multiplier is the joint force). A
closure Jacobian $\boldsymbol{J}_r(\boldsymbol{q})$ couples many coordinates and changes with
configuration, so closures keep multipliers. Elimination comes first: a
command that conflicts with a closure is still tracked exactly, and the
conflict appears as closure error (ICF) or as a stalled, unconverged solve (NCP).

### NCP-ADMM: rolling and spin resistance

With `NcpAdmmOptions::roll_spin_friction` (default off), a contact with
$\mu_r>0$ or $\mu_s>0$ has a 6-row block: the relative twist in
the contact frame $(r_1,r_2,s,t_1,t_2,n)$, unknowns
$(\boldsymbol{m}_r,m_s,\boldsymbol{y}_t,y_N)$, cone and De Saxce correction

$$
\|\boldsymbol{y}_t\|\le\mu y_N,\quad \|\boldsymbol{m}_r\|\le\mu_r y_N,\quad |m_s|\le\mu_s y_N,
\qquad
\Gamma_N(\boldsymbol{\sigma})=\mu\|\boldsymbol{\sigma}_t\|+\mu_r\|\boldsymbol{\sigma}_r\|+\mu_s|\sigma_s|.
$$

ADMM has one penalty for all rows, so each contact's angular rows are solved
in scaled units whose Delassus diagonal equals the normal row's
($G_{jj}=\|\boldsymbol{X}_{:,j}\|^2$; $s=\mu_r$ or $\mu_s$ if a diagonal
vanishes):

$$
\begin{aligned}
s_r&=\sqrt{G_{nn}\big/\tfrac12(G_{r_1r_1}+G_{r_2r_2})},&
s_s&=\sqrt{G_{nn}/G_{ss}},\\
\hat{\boldsymbol{m}}_r&=\boldsymbol{m}_r/s_r,\ \ \hat{\boldsymbol{J}}_r=s_r\boldsymbol{J}_r,\ \ \hat\mu_r=\mu_r/s_r,&
\hat m_s&=m_s/s_s,\ \ \hat{\boldsymbol{J}}_s=s_s\boldsymbol{J}_s,\ \ \hat\mu_s=\mu_s/s_s.
\end{aligned}
$$

The cone and $\boldsymbol{\Gamma}$ keep their physical meaning; the velocity bias,
warm start and write-back are scaled to match.

### NCP-ADMM: active-set polishing

Once no mode has changed for `polish_stable` iterations (default 3),
`NcpAdmmOptions::polish` (default on) solves the system the modes define,
with $\boldsymbol{\sigma}=\boldsymbol{g}+(\boldsymbol{G}+\boldsymbol{R})\boldsymbol{y}$, on the rows not fixed at zero:

| mode (from the ADMM iterate) | equation |
|---|---|
| open contact, $y_N\le0$ | $\boldsymbol{y}=\boldsymbol{0}$ |
| closed contact, normal row | $\sigma_N=0$ |
| sticking part, $\|\boldsymbol{y}_p\|<k_py_N$ | $\boldsymbol{\sigma}_p=\boldsymbol{0}$ |
| sliding part, $\|\boldsymbol{y}_p\|=k_py_N$ | $\boldsymbol{y}_p+k_py_N\,\boldsymbol{t}_p=\boldsymbol{0},\ \ \boldsymbol{t}_p=\boldsymbol{\sigma}_p/\|\boldsymbol{\sigma}_p\|$ (spin: $\operatorname{sign}\sigma_s$) |
| part with $k_p=0$ | $\boldsymbol{y}_p=\boldsymbol{0}$ |
| equality row, active one-sided row ($y_i<0$) | $\sigma_i=0$ |

The parts are the force ($k=\mu$) and, with rolling/spin, the rolling
moment and the spin. The system $\boldsymbol{F}(\boldsymbol{y})=\boldsymbol{0}$ is solved by Newton from the
ADMM iterate:

$$
\begin{aligned}
\frac{\partial \boldsymbol{F}_p}{\partial \boldsymbol{y}}&=\boldsymbol{I}_p+k_py_N\,\frac{\boldsymbol{I}-\boldsymbol{t}_p\boldsymbol{t}_p^T}{\|\boldsymbol{\sigma}_p\|}\,\frac{\partial\boldsymbol{\sigma}_p}{\partial \boldsymbol{y}}+k_p\boldsymbol{t}_p\,\boldsymbol{e}_N^T
\qquad\text{(sliding part)},\\
(\boldsymbol{J}_F^T\boldsymbol{J}_F+\epsilon \boldsymbol{I})\,\boldsymbol{\delta}&=-\boldsymbol{J}_F^T\boldsymbol{F},\qquad \epsilon=10^{-13}\operatorname{tr}(\boldsymbol{J}_F^T\boldsymbol{J}_F)/n,
\end{aligned}
$$

with one refinement step, a backtracking line search on
$\|\boldsymbol{F}\|_\infty$, and at most 12 steps. The ridge $\epsilon$ picks
the least-norm split among redundant contacts.

The result is accepted if it passes the NCP test at the ADMM tolerances:
$\boldsymbol{y}$ in its cone, $\boldsymbol{\sigma}+\boldsymbol{\Gamma}(\boldsymbol{\sigma})$ in the dual cone, and
$|\boldsymbol{y}\cdot(\boldsymbol{\sigma}+\boldsymbol{\Gamma}(\boldsymbol{\sigma}))|\le\epsilon_\text{abs}$. Otherwise the
single worst violation switches its mode (an open contact penetrating, a
closed contact pulling, a sticking part outside its cone, a one-sided row on
the wrong side), up to 10 rounds; if none is accepted, ADMM continues.

A cost budget keeps the polish at most about as expensive as the ADMM
iterations, in operations rather than time:

$$
c\leftarrow\min\bigl(c+C_\text{ADMM},\ 200\,C_\text{ADMM}\bigr)\ \text{per iteration},\qquad
\text{attempt if } c\ge b\cdot 6\,C_\text{Newton},\qquad
c\leftarrow c-\text{work spent},
$$

with $C_\text{ADMM}=2n^2$ the cost of one ADMM iteration (two
triangular solves, $n$ stacked rows) and
$C_\text{Newton}=1.4\,n_x^3$ that of one Newton step on the
$n_x$ free rows. The backoff
$b$ doubles after a failed attempt (at most 8) and resets to 1 after a
success; $c$ and $b$ carry over between solves.
`StepWorkspace::restart()` resets them.

### ICF: low-rank Newton step

The Hessian is

$$
\boldsymbol{H}=\boldsymbol{A}_c+\sum_i\boldsymbol{J}_{c,i}^T\boldsymbol{G}_i\boldsymbol{J}_{c,i}+\sum_i\boldsymbol{J}_{\omega,i}^T\boldsymbol{G}_{\omega,i}\boldsymbol{J}_{\omega,i}+\boldsymbol{J}_r^T\boldsymbol{R}^{-1}\boldsymbol{J}_r,
$$

with a 3×3 force block $\boldsymbol{G}_i$ and a separate 3×3 rolling/spin block
$\boldsymbol{G}_{\omega,i}$ per contact, and one weight per model row (one-sided rows
only while violated). Within one solve, $\boldsymbol{A}_c=\boldsymbol{S}\boldsymbol{L}\boldsymbol{L}^T\boldsymbol{S}$ and the Jacobians
are fixed; only the blocks and the row gating change. Over the $m$
columns of the nonzero blocks and active rows, the Woodbury identity gives the
Newton step without forming the Hessian:

$$
\begin{aligned}
\boldsymbol{X}&=\boldsymbol{L}^{-1}\boldsymbol{S}^{-1}\boldsymbol{J}^T\ \ \text{(once per solve)},\qquad \boldsymbol{U}=\boldsymbol{X}\boldsymbol{G}^{1/2},\qquad \boldsymbol{z}=\boldsymbol{L}^{-1}\boldsymbol{S}^{-1}\boldsymbol{r},\\
\boldsymbol{H}^{-1}\boldsymbol{r}&=\boldsymbol{S}^{-1}\boldsymbol{L}^{-T}\bigl(\boldsymbol{z}-\boldsymbol{U}(\boldsymbol{I}+\boldsymbol{U}^T\boldsymbol{U})^{-1}\boldsymbol{U}^T\boldsymbol{z}\bigr).
\end{aligned}
$$

$\boldsymbol{I}+\boldsymbol{U}^T\boldsymbol{U}$ is $m\times m$ and SPD with eigenvalues at least 1.
Each iteration takes whichever of this and the dense Cholesky of $\boldsymbol{H}$
has the lower operation count: the low-rank step wins when $m$ is small
against the number of dof. Both give the same step up to round-off.
`IcfOptions::low_rank` (default on) is ignored with `hessian_reuse`. The dense
path builds $\sum_i\boldsymbol{J}_i^T\boldsymbol{G}_i\boldsymbol{J}_i$ as one rank-$k$ update over the
nonzero blocks.

### Collision: broadphase and narrowphase

At $\boldsymbol{q}_n$, `compute_collision_update` poses every collision geometry (on a
joint, on a collision frame, or world-fixed) and its world AABB. Then
(`CollisionKinematics.hpp`):

| Stage | Function | Keeps a pair of `CollisionModel::pairs` when |
|---|---|---|
| broadphase | `compute_broadphase` | the boxes overlap, one grown by `broadphase_margin`; against a Halfspace, the box comes within the margin of its surface or reaches inside; against a two-sided Plane, within the margin on either side |
| narrowphase | `compute_narrowphase` | Coal finds contact within `speculative_margin` (contact patch, up to 4 points per pair) |

The broadphase sorts the boxes along x and sweeps when there are more than
about $2n\log_2n$ allowed pairs for $n$ geometries, and tests every
pair otherwise; both give the same pairs in the same order. With
`ImexStepOptions::collision_warmstart` (default on), the sweep starts from
the previous step's order and each pair's GJK search starts from its previous
direction; results agree to GJK's tolerance. `collision_threads` (default 1)
runs the frame poses and the narrowphase on OpenMP threads (16 or more frames
or pairs); results do not depend on it.

## Equilibrium

Headers: `EquilibriumResidual.hpp` (the residual and its Jacobians,
solver-independent) and `EquilibriumSolver.hpp` (`solve_equilibrium`,
damped Newton or trust-region dogleg), with the static tiers in `ForwardPass.hpp` /
`BackwardPass.hpp` and the closure rows in `LoopClosure.hpp`
(`closure_constraints_equilibrium` / `closure_jacobians_equilibrium`), all under `include/sorosimpp/algorithms/`.
The static solve takes equality rows only (closures, bilateral cables, coordinate
control); a model with a unilateral cable or a joint limit throws.

### Static equations

Set $\dot{\boldsymbol{q}}=\boldsymbol{0}$ and $\ddot{\boldsymbol{q}}=\boldsymbol{0}$, and define the required
gravity load $\boldsymbol{g}_{\mathrm{req}}(\boldsymbol{q})=\mathbf{ID}(\boldsymbol{q},\boldsymbol{0},\boldsymbol{0})$.
The solver finds a root of

$$
\boxed{\boldsymbol{R}_{\mathrm{eq}}(\boldsymbol{q},\boldsymbol{u},\boldsymbol{\lambda})=
\begin{bmatrix}
\boldsymbol{g}_{\mathrm{req}}(\boldsymbol{q})-\boldsymbol{A}(\boldsymbol{q})^T\boldsymbol{\lambda}-\boldsymbol{B}(\boldsymbol{q})\boldsymbol{u}+\boldsymbol{K}\boldsymbol{q}\\\boldsymbol{c}(\boldsymbol{q})
\end{bmatrix}=\boldsymbol{0},}
$$

with $\boldsymbol{c}=\boldsymbol{\Phi}^T\log(\boldsymbol{g}_{AB})$ and $\boldsymbol{A}=\boldsymbol{\Phi}^T \boldsymbol{J}_{\mathrm{rel}}$.
The force block is $\boldsymbol{R}=\mathbf{ID}-\boldsymbol{\tau}$, the same sign as the
dynamic force residual; the reaction $-\boldsymbol{A}^T\boldsymbol{\lambda}$ enters
$\mathbf{ID}$ through the applied wrenches. The lower block
enforces endpoint pose directly, without velocity or Baumgarte terms.
As in the dynamics, the multipliers live in `data.lambda`
(kept between solves as a warm start) and the closure rows in
`constraint_residual` (= $\boldsymbol{c}$), `d_constraint_residual_dq`, and
`constraint_jacobian` (= $\boldsymbol{A}$).

A passive open tree satisfies $\boldsymbol{K}\boldsymbol{q}+\boldsymbol{g}_{\mathrm{req}}(\boldsymbol{q})=\boldsymbol{0}$.
For prescribed rigid-joint poses, unknown actuator inputs can instead
supply the required holding forces.

### Separate static forward and backward passes

The static forward pass computes poses and motion subspaces. Its
derivative tier also computes tip Jacobians and local quantities needed
to differentiate force projection. The backward pass uses only gravity:

$$
\boldsymbol{f}_i^{\mathrm{eq}}=-\boldsymbol{\mathcal M}_i\operatorname{Ad}_{\boldsymbol{g}_i^{-1}}\boldsymbol{\gamma},\qquad
\frac{\partial \boldsymbol{f}_i^{\mathrm{eq}}}{\partial \boldsymbol{q}}
=-\boldsymbol{\mathcal M}_i\operatorname{ad}_{\operatorname{Ad}_{\boldsymbol{g}_i^{-1}}\boldsymbol{\gamma}}\boldsymbol{J}_i.
$$

It then accumulates and projects wrenches as in inverse dynamics.
These passes omit velocities, accelerations, their derivatives, the mass
matrix, and viscous-force assembly. The value-only residual uses the
cheap static forward tier even with closures: the reaction
$-\boldsymbol{A}^T\boldsymbol{\lambda}$ is applied as two tip wrenches built from poses
alone, so tip Jacobians are needed only for the derivative tier.

Constraint scratch storage is preallocated in `LinkageData::loop_closure`;
assembled residuals, Jacobians, and Newton state reside in
`EquilibriumWorkspace`. Applied point wrenches (values in
`point_wrench_values`) are included, as in the dynamics.

### Analytical Newton matrix

At fixed multipliers, the reaction derivative is

$$
\boldsymbol{H}_A=\frac{\partial(\boldsymbol{A}^T\boldsymbol{\lambda})}{\partial \boldsymbol{q}}.
$$

This includes derivatives of the inverse SE(3) tangent operator,
endpoint transforms, and motion subspaces. The residual derivatives are

$$
\begin{aligned}
(\boldsymbol{R}_{\mathrm{eq}})_q
&=\begin{bmatrix}
\dfrac{\partial \boldsymbol{g}_{\mathrm{req}}}{\partial \boldsymbol{q}}-\boldsymbol{H}_A
-\dfrac{\partial(\boldsymbol{B}\boldsymbol{u})}{\partial \boldsymbol{q}}+\boldsymbol{K}\\\dfrac{\partial \boldsymbol{c}}{\partial \boldsymbol{q}}
\end{bmatrix},\\
(\boldsymbol{R}_{\mathrm{eq}})_u&=\begin{bmatrix}-\boldsymbol{B}\\\boldsymbol{0}\end{bmatrix},\qquad
(\boldsymbol{R}_{\mathrm{eq}})_\lambda=\begin{bmatrix}-\boldsymbol{A}^T\\\boldsymbol{0}\end{bmatrix}.
\end{aligned}
$$

The Newton variables and matrix are

$$
\boldsymbol{z}=\begin{bmatrix}\boldsymbol{q}_{\mathcal Q_u}\\\boldsymbol{u}_{\mathcal U_u}\\\boldsymbol{\lambda}\end{bmatrix},
\qquad
\boldsymbol{J}_{\mathrm{eq}}=\begin{bmatrix}
((\boldsymbol{R}_{\mathrm{eq}})_q)_{:,\mathcal Q_u}&
((\boldsymbol{R}_{\mathrm{eq}})_u)_{:,\mathcal U_u}&
(\boldsymbol{R}_{\mathrm{eq}})_\lambda
\end{bmatrix}.
$$

Again $|\mathcal Q_u|+|\mathcal U_u|=n$, giving a square
$(n+m)\times(n+m)$ system. Known coordinates and inputs remain
fixed at the supplied values.

### Scaling, solvers, and convergence

With force and constraint tolerances $\epsilon_f$ and
$\epsilon_c$, the solver scales the rows using

$$
\boldsymbol{W}=\operatorname{diag}(\epsilon_f^{-1}\boldsymbol{I}_n,\epsilon_c^{-1}\boldsymbol{I}_m)
$$

and uses column-pivoted QR to solve

$$
(\boldsymbol{W}\boldsymbol{J}_{\mathrm{eq}})\Delta \boldsymbol{z}=-\boldsymbol{W}\boldsymbol{R}_{\mathrm{eq}}.
$$

`options.method` picks how that step is used:

- `EquilibriumMethod::DampedNewton` (default): starting with
  $\alpha=1$, it halves the step until

  $$
  \|\boldsymbol{W}\boldsymbol{R}_{\mathrm{eq}}(\boldsymbol{z}+\alpha\Delta \boldsymbol{z})\|_2
  \leq(1-10^{-4}\alpha)\|\boldsymbol{W}\boldsymbol{R}_{\mathrm{eq}}(\boldsymbol{z})\|_2.
  $$

  A rank-deficient $\boldsymbol{W}\boldsymbol{J}_{\mathrm{eq}}$ stops the solve.
- `EquilibriumMethod::TrustRegionDogleg`: Powell's dogleg on
  $\tfrac12\|\boldsymbol{W}\boldsymbol{R}_{\mathrm{eq}}\|_2^2$ within
  $\|\delta\boldsymbol{z}\|_2\le\Delta$. The step is the Gauss-Newton step if it fits, else
  the Cauchy step $-t\boldsymbol{g}$
  ($\boldsymbol{g}=(\boldsymbol{W}\boldsymbol{J}_{\mathrm{eq}})^T\boldsymbol{W}\boldsymbol{R}_{\mathrm{eq}}$) truncated to the radius,
  else the point at the radius on the segment between them. A step is
  accepted when the actual-to-predicted reduction ratio exceeds
  `accept_ratio`; the radius shrinks below a ratio of 1/4 and doubles above
  3/4. A rejected trial reuses the factorization; for a rank-deficient
  matrix the Gauss-Newton step is the least-squares (basic) solution of the pivoted QR.

Convergence requires both infinity-norm tests:

$$
\|\boldsymbol{g}_{\mathrm{req}}-\boldsymbol{A}^T\boldsymbol{\lambda}-\boldsymbol{\tau}\|_\infty\leq\epsilon_f,\qquad
\|\boldsymbol{c}(\boldsymbol{q})\|_\infty\leq\epsilon_c.
$$

`EquilibriumOptions` defaults to `force_tolerance = 1e-9`,
`constraint_tolerance = 1e-9`, `max_iterations = 50`, `max_step_trials = 20`
(halvings or rejected trust-region steps per iteration), and for the
dogleg `initial_radius = 1` and `accept_ratio = 1e-4`. The pose-log constraint mixes angular and linear
components; its tolerance bounds those components as represented,
rather than a separate Euclidean endpoint-distance metric.

```cpp
EquilibriumWorkspace ws(model);
EquilibriumOptions options;
// Set known values and initial guesses in data.q/u.
// Set data.lambda if a multiplier initial guess is available.
const EquilibriumResult result = solve_equilibrium(model, data, ws, options);
```

The solve sets `qd` and `qdd` to zero and updates unknown `q`, `u`, and
`data.lambda`. `compute_equilibrium_residual` and
`compute_equilibrium_residual_jacobians` expose the equations for use with
another root finder. The result reports convergence, iterations,
evaluation counts, and both residual norms. Failure statuses distinguish
iteration limits, a singular Newton matrix, no acceptable step, and
nonfinite values; nonconvergence leaves the last accepted iterate.
A converged root establishes static force balance and closure. The solver
does not test stability or enforce joint limits.
