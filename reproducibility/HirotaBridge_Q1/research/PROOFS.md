# Working proofs

This document records the complete argument skeletons used by the code and the
planned manuscript.  Constants are intentionally explicit where doing so
affects the reliability score.  Literature provenance will be attached before
the manuscript is written; no standard identity below will be presented as a
new historical result.

## Proposition 1: canonical-gauge bilinear equivalence

Let `q` be complex valued and sufficiently smooth on `[0,Z] x I`.  Fix the
left endpoint `t0` and set

```text
s(z,t) = integral(t0,t) (t-xi) |q(z,xi)|^2 dxi,
f(z,t) = exp(s(z,t)),
g(z,t) = q(z,t) f(z,t).
```

Then `f` is positive, `s(t0)=s_t(t0)=0`, and differentiation under the
integral gives `s_tt=|q|^2`.  If another real `s_bar` has the same second
derivative and the same two left-boundary values, `s-s_bar` is affine in `t`
and both affine coefficients vanish.  Hence the gauge-fixed lift is unique.

For arbitrary smooth `q` and `s`, direct product differentiation gives

```text
D_z(g.f)   = f^2 q_z,
D_t^2(g.f) = f^2 (q_tt + 2 s_tt q),
D_t^3(g.f) = f^2 (q_ttt + 6 s_tt q_t),
D_t^2(f.f) = 2 f^2 s_tt.
```

The symbolic audit in `scripts/verify_bilinear_identities.py` expands all four
identities without using the target equation.  Substitution of
`s_tt=|q|^2`, followed by division by positive `f^2`, proves both directions:

```text
(i D_z + alpha D_t^2 + i beta D_t^3)(g.f)=0
```

is equivalent to

```text
i q_z + alpha(q_tt+2|q|^2q)
        + i beta(q_ttt+6|q|^2q_t)=0.
```

The second bilinear equation is equivalent to the canonical-lift curvature
constraint.  The proposition remains pointwise valid when `q` is represented
on a periodic numerical window, although `s` and `f` need not be periodic.

## Proposition 1.1: periodic tau descriptor

Let `I=|q|^2` be periodic on a window of length `L` and let
`mu=L^{-1} integral I dt`.  The forcing `I-mu` has zero mean, so the periodic
Poisson equation

```text
sigma_tt = I-mu
```

has a solution.  Its Fourier coefficients are

```text
sigma_hat(0)=0,
sigma_hat(k)=-I_hat(k)/k^2,  k != 0.
```

Consequently, the zero-mean solution is unique.  Define

```text
s(t)=sigma(t)+(mu/2)(t-t0)^2
     -sigma_t(t0)(t-t0)-sigma(t0).
```

Direct differentiation gives `s_tt=I`, `s(t0)=0`, and `s_t(t0)=0`; uniqueness
of the canonical lift from Proposition 1 identifies this reconstruction with
the canonical log-tau coordinate.  If the input is translated on the torus,
uniqueness of the zero-mean Poisson solution shows that `sigma` and `sigma_t`
translate by the same amount, whereas `mu` is unchanged.  The pre-encoding
descriptor is therefore exact and translation equivariant.  The bounded
componentwise maps used in the network are numerical features rather than a
new bilinear identity.

## Theorem 2: first-order integrability-defect expansion

Let `X` be a Banach space and consider

```text
q_delta' = H(q_delta) + P_delta(q_delta),
P_delta  = sum(k=1,K) delta_k P_k,
q_delta(0)=q0.
```

Assume all solutions considered remain in a convex bounded set `U` for
`z in [0,Z]`, and on `U` assume

```text
||D H|| <= L,       ||D^2 H|| <= M2,
(sum_k ||P_k||^2)^1/2 <= P0,
(sum_k ||D P_k||^2)^1/2 <= MP.
```

Write `d=||delta||_2`, restrict `d<=d0`, and define

```text
Lambda = L + d0 MP,
A_Z = P0 Z exp(Lambda Z).
```

### Step 1: zeroth-order displacement

For `w=q_delta-q_H`, the mean-value theorem gives

```text
||w'|| <= (L+d MP)||w|| + d P0.
```

Gronwall's inequality therefore yields

```text
sup_[0,Z] ||w|| <= d A_Z.                                  (1)
```

### Step 2: tangent equations

For each coordinate, let

```text
eta_k' = D H(q_H) eta_k + P_k(q_H),  eta_k(0)=0,
eta_delta = sum_k delta_k eta_k.
```

Then

```text
eta_delta' = D H(q_H) eta_delta + P_delta(q_H).             (2)
```

### Step 3: quadratic remainder

Set `R=w-eta_delta`.  Taylor expansion with integral remainder gives

```text
R' = D H(q_H)R + R_H + R_P,
||R_H|| <= (M2/2)||w||^2,
||R_P|| <= d MP ||w||.
```

Using (1) and Gronwall again,

```text
sup_[0,Z] ||R||
 <= exp(LZ) Z [(M2/2) A_Z^2 + MP A_Z] d^2.                 (3)
```

Thus the defect expansion is uniformly first-order accurate over every finite
interval satisfying the stated invariant-neighborhood assumption.

### Corollary 2.1: architecture-level error decomposition

Suppose learned approximations satisfy

```text
||q_H_hat-q_H|| <= eps_H,
||eta_k_hat-eta_k|| <= eps_T,k,
||C_hat|| <= eps_C,
```

and the architecture is

```text
q_hat_delta = q_H_hat
            + sum_k delta_k eta_k_hat
            + rho(delta) C_hat,
|rho(delta)| <= c_rho ||delta||^2.
```

Combining the triangle inequality with (3) yields

```text
||q_hat_delta-q_delta||
 <= eps_H + sum_k |delta_k| eps_T,k
    + [C_Z + c_rho eps_C] ||delta||^2.
```

The useful content is the separation between integrable approximation error,
tangent approximation error, and unavoidable second-order defect.  A generic
conditioned FNO has no architectural requirement to satisfy this expansion.

### Corollary 2.2: source-consistent tangent jet

For normalized coordinate `epsilon_k=delta_k/c_k`, differentiation of the
perturbed evolution at the integrable manifold gives

```text
eta_k' = D H(q_H) eta_k + c_k P_k(q_H),
eta_k(0)=0.
```

Evaluation at `z=0`, where `q_H(0)=q0`, yields

```text
eta_k'(0)=c_k P_k(q0).
```

Assuming twice differentiability in `z`, Taylor's theorem gives

```text
eta_k(z)=z c_k P_k(q0)+O(z^2).
```

The proposed parameterization

```text
eta_k_hat(z)=z c_k P_k(q0)+z^2 C_theta,k(z)
```

has the same value and first derivative at the origin for every set of network
weights.  If `C_theta,k` is bounded near the origin, subtraction of the two
expansions proves `||eta_k_hat-eta_k||=O(z^2)`.  This is an initial-jet
consistency statement, not a global accuracy guarantee.

### Corollary 2.3: centered finite-difference sensitivity

Let `S(epsilon)` denote the solution map at fixed propagation distance, with
all normalized defects zero except the scalar coordinate under consideration.
If `S` is three times continuously differentiable on `[-h,h]`, Taylor
expansion in the Banach solution space gives

```text
S(h)  = S(0) + h S'(0) + (h^2/2) S''(0)
        + (h^3/6) S'''(xi_plus),
S(-h) = S(0) - h S'(0) + (h^2/2) S''(0)
        - (h^3/6) S'''(xi_minus).
```

After subtraction and division by `2h`, boundedness of the third derivative
implies

```text
||[S(h)-S(-h)]/(2h)-S'(0)|| <= C h^2.
```

Applying the bound to every coordinate and inserting the result into Theorem
2 yields

```text
||q_delta-q_H-sum_k epsilon_k eta_k^[h]||
 <= C_1 ||epsilon||^2 + C_2 h^2 ||epsilon||_1.
```

The argument is uniform in propagation distance whenever the derivative
bounds are uniform on the finite interval.  The comparator costs one nominal
solve and two perturbed solves per defect coordinate; stored sensitivities may
be used for accuracy evaluation, whereas separately timed online reruns are
required for an honest computational comparison.

### Corollary 2.4: solver-anchored error decomposition

Let the fixed numerical integrable anchor satisfy

```text
||Phi_z^[m](q0)-Phi_z(q0)|| <= eps_A(m)
```

uniformly over the evaluation set and propagation interval.  Define

```text
q_hat_delta = Phi_z^[m](q0)+sum_k epsilon_k eta_k_hat(z).
```

Adding and subtracting `Phi_z(q0)+sum_k epsilon_k eta_k(z)`, applying the
triangle inequality, and then using Theorem 2 gives

```text
||q_hat_delta-q_delta||
 <= eps_A(m)+sum_k |epsilon_k| eps_T,k+C_Z||epsilon||^2.
```

If a stable order-`p` discretization supplies `eps_A(m)<=C_A(Z/m)^p`, the
first term has the stated mesh dependence.  For the implemented
symmetric-split/RK4 anchor, the nominal 256-point step count is conservatively
refined by `max{1,ceil[(N/256)^2]}`.  This rate and grid rule are treated as
empirical numerical properties to be audited rather than a proved global
order for the nonlinear PDE.  Non-finite sample paths trigger deterministic
per-sample step doubling, with no more than three refinements; unresolved
failures raise an exception, and the audit reports both incidence and maximum
refinement depth.  This numerical safeguard is not part of the formal error
bound, whose stability premise remains explicit.  Because the implementation explicitly returns
`q0` when `z=0`, both the
anchor and the full learned map satisfy the initial value exactly in machine
arithmetic; the source-consistent branch additionally satisfies the first
defect jet described in Corollary 2.2.

For the support-gated implementation, write the raw learned correction as
`C_theta` and let `gamma=exp(-d_support^2)`.  Since `0<gamma<=1`, direct
homogeneity gives

```text
||q_hat_delta-Phi_z^[m](q0)||=gamma ||C_theta||<=||C_theta||.
```

The identity proves contraction toward the audited anchor, but not contraction
toward the unavailable exact perturbed field.  No stronger safety claim is
licensed without an independent error estimator.

### Regularity warning for highest-order defects

When a defect multiplies an unbounded operator such as `partial_tttt`, the
Frechet differentiability assumption is not automatic in the base `L2` space.
The initial condition and the flow must lie in a sufficiently regular domain of
that operator.  A pulse that is merely small, rather than periodically smooth,
at the edges of an FFT window violates the numerical analogue of this
assumption.  The defect audit therefore contains an untapered negative control
and a `C-infinity` periodic-compatible condition.  Only the latter is used to
test the quadratic expansion.

## Theorem 3: conditional residual-to-field error bound

Let `u=q_hat`, `v=q`, and `w=u-v`.  Suppose both fields satisfy periodic or
sufficiently decaying boundary conditions and

```text
||u||_infinity, ||v||_infinity <= M,
||u_t||_infinity, ||v_t||_infinity <= M_t.
```

Let `u` satisfy the Hirota evolution with additive evolution residual `r`,
whereas `v` satisfies the equation exactly.  Under the real complex `L2`
inner product, the operators `i alpha partial_tt` and `-beta partial_ttt` are
skew and contribute zero to the energy derivative.

For `N0(u)=|u|^2u`,

```text
||N0(u)-N0(v)||_2 <= 3 M^2 ||w||_2.
```

For `N1(u)=|u|^2u_t`, decompose

```text
N1(u)-N1(v)=|u|^2w_t+(|u|^2-|v|^2)v_t.
```

Integration by parts in the first term gives

```text
|Re <w, |u|^2 w_t>| <= M M_t ||w||_2^2,
|Re <w, (|u|^2-|v|^2)v_t>| <= 2 M M_t ||w||_2^2.
```

Consequently,

```text
(1/2) d/dz ||w||_2^2
 <= K ||w||_2^2 + ||w||_2 ||r||_2,
K = 6 |alpha| M^2 + 18 |beta| M M_t.
```

Dividing by `||w||_2` through a standard epsilon regularization and applying
Gronwall yields

```text
||w(z)||_2
 <= exp(Kz) [||w(0)||_2 + integral(0,z) exp(-Kxi)||r(xi)||_2 dxi].
```

The theorem explains why a residual may rank prediction risk, but the bound is
not automatically computable because `M` and `M_t` also bound the unknown exact
solution.  The empirical paper must distinguish a conditional theorem from a
calibrated validation-set risk indicator.

## Proposition 4: exact mass balance for the chosen defect family

For

```text
q_z = H(q) - a q - r q (|q|^2)_t + i d4 q_tttt,
```

with real coefficients and periodic or decaying boundaries, define

```text
Mass(z)=integral |q(z,t)|^2 dt.
```

The integrable Hirota flow contributes zero.  The fourth derivative term has a
real fourth-derivative quadratic form multiplied by `i`, so its real part is
zero.  The Raman contribution is

```text
-2r integral |q|^2 (|q|^2)_t dt
=-r integral partial_t |q|^4 dt=0.
```

Only attenuation remains, giving

```text
Mass'(z)=-2a Mass(z),
Mass(z)=Mass(0) exp(-2az).
```

This balance law replaces an incorrect conservation penalty in attenuating
experiments and supplies a separate solver and model audit.
