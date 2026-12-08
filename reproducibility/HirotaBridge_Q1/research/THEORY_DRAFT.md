# Theory draft: canonical tau lift and perturbation consistency

## 1. Setting

For a complex field `q(z,t)`, consider

```text
i q_z + alpha (q_tt + 2 |q|^2 q)
      + i beta (q_ttt + 6 |q|^2 q_t) = 0.                 (H)
```

The intended boundary class is either sufficiently decaying on the real line
or periodic for the physical field.  The canonical log-tau variable need not be
periodic even when the physical field is represented on a periodic numerical
window.

## 2. Canonical normalized tau lift

Let `t0` be the left boundary and define

```text
s(z,t) = integral(t0,t) (t-xi) |q(z,xi)|^2 dxi,
f = exp(s),
g = q f.
```

Then `s(t0)=s_t(t0)=0` and `s_tt=|q|^2`.

### Proposition 1 (canonical-gauge bilinear equivalence)

Assume `q` is sufficiently smooth for all derivatives below.  The canonical
pair `(g,f)` satisfies

```text
(i D_z + alpha D_t^2 + i beta D_t^3)(g . f) = 0,
D_t^2(f . f) = 2 g g*,
```

if and only if `q` satisfies (H).

The proof follows from the normalized identities

```text
D_z(g.f)/f^2   = q_z,
D_t^2(g.f)/f^2 = q_tt + 2 s_tt q,
D_t^3(g.f)/f^2 = q_ttt + 6 s_tt q_t,
D_t^2(f.f)/(2 f^2) = s_tt.
```

The important consequence is not a second independent physics equation.  The
result supplies a unique, non-overflowing tau lift after gauge fixing and
states exactly when the bilinear and physical residuals coincide.

### Proposition 1.1 (periodic tau descriptor)

On a periodic window of length `L`, set

```text
mu = (1/L) integral |q|^2 dt,
sigma_tt = |q|^2 - mu,
integral sigma dt = 0.
```

The zero-mean periodic `sigma` is unique.  Moreover, the canonical unwrapped
log-tau coordinate can be reconstructed by

```text
s(t) = sigma(t) + (mu/2)(t-t0)^2
       - sigma_t(t0)(t-t0) - sigma(t0).
```

Thus `(mu, sigma, sigma_t)` is an exact periodic descriptor of the canonical
tau curvature, even though `s` and `f=exp(s)` are not periodic.  The descriptor
is translation equivariant: translating the physical field translates
`sigma` and `sigma_t`, whereas `mu` remains invariant.  This decomposition is
used by the periodic-tau neural operators, with bounded monotone encodings
applied only for numerical conditioning.

## 3. Near-integrable family

Write the perturbed evolution abstractly as

```text
q_z = H(q) + sum_k delta_k P_k(q),       q(0)=q0.          (P)
```

Let `q_H` solve the unperturbed flow and let `eta_k` solve

```text
(eta_k)_z = D H(q_H) eta_k + P_k(q_H),   eta_k(0)=0.       (T)
```

### Theorem 2 (first-order integrability-defect expansion)

Suppose `H` is twice continuously Frechet differentiable and each `P_k` is
continuously Frechet differentiable on a bounded invariant neighborhood of
the unperturbed trajectory.  For a finite propagation interval `[0,Z]`,

```text
q_delta(z) = q_H(z) + sum_k delta_k eta_k(z) + R_delta(z),
sup_[0,Z] ||R_delta(z)|| <= C_Z ||delta||^2.
```

The constant depends on derivative bounds of the vector fields and the
unperturbed flow, but not on `delta` inside the stated neighborhood.

This theorem motivates an architecture whose free nonlinear correction is
multiplied by a function that is quadratic at the integrable manifold.

### Corollary 2.2 (source-consistent tangent jet)

When `delta_k` is normalized by a physical scale `c_k`, the corresponding
tangent satisfies

```text
eta_k(0)=0,                  (eta_k)_z(0)=c_k P_k(q0).
```

The source-consistent branch is parameterized as

```text
eta_k_hat(z)=z c_k P_k(q0)+z^2 C_theta,k(q0,alpha,beta,z).
```

Therefore, both initial conditions of the tangent jet are exact by
construction.  If the true tangent is twice differentiable in propagation
distance and the learned correction is locally bounded, the tangent error is
`O(z^2)` as `z -> 0` independently of the trained weights.  Attenuation,
Raman, and fourth-order-dispersion generators are evaluated spectrally from
the initial field with the same normalized scales used to generate data.

### Corollary 2.3 (centered-sensitivity numerical comparator)

Assume one additional defect derivative so that the solution map is three
times continuously differentiable in each normalized defect coordinate.  For
step `h`, define the intrusive centered sensitivity

```text
eta_k^[h](z) = [q_(h e_k)(z)-q_(-h e_k)(z)]/(2h).
```

Uniformly on a finite propagation interval,

```text
eta_k^[h] = eta_k + O(h^2),
q_delta = q_H + sum_k epsilon_k eta_k^[h]
          + O(||epsilon||^2 + h^2 ||epsilon||_1),
```

where `epsilon_k=delta_k/c_k` denotes the normalized defect.  This formula
defines a strong non-neural comparator rather than training supervision alone.
For `K` defect directions, online evaluation requires `2K+1` complete PDE
solves per initial condition; the proposed operator amortizes the same map in
one forward pass.  Accuracy and runtime must therefore be reported together,
and superiority may be claimed only in a speed--accuracy or repeated-query
sense when the intrusive comparator remains more accurate.

### Corollary 2.4 (solver-anchored defect error decomposition)

Let `Phi_z(q0)` denote the integrable flow and let `Phi_z^[m](q0)` be a stable
order-`p` numerical approximation formed from `m` propagation steps, with

```text
sup_[0,Z] ||Phi_z^[m](q0)-Phi_z(q0)|| <= C_A (Z/m)^p.
```

For source-consistent learned tangents `eta_k_hat`, the solver-anchored map

```text
q_hat_delta = Phi_z^[m](q0) + sum_k epsilon_k eta_k_hat
```

obeys

```text
||q_hat_delta-q_delta||
 <= C_A (Z/m)^p + sum_k |epsilon_k| eps_T,k + C_Z ||epsilon||^2,
```

whenever `||eta_k_hat-eta_k|| <= eps_T,k` on the stated bounded set.  The
anchor error is therefore separated from tangent-learning error and the
unavoidable first-order truncation.  The implementation uses a symmetric
spectral split with RK4 for the nonlinear subflow.  A nominal count `m0` at
256 grid points is refined as

```text
m_N = m0 max{1, ceil[(N/256)^2]}.
```

This conservative grid rule is fixed before model evaluation; the order and
constant are not assumed from the scheme name and are measured by a
step-doubling audit against independently resolved reference trajectories.
Exactness is claimed only at `z=0`, which is imposed structurally.  A
deterministic numerical safeguard recomputes only non-finite samples with
twice the nominal step count, for at most three refinements; a remaining
failure raises an exception rather than being imputed.  Refinement incidence
and maximum depth are recorded in the anchor audit, so this safeguard cannot
silently improve or censor the reported evaluation set.

The learned defect correction is additionally multiplied by a deterministic
support factor `gamma(x) in (0,1]`.  Six low-order features of the initial
field and the integrable coefficients are enclosed by a robust box calibrated
only on training trajectories; a squared exponential of normalized distance
to that box defines `gamma`.  Hence

```text
||q_hat_delta-Phi_z^[m](q0)|| = gamma(x) ||C_theta(x,delta)||,
```

and the method continuously reverts to the audited numerical anchor as the
integrable coordinates leave training support.  The gate does not constitute
a formal no-harm guarantee relative to the unknown perturbed solution; the
gate value and OOD errors must be reported jointly.

## 4. Conditional residual-to-error control

Let `q_hat` have initial mismatch `e0` and physical residual `r`.  Under
periodic or decaying boundaries, the second- and third-order linear dispersion
terms are skew in the real `L2` energy estimate.  If the exact and predicted
fields obey uniform amplitude and first-derivative bounds `M` and `M_t`, an
energy estimate has the form

```text
||q_hat(z)-q(z)||_2
 <= exp(K z) [ ||e0||_2 + integral(0,z) ||r(xi)||_2 dxi ],
K = 6 |alpha| M^2 + 18 |beta| M M_t.
```

The coefficient is deliberately conservative.  A complete proof must track
the complex real inner product and integration-by-parts terms.  The result is
conditional because an a priori bound on the exact trajectory is required;
the paper must not call the empirical risk score a rigorous certificate unless
this assumption is made operational and checked.
