# Novelty audit (journal-only verified set, 2026-08-10)

This ledger separates the journal articles whose terminology or task setting is
closest to HirotaBridge. Bibliographic metadata were checked against DOI
records or the official journal page. The comparison supports a scoped research
gap; no exhaustive priority claim is inferred from a finite literature set.

| Work | Verified contribution | Difference from HirotaBridge |
|---|---|---|
| Kovachki et al., *Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs*, JMLR 24(89), 1--97 (2023) | Defines discretization-invariant neural operators and includes Fourier neural operators among the efficient parameterizations. | Supplies the global spectral operator backbone, whereas no integrable anchor, tau descriptor, or first-order defect decomposition is imposed. |
| Lu et al., *Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators*, Nature Machine Intelligence 3, 218--229 (2021), DOI `10.1038/s42256-021-00302-5` | Establishes and evaluates the branch--trunk DeepONet architecture. | Supplies a non-Fourier operator baseline; no near-integrable decomposition is imposed. |
| Li et al., *Physics-Informed Neural Operator for Learning Partial Differential Equations*, ACM/IMS Journal of Data Science 1(3), 1--27 (2024), DOI `10.1145/3648506` | Combines operator supervision with governing-equation residuals. | A governing residual does not encode agreement with a supplied integrable solver or the first variation in defect space. |
| Pu and Chen, *Lax pairs informed neural networks solving integrable systems*, Journal of Computational Physics 510, 113090 (2024), DOI `10.1016/j.jcp.2024.113090` | Inserts Lax-pair equations and compatibility conditions into per-instance physics-informed networks. | The reported setting concerns per-instance learning on integrable systems rather than an amortized operator across integrable and nonintegrable regimes. |
| Sun, Tian, and Li, *The data-driven rogue waves of the Hirota equation by using Mix-training PINNs approach*, Physica D 465, 134202 (2024), DOI `10.1016/j.physd.2024.134202` | Evaluates mix-training PINNs for localized rogue-wave solutions of the Hirota equation. | No tau-feature operator, tangent defect branch, trajectory-level OOD evaluation, or perturbation theorem is supplied. |
| Jiang et al., *Physics-Informed Neural Network for Optical Fiber Parameter Estimation From the Nonlinear Schrödinger Equation*, Journal of Lightwave Technology 40(21), 7095--7105 (2022), DOI `10.1109/JLT.2022.3199782` | Uses an NLSE-constrained PINN for optical-fiber parameter estimation and reports several signal scenarios. | The task is inverse parameter estimation rather than repeated forward operator prediction around an integrable anchor. |
| Tuan and Thua, *On implementing Hirota bilinear neural network method and physic-informed of a new fourth-order nonlinear (3+1)-dimensional AKNS equation*, Journal of Computational Mathematics and Data Science 21, 100138 (2026), DOI `10.1016/j.jcmds.2026.100138` | Uses bilinear-neural and physics-informed constructions for a higher-dimensional AKNS equation. | The neural trial-function setting differs from an amortized solution operator with an audited numerical anchor. |
| Tuan and Meesad, *New solutions of sixth-order Benney--Luke equation using bilinear neural network method*, ZAMP 76, article 133 (2025), DOI `10.1007/s00033-025-02516-8` | Constructs solution families through a bilinear neural-network method. | The target PDE, exact-solution objective, and neural object differ from the proposed near-integrable operator. |

## Defensible gap within the verified set

No article in the table jointly supplies all of the following components:

1. an equation-specific, gauge-fixed periodic tau descriptor for operator inputs;
2. a learned solution operator split into a numerical integrable anchor and
   supervised first variations with respect to normalized physical defects;
3. an architecture-level first-order consistency statement with a quadratic
   perturbation remainder;
4. trajectory-disjoint tests on unseen pulse families, base parameters, and
   out-of-range nonintegrable defects; and
5. an empirical failure-ranking score accompanied by solver and refinement
   audits.

The preceding statement is restricted to the verified set and is not a claim of
global priority. A database search and backward/forward citation-chain check
must be repeated immediately before journal submission.

## Terminology and comparator boundaries

The phrase *bilinear neural network method* commonly denotes a neural or
polynomial trial function inserted into a Hirota bilinear form. HirotaBridge
instead denotes an amortized neural solution operator whose tau descriptor is a
gauge-normalized structural coordinate; the manuscript states this distinction
before presenting the method.

The centered-sensitivity solver,
`q_H + sum_k epsilon_k eta_k^[h]`, remains the strongest intrusive comparator
because one nominal and two perturbed PDE solves are required per defect
direction. Consequently, the paper reports accuracy, online runtime, and the
amortization setting separately, while no claim of unconditional accuracy
superiority is made.
