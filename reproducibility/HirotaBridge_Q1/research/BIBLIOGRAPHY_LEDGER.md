# Verified bibliography ledger (journal-only freeze, 2026-08-10)

This ledger records the exact bibliography used by the manuscript after the
journal-only reference freeze. All 17 entries are journal articles: 16 DOI
records were matched against Crossref and publisher metadata, while the JMLR
article was matched against the journal's official article page. The two
entries supplied through `refs.docx` were also resolved independently by DOI;
their inclusion does not rely on the Word file alone.

Venue quartiles are deliberately not encoded as permanent bibliographic facts,
because indexing assignments can change by database and year. No conference,
preprint, book, or unverified web citation appears in the manuscript
bibliography.

## Final sources and permitted use

| Key | Verified source | Verification route | Permitted manuscript role |
|---|---|---|---|
| `Hirota1973` | R. Hirota, "Exact envelope-soliton solutions of a nonlinear wave equation," *Journal of Mathematical Physics* 14(7), 805--809 (1973), DOI `10.1063/1.1666399` | Crossref and AIP DOI record | Original Hirota equation, envelope-soliton result, and Hirota derivative provenance. |
| `Dudley2006` | J. M. Dudley, G. Genty, and S. Coen, "Supercontinuum generation in photonic crystal fiber," *Reviews of Modern Physics* 78(4), 1135--1184 (2006), DOI `10.1103/RevModPhys.78.1135` | Crossref and APS DOI record | Generalized NLSE structure, higher-order dispersion, and delayed Raman response. |
| `Wai1986` | P. K. A. Wai, C. R. Menyuk, Y. C. Lee, and H. H. Chen, "Nonlinear pulse propagation in the neighborhood of the zero-dispersion wavelength of monomode optical fibers," *Optics Letters* 11(7), 464--466 (1986), DOI `10.1364/OL.11.000464` | Crossref and Optica article page | Higher-order optical-pulse propagation near zero dispersion. |
| `Ohkuma1987` | K. Ohkuma, Y. H. Ichikawa, and Y. Abe, "Soliton propagation along optical fibers," *Optics Letters* 12(7), 516--518 (1987), DOI `10.1364/OL.12.000516` | Crossref; page range checked on Optica article page | Optical-fiber interpretation of the integrable modified nonlinear Schrödinger/Hirota flow. |
| `Kassam2005` | A.-K. Kassam and L. N. Trefethen, "Fourth-order time-stepping for stiff PDEs," *SIAM Journal on Scientific Computing* 26(4), 1214--1233 (2005), DOI `10.1137/S1064827502410633` | Crossref and SIAM DOI record | ETDRK4 numerical methodology. |
| `Cox2002` | S. M. Cox and P. C. Matthews, "Exponential time differencing for stiff systems," *Journal of Computational Physics* 176(2), 430--455 (2002), DOI `10.1006/jcph.2002.6995` | Crossref and Elsevier DOI record | Exponential time-differencing provenance. |
| `Kovachki2023` | N. Kovachki et al., "Neural operator: Learning maps between function spaces with applications to PDEs," *Journal of Machine Learning Research* 24(89), 1--97 (2023) | Official JMLR article page `https://www.jmlr.org/papers/v24/21-1524.html` | Neural-operator and Fourier neural-operator definitions. |
| `Lu2021DeepONet` | L. Lu et al., "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators," *Nature Machine Intelligence* 3, 218--229 (2021), DOI `10.1038/s42256-021-00302-5` | Crossref and Nature DOI record | DeepONet architecture and operator-regression baseline. |
| `Li2024PINO` | Z. Li et al., "Physics-Informed Neural Operator for Learning Partial Differential Equations," *ACM/IMS Journal of Data Science* 1(3), 1--27 (2024), DOI `10.1145/3648506` | Crossref and ACM DOI record | Governing-residual constraints for neural operators. |
| `Raissi2019` | M. Raissi, P. Perdikaris, and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," *Journal of Computational Physics* 378, 686--707 (2019), DOI `10.1016/j.jcp.2018.10.045` | Crossref and Elsevier DOI record | PINN formulation. |
| `Pu2024` | J. Pu and Y. Chen, "Lax pairs informed neural networks solving integrable systems," *Journal of Computational Physics* 510, 113090 (2024), DOI `10.1016/j.jcp.2024.113090` | Crossref and Elsevier DOI record | Lax-pair constraints for per-instance integrable-system learning. |
| `Zhang2024` | S.-f. Sun, S.-f. Tian, and B. Li, "The data-driven rogue waves of the Hirota equation by using Mix-training PINNs approach," *Physica D: Nonlinear Phenomena* 465, 134202 (2024), DOI `10.1016/j.physd.2024.134202` | Crossref and Elsevier DOI record | PINN study of localized Hirota rogue waves. |
| `Jiang2022` | X. Jiang, D. Wang, X. Chen, and M. Zhang, "Physics-Informed Neural Network for Optical Fiber Parameter Estimation From the Nonlinear Schrödinger Equation," *Journal of Lightwave Technology* 40(21), 7095--7105 (2022), DOI `10.1109/JLT.2022.3199782` | Crossref and IEEE Xplore record | NLSE-constrained inverse learning in fiber optics, including the reported ultrashort-pulse scenario. |
| `TuanThua2026` | N. M. Tuan and H. T. Thua, "On implementing Hirota bilinear neural network method and physic-informed of a new fourth-order nonlinear (3+1)-dimensional Ablowitz--Kaup--Newell--Segur equation," *Journal of Computational Mathematics and Data Science* 21, 100138 (2026), DOI `10.1016/j.jcmds.2026.100138` | Present in `refs.docx`; independently matched to Crossref and Elsevier metadata | User-requested terminology boundary for bilinear neural trial functions. |
| `TuanMeesad2025` | N. M. Tuan and P. Meesad, "New solutions of sixth-order Benney--Luke equation using bilinear neural network method," *Zeitschrift fuer Angewandte Mathematik und Physik* 76(4), article 133 (2025), DOI `10.1007/s00033-025-02516-8` | Present in `refs.docx`; independently matched to Crossref and Springer metadata | User-requested exact-solution bilinear-neural precedent. |
| `FieldWelsh2007` | C. A. Field and A. H. Welsh, "Bootstrapping clustered data," *Journal of the Royal Statistical Society Series B: Statistical Methodology* 69(3), 369--390 (2007), DOI `10.1111/j.1467-9868.2007.00593.x` | Crossref and journal DOI record | Cluster-aware resampling for correlated observations. |
| `Hendrickx2024` | K. Hendrickx, L. Perini, D. Van der Plas, W. Meert, and J. Davis, "Machine learning with a reject option: a survey," *Machine Learning* 113(5), 3073--3110 (2024), DOI `10.1007/s10994-024-06534-x` | Crossref and Springer article page | Reject-option evaluation and risk--coverage context. |

## Citation restrictions

1. A citation may support only the claim stated in the cited source; venue
   prestige is not treated as evidence for a scientific assertion.
2. The normalized perturbation model, canonical tau lift, propositions, and
   bounds are identified as the present derivations; no equation is represented
   as copied from a source when the cited article supplies only provenance.
3. Priority terms such as "first," "novel," and "state of the art" remain
   prohibited unless a fresh database and citation-chain audit is performed
   immediately before submission.
4. DOI and official journal records take precedence over search snippets,
   author-uploaded manuscripts, and automatically generated citations.
