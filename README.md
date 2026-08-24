# A Configurational Phase-Field Framework for Classifying Residual-Stress Effects in Brittle Fracture

[![Year](https://img.shields.io/badge/Year-2026-blue)](#)
[![Method](https://img.shields.io/badge/Method-Phase--Field%20Fracture-purple)](#)
[![Mechanics](https://img.shields.io/badge/Mechanics-Configurational%20Mechanics-darkgreen)](#)
[![Physics](https://img.shields.io/badge/Physics-Residual%20Stress-red)](#)
[![License](https://img.shields.io/badge/License-TBD-lightgrey)](#license)

This repository contains the computational framework and numerical examples associated with the paper:

> **A Configurational Phase-Field Framework for Classifying Residual-Stress Effects in Brittle Fracture**  
> Kalyana B. Nakshatrala  
> Department of Civil and Environmental Engineering, University of Houston

The work develops a mechanics-based criterion for determining whether a self-equilibrated residual-stress field **shields**, is **neutral to**, or **anti-shields** a prescribed crack-extension mode. Residual stress is generated from a prescribed residual eigenstrain, mechanically equilibrated before external loading, and then carried into a variational phase-field fracture calculation. A diffuse virtual crack-extension argument separates the residual contribution to the crack-driving force from the externally induced contribution.

The central physical message is simple: **residual-stress shielding is a configurational-overlap effect, not a pointwise stress-sign effect.**

---

## Conceptual overview

<p align="center">
  <img src="assets/Fig_1_Conceptual_Framework.png" width="900" alt="Conceptual framework for residual-stress shielding and anti-shielding">
</p>

<p align="center">
  <b>Figure 1.</b> Residual eigenstrain is prescribed and mechanically equilibrated first. External loading and phase-field fracture are then applied, followed by a diffuse virtual crack-extension calculation and shielding assessment.
</p>

---

## Highlights

- **Eigenstrain-generated residual stress:** residual stress is obtained from mechanical equilibration of a prescribed residual eigenstrain field rather than imposed directly as an arbitrary stress tensor.
- **Two-stage mechanics:** residual equilibration is solved first; external loading and fracture are subsequently applied to the equilibrated body.
- **Diffuse virtual crack extension:** the phase-field crack is virtually advanced through a smooth material perturbation field.
- **Residual interaction functional:** the residual contribution to the crack-driving force is isolated relative to a residual-free fixed-state comparison.
- **Bounded shielding index:** the sign of the index classifies shielding, neutrality, and anti-shielding.
- **Mode dependence:** shielding is a property of the pair consisting of the residual field and the selected crack-extension mode.
- **Configurational overlap:** the effect depends on the spatial overlap between the residual state and the crack-extension sensitivity field, not on the local sign of residual stress alone.

---

## Two-stage boundary-value problem

<p align="center">
  <img src="assets/Fig_2_Two_Stage_BVP.png" width="850" alt="Residual equilibration followed by externally loaded phase-field fracture">
</p>

<p align="center">
  <b>Figure 2.</b> The prescribed residual eigenstrain is first equilibrated to obtain the residual displacement and self-equilibrated residual stress. The equilibrated residual state is then carried into the externally loaded phase-field fracture problem.
</p>

The infinitesimal elastic strain is

```math
\mathbf{E}_{e}(\mathbf{u},\mathbf{x})
=
\mathbf{E}(\mathbf{u})-\mathbf{E}_{r}(\mathbf{x}),
\qquad
\mathbf{E}(\mathbf{u})
=
\operatorname{sym}(\operatorname{grad}[\mathbf{u}]).
```

For the initially intact residual-equilibration problem,

```math
\mathbf{T}_{r}
=
\mathbb{C}\big(\mathbf{E}(\mathbf{u}_{r})-\mathbf{E}_{r}\big),
```

with

```math
\operatorname{div}[\mathbf{T}_{r}]=\mathbf{0}
\qquad \text{in }\Omega,
```

subject only to the minimal constraints required to eliminate rigid-body modes. Thus, the residual stress used in the fracture calculation is a mechanically self-equilibrated internal state.

---

## Phase-field fracture model

The phase-field variable satisfies

```math
\phi:\Omega\rightarrow[0,1],
```

where `phi = 0` denotes intact material and `phi = 1` denotes fully fractured material. The tensile part of the elastic energy is degraded through

```math
g(\phi)=(1-\eta)(1-\phi)^2+\eta,
\qquad 0<\eta\ll1.
```

The regularized total potential energy has the form

```math
\Pi_{\ell}(\mathbf{u},\phi;\mathbf{E}_{r})
=
\int_{\Omega}
\psi_{\mathrm d}\big(\mathbf{E}(\mathbf{u})-\mathbf{E}_{r},\phi\big)
\,\mathrm d\Omega
+
\int_{\Omega}
G_{c0}\,\gamma_{\ell}^{\mathbf H}(\phi,\operatorname{grad}[\phi])
\,\mathrm d\Omega
-
W_{\mathrm{ext}}(\mathbf{u}).
```

The formulation permits isotropic or direction-dependent fracture resistance through the structural tensor `H`.

---

## Diffuse virtual crack extension

<p align="center">
  <img src="assets/Fig_3_Diffuse_Virtual_Crack_Extension.png" width="760" alt="Diffuse virtual crack extension used to evaluate configurational driving force">
</p>

<p align="center">
  <b>Figure 3.</b> A smooth material perturbation field virtually advances the active diffuse crack zone. The negative material derivative of the total potential energy defines the regularized configurational crack-driving force for the selected extension mode.
</p>

For a virtual crack-extension field `V`, the regularized crack-driving force is

```math
\mathcal{G}_{\ell}[\boldsymbol{\mathcal V}]
:=
-\mathrm{D}_{\boldsymbol{\mathcal V}}\Pi_{\ell}.
```

For the residually stressed state and its residual-free fixed-state comparison,

```math
\mathcal{G}_{\ell}^{R}[\boldsymbol{\mathcal V}]
=
-\mathrm{D}_{\boldsymbol{\mathcal V}}
\Pi_{\ell}(\mathbf{u}^{R},\phi;\mathbf{E}_{r}),
```

```math
\mathcal{G}_{\ell}^{0}[\boldsymbol{\mathcal V}]
=
-\mathrm{D}_{\boldsymbol{\mathcal V}}
\Pi_{\ell}(\mathbf{u}^{0},\phi;\mathbf{0}).
```

The residual-stress interaction functional is the difference

```math
\mathcal{I}_{\ell}^{\mathrm{res}}
[\mathcal Z,\boldsymbol{\mathcal V}]
:=
\mathcal{G}_{\ell}^{R}[\boldsymbol{\mathcal V}]
-
\mathcal{G}_{\ell}^{0}[\boldsymbol{\mathcal V}].
```

This is the central diagnostic quantity. It is **not** the residual stress at the crack tip and **not** an average residual stress over the process zone; it is the signed configurational work of the residual state on the selected diffuse crack-extension mode.

---

## Shielding index and classification

For comparison across different loads, geometries, and residual-stress magnitudes, the bounded shielding index is

```math
S_{\ell}[\boldsymbol{\mathcal V}]
:=
\frac{
\mathcal{I}_{\ell}^{\mathrm{res}}[\mathcal Z,\boldsymbol{\mathcal V}]
}{
\left|\mathcal{G}_{\ell}^{\mathrm{ext}}[\boldsymbol{\mathcal V}]\right|
+
\left|\mathcal{I}_{\ell}^{\mathrm{res}}[\mathcal Z,\boldsymbol{\mathcal V}]\right|
+
\epsilon
}.
```

The sign gives the classification:

| Shielding index | Classification | Mechanical interpretation |
|---:|:---|:---|
| `S_l < 0` | **Shielding** | Residual state reduces the crack-driving force |
| `S_l ≈ 0` | **Neutral** | Residual state has negligible net effect for the selected mode |
| `S_l > 0` | **Anti-shielding** | Residual state increases the crack-driving force |

In numerical calculations, neutrality is evaluated using a tolerance chosen above the numerical noise associated with mesh resolution, nonlinear solver tolerances, and the virtual-extension finite-difference parameter.

---

## Configurational-overlap mechanism

<p align="center">
  <img src="assets/Fig_4_Configurational_Overlap.png" width="930" alt="Configurational overlap mechanism for shielding neutral and anti-shielding residual stress states">
</p>

<p align="center">
  <b>Figure 4.</b> Shielding depends on the signed spatial overlap between the residual state and the diffuse crack-extension sensitivity field. Weak overlap produces a near-neutral response; favorable overlap reduces the driving force; unfavorable overlap increases it.
</p>

This interpretation explains why the sign of a local residual-stress component is insufficient. A compressive residual-stress zone can have little effect when it is far from the active crack-extension region, while the tensile compensation required by self-equilibration can become anti-shielding if it overlaps strongly with the crack-extension sensitivity field.

For crack deflection or branching, a family of virtual extensions can be used to construct directional shielding maps `S_l(theta)`.

---

## Computational workflow

<p align="center">
  <img src="assets/Fig_5_Computational_Workflow.png" width="620" alt="Computational workflow for evaluating residual stress shielding index">
</p>

<p align="center">
  <b>Figure 5.</b> Computational sequence: prescribe the residual eigenstrain, solve residual equilibration, apply external loading, solve the phase-field problem, choose a virtual extension field, evaluate the configurational interaction, and classify the residual-stress effect.
</p>

The implementation follows the mechanics in this order:

1. Prescribe the geometry, constitutive data, fracture parameters, and residual eigenstrain field.
2. Solve the residual-equilibration problem for the residual displacement and residual stress.
3. Carry the equilibrated residual state into the externally loaded fracture problem.
4. Solve the displacement/phase-field problem with irreversibility.
5. Define and normalize the diffuse virtual crack-extension field.
6. Evaluate the residual and residual-free fixed-state configurational driving forces.
7. Compute the residual interaction functional and shielding index.
8. Classify the selected crack-extension mode as shielding, neutral, or anti-shielding.

---

## Numerical examples

The paper uses notched brittle specimens with representative residual-eigenstrain patterns to examine the relation between the shielding index and the observed fracture response. The examples include:

- residual-stress-free reference states;
- residual bands overlapping the active crack-extension zone;
- shifted residual-stress zones with weak configurational overlap;
- self-equilibrated compressive-tensile patterns;
- asymmetric residual-stress fields for crack-deflection studies; and
- isotropic and direction-dependent fracture resistance.

The calculations are designed to test whether the sign and magnitude of the configurational interaction correctly distinguish delayed propagation, near-neutral behavior, accelerated fracture, crack arrest, and deflection.

---

## Repository use

The code in this repository is intended to reproduce the numerical procedures developed in the paper. A typical workflow is:

```text
residual eigenstrain
      ↓
residual equilibration
      ↓
external loading + phase-field fracture
      ↓
diffuse virtual crack extension
      ↓
residual interaction functional
      ↓
shielding / neutral / anti-shielding classification
```

Specific run scripts, benchmark folders, and post-processing commands should follow the final repository organization.

---

## Citation

Please cite the associated paper if you use this repository or the shielding-index formulation in your work.

```bibtex
@misc{nakshatrala2026residualstress,
  title  = {A Configurational Phase-Field Framework for Classifying Residual-Stress Effects in Brittle Fracture},
  author = {Nakshatrala, Kalyana B.},
  year   = {2026},
  note   = {Preprint}
}
```

The citation block can be updated with the arXiv identifier, DOI, journal, volume, and page/article number once the final bibliographic metadata are available.

---

## Acknowledgments

This work was supported by the **U.S. Army Research Office** under Contract No. **W911NF2510289**.

---

## License

License information will be added with the public release of the repository.
