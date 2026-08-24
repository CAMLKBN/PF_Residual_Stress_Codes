# A Configurational Phase-Field Criterion for Residual-Stress Shielding in Brittle Fracture

[![Python](https://img.shields.io/badge/Python-scientific%20computing-blue)](#)
[![DOLFINx](https://img.shields.io/badge/FEM-DOLFINx-orange)](#)
[![PETSc](https://img.shields.io/badge/Solver-PETSc-red)](#)
[![Phase Field](https://img.shields.io/badge/Method-Phase--Field%20Fracture-purple)](#)
[![Configurational Mechanics](https://img.shields.io/badge/Mechanics-Configurational%20Forces-green)](#)

This repository accompanies the paper:

> **A Configurational Phase-Field Criterion for Residual-Stress Shielding in Brittle Fracture**  
> **V. S. Maduri and K. B. Nakshatrala**  
> Department of Civil and Environmental Engineering, University of Houston

The central question is:

> **When does a self-equilibrated residual-stress field shield a crack, and when does it anti-shield it?**

Residual stress is introduced through a prescribed eigenstrain and mechanically equilibrated before external loading. A diffuse virtual crack-extension calculation then isolates the residual contribution to the configurational crack-driving force. The resulting shielding index classifies a selected crack-extension mode as **shielding**, **neutral**, or **anti-shielding**.

The key physical message is simple: **residual stress does not shield a crack by sign alone; it shields by where it acts relative to the crack-extension sensitivity field.**

---

## Graphical abstract

<p align="center">
  <img src="assets/Graphical_Abstract.png" width="880" alt="Graphical abstract for residual-stress shielding">
</p>

<p align="center">
  <b>Graphical abstract.</b> Residual-stress shielding is governed by the configurational interaction between a self-equilibrated residual field and the crack-extension sensitivity field.
</p>

---

## Main ideas

- Residual stress is generated from a **prescribed residual eigenstrain**, not imposed as an arbitrary stress tensor.
- The residual state is **mechanically equilibrated** before external loading.
- Fracture is described by a **variational AT2 phase-field formulation** with tensile degradation.
- A **diffuse virtual crack extension** defines a regularized configurational crack-driving force.
- A **fixed-state residual-free comparison** isolates the contribution caused by residual stress.
- The interaction functional is normalized into a bounded **shielding index**.
- The sign of the index is **mode dependent**: the same residual field can shield one crack extension and assist another.
- The relevant mechanism is **configurational overlap**, not the local sign of a residual-stress component.

---

## Conceptual framework

<p align="center">
  <img src="assets/Fig_2_Conceptual_Overview.png" width="920" alt="Conceptual framework for residual-stress shielding">
</p>

<p align="center">
  <b>Figure 2.</b> Processing-induced incompatibility generates a self-equilibrated residual state. The eigenstrain-based phase-field model carries this state into fracture, and a virtual crack-extension field interrogates whether the residual contribution lowers or raises the crack-driving force.
</p>

---

# Ten key equations

The equations below summarize the essential mechanics used in the paper.

### 1. Small-strain kinematics and elastic strain

```math
\mathbf{E}(\mathbf{u})
=
\frac{1}{2}
\left(
\mathrm{grad}[\mathbf{u}]
+
\mathrm{grad}[\mathbf{u}]^{T}
\right),
\qquad
\mathbf{E}_{e}(\mathbf{u})
=
\mathbf{E}(\mathbf{u})-\mathbf{E}_{r}.
```

### 2. Tensile degradation of the elastic energy

```math
g(\phi)
=
(1-\eta)(1-\phi)^2+\eta,
\qquad
\psi_d(\mathbf{E}_e,\phi)
=
g(\phi)\psi^{+}(\mathbf{E}_e)
+
\psi^{-}(\mathbf{E}_e).
```

### 3. AT2 regularized crack density

```math
\gamma_{\ell}
\left(
\phi,\mathrm{grad}[\phi]
\right)
=
\frac{\phi^2}{2\ell}
+
\frac{\ell}{2}
\mathrm{grad}[\phi]
\boldsymbol{\cdot}
\mathrm{grad}[\phi].
```

### 4. Residual equilibration

```math
\mathbf{u}_r
=
\underset{\mathbf{v}\in\mathcal{U}_r}{\mathrm{arg\,min}}
\int_{\Omega}
\psi_0
\left(
\mathbf{E}(\mathbf{v})-\mathbf{E}_r
\right)
\,\mathrm{d}\Omega,
\qquad
\mathbf{T}_r
=
\mathbb{C}
\left(
\mathbf{E}(\mathbf{u}_r)-\mathbf{E}_r
\right).
```

### 5. Phase-field total potential

```math
\Pi_{\ell}
(\mathbf{u},\phi;\mathbf{E}_r)
=
\int_{\Omega}
\psi_d
\left(
\mathbf{E}(\mathbf{u})-\mathbf{E}_r,\phi
\right)
\,\mathrm{d}\Omega
+
\int_{\Omega}
G_{c0}\,
\gamma_{\ell}
\left(
\phi,\mathrm{grad}[\phi]
\right)
\,\mathrm{d}\Omega
-
W_{\mathrm{ext}}(\mathbf{u}).
```

### 6. Diffuse virtual crack extension

```math
\boldsymbol{\chi}_a(\mathbf{x})
=
\mathbf{x}+a\mathbf{V}(\mathbf{x}),
\qquad
D_{\mathbf{V}}\mathbf{E}_e
=
-
\mathrm{sym}
\left[
\mathrm{grad}[\mathbf{u}]
\mathrm{grad}[\mathbf{V}]
\right]
-
\mathrm{grad}[\mathbf{E}_r]\mathbf{V}.
```

### 7. Diffuse energy-momentum tensor and eigenstrain source

```math
\mathbf{P}_{\ell}
=
\Psi_{\ell}\mathbf{I}
-
\mathrm{grad}[\mathbf{u}]^{T}\mathbf{T}
-
G_{c0}\ell\,
\mathrm{grad}[\phi]
\otimes
\mathrm{grad}[\phi],
\qquad
\left(
\mathbf{b}^{E}_{\ell}
\right)_k
=
T_{ij}
\frac{\partial (E_r)_{ij}}{\partial x_k}.
```

### 8. Regularized configurational crack-driving force

```math
\mathcal{G}_{\ell}[\mathbf{V}]
=
-
D_{\mathbf{V}}\Pi_{\ell}
=
-
\int_{\Omega}
\mathbf{P}_{\ell}
\boldsymbol{\cdot}
\mathrm{grad}[\mathbf{V}]
\,\mathrm{d}\Omega
+
\int_{\Omega}
\mathbf{b}^{E}_{\ell}
\boldsymbol{\cdot}
\mathbf{V}
\,\mathrm{d}\Omega.
```

### 9. Residual-stress interaction functional

```math
\mathbf{u}^{R}
=
\mathbf{u}_r+\mathbf{u}_e,
\qquad
\mathbf{u}^{F}
=
\mathbf{u}_e,
\qquad
\mathcal{I}^{\mathrm{res}}_{\ell}[\mathbf{V}]
=
\mathcal{G}^{R}_{\ell}[\mathbf{V}]
-
\mathcal{G}^{F}_{\ell}[\mathbf{V}].
```

### 10. Bounded shielding index

```math
S_{\ell}[\mathbf{V}]
=
\frac{
\mathcal{I}^{\mathrm{res}}_{\ell}[\mathbf{V}]
}{
\left|\mathcal{G}^{F}_{\ell}[\mathbf{V}]\right|
+
\left|\mathcal{I}^{\mathrm{res}}_{\ell}[\mathbf{V}]\right|
+
\epsilon
},
\qquad
\begin{cases}
S_{\ell}<0 & \mathrm{shielding},\\
S_{\ell}\approx 0 & \mathrm{neutral},\\
S_{\ell}>0 & \mathrm{anti\! - \!shielding}.
\end{cases}
```

The classification belongs to the pair **(residual state, crack-extension mode)**; it is not a permanent label attached to a residual-stress field.

---

## Configurational diagnostic

<p align="center">
  <img src="assets/Fig_3_Configurational_Workflow.png" width="850" alt="Configurational diagnostic workflow">
</p>

<p align="center">
  <b>Figure 3.</b> The residual eigenstrain is equilibrated first, followed by the phase-field state solve. The configurational diagnostic is then evaluated as post-processing using the same crack geometry and virtual extension in the residual and residual-free fixed-state evaluations.
</p>

```text
Prescribed residual eigenstrain
            |
            v
Residual equilibration
      (u_r, T_r)
            |
            v
Phase-field fracture state
      (u, phi, T)
            |
            v
Virtual crack extension V
            |
            v
G_l^R and G_l^F
            |
            v
I_l^res = G_l^R - G_l^F
            |
            v
Shielding index S_l
            |
     -------------------
     |        |        |
 shielding  neutral  anti-shielding
```

---

## Staggered solution algorithm

<p align="center">
  <img src="assets/Fig_4_Staggered_Acceleration.png" width="760" alt="Residual-controlled staggered phase-field algorithm">
</p>

<p align="center">
  <b>Figure 4.</b> Residual-controlled acceleration of the staggered phase-field solve. Anderson acceleration is retained while the fixed-point residual decreases; otherwise over-relaxation is used until monotone residual decay is recovered.
</p>

The acceleration acts on the staggered iterates only. It does not alter the governing finite-element equations or the converged solution.

---

## Physical interpretation

The shielding index is a **configurational interaction measure**, not a local stress criterion. A residual field contributes to fracture only where its energy-momentum and eigenstrain-source terms interact with the chosen virtual crack-extension field.

> **Residual-stress engineering should control not only the magnitude and sign of residual stress, but its placement relative to likely crack-extension modes.**

---

## Citation

If you use this repository, please cite the accompanying manuscript:

```bibtex
@article{MaduriNakshatrala2026ResidualStressShielding,
  title  = {A Configurational Phase-Field Criterion for Residual-Stress Shielding in Brittle Fracture},
  author = {Maduri, V. S. and Nakshatrala, K. B.},
  year   = {2026},
  note   = {Manuscript}
}
```

---

## Funding

This work was supported by the **U.S. Army Research Office** under Contract No. **W911NF2510289**.
