# A Configurational Phase-Field Criterion for Residual-Stress Shielding in Brittle Fracture

[![Phase Field](https://img.shields.io/badge/Method-Phase--Field%20Fracture-purple)](#)
[![Configurational Mechanics](https://img.shields.io/badge/Mechanics-Configurational%20Forces-green)](#)
[![DOLFINx](https://img.shields.io/badge/FEM-DOLFINx-orange)](#)
[![PETSc](https://img.shields.io/badge/Solver-PETSc-red)](#)

This repository accompanies the paper

> **A Configurational Phase-Field Criterion for Residual-Stress Shielding in Brittle Fracture**  
> **V. S. Maduri and K. B. Nakshatrala**  
> Department of Civil and Environmental Engineering, University of Houston

The paper asks a basic fracture-mechanics question:

> **When does a self-equilibrated residual-stress field shield a crack, and when does it anti-shield it?**

The central result is that shielding cannot be inferred from the local sign of residual stress alone. Residual stress influences fracture through its **configurational interaction with the crack-extension sensitivity field**. The framework therefore proceeds from a prescribed residual eigenstrain, to mechanical equilibration, to phase-field fracture, and finally to a virtual crack-extension diagnostic that isolates the residual contribution to crack driving.

---

## Graphical abstract

<p align="center">
  <img src="assets/Graphical_Abstract.png" width="880" alt="Graphical abstract for configurational residual-stress shielding">
</p>

<p align="center">
  <b>Graphical abstract.</b> Residual-stress shielding is controlled by where the self-equilibrated residual field acts relative to the crack-extension sensitivity field.
</p>

---

## From residual eigenstrain to fracture

Residual stress is **not prescribed directly**. The material input is a residual eigenstrain field \(\mathbf{E}_r(\mathbf{x})\). Under infinitesimal kinematics,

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
\mathbf{E}_e(\mathbf{u})
=
\mathbf{E}(\mathbf{u})-\mathbf{E}_r .
```

The residual displacement is obtained by allowing the body to equilibrate elastically in the absence of external loading:

```math
\mathbf{u}_r
=
\underset{\mathbf{v}\in\mathcal{U}_r}{\mathrm{arg\,min}}
\int_{\Omega}
\psi_0
\left(
\mathbf{E}(\mathbf{v})-\mathbf{E}_r
\right)
\,\mathrm{d}\Omega ,
```

with the corresponding self-equilibrated residual stress

```math
\mathbf{T}_r
=
\mathbb{C}
\left(
\mathbf{E}(\mathbf{u}_r)-\mathbf{E}_r
\right),
\qquad
\mathrm{div}[\mathbf{T}_r]=\mathbf{0}.
```

Thus, the residual stress follows from the eigenstrain, constitutive law, geometry, boundary conditions, and equilibrium; it is not an independently imposed stress pattern.

<p align="center">
  <img src="assets/Fig_2_Conceptual_Overview.png" width="920" alt="Conceptual overview of the residual-stress phase-field framework">
</p>

<p align="center">
  <b>Figure 2.</b> Processing-induced incompatibility generates a self-equilibrated residual state. The residual eigenstrain then enters the phase-field fracture problem, and its effect on crack advance is interrogated configurationally.
</p>

---

## Phase-field fracture on the equilibrated residual state

External loading is applied after residual equilibration. The total displacement is decomposed as

```math
\mathbf{u}
=
\mathbf{u}_r+\mathbf{u}_e ,
```

so that the residual state remains embedded in the elastic strain throughout fracture evolution.

The regularized potential energy is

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
G_{c0}
\left[
\frac{\phi^2}{2\ell}
+
\frac{\ell}{2}
\mathrm{grad}[\phi]\cdot\mathrm{grad}[\phi]
\right]
\,\mathrm{d}\Omega
-
W_{\mathrm{ext}}(\mathbf{u}) .
```

The elastic energy uses a tension-compression split,

```math
\psi_d(\mathbf{E}_e,\phi)
=
g(\phi)\psi^{+}(\mathbf{E}_e)
+
\psi^{-}(\mathbf{E}_e),
\qquad
g(\phi)
=
(1-\eta)(1-\phi)^2+\eta ,
```

so that tensile deformation drives fracture while the compressive contribution is retained without degradation.

The phase field is irreversible: once a crack has formed, subsequent loading cannot heal it. In the computations this is enforced through the history field

```math
\mathcal{H}(\mathbf{x},t)
=
\max_{\tau\in[0,t]}
\psi^{+}
\left(
\mathbf{E}(\mathbf{u}(\mathbf{x},\tau))-\mathbf{E}_r(\mathbf{x})
\right).
```

---

## Diffuse virtual crack extension

Once a converged fracture state has been obtained, the crack is interrogated by a smooth material perturbation localized near the active diffuse crack front:

```math
\boldsymbol{\chi}_a(\mathbf{x})
=
\mathbf{x}
+
a\,\mathbf{V}(\mathbf{x}) .
```

This is a **material variation**, not an additional physical loading step. It virtually advances the current diffuse crack relative to the prescribed residual-eigenstrain field.

The corresponding elastic-strain sensitivity is

```math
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

The material derivative of the phase-field energy introduces the diffuse energy-momentum tensor

```math
\mathbf{P}_{\ell}
=
\Psi_{\ell}\mathbf{I}
-
\mathrm{grad}[\mathbf{u}]^{T}\mathbf{T}
-
G_{c0}\ell\,
\mathrm{grad}[\phi]\otimes\mathrm{grad}[\phi],
```

together with the configurational source generated by spatial variation of the prescribed eigenstrain,

```math
\left(\mathbf{b}^{E}_{\ell}\right)_k
=
T_{ij}
\frac{\partial (E_r)_{ij}}{\partial x_k}.
```

The regularized configurational crack-driving force associated with the selected virtual extension is then

```math
\mathcal{G}_{\ell}[\mathbf{V}]
=
-
D_{\mathbf{V}}\Pi_{\ell}
=
-
\int_{\Omega}
\mathbf{P}_{\ell}
\cdot
\mathrm{grad}[\mathbf{V}]
\,\mathrm{d}\Omega
+
\int_{\Omega}
\mathbf{b}^{E}_{\ell}
\cdot
\mathbf{V}
\,\mathrm{d}\Omega .
```

This is the phase-field counterpart of a material-force or configurational-force measure of crack advance.

---

## Isolating the residual-stress contribution

The crucial step is a **fixed-state comparison**. At the same loading step, with the same crack geometry and the same virtual extension field,

```math
\mathbf{u}^{R}
=
\mathbf{u}_r+\mathbf{u}_e,
\qquad
\mathbf{u}^{F}
=
\mathbf{u}_e .
```

The superscript \(R\) denotes the residually stressed diagnostic state, while \(F\) denotes the residual-free fixed-state comparison. No second residual-free fracture evolution is required.

The residual-stress interaction functional is defined by

```math
\mathcal{I}^{\mathrm{res}}_{\ell}[\mathbf{V}]
=
\mathcal{G}^{R}_{\ell}[\mathbf{V}]
-
\mathcal{G}^{F}_{\ell}[\mathbf{V}] .
```

This quantity isolates the part of the configurational crack-driving force attributable to the residual state.

The bounded shielding index is

```math
S_{\ell}[\mathbf{V}]
=
\frac{
\mathcal{I}^{\mathrm{res}}_{\ell}[\mathbf{V}]
}{
\left|
\mathcal{G}^{F}_{\ell}[\mathbf{V}]
\right|
+
\left|
\mathcal{I}^{\mathrm{res}}_{\ell}[\mathbf{V}]
\right|
+
\epsilon
}.
```

Its sign gives the classification

```math
S_{\ell}<0
\quad\Longrightarrow\quad
\mathrm{shielding},
\qquad
S_{\ell}\approx 0
\quad\Longrightarrow\quad
\mathrm{neutral},
\qquad
S_{\ell}>0
\quad\Longrightarrow\quad
\mathrm{anti\mbox{-}shielding}.
```

The classification belongs to the **pair consisting of the residual state and the selected crack-extension mode**. A residual field can therefore shield one admissible extension while assisting another.

---

## Configurational diagnostic workflow

<p align="center">
  <img src="assets/Fig_3_Configurational_Workflow.png" width="850" alt="Configurational residual-stress diagnostic workflow">
</p>

<p align="center">
  <b>Figure 3.</b> The fracture state is solved first. The residual contribution is then evaluated as a post-processing diagnostic by comparing residual and residual-free configurational forces at the same crack geometry and virtual extension.
</p>

The mechanics can be summarized as

```text
Residual eigenstrain
        |
        v
Mechanical equilibration
   (u_r, T_r)
        |
        v
External loading + phase-field fracture
   (u, phi, T)
        |
        v
Diffuse virtual crack extension V
        |
        v
G_l^R   and   G_l^F
        |
        v
I_l^res = G_l^R - G_l^F
        |
        v
Shielding index S_l
   /        |        \
shielding  neutral  anti-shielding
```

---

## Numerical solution strategy

The residual equilibration is solved first. The externally loaded fracture problem is then advanced incrementally using a staggered displacement/phase-field scheme. The configurational diagnostic is evaluated only after the fracture state at a load step has converged.

<p align="center">
  <img src="assets/Fig_4_Staggered_Acceleration.png" width="760" alt="Residual-controlled acceleration of the staggered phase-field solve">
</p>

<p align="center">
  <b>Figure 4.</b> Residual-controlled acceleration of the staggered phase-field solve. Anderson acceleration is used while the fixed-point residual decreases; otherwise over-relaxation is activated until monotone decay is recovered.
</p>

The finite-element systems are assembled in **DOLFINx** and solved with **PETSc**. The acceleration acts only on the staggered iterates and does not modify the governing equations or the converged solution.

---

## Physical interpretation

The interaction functional makes precise why **stress sign alone is not a fracture criterion**.

The virtual extension field identifies the material region participating in a prospective crack advance. Residual stresses matter only through their signed configurational interaction with that region. Consequently,

- a compressive region can have little influence when it lies outside the active crack-extension zone;
- a tensile compensating region can be nearly neutral when its overlap is weak;
- the same residual field can become important as the crack approaches it;
- the classification can change when the admissible crack-extension direction changes.

The resulting design principle is:

> **Residual-stress engineering should control the placement of self-equilibrated stress fields relative to likely crack-extension modes, rather than relying only on the local magnitude or sign of residual stress.**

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
