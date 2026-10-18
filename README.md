# Residual-Stress Shielding in Brittle Fracture: A Configurational Phase-Field Framework with Diffuse Virtual Crack Extension

[![Phase Field](https://img.shields.io/badge/Method-Phase--Field%20Fracture-purple)](#)
[![Configurational Mechanics](https://img.shields.io/badge/Mechanics-Configurational%20Forces-green)](#)
[![DOLFINx](https://img.shields.io/badge/FEM-DOLFINx-orange)](#)
[![PETSc](https://img.shields.io/badge/Solver-PETSc-red)](#)

This repository accompanies the paper

> **Residual-Stress Shielding in Brittle Fracture: A Configurational Phase-Field Framework with Diffuse Virtual Crack Extension**  
> **V. S. Maduri and K. B. Nakshatrala**  
> Department of Civil and Environmental Engineering, University of Houston

The paper asks a basic fracture-mechanics question:

> **When does a self-equilibrated residual-stress field shield a crack, and when does it anti-shield it?**

The central result is that shielding cannot be inferred from the local sign of residual stress alone. Residual stress influences fracture through its **configurational interaction with the selected virtual crack extension**. The framework therefore proceeds from a prescribed eigenstrain, to mechanical equilibration, to phase-field fracture, and finally to a virtual crack-extension diagnostic that isolates the residual contribution to crack driving.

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

The material input is a prescribed eigenstrain field $\boldsymbol{\mathcal E}(\mathbf{x})$. Under infinitesimal kinematics, the linearized strain operator and the elastic strain are

```math
\mathbf{E}[\mathbf{u}]
=
\frac{1}{2}
\left(
\mathrm{grad}[\mathbf{u}]
+
\mathrm{grad}[\mathbf{u}]^{\mathrm T}
\right)
\qquad
\boldsymbol{\varepsilon}
=
\mathbf{E}[\mathbf{u}]-\boldsymbol{\mathcal E}
```

The residual displacement is obtained by allowing the undamaged body to equilibrate elastically in the absence of prescribed tractions and body forces, subject to the imposed homogeneous displacement constraints:

```math
\mathbf{u}_{\mathrm{res}}
\in
\underset{\mathbf{v}\in\mathcal{U}_{\mathrm{res}}}{\operatorname{arg\,min}}
\Pi_{\mathrm{res}}[\mathbf{v};\boldsymbol{\mathcal E}]
\qquad
\Pi_{\mathrm{res}}[\mathbf{v};\boldsymbol{\mathcal E}]
=
\int_{\Omega}
\psi_{\mathrm{res}}
\left(
\mathbf{E}[\mathbf{v}]-\boldsymbol{\mathcal E}
\right)
\,\mathrm{d}\Omega
```

The residual elastic strain, undamaged stored-energy density, and corresponding stress are

```math
\boldsymbol{\varepsilon}_{\mathrm{res}}
=
\mathbf{E}[\mathbf{u}_{\mathrm{res}}]-\boldsymbol{\mathcal E}
\qquad
\psi_{\mathrm{res}}(\boldsymbol{\varepsilon}_{\mathrm{res}})
=
\frac{1}{2}
\boldsymbol{\varepsilon}_{\mathrm{res}}
\bullet
\mathbb{C}\boldsymbol{\varepsilon}_{\mathrm{res}}
```

```math
\mathbf{T}_{\mathrm{res}}
=
\frac{\partial\psi_{\mathrm{res}}}{\partial\boldsymbol{\varepsilon}_{\mathrm{res}}}
=
\mathbb{C}\boldsymbol{\varepsilon}_{\mathrm{res}}
\qquad
\mathrm{div}[\mathbf{T}_{\mathrm{res}}]=\mathbf{0}
```

Here $\mathbb{C}$ is the elasticity tensor, and $\bullet$ denotes the Euclidean inner product, including full contraction for second-order tensors. Residual stress follows from the eigenstrain, constitutive law, geometry, boundary conditions, and equilibrium. For a completely traction-free body, the residual displacement is determined up to an infinitesimal rigid motion; its representative is fixed before the subsequent comparison.

<p align="center">
  <img src="assets/Fig_2_Conceptual_Overview.png" width="920" alt="Conceptual overview of the residual-stress phase-field framework">
</p>

<p align="center">
  <b>Figure 1.</b> Processing-induced incompatibility generates a self-equilibrated residual state. The prescribed eigenstrain then enters the phase-field fracture problem, and its effect on crack advance is interrogated configurationally.
</p>

---

## Phase-field fracture on the equilibrated residual state

External loading is applied after residual equilibration. The displacement increment relative to the residual state is

```math
\widetilde{\mathbf{u}}
:=
\mathbf{u}-\mathbf{u}_{\mathrm{res}}
\qquad
\mathbf{u}
=
\mathbf{u}_{\mathrm{res}}+\widetilde{\mathbf{u}}
\qquad
\boldsymbol{\varepsilon}
=
\boldsymbol{\varepsilon}_{\mathrm{res}}+\mathbf{E}[\widetilde{\mathbf{u}}]
```

This is a kinematic decomposition; it does not imply a superposition of independently equilibrated residual and externally induced responses.

The regularized total potential and internal energy are

```math
\Pi[\mathbf{u},\phi;\boldsymbol{\mathcal E}]
=
\Pi_{\mathrm{int}}[\mathbf{u},\phi;\boldsymbol{\mathcal E}]
-
\mathcal{W}_{\mathrm{ext}}[\mathbf{u}]
```

```math
\Pi_{\mathrm{int}}[\mathbf{u},\phi;\boldsymbol{\mathcal E}]
=
\int_{\Omega}
\psi\left(\mathbf{E}[\mathbf{u}]-\boldsymbol{\mathcal E},\phi\right)
\,\mathrm{d}\Omega
+
\int_{\Omega}
G_c\,\gamma(\phi,\mathrm{grad}[\phi])
\,\mathrm{d}\Omega
```

For the isotropic AT2 model,

```math
\gamma(\phi,\mathrm{grad}[\phi])
=
\frac{\phi^2}{2\ell}
+
\frac{\ell}{2}
\mathrm{grad}[\phi]\bullet\mathrm{grad}[\phi]
```

Here $\phi=0$ denotes intact material and $\phi=1$ the fully developed diffuse-crack state, subject to residual-stiffness regularization. The toughness $G_c$ and regularization length $\ell$ are spatially uniform. The semicolon separates the variable fields from the prescribed eigenstrain. Dependence on $\ell$ is retained in the model, although the subscript is suppressed in the potential and configurational quantities.

The elastic energy uses a tension-compression split,

```math
\psi(\boldsymbol{\varepsilon},\phi)
=
g(\phi)\psi^{+}(\boldsymbol{\varepsilon})
+
\psi^{-}(\boldsymbol{\varepsilon})
\qquad
g(\phi)
=
(1-\eta)(1-\phi)^2+\eta
\qquad
0<\eta\ll1
```

so that only the active tensile contribution is degraded. The state problem imposes phase-field irreversibility. The computations use the history-field approximation described in Appendix B of the paper:

```math
\mathcal{H}_0(\mathbf{x})
=
\psi^{+}\left(\boldsymbol{\varepsilon}_{\mathrm{res}}(\mathbf{x})\right)
\qquad
\mathcal{H}_{n+1}(\mathbf{x})
=
\max\left\{
\mathcal{H}_n(\mathbf{x}),
\psi^{+}\left(\boldsymbol{\varepsilon}_{n+1}(\mathbf{x})\right)
\right\}
```

The history includes preparation increments and is not reset when external loading begins. It enters only the phase-field equation; the current stress and energy retain $\psi^{+}(\boldsymbol{\varepsilon})$. Equivalence of this approximation to the constrained incremental minimization is not assumed.

---

## Diffuse virtual crack extension

Once a converged fracture state has been obtained, a smooth material perturbation is prescribed near the selected diffuse crack front:

```math
\boldsymbol{\chi}_a(\mathbf{x})
=
\mathbf{x}+a\boldsymbol{\mathcal V}(\mathbf{x})
\qquad
\boldsymbol{\mathcal V}
\in[C_c^1(\Omega_{\mathrm{cz}})]^d
\qquad
\overline{\Omega_{\mathrm{cz}}}\subset\Omega
```

The parameter $a$ has units of length and $\boldsymbol{\mathcal V}$ is dimensionless. This material variation probes the computed state without additional loading, crack evolution, or re-equilibration. The displacement and phase field are transported by inverse composition,

```math
\mathbf{u}_a=\mathbf{u}\circ\boldsymbol{\chi}_a^{-1}
\qquad
\phi_a=\phi\circ\boldsymbol{\chi}_a^{-1}
```

while the prescribed eigenstrain remains fixed as a function of reference position. Its pullback is therefore $\boldsymbol{\mathcal E}\circ\boldsymbol{\chi}_a$. With $\delta_{\boldsymbol{\mathcal V}}^{\mathrm P}$ denoting the derivative of a pulled-back field, the elastic-strain sensitivity is

```math
\delta_{\boldsymbol{\mathcal V}}^{\mathrm P}\boldsymbol{\varepsilon}
=
-\operatorname{sym}\left[
\mathrm{grad}[\mathbf{u}]\mathrm{grad}[\boldsymbol{\mathcal V}]
\right]
-\mathrm{grad}[\boldsymbol{\mathcal E}]\boldsymbol{\mathcal V}
```

The regularized internal-energy density and current stress are

```math
\Psi_{\ell}[\mathbf{u},\phi;\boldsymbol{\mathcal E}]
=
\psi(\boldsymbol{\varepsilon},\phi)
+G_c\,\gamma(\phi,\mathrm{grad}[\phi])
\qquad
\mathbf{T}
=
\frac{\partial\psi}{\partial\boldsymbol{\varepsilon}}
(\boldsymbol{\varepsilon},\phi)
```

The corresponding energy-momentum tensor is

```math
\mathbf{P}
=
\Psi_{\ell}\mathbf{I}
-\mathrm{grad}[\mathbf{u}]^{\mathrm T}\mathbf{T}
-G_c\ell\,\mathrm{grad}[\phi]\otimes\mathrm{grad}[\phi]
```

and the configurational source generated by spatial variation of the prescribed eigenstrain is

```math
f_k
:=
T_{ij}\frac{\partial\mathcal{E}_{ij}}{\partial x_k}
```

Repeated indices are summed. The inner derivative of the internal-energy functional is

```math
D_{\boldsymbol{\mathcal V}}\Pi_{\mathrm{int}}
=
\int_{\Omega}
\left(
\mathbf{P}\bullet\mathrm{grad}[\boldsymbol{\mathcal V}]
-\mathbf{f}\bullet\boldsymbol{\mathcal V}
\right)
\,\mathrm{d}\Omega
```

With body forces omitted and the virtual extension compactly supported away from the external boundary, $D_{\boldsymbol{\mathcal V}}\mathcal{W}_{\mathrm{ext}}=0$. The configurational driving force conjugate to $a$ is then

```math
\mathcal{G}[\boldsymbol{\mathcal V}]
:=
-D_{\boldsymbol{\mathcal V}}\Pi
=
-\int_{\Omega}
\mathbf{P}\bullet\mathrm{grad}[\boldsymbol{\mathcal V}]
\,\mathrm{d}\Omega
+\int_{\Omega}
\mathbf{f}\bullet\boldsymbol{\mathcal V}
\,\mathrm{d}\Omega
```

The pullback derivative $\delta_{\boldsymbol{\mathcal V}}^{\mathrm P}$ acts on fields, whereas $D_{\boldsymbol{\mathcal V}}$ differentiates the energy functional, including its volume measure. The domain expression above is evaluated at the computed state; it does not require imposing an additional configurational equilibrium equation.

### Common normalization of the virtual extension

At loading step $n$, the numerical diagnostic uses

```math
\boldsymbol{\mathcal V}_n
=
\alpha_n\zeta_n\mathbf{d}_n
\qquad
\|\mathbf{d}_n\|=1
\qquad
\zeta_n\in C_c^1(\Omega_{\mathrm{cz}})
\qquad
\zeta_n\ge0
```

Here $\mathbf{d}_n$ is the selected direction of advance and $\zeta_n$ localizes the probe near the active crack tip. Following Section 4.3 of the paper, the crack-density weight and amplitude are

```math
\varpi_n
=
\frac{
\zeta_n\,\gamma(\phi_n,\mathrm{grad}[\phi_n])
}{
\displaystyle\int_{\Omega}
\zeta_n\,\gamma(\phi_n,\mathrm{grad}[\phi_n])\,\mathrm{d}\Omega
}
\qquad
\alpha_n
=
\left(
\int_{\Omega}\varpi_n\zeta_n\,\mathrm{d}\Omega
\right)^{-1}
```

Both denominators must be strictly positive. The resulting field satisfies

```math
\int_{\Omega}
\varpi_n\,\boldsymbol{\mathcal V}_n\bullet\mathbf{d}_n
\,\mathrm{d}\Omega
=1
```

Thus $a$ represents the weighted mean virtual advance. The direction, cutoff, weight, and normalized field remain fixed during the material variation. The same field is used in both configurational evaluations.

---

## Isolating the residual-stress contribution

The crucial step is a **fixed-state comparison**. At the same loading step, the two evaluations use

```math
\begin{aligned}
\text{Residually stressed evaluation:}\quad
& (\mathbf{u},\phi;\boldsymbol{\mathcal E})
&& \mathbf{u}=\mathbf{u}_{\mathrm{res}}+\widetilde{\mathbf{u}}
\\[4pt]
\text{Residual-free evaluation:}\quad
& (\widetilde{\mathbf{u}},\phi;\mathbf{0})
\end{aligned}
```

Untilded quantities refer to the residually stressed evaluation, and tilded quantities to the residual-free comparison. The displacement increment, phase field, and normalized virtual extension are held in common. The comparison uses the inherited fields directly and does not require a second equilibrium solution. In particular, $\widetilde{\mathbf{u}}$ need not satisfy the residual-free equilibrium problem.

The paired configurational sensitivities and their difference are

```math
\begin{aligned}
\mathcal{G}[\boldsymbol{\mathcal V}]
&=-D_{\boldsymbol{\mathcal V}}
\Pi_{\mathrm{int}}[\mathbf{u},\phi;\boldsymbol{\mathcal E}]
\\[4pt]
\widetilde{\mathcal{G}}[\boldsymbol{\mathcal V}]
&:=-D_{\boldsymbol{\mathcal V}}
\Pi_{\mathrm{int}}[\widetilde{\mathbf{u}},\phi;\mathbf{0}]
\\[4pt]
\mathcal{I}[\boldsymbol{\mathcal V}]
&:=\mathcal{G}[\boldsymbol{\mathcal V}]
-\widetilde{\mathcal{G}}[\boldsymbol{\mathcal V}]
\end{aligned}
```

Equivalently,

```math
\mathcal{I}[\boldsymbol{\mathcal V}]
=
-\int_{\Omega}
\left(\mathbf{P}-\widetilde{\mathbf{P}}\right)
\bullet\mathrm{grad}[\boldsymbol{\mathcal V}]
\,\mathrm{d}\Omega
+\int_{\Omega}
\mathbf{f}\bullet\boldsymbol{\mathcal V}
\,\mathrm{d}\Omega
```

Here $\widetilde{\mathbf{P}}$ is evaluated at $(\widetilde{\mathbf{u}},\phi;\mathbf{0})$, and $\widetilde{\mathbf{f}}=\mathbf{0}$. The common crack-surface contributions cancel, so $\mathcal I$ is the negative inner derivative of the elastic-energy difference for this prescribed pair. The inherited displacement increment and phase field retain their dependence on the residually stressed calculation; the interaction is not a quantity determined by the initial residual stress alone.

The bounded shielding index is

```math
S[\boldsymbol{\mathcal V}]
:=
\frac{
\mathcal{I}[\boldsymbol{\mathcal V}]
}{
\left|\widetilde{\mathcal{G}}[\boldsymbol{\mathcal V}]\right|
+\left|\mathcal{I}[\boldsymbol{\mathcal V}]\right|
+\varsigma
}
\qquad
\varsigma>0
```

The fixed positive scalar $\varsigma$ has the units of configurational force. Consequently,

```math
-1<S[\boldsymbol{\mathcal V}]<1
\qquad
\operatorname{sign}\left(S[\boldsymbol{\mathcal V}]\right)
=
\operatorname{sign}\left(\mathcal I[\boldsymbol{\mathcal V}]\right)
```

Its sign gives the classification

```math
\begin{aligned}
S[\boldsymbol{\mathcal V}]<0
&\quad\Longleftrightarrow\quad\text{shielding}
\\[4pt]
S[\boldsymbol{\mathcal V}]=0
&\quad\Longleftrightarrow\quad\text{neutrality}
\\[4pt]
S[\boldsymbol{\mathcal V}]>0
&\quad\Longleftrightarrow\quad\text{anti-shielding}
\end{aligned}
```

The classification belongs to the **pair consisting of the computed residual-stress state and the selected crack-extension mode**, under the stated fixed-state comparison. A residual field can therefore shield one admissible extension while assisting another. In numerical reporting, any tolerance used to identify near-neutral values should be stated separately from the exact criterion above.

---

## Configurational diagnostic workflow

<p align="center">
  <img src="assets/Fig_3_Configurational_Workflow.png" width="850" alt="Configurational residual-stress diagnostic workflow">
</p>

<p align="center">
  <b>Figure 2.</b> The fracture state is solved first. The residual contribution is then evaluated as a post-processing diagnostic by comparing residual and residual-free configurational forces at the same displacement increment, crack geometry, and normalized virtual extension.
</p>

---

## Numerical solution strategy

The residual equilibration is solved first. The externally loaded fracture problem is then advanced incrementally using a staggered displacement/phase-field scheme. The configurational diagnostic is evaluated only after the fracture state at a load step has converged.

<p align="center">
  <img src="assets/Fig_4_Staggered_Acceleration.png" width="950" alt="Residual-controlled acceleration of the staggered phase-field solve">
</p>

<p align="center">
  <b>Figure 3.</b> Residual-controlled acceleration of the staggered phase-field solve. Anderson acceleration is used while the fixed-point residual decreases; otherwise over-relaxation is activated until the prescribed number of consecutive residual decreases is reached.
</p>

The finite-element systems are assembled in **DOLFINx** and solved with **PETSc**. The acceleration acts only on the staggered iterates and does not alter the discrete finite-element equations.

---

## Physical interpretation

The interaction functional makes precise why **stress sign alone is not a fracture criterion**.

The virtual extension field identifies the material region participating in a prospective crack advance. The diagnostic measures the residual contribution through its signed configurational interaction with this prescribed extension. Consequently,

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
  title  = {Residual-Stress Shielding in Brittle Fracture: A Configurational Phase-Field Framework with Diffuse Virtual Crack Extension},
  author = {Maduri, V. S. and Nakshatrala, K. B.},
  year   = {2026},
  note   = {Manuscript}
}
```

---

## Funding

This work was supported by the **U.S. Army Research Office** under Contract No. **W911NF2510289**.
