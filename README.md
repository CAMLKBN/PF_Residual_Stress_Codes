# Residual-Stress Shielding in Brittle Fracture: A Configurational Phase-Field Framework with Diffuse Virtual Crack Extension

[![Phase Field](assets/badges/phase-field.svg)](#)
[![Configurational Mechanics](assets/badges/configurational.svg)](#)
[![DOLFINx](assets/badges/dolfinx.svg)](#)
[![PETSc](assets/badges/petsc.svg)](#)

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

The material input is a prescribed eigenstrain field <img src="assets/equations/inline_001.svg" width="41" height="23" align="absmiddle" alt="\boldsymbol{\mathcal{E}}(\mathbf{x})">. Under infinitesimal kinematics, the linearized strain operator and the elastic strain are

<p align="center">
  <img src="assets/equations/display_001.svg" width="395" alt="Linearized strain and elastic strain">
</p>

The residual displacement is obtained by allowing the undamaged body to equilibrate elastically in the absence of prescribed tractions and body forces, subject to the imposed homogeneous displacement constraints:

<p align="center">
  <img src="assets/equations/display_002.svg" width="496" alt="Residual displacement and residual potential">
</p>

The residual elastic strain, undamaged stored-energy density, and corresponding stress are

<p align="center">
  <img src="assets/equations/display_003.svg" width="385" alt="Residual elastic strain and stored energy">
</p>

<p align="center">
  <img src="assets/equations/display_004.svg" width="321" alt="Residual stress and mechanical equilibrium">
</p>

Here <img src="assets/equations/inline_002.svg" width="18" height="18" align="absmiddle" alt="\mathbb{C}"> is the elasticity tensor, and <img src="assets/equations/inline_003.svg" width="14" height="12" align="absmiddle" alt="\bullet"> denotes the Euclidean inner product, including full contraction for second-order tensors. Residual stress follows from the eigenstrain, constitutive law, geometry, boundary conditions, and equilibrium. For a completely traction-free body, the residual displacement is determined up to an infinitesimal rigid motion; its representative is fixed before the subsequent comparison.

<p align="center">
  <img src="assets/Fig_2_Conceptual_Overview.png" width="920" alt="Conceptual overview of the residual-stress phase-field framework">
</p>

<p align="center">
  <b>Figure 1.</b> Processing-induced incompatibility generates a self-equilibrated residual state. The prescribed eigenstrain then enters the phase-field fracture problem, and its effect on crack advance is interrogated configurationally.
</p>

---

## Phase-field fracture on the equilibrated residual state

External loading is applied after residual equilibration. The displacement increment relative to the residual state is

<p align="center">
  <img src="assets/equations/display_005.svg" width="408" alt="Displacement increment and strain decomposition">
</p>

This is a kinematic decomposition; it does not imply a superposition of independently equilibrated residual and externally induced responses.

The regularized total potential and internal energy are

<p align="center">
  <img src="assets/equations/display_006.svg" width="285" alt="Total potential energy">
</p>

<p align="center">
  <img src="assets/equations/display_007.svg" width="493" alt="Internal energy">
</p>

For the isotropic AT2 model,

<p align="center">
  <img src="assets/equations/display_008.svg" width="335" alt="AT2 crack-surface density">
</p>

Here <img src="assets/equations/inline_004.svg" width="48" height="21" align="absmiddle" alt="\phi=0"> denotes intact material and <img src="assets/equations/inline_005.svg" width="48" height="21" align="absmiddle" alt="\phi=1"> the fully developed diffuse-crack state, subject to residual-stiffness regularization. The toughness <img src="assets/equations/inline_006.svg" width="26" height="20" align="absmiddle" alt="G_c"> and regularization length <img src="assets/equations/inline_007.svg" width="12" height="18" align="absmiddle" alt="\ell"> are spatially uniform. The semicolon separates the variable fields from the prescribed eigenstrain. Dependence on <img src="assets/equations/inline_008.svg" width="12" height="18" align="absmiddle" alt="\ell"> is retained in the model, although the subscript is suppressed in the potential and configurational quantities.

The elastic energy uses a tension-compression split,

<p align="center">
  <img src="assets/equations/display_009.svg" width="603" alt="Elastic energy split and degradation function">
</p>

so that only the active tensile contribution is degraded. The state problem imposes phase-field irreversibility. The computations use the history-field approximation described in Appendix B of the paper:

<p align="center">
  <img src="assets/equations/display_010.svg" width="523" alt="Initialization and update of the history field">
</p>

The history includes preparation increments and is not reset when external loading begins. It enters only the phase-field equation; the current stress and energy retain <img src="assets/equations/inline_009.svg" width="51" height="23" align="absmiddle" alt="\psi^{+}(\boldsymbol{\varepsilon})">. Equivalence of this approximation to the constrained incremental minimization is not assumed.

---

## Diffuse virtual crack extension

Once a converged fracture state has been obtained, a smooth material perturbation is prescribed near the selected diffuse crack front:

<p align="center">
  <img src="assets/equations/display_011.svg" width="421" alt="Material map and admissible virtual-extension field">
</p>

The parameter <img src="assets/equations/inline_010.svg" width="14" height="13" align="absmiddle" alt="a"> has units of length and <img src="assets/equations/inline_011.svg" width="19" height="18" align="absmiddle" alt="\boldsymbol{\mathcal{V}}"> is dimensionless. This material variation probes the computed state without additional loading, crack evolution, or re-equilibration. The displacement and phase field are transported by inverse composition,

<p align="center">
  <img src="assets/equations/display_012.svg" width="258" alt="Transport of displacement and phase field">
</p>

while the prescribed eigenstrain remains fixed as a function of reference position. Its pullback is therefore <img src="assets/equations/inline_012.svg" width="54" height="21" align="absmiddle" alt="\boldsymbol{\mathcal{E}}\circ\boldsymbol{\chi}_a">. With <img src="assets/equations/inline_013.svg" width="24" height="26" align="absmiddle" alt="\delta_{\boldsymbol{\mathcal{V}}}^{\mathrm{P}}"> denoting the derivative of a pulled-back field, the elastic-strain sensitivity is

<p align="center">
  <img src="assets/equations/display_013.svg" width="341" alt="Pullback derivative of the elastic strain">
</p>

The regularized internal-energy density and current stress are

<p align="center">
  <img src="assets/equations/display_014.svg" width="468" alt="Internal-energy density and current stress">
</p>

The corresponding energy-momentum tensor is

<p align="center">
  <img src="assets/equations/display_015.svg" width="376" alt="Energy-momentum tensor">
</p>

and the configurational source generated by spatial variation of the prescribed eigenstrain is

<p align="center">
  <img src="assets/equations/display_016.svg" width="123" alt="Configurational eigenstrain source">
</p>

Repeated indices are summed. The inner derivative of the internal-energy functional is

<p align="center">
  <img src="assets/equations/display_017.svg" width="314" alt="Inner derivative of the internal energy">
</p>

With body forces omitted and the virtual extension compactly supported away from the external boundary, <img src="assets/equations/inline_014.svg" width="101" height="21" align="absmiddle" alt="D_{\boldsymbol{\mathcal{V}}}\mathcal{W}_{\mathrm{ext}}=0">. The configurational driving force conjugate to <img src="assets/equations/inline_015.svg" width="14" height="13" align="absmiddle" alt="a"> is then

<p align="center">
  <img src="assets/equations/display_018.svg" width="428" alt="Configurational driving force">
</p>

The pullback derivative <img src="assets/equations/inline_016.svg" width="24" height="26" align="absmiddle" alt="\delta_{\boldsymbol{\mathcal{V}}}^{\mathrm{P}}"> acts on fields, whereas <img src="assets/equations/inline_017.svg" width="31" height="21" align="absmiddle" alt="D_{\boldsymbol{\mathcal{V}}}"> differentiates the energy functional, including its volume measure. The domain expression above is evaluated at the computed state; it does not require imposing an additional configurational equilibrium equation.

### Common normalization of the virtual extension

At loading step <img src="assets/equations/inline_018.svg" width="15" height="13" align="absmiddle" alt="n">, the numerical diagnostic uses

<p align="center">
  <img src="assets/equations/display_019.svg" width="455" alt="Localized virtual extension">
</p>

Here <img src="assets/equations/inline_019.svg" width="25" height="20" align="absmiddle" alt="\mathbf{d}_n"> is the selected direction of advance and <img src="assets/equations/inline_020.svg" width="22" height="21" align="absmiddle" alt="\zeta_n"> localizes the probe near the active crack tip. Following Section 4.3 of the paper, the crack-density weight and amplitude are

<p align="center">
  <img src="assets/equations/display_020.svg" width="477" alt="Crack-density weight and amplitude normalization">
</p>

Both denominators must be strictly positive. The resulting field satisfies

<p align="center">
  <img src="assets/equations/display_021.svg" width="187" alt="Weighted mean virtual advance">
</p>

Thus <img src="assets/equations/inline_021.svg" width="14" height="13" align="absmiddle" alt="a"> represents the weighted mean virtual advance. The direction, cutoff, weight, and normalized field remain fixed during the material variation. The same field is used in both configurational evaluations.

---

## Isolating the residual-stress contribution

The crucial step is a **fixed-state comparison**. At the same loading step, the two evaluations use

<p align="center">
  <img src="assets/equations/display_022.svg" width="473" alt="Residually stressed and residual-free evaluation inputs">
</p>

Untilded quantities refer to the residually stressed evaluation, and tilded quantities to the residual-free comparison. The displacement increment, phase field, and normalized virtual extension are held in common. The comparison uses the inherited fields directly and does not require a second equilibrium solution. In particular, <img src="assets/equations/inline_022.svg" width="16" height="19" align="absmiddle" alt="\widetilde{\mathbf{u}}"> need not satisfy the residual-free equilibrium problem.

The paired configurational sensitivities and their difference are

<p align="center">
  <img src="assets/equations/display_023.svg" width="211" alt="Paired configurational forces and residual interaction">
</p>

Equivalently,

<p align="center">
  <img src="assets/equations/display_024.svg" width="403" alt="Domain representation of the residual interaction">
</p>

Here <img src="assets/equations/inline_023.svg" width="19" height="23" align="absmiddle" alt="\widetilde{\mathbf{P}}"> is evaluated at <img src="assets/equations/inline_024.svg" width="67" height="23" align="absmiddle" alt="(\widetilde{\mathbf{u}},\phi;\mathbf{0})">, and <img src="assets/equations/inline_025.svg" width="47" height="24" align="absmiddle" alt="\widetilde{\mathbf{f}}=\mathbf{0}">. The common crack-surface contributions cancel, so <img src="assets/equations/inline_026.svg" width="16" height="17" align="absmiddle" alt="\mathcal{I}"> is the negative inner derivative of the elastic-energy difference for this prescribed pair. The inherited displacement increment and phase field retain their dependence on the residually stressed calculation; the interaction is not a quantity determined by the initial residual stress alone.

The bounded shielding index is

<p align="center">
  <img src="assets/equations/display_025.svg" width="310" alt="Bounded shielding index">
</p>

The fixed positive scalar <img src="assets/equations/inline_027.svg" width="12" height="14" align="absmiddle" alt="\varsigma"> has the units of configurational force. Consequently,

<p align="center">
  <img src="assets/equations/display_026.svg" width="364" alt="Bounds and sign of the shielding index">
</p>

Its sign gives the classification

<p align="center">
  <img src="assets/equations/display_027.svg" width="267" alt="Shielding, neutrality, and anti-shielding criterion">
</p>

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
