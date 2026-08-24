"""
Residual-eigenstrain definitions for the residual-stress cases
used in the mid-span edge-notched three-point-bending example.

This file contains ONLY the residual-field specification. The mechanical
equilibration is performed by phase_field_fracture.py.

Cases
-----
reference         : no residual eigenstrain
near_contraction  : negative mismatch close to the notch
far_contraction   : same negative mismatch translated farther ahead
near_expansion    : sign-reversed mismatch at the near location

The signs below specify the prescribed process-mismatch eigenstrain. They do
NOT prescribe shielding/anti-shielding; that classification is computed from
the configurational interaction.
"""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem
from petsc4py import PETSc


#========================================================;
# USER DEFINED -- residual eigenstrain / residual cases ;
#========================================================;

# Smooth effective mismatch region:
#
#   f_q(x) = exp[-(2 s_q / L_I)^4 - (rho_q / delta_I)^2]
#
# The values below are in millimetres.
INCLUSION_LENGTH = 0.50
INCLUSION_HALF_THICKNESS = 0.155

# Absolute magnitude of the signed process mismatch.
MISMATCH_AMPLITUDE = 2.5e-3

# Inclusion centers measured in the coordinate system used by the solver:
# origin = mid-span lower edge; y points upward.
NEAR_CENTER = (0.00, 0.83)
FAR_CENTER = (0.00, 1.18)

# Signed mismatch convention:
#   epsilon_star < 0 : extra contraction / shrinkage
#   epsilon_star > 0 : lower contraction / effective expansion
CASES = {
    "reference": {
        "epsilon_star": 0.0,
        "center": NEAR_CENTER,
        "label": "Reference",
    },
    "near_contraction": {
        "epsilon_star": -MISMATCH_AMPLITUDE,
        "center": NEAR_CENTER,
        "label": "Near contraction",
    },
    "far_contraction": {
        "epsilon_star": -MISMATCH_AMPLITUDE,
        "center": FAR_CENTER,
        "label": "Far contraction",
    },
    "near_expansion": {
        "epsilon_star": +MISMATCH_AMPLITUDE,
        "center": NEAR_CENTER,
        "label": "Near expansion",
    },
}


#===========================;
# Residual-field constructor ;
#===========================;

def validate_cases() -> None:
    required = {"epsilon_star", "center", "label"}

    for name, data in CASES.items():
        missing = required.difference(data)
        if missing:
            raise KeyError(f"{name}: missing residual-case keys {sorted(missing)}")

        center = tuple(data["center"])
        if len(center) != 2:
            raise ValueError(f"{name}: center must contain exactly two coordinates")


def build_eigenstrain(mesh, x, identity_tensor, case_data):
    """
    Return the smooth isotropic mismatch eigenstrain and localization profile.

    Parameters
    ----------
    mesh
        DOLFINx mesh.
    x
        UFL SpatialCoordinate(mesh).
    identity_tensor
        Two-dimensional UFL identity tensor.
    case_data
        One dictionary from CASES.
    """
    epsilon_star = fem.Constant(
        mesh,
        PETSc.ScalarType(float(case_data["epsilon_star"])),
    )

    center_x, center_y = (
        float(value) for value in case_data["center"]
    )

    axial_coordinate = (
        2.0 * (x[0] - center_x) / INCLUSION_LENGTH
    )
    transverse_coordinate = (
        (x[1] - center_y) / INCLUSION_HALF_THICKNESS
    )

    profile = ufl.exp(
        -(axial_coordinate ** 4)
        -(transverse_coordinate ** 2)
    )

    eigenstrain = epsilon_star * profile * identity_tensor
    return eigenstrain, profile


validate_cases()
