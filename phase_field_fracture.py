"""
Complete DOLFINx/PETSc residual-stress phase-field fracture solver for the
mid-span edge-notched beam under three-point bending.

Repository split
----------------
setup_installation_parallel.py
    Installation, CUDA/PETSc configuration, and backend solver options.

residual_stress_cases.py
    The reference plus the three residual-eigenstrain cases.

phase_field_fracture.py
    Geometry, mesh generation, phase-field fracture, residual equilibration,
    configurational diagnostic, residual-controlled Anderson/over-relaxation acceleration, output, and case loop.

All quantities that a user should normally change are collected below under
USER DEFINED. Derived quantities and implementation details are kept separate.
"""

from __future__ import annotations

import os
os.environ.setdefault("PETSC_OPTIONS", "-use_gpu_aware_mpi 0")

import csv
import json
import math
import shutil
import time

import gmsh
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc

import dolfinx
from dolfinx import fem
from dolfinx import mesh as dmesh
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from dolfinx.io import VTKFile

try:
    from dolfinx.io import gmsh as gmshio
except ImportError:
    from dolfinx.io import gmshio

from ufl import And, conditional, ge, le, lt
from ufl import sqrt as ufl_sqrt

from setup_installation_parallel import (
    configure_runtime,
    set_cuda_types,
)

from residual_stress_cases import (
    CASES,
    INCLUSION_LENGTH,
    INCLUSION_HALF_THICKNESS,
    MISMATCH_AMPLITUDE,
    build_eigenstrain,
)


#==========================================================;
# USER DEFINED -- output and cases                         ;
#==========================================================;

RESULTS_ROOT = os.environ.get(
    "RESIDUAL_TPB_RESULTS",
    "Results_Residual_Three_Point_Bending",
)

# Set True only when an existing results tree may be replaced.
OVERWRITE_RESULTS = True

# Reference + three residual cases used in the paper.
# This can also be overridden with RESIDUAL_TPB_CASES.
CASES_TO_RUN = [
    name.strip()
    for name in os.environ.get(
        "RESIDUAL_TPB_CASES",
        "reference,near_contraction,far_contraction,near_expansion",
    ).split(",")
    if name.strip()
]


#==========================================================;
# USER DEFINED -- geometry and units                       ;
#==========================================================;

# Consistent N--mm--MPa unit system.
BEAM_LENGTH = 12.60
BEAM_HEIGHT = 2.80
THICKNESS = 2.00

SUPPORT_SPAN = 11.20
SUPPORT_WIDTH = 0.28
LOAD_WIDTH = 0.28

NOTCH_LENGTH = 0.60
NOTCH_MOUTH_WIDTH = 0.05

# Geometric notch: no phase-field pre-crack is imposed.
SUPPRESS_DAMAGE_ON_SUPPORTS_AND_LOAD = False


#==========================================================;
# USER DEFINED -- material and phase-field model           ;
#==========================================================;

YOUNG_MODULUS = 21.45e3
POISSON_RATIO = 0.11
PLANE_STRESS = True

GC = 0.390
ELL = 0.007
ETA = 1.0e-8

# Smooth regularization used when differentiating the spectral split.
SPECTRAL_REGULARIZATION = 1.0e-12


#==========================================================;
# USER DEFINED -- displacement loading                     ;
#==========================================================;

# U is the positive magnitude of the imposed downward displacement.
U_MAX = 0.060
DU_INITIAL = 1.0e-4
DU_MIN = 1.0e-5
DU_MAX = 2.5e-4


#======================================================================;
# USER DEFINED -- residual-controlled staggered acceleration           ;
#======================================================================;
#
# Anderson acceleration is retained while the fixed-point residual
# decreases. If the residual increases, switch to over-relaxation.
# Anderson is restarted after a prescribed monotone residual history.
#======================================================================;

ANDERSON_DEPTH = 1
OVER_RELAXATION = 1.6
N_RELAX_TO_ANDERSON = 5

TOL_RES_ABS = 1.0e-8
TOL_INC_ABS = 1.0e-8
TOL_RES_REL = 5.0e-3
TOL_INC_REL = 1.0e-2

TOL_INNER = 1.0e-4

MAX_STAGGERED_ITERATIONS = 1000
MAX_NEWTON_ITERATIONS = 100

ZERO_DENOMINATOR_TOL = 1.0e-30


#==========================================================;
# USER DEFINED -- output / crack tracking / stopping       ;
#==========================================================;

FIELD_OUTPUT_EVERY = 10

TIP_PHASE_THRESHOLD = 0.75
TIP_TANGENT_WINDOW = 8.0 * ELL

# Initiation is based on tracked notch-connected crack advance.
CRACK_EXTENSION_INITIATION = 6.0 * ELL

REACTION_DROP_STOP_RATIO = 0.03
ZERO_LOAD_DAMAGE_LIMIT = 0.05


#==========================================================;
# USER DEFINED -- configurational diagnostic               ;
#==========================================================;

VIRTUAL_SUPPORT_RADIUS = 4.0 * ELL
CONFIGURATIONAL_ACTIVATION_DISTANCE = 1.5 * VIRTUAL_SUPPORT_RADIUS

ENABLE_DIRECTIONAL_DIAGNOSTICS = False
DIRECTIONAL_OUTPUT_EVERY = 10
DIRECTIONAL_ANGLE_OFFSETS_DEG = np.linspace(-45.0, 45.0, 19)

# Residual tensile energy initializes the fracture history field.
RESIDUAL_STATE_IS_MECHANICAL_PRELOAD = True


#==========================================================;
# USER DEFINED -- mesh resolution                          ;
#==========================================================;

TARGET_ELL_OVER_H = 2.0

H_FINE = ELL / TARGET_ELL_OVER_H
H_SUPPORT = 0.010
H_REMOTE = 0.100

CRACK_CORRIDOR_HALF_WIDTH = 0.65
CRACK_CORRIDOR_BELOW_TIP = 0.10
MESH_TRANSITION_WIDTH = 0.15

GENERATED_MSH_FILE = os.environ.get(
    "RESIDUAL_TPB_MESH_OUTPUT",
    "three_point_bending_plane_stress.msh",
)


#==========================================================;
# USER DEFINED -- numerical integration / tracking details ;
#==========================================================;

QUADRATURE_DEGREE = 4

# Small geometric margins used by the resolution diagnostic.
CRACK_CORE_MARGIN = 0.02

# Crack-front connectivity tracker.
TIP_CONNECTIVITY_RADIUS = 4.0 * ELL
TIP_MAX_CONNECTIVITY_HOPS = 500
TIP_MIN_PROGRESS_FACTOR = 0.20

# Virtual-extension disk boundary-clearance factor.
CONFIGURATIONAL_CLEARANCE_FACTOR = 1.05


#===================;
# Derived quantities ;
#===================;

X_MIN = -0.5 * BEAM_LENGTH
X_MAX = +0.5 * BEAM_LENGTH
Y_MIN = 0.0
Y_MAX = BEAM_HEIGHT

X_SUPPORT_LEFT = -0.5 * SUPPORT_SPAN
X_SUPPORT_RIGHT = +0.5 * SUPPORT_SPAN

X_SUPPORT_LEFT_MIN = X_SUPPORT_LEFT - 0.5 * SUPPORT_WIDTH
X_SUPPORT_LEFT_MAX = X_SUPPORT_LEFT + 0.5 * SUPPORT_WIDTH
X_SUPPORT_RIGHT_MIN = X_SUPPORT_RIGHT - 0.5 * SUPPORT_WIDTH
X_SUPPORT_RIGHT_MAX = X_SUPPORT_RIGHT + 0.5 * SUPPORT_WIDTH

X_LOAD_MIN = -0.5 * LOAD_WIDTH
X_LOAD_MAX = +0.5 * LOAD_WIDTH

X_NOTCH_LEFT = -0.5 * NOTCH_MOUTH_WIDTH
X_NOTCH_RIGHT = +0.5 * NOTCH_MOUTH_WIDTH

NOTCH_TIP = np.array([0.0, NOTCH_LENGTH], dtype=float)
NOMINAL_DIRECTION = np.array([0.0, 1.0], dtype=float)

MU = YOUNG_MODULUS / (2.0 * (1.0 + POISSON_RATIO))

if PLANE_STRESS:
    LAMBDA = (
        YOUNG_MODULUS
        * POISSON_RATIO
        / (1.0 - POISSON_RATIO ** 2)
    )
else:
    LAMBDA = (
        YOUNG_MODULUS
        * POISSON_RATIO
        / (
            (1.0 + POISSON_RATIO)
            * (1.0 - 2.0 * POISSON_RATIO)
        )
    )

CRACK_CORRIDOR_Y_MIN = max(
    Y_MIN,
    NOTCH_LENGTH - CRACK_CORRIDOR_BELOW_TIP,
)


#===========================;
# Internal Gmsh physical tags ;
#===========================;

DOMAIN_TAG = 1
SUPPORT_LEFT_TAG = 101
SUPPORT_RIGHT_TAG = 102
LOAD_TOP_TAG = 103
NOTCH_FACES_TAG = 104
BOTTOM_FREE_TAG = 105
TOP_FREE_TAG = 106
SIDE_FREE_TAG = 107


#====================================;
# PETSc / CUDA runtime configuration ;
#====================================;

RUNTIME = configure_runtime()

comm = RUNTIME["comm"]
rank = RUNTIME["rank"]
size = RUNTIME["size"]

GPU_MATRIX_TYPE = RUNTIME["matrix_type"]
GPU_VECTOR_TYPE = RUNTIME["vector_type"]
GPU_LINEAR_OPTIONS = RUNTIME["linear_options"]
GPU_NONLINEAR_OPTIONS = RUNTIME["nonlinear_options"]
FORM_COMPILER_OPTIONS = RUNTIME["form_compiler_options"]


def _set_cuda_types(problem, label):
    set_cuda_types(problem, label, RUNTIME)



def build_three_point_bending_mesh():
    """Generate the tagged V-notched beam directly with the Gmsh Python API."""
    if rank != 0:
        raise RuntimeError("This notebook is configured for a single MPI rank")

    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("three_point_bending_plane_stress")

    points = {
        1: (X_MIN, Y_MIN, H_REMOTE),
        2: (X_SUPPORT_LEFT_MIN, Y_MIN, H_SUPPORT),
        3: (X_SUPPORT_LEFT, Y_MIN, H_SUPPORT),
        4: (X_SUPPORT_LEFT_MAX, Y_MIN, H_SUPPORT),
        5: (X_NOTCH_LEFT, Y_MIN, H_FINE),
        6: (0.0, NOTCH_LENGTH, H_FINE),
        7: (X_NOTCH_RIGHT, Y_MIN, H_FINE),
        8: (X_SUPPORT_RIGHT_MIN, Y_MIN, H_SUPPORT),
        9: (X_SUPPORT_RIGHT, Y_MIN, H_SUPPORT),
        10: (X_SUPPORT_RIGHT_MAX, Y_MIN, H_SUPPORT),
        11: (X_MAX, Y_MIN, H_REMOTE),
        12: (X_MAX, Y_MAX, H_REMOTE),
        13: (X_LOAD_MAX, Y_MAX, H_FINE),
        14: (0.0, Y_MAX, H_FINE),
        15: (X_LOAD_MIN, Y_MAX, H_FINE),
        16: (X_MIN, Y_MAX, H_REMOTE),
    }
    for tag, (px, py, h) in points.items():
        gmsh.model.geo.addPoint(px, py, 0.0, h, tag)

    line_pairs = {
        1: (1, 2), 2: (2, 3), 3: (3, 4), 4: (4, 5),
        5: (5, 6), 6: (6, 7), 7: (7, 8), 8: (8, 9),
        9: (9, 10), 10: (10, 11), 11: (11, 12), 12: (12, 13),
        13: (13, 14), 14: (14, 15), 15: (15, 16), 16: (16, 1),
    }
    for tag, (start, end) in line_pairs.items():
        gmsh.model.geo.addLine(start, end, tag)

    gmsh.model.geo.addCurveLoop(list(range(1, 17)), 1)
    gmsh.model.geo.addPlaneSurface([1], 1)
    gmsh.model.geo.synchronize()

    physical_groups = [
        (2, [1], DOMAIN_TAG, "domain"),
        (1, [2, 3], SUPPORT_LEFT_TAG, "support_left"),
        (1, [8, 9], SUPPORT_RIGHT_TAG, "support_right"),
        (1, [13, 14], LOAD_TOP_TAG, "load_top"),
        (1, [5, 6], NOTCH_FACES_TAG, "notch_faces"),
        (1, [1, 4, 7, 10], BOTTOM_FREE_TAG, "bottom_free"),
        (1, [12, 15], TOP_FREE_TAG, "top_free"),
        (1, [11, 16], SIDE_FREE_TAG, "side_free"),
    ]
    for dim, entities, tag, name in physical_groups:
        gmsh.model.addPhysicalGroup(dim, entities, tag)
        gmsh.model.setPhysicalName(dim, tag, name)

    corridor = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(corridor, "VIn", H_FINE)
    gmsh.model.mesh.field.setNumber(corridor, "VOut", H_REMOTE)
    gmsh.model.mesh.field.setNumber(
        corridor, "XMin", -CRACK_CORRIDOR_HALF_WIDTH
    )
    gmsh.model.mesh.field.setNumber(
        corridor, "XMax", +CRACK_CORRIDOR_HALF_WIDTH
    )
    gmsh.model.mesh.field.setNumber(corridor, "YMin", CRACK_CORRIDOR_Y_MIN)
    gmsh.model.mesh.field.setNumber(corridor, "YMax", Y_MAX)
    gmsh.model.mesh.field.setNumber(corridor, "ZMin", -0.5)
    gmsh.model.mesh.field.setNumber(corridor, "ZMax", +0.5)
    gmsh.model.mesh.field.setNumber(
        corridor, "Thickness", MESH_TRANSITION_WIDTH
    )

    support_distance = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(
        support_distance, "CurvesList", [2, 3, 8, 9]
    )
    gmsh.model.mesh.field.setNumber(support_distance, "Sampling", 100)

    support_threshold = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(
        support_threshold, "InField", support_distance
    )
    gmsh.model.mesh.field.setNumber(support_threshold, "SizeMin", H_SUPPORT)
    gmsh.model.mesh.field.setNumber(support_threshold, "SizeMax", H_REMOTE)
    gmsh.model.mesh.field.setNumber(support_threshold, "DistMin", 0.0)
    gmsh.model.mesh.field.setNumber(support_threshold, "DistMax", 0.20)

    minimum = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(
        minimum, "FieldsList", [corridor, support_threshold]
    )
    gmsh.model.mesh.field.setAsBackgroundMesh(minimum)

    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", H_FINE)
    gmsh.option.setNumber("Mesh.MeshSizeMax", H_REMOTE)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)

    gmsh.model.mesh.generate(2)
    gmsh.write(GENERATED_MSH_FILE)

    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    if hasattr(mesh_data, "mesh"):
        generated_mesh = mesh_data.mesh
        generated_cell_tags = mesh_data.cell_tags
        generated_facet_tags = mesh_data.facet_tags
    else:
        generated_mesh, generated_cell_tags, generated_facet_tags = mesh_data[:3]

    gmsh.finalize()
    return generated_mesh, generated_cell_tags, generated_facet_tags


mesh, cell_tags, facet_tags = build_three_point_bending_mesh()
if facet_tags is None:
    raise RuntimeError("Gmsh-to-DOLFINx conversion did not return facet tags")


def _owned_cells(current_mesh):
    tdim = current_mesh.topology.dim
    index_map = current_mesh.topology.index_map(tdim)
    return np.arange(index_map.size_local, dtype=np.int32)


def _cell_h_values(current_mesh):
    tdim = current_mesh.topology.dim
    cells_local = _owned_cells(current_mesh)
    return cells_local, current_mesh.h(tdim, cells_local)


def in_crack_resolution_core(px, py):
    return bool(
        abs(float(px)) <= CRACK_CORRIDOR_HALF_WIDTH - CRACK_CORE_MARGIN
        and CRACK_CORRIDOR_Y_MIN + CRACK_CORE_MARGIN <= float(py) <= Y_MAX - CRACK_CORE_MARGIN
    )


coordinates = mesh.geometry.x
local_x_min = float(np.min(coordinates[:, 0]))
local_x_max = float(np.max(coordinates[:, 0]))
local_y_min = float(np.min(coordinates[:, 1]))
local_y_max = float(np.max(coordinates[:, 1]))
x_min = comm.allreduce(local_x_min, op=MPI.MIN)
x_max = comm.allreduce(local_x_max, op=MPI.MAX)
y_min = comm.allreduce(local_y_min, op=MPI.MIN)
y_max = comm.allreduce(local_y_max, op=MPI.MAX)
width = x_max - x_min
height = y_max - y_min

if not (
    abs(x_min - X_MIN) <= 1.0e-8
    and abs(x_max - X_MAX) <= 1.0e-8
    and abs(y_min - Y_MIN) <= 1.0e-8
    and abs(y_max - Y_MAX) <= 1.0e-8
):
    raise RuntimeError("Generated mesh bounds do not match the prescribed beam")

cells_local, local_h = _cell_h_values(mesh)
h_min = comm.allreduce(float(np.min(local_h)), op=MPI.MIN)
h_max = comm.allreduce(float(np.max(local_h)), op=MPI.MAX)
midpoints = dmesh.compute_midpoints(mesh, mesh.topology.dim, cells_local)
local_h_values = [
    float(h_value)
    for midpoint, h_value in zip(midpoints, local_h)
    if in_crack_resolution_core(float(midpoint[0]), float(midpoint[1]))
]
if not local_h_values:
    raise RuntimeError("No cells were found in the crack-resolution corridor")
h_crack_max = comm.allreduce(max(local_h_values), op=MPI.MAX)
if ELL / h_crack_max < 0.5 * TARGET_ELL_OVER_H:
    raise RuntimeError(
        f"Crack corridor is under-resolved: ell/h={ELL / h_crack_max:.3f}"
    )

geometry_tol = max(1.0e-10, 1.0e-8 * max(width, height))

V = fem.functionspace(mesh, ("Lagrange", 1))
W = fem.functionspace(mesh, ("Lagrange", 1, (2,)))
Q0 = fem.functionspace(mesh, ("DG", 0))

x = ufl.SpatialCoordinate(mesh)
I2 = ufl.Identity(2)
n = ufl.FacetNormal(mesh)
dx_measure = ufl.Measure(
    "dx", domain=mesh, metadata={"quadrature_degree": QUADRATURE_DEGREE}
)
ds_all = ufl.Measure(
    "ds", domain=mesh, metadata={"quadrature_degree": QUADRATURE_DEGREE}
)

V_DOF_COORDINATES = V.tabulate_dof_coordinates()[:, :2].copy()
NOTCH_TIP_ARRAY = NOTCH_TIP.copy()



#======================;
# Boundary definitions ;
#======================;

fdim = mesh.topology.dim - 1
mesh.topology.create_connectivity(fdim, mesh.topology.dim)


def facets_with_tag(tag):
    values = np.asarray(facet_tags.find(tag), dtype=np.int32)
    if values.size == 0:
        raise RuntimeError(f"No boundary facets found for physical tag {tag}")
    return values


support_left_facets = facets_with_tag(SUPPORT_LEFT_TAG)
support_right_facets = facets_with_tag(SUPPORT_RIGHT_TAG)
loading_facets = facets_with_tag(LOAD_TOP_TAG)
notch_facets = facets_with_tag(NOTCH_FACES_TAG)


def left_pin_point(X):
    return np.logical_and(
        np.isclose(X[0], X_SUPPORT_LEFT, atol=geometry_tol),
        np.isclose(X[1], Y_MIN, atol=geometry_tol),
    )


def right_roller_point(X):
    return np.logical_and(
        np.isclose(X[0], X_SUPPORT_RIGHT, atol=geometry_tol),
        np.isclose(X[1], Y_MIN, atol=geometry_tol),
    )


left_pin_vertices = dmesh.locate_entities_boundary(mesh, 0, left_pin_point)
right_roller_vertices = dmesh.locate_entities_boundary(mesh, 0, right_roller_point)
if left_pin_vertices.size != 1 or right_roller_vertices.size != 1:
    raise RuntimeError(
        "The split support segments must contain one center vertex each; "
        f"found left={left_pin_vertices.size}, right={right_roller_vertices.size}"
    )

support_dofs_V = fem.locate_dofs_topological(
    V,
    fdim,
    np.unique(np.hstack([support_left_facets, support_right_facets])),
)
loading_dofs_V = fem.locate_dofs_topological(V, fdim, loading_facets)
BOUNDARY_MONITOR_DOFS = np.unique(
    np.hstack([support_dofs_V, loading_dofs_V])
).astype(np.int32)

PHASE_DIRICHLET_DOFS = np.array([], dtype=np.int32)
PHASE_DIRICHLET_BCS = []
if SUPPRESS_DAMAGE_ON_SUPPORTS_AND_LOAD:
    PHASE_DIRICHLET_DOFS = np.unique(
        np.hstack([support_dofs_V, loading_dofs_V])
    ).astype(np.int32)
    zero_phase = fem.Constant(mesh, PETSc.ScalarType(0.0))
    PHASE_DIRICHLET_BCS = [
        fem.dirichletbc(zero_phase, support_dofs_V, V),
        fem.dirichletbc(zero_phase, loading_dofs_V, V),
    ]


def apply_phase_dirichlet_bcs(function):
    if PHASE_DIRICHLET_DOFS.size:
        function.x.array[PHASE_DIRICHLET_DOFS] = 0.0
    function.x.scatter_forward()


ds = ufl.Measure(
    "ds",
    domain=mesh,
    subdomain_data=facet_tags,
    metadata={"quadrature_degree": QUADRATURE_DEGREE},
)

load_width_measured = fem.assemble_scalar(fem.form(1.0 * ds(LOAD_TOP_TAG)))
load_width_measured = float(comm.allreduce(load_width_measured, op=MPI.SUM))
if abs(load_width_measured - LOAD_WIDTH) > 1.0e-8:
    raise RuntimeError(
        f"Tagged load width is {load_width_measured}, expected {LOAD_WIDTH}"
    )

#====================================;
# Kinematic & Constitutive functions ;
#====================================;


def epsilon(u):
    return ufl.sym(ufl.grad(u))


def sigma_linear(E):
    return 2.0 * MU * E + LAMBDA * ufl.tr(E) * I2


def positive_part(value):
    return 0.5 * (
        value
        + ufl_sqrt(value * value + SPECTRAL_REGULARIZATION ** 2)
    )


def negative_part(value):
    return 0.5 * (
        value
        - ufl_sqrt(value * value + SPECTRAL_REGULARIZATION ** 2)
    )


def spectral_energies(E):
    """Miehe spectral split for a two-dimensional symmetric strain tensor."""
    tr_E = ufl.tr(E)
    radius = ufl_sqrt(
        (E[0, 0] - E[1, 1]) ** 2
        + 4.0 * E[0, 1] ** 2
        + SPECTRAL_REGULARIZATION ** 2
    )
    e_1 = 0.5 * (tr_E + radius)
    e_2 = 0.5 * (tr_E - radius)

    psi_plus = (
        0.5 * LAMBDA * positive_part(tr_E) ** 2
        + MU * (positive_part(e_1) ** 2 + positive_part(e_2) ** 2)
    )
    psi_minus = (
        0.5 * LAMBDA * negative_part(tr_E) ** 2
        + MU * (negative_part(e_1) ** 2 + negative_part(e_2) ** 2)
    )
    return psi_plus, psi_minus


def degradation(phi):
    return (1.0 - ETA) * (1.0 - phi) ** 2 + ETA


def state_energy_and_stress(u_state, phi_state, eigenstrain):
    """Return elastic strain, split energies, degraded energy, and stress."""
    E_e = ufl.variable(epsilon(u_state) - eigenstrain)
    psi_plus, psi_minus = spectral_energies(E_e)
    psi_d = degradation(phi_state) * psi_plus + psi_minus
    stress = ufl.diff(psi_d, E_e)
    return E_e, psi_plus, psi_minus, psi_d, stress


def crack_density(phi):
    return (
        phi * phi / (2.0 * ELL)
        + 0.5 * ELL * ufl.inner(ufl.grad(phi), ufl.grad(phi))
    )


#===================;
# Utility functions ;
#===================;

_Q0_TEST = ufl.TestFunction(Q0)
_Q0_MASS_FORM = fem.form(_Q0_TEST * dx_measure)
_Q0_MASS_VECTOR = fem.petsc.assemble_vector(_Q0_MASS_FORM)
_Q0_MASS_VECTOR.ghostUpdate(
    addv=PETSc.InsertMode.ADD_VALUES,
    mode=PETSc.ScatterMode.REVERSE,
)
_Q0_MASS_VALUES = _Q0_MASS_VECTOR.array_r.copy()
if np.any(_Q0_MASS_VALUES <= 0.0):
    raise RuntimeError("DG0 cell-mass vector contains non-positive entries")


def local_project(expression, space, output=None):
    """Element-local L2 projection. The present code uses this for DG0 fields."""
    if space is not Q0:
        raise ValueError("local_project is reserved for Q0 in this notebook")
    if output is None:
        output = fem.Function(space)

    rhs_form = fem.form(expression * _Q0_TEST * dx_measure)
    rhs = fem.petsc.assemble_vector(rhs_form)
    rhs.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )
    rhs_values = rhs.array_r
    output.x.array[: rhs_values.size] = rhs_values / _Q0_MASS_VALUES
    output.x.scatter_forward()
    rhs.destroy()
    return output


_projection_counter = 0


def project(expression, space, output=None):
    """L2 projection used for smooth vector output fields."""
    global _projection_counter
    _projection_counter += 1
    if output is None:
        output = fem.Function(space)

    trial = ufl.TrialFunction(space)
    test = ufl.TestFunction(space)
    a_project = ufl.inner(trial, test) * dx_measure
    L_project = ufl.inner(expression, test) * dx_measure

    problem = LinearProblem(
        a_project,
        L_project,
        u=output,
        petsc_options_prefix=f"gpu_projection_{_projection_counter}_",
        petsc_options=GPU_LINEAR_OPTIONS,
        form_compiler_options=FORM_COMPILER_OPTIONS,
    )
    _set_cuda_types(problem, f"projection-{_projection_counter}")
    problem.solve()
    output.x.scatter_forward()
    return output


def assign_function(output, source):
    output.x.array[:] = source.x.array
    output.x.scatter_forward()


def assign_vector_sum(output, field_a, field_b):
    output.x.array[:] = field_a.x.array + field_b.x.array
    output.x.scatter_forward()


def pack_state(displacement_field, phase_field):
    return np.concatenate(
        (
            displacement_field.x.array.copy(),
            phase_field.x.array.copy(),
        )
    )


def anderson_coefficients(delta_history):
    # min ||F alpha||_2 subject to sum(alpha)=1
    number = len(delta_history)

    if number == 1:
        return np.array([1.0], dtype=float)

    F = np.column_stack(delta_history)
    G = F.T @ F
    ones = np.ones((number, 1), dtype=float)

    KKT = np.block(
        [
            [G, ones],
            [ones.T, np.zeros((1, 1), dtype=float)],
        ]
    )

    rhs = np.zeros(number + 1, dtype=float)
    rhs[-1] = 1.0

    try:
        solution = np.linalg.solve(KKT, rhs)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(KKT, rhs, rcond=None)[0]

    return solution[:number]


def make_results_directory(path):
    if rank == 0:
        is_root = os.path.abspath(path) == os.path.abspath(RESULTS_ROOT)
        if os.path.isdir(path):
            if OVERWRITE_RESULTS:
                shutil.rmtree(path)
            elif not is_root:
                raise FileExistsError(
                    f"Case directory already exists: {path}. "
                    "Change RESULTS_ROOT or set OVERWRITE_RESULTS=True."
                )
        os.makedirs(path, exist_ok=True)
    comm.barrier()


def json_safe(value):
    """Convert NumPy scalars and non-finite floats to strict-JSON values."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, data):
    if rank == 0:
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(json_safe(data), stream, indent=2, allow_nan=False)


def normalized_vector(vector, fallback):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-14:
        return np.asarray(fallback, dtype=float) / np.linalg.norm(fallback)
    return vector / norm


def assemble_scalar_global(compiled_form):
    local_value = fem.assemble_scalar(compiled_form)
    return float(comm.allreduce(local_value, op=MPI.SUM))


def estimate_crack_tip_and_direction(phi):
    """Estimate the advancing tip and local tangent above the geometric notch."""
    phi.x.scatter_forward()
    values = phi.x.array
    coordinates_local = V_DOF_COORDINATES

    relative = coordinates_local - NOTCH_TIP_ARRAY[None, :]
    forward_distance = relative @ NOMINAL_DIRECTION
    damaged = values >= TIP_PHASE_THRESHOLD
    forward = forward_distance >= -max(h_min, 0.25 * ELL)
    exclude_loading_region = np.logical_not(
        np.logical_and(
            np.abs(coordinates_local[:, 0]) <= 0.5 * LOAD_WIDTH + 2.0 * ELL,
            np.abs(coordinates_local[:, 1] - Y_MAX) <= 2.0 * ELL,
        )
    )
    candidate_indices = np.where(damaged & forward & exclude_loading_region)[0]

    if candidate_indices.size == 0:
        return (
            float(NOTCH_TIP_ARRAY[0]),
            float(NOTCH_TIP_ARRAY[1]),
            float(NOMINAL_DIRECTION[0]),
            float(NOMINAL_DIRECTION[1]),
            0.0,
        )

    # Trace the notch-connected damaged band by short forward hops. This avoids
    # jumping directly to a detached damaged island.
    connectivity_radius = TIP_CONNECTIVITY_RADIUS
    tip = NOTCH_TIP_ARRAY.copy()
    maximum_advance = 0.0
    for _ in range(TIP_MAX_CONNECTIVITY_HOPS):
        distance_from_tip = np.linalg.norm(
            coordinates_local[candidate_indices] - tip[None, :], axis=1
        )
        local_candidates = candidate_indices[
            distance_from_tip <= connectivity_radius
        ]
        if local_candidates.size == 0:
            break

        next_advance = float(np.max(forward_distance[local_candidates]))
        if next_advance <= maximum_advance + TIP_MIN_PROGRESS_FACTOR * h_min:
            break

        tip_band = local_candidates[
            forward_distance[local_candidates]
            >= next_advance - max(h_min, 0.25 * ELL)
        ]
        tip_weights = np.maximum(values[tip_band], 1.0e-12)
        tip = np.average(
            coordinates_local[tip_band], axis=0, weights=tip_weights
        )
        maximum_advance = max(
            maximum_advance,
            float(np.dot(tip - NOTCH_TIP_ARRAY, NOMINAL_DIRECTION)),
        )

    recent_indices = candidate_indices[
        np.logical_and(
            forward_distance[candidate_indices]
            >= maximum_advance - TIP_TANGENT_WINDOW,
            np.linalg.norm(
                coordinates_local[candidate_indices] - tip[None, :], axis=1
            ) <= 1.25 * TIP_TANGENT_WINDOW,
        )
    ]

    if recent_indices.size >= 3:
        recent_points = coordinates_local[recent_indices]
        recent_weights = np.maximum(values[recent_indices], 1.0e-12)
        centroid = np.average(recent_points, axis=0, weights=recent_weights)
        centered = recent_points - centroid[None, :]
        covariance = (
            centered.T @ (centered * recent_weights[:, None])
            / np.sum(recent_weights)
        )
        _, eigenvectors = np.linalg.eigh(covariance)
        direction = eigenvectors[:, -1]
    else:
        direction = tip - NOTCH_TIP_ARRAY

    if np.dot(direction, NOMINAL_DIRECTION) < 0.0:
        direction = -direction
    direction = normalized_vector(direction, NOMINAL_DIRECTION)
    advance = max(0.0, float(np.dot(tip - NOTCH_TIP_ARRAY, NOMINAL_DIRECTION)))

    return (
        float(tip[0]),
        float(tip[1]),
        float(direction[0]),
        float(direction[1]),
        advance,
    )


def configurational_diagnostic_is_active(tip_data):
    """Activate only after the virtual-field disk clears the notch and boundaries."""
    tip_x, tip_y, _, _, tip_advance = tip_data
    clearance = CONFIGURATIONAL_CLEARANCE_FACTOR * VIRTUAL_SUPPORT_RADIUS
    return bool(
        float(tip_advance) >= CONFIGURATIONAL_ACTIVATION_DISTANCE
        and float(tip_x) - X_MIN >= clearance
        and X_MAX - float(tip_x) >= clearance
        and float(tip_y) - NOTCH_LENGTH >= clearance
        and Y_MAX - float(tip_y) >= clearance
    )

class FieldWriter:
    """PVD/VTK writer for DOLFINx field output."""

    def __init__(self, path):
        self.path = path

        if not str(path).lower().endswith(".pvd"):
            raise ValueError(
                f"FieldWriter expects a .pvd path, received: {path}"
            )

        self.file = VTKFile(
            comm,
            path,
            "w",
        )

    def write(self, function, time_value=0.0):
        function.x.scatter_forward()

        self.file.write_function(
            function,
            float(time_value),
        )

        #-- Force the XML collection files to disk during the run --;
        if hasattr(self.file, "flush"):
            self.file.flush()

    def close(self):
        self.file.close()


#=====================;
# Initial phase field ;
#=====================;


def compute_initial_phase_field():
    """Return the uncracked initial state phi_0 = 0."""
    phase_initial = fem.Function(V, name="phi_initial")
    phase_initial.x.array[:] = 0.0
    apply_phase_dirichlet_bcs(phase_initial)
    return phase_initial


PHI_INITIAL = compute_initial_phase_field()


#========================================;
# Eigenstrain and residual equilibration ;
#========================================;




def solve_residual_equilibrium(eigenstrain):
    """Equilibrate eigenstrain with traction-free boundaries and three gauges."""
    trial = ufl.TrialFunction(W)
    test = ufl.TestFunction(W)
    u_residual = fem.Function(W, name="u_r")

    a_residual = ufl.inner(
        sigma_linear(epsilon(trial)), epsilon(test)
    ) * dx_measure
    L_residual = ufl.inner(
        sigma_linear(eigenstrain), epsilon(test)
    ) * dx_measure

    left_anchor_x_dofs = fem.locate_dofs_topological(
        W.sub(0), 0, left_pin_vertices
    )
    left_anchor_y_dofs = fem.locate_dofs_topological(
        W.sub(1), 0, left_pin_vertices
    )
    right_anchor_y_dofs = fem.locate_dofs_topological(
        W.sub(1), 0, right_roller_vertices
    )
    if not (
        left_anchor_x_dofs.size == 1
        and left_anchor_y_dofs.size == 1
        and right_anchor_y_dofs.size == 1
    ):
        raise RuntimeError(
            "Residual rigid-body gauges were not located as three scalar DOFs"
        )

    zero_scalar = fem.Constant(mesh, PETSc.ScalarType(0.0))
    residual_bcs = [
        fem.dirichletbc(zero_scalar, left_anchor_x_dofs, W.sub(0)),
        fem.dirichletbc(zero_scalar, left_anchor_y_dofs, W.sub(1)),
        fem.dirichletbc(zero_scalar, right_anchor_y_dofs, W.sub(1)),
    ]

    problem = LinearProblem(
        a_residual,
        L_residual,
        u=u_residual,
        bcs=residual_bcs,
        petsc_options_prefix="gpu_residual_equilibrium_",
        petsc_options=GPU_LINEAR_OPTIONS,
        form_compiler_options=FORM_COMPILER_OPTIONS,
    )
    _set_cuda_types(problem, "residual-equilibrium")
    problem.solve()
    u_residual.x.scatter_forward()

    residual_stress = sigma_linear(epsilon(u_residual) - eigenstrain)
    return u_residual, residual_stress


def residual_equilibrium_diagnostics(residual_stress, inclusion_profile):
    traction = ufl.dot(residual_stress, n)
    resultant_x = assemble_scalar_global(
        fem.form(THICKNESS * traction[0] * ds_all)
    )
    resultant_y = assemble_scalar_global(
        fem.form(THICKNESS * traction[1] * ds_all)
    )
    resultant_moment = assemble_scalar_global(
        fem.form(
            THICKNESS * (x[0] * traction[1] - x[1] * traction[0]) * ds_all
        )
    )

    tip_zone = conditional(
        And(
            le(abs(x[0]), 6.0 * ELL),
            And(
                ge(x[1], NOTCH_LENGTH),
                le(x[1], NOTCH_LENGTH + 12.0 * ELL),
            ),
        ),
        1.0,
        0.0,
    )
    inclusion_zone = conditional(ge(inclusion_profile, 0.25), 1.0, 0.0)

    def weighted_average(expression, indicator):
        measure = assemble_scalar_global(fem.form(indicator * dx_measure))
        if measure <= 0.0:
            return 0.0
        numerator = assemble_scalar_global(
            fem.form(expression * indicator * dx_measure)
        )
        return numerator / measure

    residual_xx = local_project(residual_stress[0, 0], Q0)
    residual_yy = local_project(residual_stress[1, 1], Q0)
    residual_xy = local_project(residual_stress[0, 1], Q0)

    return {
        "resultant_x": resultant_x,
        "resultant_y": resultant_y,
        "resultant_moment": resultant_moment,
        "average_T_r_xx_tip_zone": weighted_average(
            residual_stress[0, 0], tip_zone
        ),
        "average_T_r_xx_inclusion_zone": weighted_average(
            residual_stress[0, 0], inclusion_zone
        ),
        "average_T_r_yy_inclusion_zone": weighted_average(
            residual_stress[1, 1], inclusion_zone
        ),
        "minimum_T_r_xx": float(np.min(residual_xx.x.array)),
        "maximum_T_r_xx": float(np.max(residual_xx.x.array)),
        "minimum_T_r_yy": float(np.min(residual_yy.x.array)),
        "maximum_T_r_yy": float(np.max(residual_yy.x.array)),
        "minimum_T_r_xy": float(np.min(residual_xy.x.array)),
        "maximum_T_r_xy": float(np.max(residual_xy.x.array)),
    }

#==================================================;
# One complete residual-stress fracture simulation ;
#==================================================;


def run_case(case_name, case_data):
    case_start = time.time()
    case_directory = os.path.join(RESULTS_ROOT, case_name)
    make_results_directory(case_directory)

    if rank == 0:
        print("\n" + "=" * 78)
        print(f"CASE: {case_name} -- {case_data['label']}")
        print("=" * 78)

    eigenstrain, inclusion_profile = build_eigenstrain(mesh, x, I2, case_data)
    u_residual, residual_stress = solve_residual_equilibrium(eigenstrain)
    residual_checks = residual_equilibrium_diagnostics(
        residual_stress,
        inclusion_profile,
    )

    if rank == 0:
        print(
            "Residual stress diagnostics:\n"
            f"  avg T_r,xx in tip zone       = "
            f"{residual_checks['average_T_r_xx_tip_zone']:+.6e} MPa\n"
            f"  avg T_r,xx in mismatch zone  = "
            f"{residual_checks['average_T_r_xx_inclusion_zone']:+.6e} MPa\n"
            f"  avg T_r,yy in mismatch zone  = "
            f"{residual_checks['average_T_r_yy_inclusion_zone']:+.6e} MPa\n"
            f"  min/max T_r,xx               = "
            f"{residual_checks['minimum_T_r_xx']:+.6e} / "
            f"{residual_checks['maximum_T_r_xx']:+.6e} MPa\n"
            f"  boundary resultant           = "
            f"({residual_checks['resultant_x']:+.3e}, "
            f"{residual_checks['resultant_y']:+.3e}) N\n"
            f"  boundary moment              = "
            f"{residual_checks['resultant_moment']:+.3e} N mm"
        )

    #--------------------------------------;
    # Current unknowns and committed state ;
    #--------------------------------------;

    u_external = fem.Function(W, name="u_external")
    phi = fem.Function(V, name="phi")
    assign_function(phi, PHI_INITIAL)

    history_committed = fem.Function(Q0, name="history")
    history_work = fem.Function(Q0, name="history_work")
    history_trial = fem.Function(Q0, name="history_trial")

    if RESIDUAL_STATE_IS_MECHANICAL_PRELOAD:
        residual_elastic_strain = ufl.variable(
            epsilon(u_residual) - eigenstrain
        )
        residual_psi_plus, _ = spectral_energies(residual_elastic_strain)
        local_project(residual_psi_plus, Q0, history_committed)
    else:
        history_committed.x.array[:] = 0.0
        history_committed.x.scatter_forward()

    assign_function(history_work, history_committed)

    #-----------------------------------------------------------------------;
    # External-loading boundary conditions for the incremental displacement ;
    #-----------------------------------------------------------------------;

    # These conditions act on u_external. Consequently, U=0 preserves the
    # equilibrated residual displacement rather than suppressing residual warpage.
    applied_displacement = fem.Constant(mesh, PETSc.ScalarType(0.0))

    support_left_y_dofs = fem.locate_dofs_topological(
        W.sub(1), fdim, support_left_facets
    )
    support_right_y_dofs = fem.locate_dofs_topological(
        W.sub(1), fdim, support_right_facets
    )
    support_y_dofs = np.unique(
        np.hstack([support_left_y_dofs, support_right_y_dofs])
    ).astype(np.int32)
    left_pin_x_dofs = fem.locate_dofs_topological(
        W.sub(0), 0, left_pin_vertices
    )
    loading_y_dofs = fem.locate_dofs_topological(
        W.sub(1), fdim, loading_facets
    )
    if (
        support_left_y_dofs.size == 0
        or support_right_y_dofs.size == 0
        or left_pin_x_dofs.size != 1
        or loading_y_dofs.size == 0
    ):
        raise RuntimeError("One or more external boundary-condition DOF sets are empty")

    zero_scalar = fem.Constant(mesh, PETSc.ScalarType(0.0))
    displacement_bcs = [
        fem.dirichletbc(zero_scalar, support_y_dofs, W.sub(1)),
        fem.dirichletbc(zero_scalar, left_pin_x_dofs, W.sub(0)),
        fem.dirichletbc(applied_displacement, loading_y_dofs, W.sub(1)),
    ]

    #--------------------------------------------------------;
    # Nonlinear mechanics form from the same degraded energy ;
    #--------------------------------------------------------;

    displacement_increment = ufl.TrialFunction(W)
    displacement_test = ufl.TestFunction(W)

    u_total = u_residual + u_external
    (
        elastic_strain_R,
        psi_plus_R,
        psi_minus_R,
        psi_d_R,
        stress_R,
    ) = state_energy_and_stress(u_total, phi, eigenstrain)

    mechanical_residual = (
        ufl.inner(stress_R, epsilon(displacement_test)) * dx_measure
    )
    mechanical_jacobian = ufl.derivative(
        mechanical_residual,
        u_external,
        displacement_increment,
    )

    mechanical_problem = NonlinearProblem(
        mechanical_residual,
        u_external,
        bcs=displacement_bcs,
        J=mechanical_jacobian,
        petsc_options_prefix=f"gpu_mechanics_{case_name}_",
        petsc_options=GPU_NONLINEAR_OPTIONS,
        form_compiler_options=FORM_COMPILER_OPTIONS,
    )
    _set_cuda_types(mechanical_problem, f"mechanics-{case_name}")

    #-------------------------------------;
    # Linear history-field phase equation ;
    #-------------------------------------;

    phase_trial = ufl.TrialFunction(V)
    phase_test = ufl.TestFunction(V)
    phase_candidate = fem.Function(V, name="phi_candidate")

    phase_bilinear = (
        GC * ELL * ufl.inner(ufl.grad(phase_trial), ufl.grad(phase_test))
        + (
            GC / ELL
            + 2.0 * (1.0 - ETA) * history_work
        )
        * phase_trial
        * phase_test
    ) * dx_measure
    phase_linear = (
        2.0 * (1.0 - ETA) * history_work * phase_test
    ) * dx_measure

    phase_problem = LinearProblem(
        phase_bilinear,
        phase_linear,
        u=phase_candidate,
        bcs=PHASE_DIRICHLET_BCS,
        petsc_options_prefix=f"gpu_phase_{case_name}_",
        petsc_options=GPU_LINEAR_OPTIONS,
        form_compiler_options=FORM_COMPILER_OPTIONS,
    )
    _set_cuda_types(phase_problem, f"phase-{case_name}")

    #----------------------------------------------------;
    # Residual-free fixed-state quantities for Section 3 ;
    #----------------------------------------------------;

    zero_eigenstrain = ufl.as_tensor(
        (
            (0.0, 0.0),
            (0.0, 0.0),
        )
    )
    (
        elastic_strain_F,
        psi_plus_F,
        psi_minus_F,
        psi_d_F,
        stress_F,
    ) = state_energy_and_stress(u_external, phi, zero_eigenstrain)

    fracture_energy_density = GC * crack_density(phi)
    total_internal_density_R = psi_d_R + fracture_energy_density
    total_internal_density_F = psi_d_F + fracture_energy_density

    energy_momentum_R = (
        total_internal_density_R * I2
        - ufl.dot(ufl.grad(u_total).T, stress_R)
        - GC * ELL * ufl.outer(ufl.grad(phi), ufl.grad(phi))
    )
    energy_momentum_F = (
        total_internal_density_F * I2
        - ufl.dot(ufl.grad(u_external).T, stress_F)
        - GC * ELL * ufl.outer(ufl.grad(phi), ufl.grad(phi))
    )

    eigenstrain_source = ufl.as_vector(
        tuple(ufl.inner(stress_R, eigenstrain.dx(k)) for k in range(2))
    )

    #-------------------------------------------------;
    # Smooth normalized virtual crack-extension field ;
    #-------------------------------------------------;

    initial_tip = NOTCH_TIP_ARRAY.copy()
    tip_x_constant = fem.Constant(mesh, PETSc.ScalarType(float(initial_tip[0])))
    tip_y_constant = fem.Constant(mesh, PETSc.ScalarType(float(initial_tip[1])))
    direction_x_constant = fem.Constant(
        mesh,
        PETSc.ScalarType(float(NOMINAL_DIRECTION[0])),
    )
    direction_y_constant = fem.Constant(
        mesh,
        PETSc.ScalarType(float(NOMINAL_DIRECTION[1])),
    )
    virtual_norm_constant = fem.Constant(mesh, PETSc.ScalarType(1.0))
    virtual_activation_constant = fem.Constant(mesh, PETSc.ScalarType(0.0))
    support_radius_constant = fem.Constant(
        mesh,
        PETSc.ScalarType(VIRTUAL_SUPPORT_RADIUS),
    )

    radial_square = (
        (x[0] - tip_x_constant) ** 2
        + (x[1] - tip_y_constant) ** 2
    )
    raw_cutoff = 1.0 - radial_square / support_radius_constant ** 2
    cutoff = conditional(
        lt(radial_square, support_radius_constant ** 2),
        raw_cutoff ** 2,
        0.0,
    )
    direction_vector = ufl.as_vector(
        (direction_x_constant, direction_y_constant)
    )
    virtual_extension = (
        virtual_activation_constant
        * cutoff
        * direction_vector
        / virtual_norm_constant
    )

    configurational_form_R = fem.form(
        THICKNESS
        * (
            -ufl.inner(energy_momentum_R, ufl.grad(virtual_extension))
            + ufl.dot(eigenstrain_source, virtual_extension)
        )
        * dx_measure
    )
    configurational_form_F = fem.form(
        THICKNESS
        * (-ufl.inner(energy_momentum_F, ufl.grad(virtual_extension)))
        * dx_measure
    )
    interaction_density_expression = THICKNESS * (
        -ufl.inner(
            energy_momentum_R - energy_momentum_F,
            ufl.grad(virtual_extension),
        )
        + ufl.dot(eigenstrain_source, virtual_extension)
    )

    gamma_expression = crack_density(phi)
    normalization_denominator_1_form = fem.form(
        cutoff * gamma_expression * dx_measure
    )
    normalization_denominator_2_form = fem.form(
        cutoff * cutoff * gamma_expression * dx_measure
    )
    normalization_numerator_form = fem.form(
        cutoff
        * gamma_expression
        * ufl.dot(virtual_extension, direction_vector)
        * dx_measure
    )

    def evaluate_configurational_force(
        tip_data=None,
        direction_override=None,
    ):
        if tip_data is None:
            tip_data = estimate_crack_tip_and_direction(phi)

        tip_x, tip_y, tangent_x, tangent_y, tip_distance = tip_data
        tip_x_constant.value = PETSc.ScalarType(float(tip_x))
        tip_y_constant.value = PETSc.ScalarType(float(tip_y))

        if not configurational_diagnostic_is_active(tip_data):
            virtual_activation_constant.value = PETSc.ScalarType(0.0)
            virtual_norm_constant.value = PETSc.ScalarType(1.0)
            direction = normalized_vector(
                (tangent_x, tangent_y),
                NOMINAL_DIRECTION,
            )
            direction_x_constant.value = PETSc.ScalarType(float(direction[0]))
            direction_y_constant.value = PETSc.ScalarType(float(direction[1]))
            return {
                "tip_x": float(tip_x),
                "tip_y": float(tip_y),
                "tip_distance": float(tip_distance),
                "direction_x": float(direction[0]),
                "direction_y": float(direction[1]),
                "G_R": float("nan"),
                "G_F": float("nan"),
                "I_res": float("nan"),
                "S_l": float("nan"),
                "virtual_normalization": float("nan"),
                "configurational_active": False,
            }

        virtual_activation_constant.value = PETSc.ScalarType(1.0)

        if direction_override is None:
            direction = normalized_vector(
                (tangent_x, tangent_y),
                NOMINAL_DIRECTION,
            )
        else:
            direction = normalized_vector(
                direction_override,
                NOMINAL_DIRECTION,
            )

        direction_x_constant.value = PETSc.ScalarType(float(direction[0]))
        direction_y_constant.value = PETSc.ScalarType(float(direction[1]))

        denominator_1 = assemble_scalar_global(
            normalization_denominator_1_form
        )
        denominator_2 = assemble_scalar_global(
            normalization_denominator_2_form
        )

        if denominator_1 <= 1.0e-16 or denominator_2 <= 1.0e-16:
            return {
                "tip_x": float(tip_x),
                "tip_y": float(tip_y),
                "tip_distance": float(tip_distance),
                "direction_x": float(direction[0]),
                "direction_y": float(direction[1]),
                "G_R": float("nan"),
                "G_F": float("nan"),
                "I_res": float("nan"),
                "S_l": float("nan"),
                "virtual_normalization": float("nan"),
                "configurational_active": False,
            }

        normalization = denominator_2 / denominator_1
        virtual_norm_constant.value = PETSc.ScalarType(normalization)

        G_R = assemble_scalar_global(configurational_form_R)
        G_F = assemble_scalar_global(configurational_form_F)
        interaction = G_R - G_F
        epsilon_force = 1.0e-12 * max(
            1.0,
            abs(G_R),
            abs(G_F),
            abs(interaction),
        )
        shielding_index = interaction / (
            abs(G_F) + abs(interaction) + epsilon_force
        )

        normalization_check = (
            assemble_scalar_global(normalization_numerator_form)
            / denominator_1
        )

        return {
            "tip_x": float(tip_x),
            "tip_y": float(tip_y),
            "tip_distance": float(tip_distance),
            "direction_x": float(direction[0]),
            "direction_y": float(direction[1]),
            "G_R": G_R,
            "G_F": G_F,
            "I_res": interaction,
            "S_l": shielding_index,
            "virtual_normalization": normalization_check,
            "configurational_active": True,
        }

    #===============================================================;
    # Residual-controlled accelerated staggered phase-field solver ;
    #===============================================================;
    #
    # Current mode:
    #   AA    -> Anderson acceleration
    #   RELAX -> over-relaxed staggered iteration
    #
    # A residual increase triggers AA -> RELAX.
    # Monotone residual decay triggers RELAX -> AA restart.
    #
    # The Miehe history field is the irreversibility mechanism.
    # No extra pointwise max(phi,phi_previous) projection is added.
    #===============================================================;

    mechanical_snes = mechanical_problem.solver
    mechanical_snes.setErrorIfNotConverged(False)
    mechanical_snes.setTolerances(
        max_it=MAX_NEWTON_ITERATIONS
    )

    inner_newton_context = {
        "reference": None,
    }

    def storvik_newton_convergence(
        snes,
        iteration,
        norms,
    ):
        _, _, fnorm = norms

        fnorm = float(fnorm)
        reference = inner_newton_context["reference"]

        if not math.isfinite(fnorm):
            return PETSc.SNES.ConvergedReason.DIVERGED_FNORM_NAN

        if (
            reference is None
            or reference <= ZERO_DENOMINATOR_TOL
        ):
            if fnorm <= TOL_RES_ABS:
                return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS

        else:
            if fnorm / reference <= TOL_INNER:
                return PETSc.SNES.ConvergedReason.CONVERGED_FNORM_RELATIVE

        if iteration >= MAX_NEWTON_ITERATIONS:
            return PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT

        return PETSc.SNES.ConvergedReason.ITERATING

    mechanical_snes.setConvergenceTest(
        storvik_newton_convergence
    )

    #---------------------------;
    # L2 metrics                ;
    #---------------------------;

    u_metric = fem.Function(
        W,
        name="u_metric",
    )

    phi_metric = fem.Function(
        V,
        name="phi_metric",
    )

    u_metric_form = fem.form(
        ufl.inner(u_metric, u_metric)
        * dx_measure
    )

    phi_metric_form = fem.form(
        phi_metric
        * phi_metric
        * dx_measure
    )

    def u_l2_array(array):
        u_metric.x.array[:] = array
        u_metric.x.scatter_forward()

        return math.sqrt(
            max(
                0.0,
                assemble_scalar_global(
                    u_metric_form
                ),
            )
        )

    def phi_l2_array(array):
        phi_metric.x.array[:] = array
        phi_metric.x.scatter_forward()

        return math.sqrt(
            max(
                0.0,
                assemble_scalar_global(
                    phi_metric_form
                ),
            )
        )

    #---------------------------;
    # State operations          ;
    #---------------------------;

    def enforce_displacement_bcs(
        load_value,
    ):
        applied_displacement.value = PETSc.ScalarType(
            -float(load_value)
        )

        u_external.x.array[
            support_y_dofs
        ] = 0.0

        u_external.x.array[
            left_pin_x_dofs
        ] = 0.0

        u_external.x.array[
            loading_y_dofs
        ] = -float(load_value)

        u_external.x.scatter_forward()

    def set_staggered_state(
        state,
        load_value,
    ):
        n_u = u_external.x.array.size

        u_external.x.array[:] = state[:n_u]
        u_external.x.scatter_forward()

        phi.x.array[:] = state[n_u:]
        phi.x.scatter_forward()

        enforce_displacement_bcs(
            load_value
        )

        apply_phase_dirichlet_bcs(
            phi
        )

    def update_history(
        history_lower,
    ):
        local_project(
            psi_plus_R,
            Q0,
            history_trial,
        )

        history_work.x.array[:] = np.maximum(
            history_lower.x.array,
            history_trial.x.array,
        )

        history_work.x.scatter_forward()

    #---------------------------;
    # Mechanical solve          ;
    #---------------------------;

    def mechanical_residual_norm():
        fem.petsc.assign(
            u_external,
            mechanical_problem.x,
        )

        mechanical_snes.computeFunction(
            mechanical_problem.x,
            mechanical_problem.b,
        )

        return float(
            mechanical_problem.b.norm()
        )

    def solve_mechanics(
        load_value,
        equation25_reference,
    ):
        enforce_displacement_bcs(
            load_value
        )

        initial_residual = (
            mechanical_residual_norm()
        )

        if (
            equation25_reference is None
            or equation25_reference
            <= ZERO_DENOMINATOR_TOL
        ):
            inner_reference = (
                initial_residual
            )
        else:
            inner_reference = (
                equation25_reference
            )

        inner_newton_context[
            "reference"
        ] = inner_reference

        if initial_residual <= TOL_RES_ABS:
            return 0, initial_residual

        fem.petsc.assign(
            u_external,
            mechanical_problem.x,
        )

        mechanical_problem.solve()
        u_external.x.scatter_forward()

        enforce_displacement_bcs(
            load_value
        )

        reason = int(
            mechanical_snes.getConvergedReason()
        )

        newton_iterations = int(
            mechanical_snes.getIterationNumber()
        )

        if reason < 0:
            raise RuntimeError(
                "Mechanical Newton failure: "
                f"reason={reason}, "
                f"iterations={newton_iterations}"
            )

        final_residual = (
            mechanical_residual_norm()
        )

        return (
            newton_iterations,
            final_residual,
        )

    def solve_phase():
        phase_problem.solve()
        phase_candidate.x.scatter_forward()

    #---------------------------;
    # Standard staggered map   ;
    #---------------------------;

    def staggered_map(
        load_value,
        history_lower,
        equation25_reference,
        capture_reference,
    ):
        x_old = pack_state(
            u_external,
            phi,
        )

        solve_mechanics(
            load_value,
            equation25_reference,
        )

        equation23_reference = None

        if capture_reference:
            equation23_reference = (
                mechanical_residual_norm()
            )

        update_history(
            history_lower
        )

        solve_phase()

        assign_function(
            phi,
            phase_candidate,
        )

        apply_phase_dirichlet_bcs(
            phi
        )

        Sx = pack_state(
            u_external,
            phi,
        )

        delta_S = Sx - x_old

        return (
            x_old,
            Sx,
            delta_S,
            equation23_reference,
        )

    #---------------------------;
    # Anderson acceleration    ;
    #---------------------------;

    def do_anderson(
        load_value,
        history_lower,
        equation25_reference,
        S_history,
        delta_history,
        first_iteration,
    ):
        (
            x_old,
            Sx,
            delta_S,
            equation23_reference,
        ) = staggered_map(
            load_value,
            history_lower,
            equation25_reference,
            capture_reference=first_iteration,
        )

        S_history.append(
            Sx.copy()
        )

        delta_history.append(
            delta_S.copy()
        )

        maximum_store = (
            ANDERSON_DEPTH + 1
        )

        if len(S_history) > maximum_store:
            S_history.pop(0)
            delta_history.pop(0)

        m_i = min(
            ANDERSON_DEPTH,
            len(S_history) - 1,
        )

        S_use = S_history[
            -(m_i + 1):
        ]

        delta_use = delta_history[
            -(m_i + 1):
        ]

        alpha = anderson_coefficients(
            delta_use
        )

        x_new = np.zeros_like(
            S_use[-1]
        )

        for coefficient, state in zip(
            alpha,
            S_use,
        ):
            x_new += (
                coefficient
                * state
            )

        set_staggered_state(
            x_new,
            load_value,
        )

        return (
            x_old,
            equation23_reference,
            m_i,
        )

    #---------------------------;
    # Over-relaxation          ;
    #---------------------------;

    def do_relaxation(
        load_value,
        history_lower,
        equation25_reference,
    ):
        x_old = pack_state(
            u_external,
            phi,
        )

        u_old = (
            u_external.x.array.copy()
        )

        phi_old = (
            phi.x.array.copy()
        )

        solve_mechanics(
            load_value,
            equation25_reference,
        )

        u_hat = (
            u_external.x.array.copy()
        )

        u_external.x.array[:] = (
            u_old
            + OVER_RELAXATION
            * (u_hat - u_old)
        )

        enforce_displacement_bcs(
            load_value
        )

        update_history(
            history_lower
        )

        solve_phase()

        phi_hat = (
            phase_candidate.x.array.copy()
        )

        phi.x.array[:] = (
            phi_old
            + OVER_RELAXATION
            * (phi_hat - phi_old)
        )

        phi.x.scatter_forward()

        apply_phase_dirichlet_bcs(
            phi
        )

        return x_old

    #---------------------------;
    # Convergence measures     ;
    #---------------------------;

    def convergence_values(
        x_old,
        residual,
        residual_reference,
        u1_norm,
        phi0_norm,
    ):
        n_u = (
            u_external.x.array.size
        )

        delta_u = (
            u_external.x.array
            - x_old[:n_u]
        )

        delta_phi = (
            phi.x.array
            - x_old[n_u:]
        )

        delta_u_norm = (
            u_l2_array(
                delta_u
            )
        )

        delta_phi_norm = (
            phi_l2_array(
                delta_phi
            )
        )

        residual_absolute = (
            residual
        )

        increment_absolute = (
            delta_u_norm
            + delta_phi_norm
        )

        absolute_pair = (
            residual_absolute
            <= TOL_RES_ABS
            and increment_absolute
            <= TOL_INC_ABS
        )

        equation23_available = (
            residual_reference
            is not None
            and residual_reference
            > ZERO_DENOMINATOR_TOL
        )

        equation24_available = (
            u1_norm is not None
            and u1_norm
            > ZERO_DENOMINATOR_TOL
            and phi0_norm
            > ZERO_DENOMINATOR_TOL
        )

        if equation23_available:
            residual_relative = (
                residual_absolute
                / residual_reference
            )
        else:
            residual_relative = (
                math.inf
            )

        if equation24_available:
            increment_relative = (
                delta_u_norm / u1_norm
                + delta_phi_norm / phi0_norm
            )
        else:
            increment_relative = (
                math.inf
            )

        relative_pair = (
            equation23_available
            and equation24_available
            and residual_relative
            <= TOL_RES_REL
            and increment_relative
            <= TOL_INC_REL
        )

        return {
            "converged": (
                absolute_pair
                or relative_pair
            ),
            "residual_abs": (
                residual_absolute
            ),
            "residual_rel": (
                residual_relative
            ),
            "increment_abs": (
                increment_absolute
            ),
            "increment_rel": (
                increment_relative
            ),
            "absolute_pair": (
                absolute_pair
            ),
            "relative_pair": (
                relative_pair
            ),
            "eq24_available": (
                equation24_available
            ),
        }

    #---------------------------;
    # Combined algorithm       ;
    #---------------------------;

    def solve_accelerated_staggered_step(
        load_value,
        history_lower,
    ):
        enforce_displacement_bcs(
            load_value
        )

        assign_function(
            history_work,
            history_lower,
        )

        phi0_norm = (
            phi_l2_array(
                phi.x.array.copy()
            )
        )

        relaxing = False

        S_history = []
        delta_history = []
        residual_history = []

        equation23_reference = None
        equation25_reference = None
        u1_norm = None

        aa_to_relax = 0
        relax_to_aa = 0

        report = {
            "converged": False,
            "iterations": 0,
            "mode": "AA",
            "residual_abs": math.inf,
            "residual_rel": math.inf,
            "increment_abs": math.inf,
            "increment_rel": math.inf,
            "absolute_pair": False,
            "relative_pair": False,
            "eq24_available": False,
            "AA_to_RELAX": 0,
            "RELAX_to_AA": 0,
            "status": "NOT STARTED",
        }

        for iteration in range(
            1,
            MAX_STAGGERED_ITERATIONS + 1,
        ):
            mode = (
                "RELAX"
                if relaxing
                else "AA"
            )

            try:
                if not relaxing:
                    (
                        x_old,
                        new_reference,
                        _,
                    ) = do_anderson(
                        load_value,
                        history_lower,
                        equation25_reference,
                        S_history,
                        delta_history,
                        first_iteration=(
                            iteration == 1
                        ),
                    )

                    if iteration == 1:
                        equation23_reference = (
                            new_reference
                        )

                        equation25_reference = (
                            new_reference
                        )

                        u1_norm = (
                            u_l2_array(
                                u_external.x.array.copy()
                            )
                        )

                else:
                    x_old = (
                        do_relaxation(
                            load_value,
                            history_lower,
                            equation25_reference,
                        )
                    )

            except (
                RuntimeError,
                PETSc.Error,
            ) as error:
                report.update(
                    {
                        "iterations": (
                            iteration
                        ),
                        "mode": mode,
                        "AA_to_RELAX": (
                            aa_to_relax
                        ),
                        "RELAX_to_AA": (
                            relax_to_aa
                        ),
                        "status": (
                            "SUBPROBLEM FAILURE: "
                            f"{error}"
                        ),
                    }
                )

                return report

            current_residual = (
                mechanical_residual_norm()
            )

            residual_history.append(
                current_residual
            )

            values = (
                convergence_values(
                    x_old,
                    current_residual,
                    equation23_reference,
                    u1_norm,
                    phi0_norm,
                )
            )

            report.update(
                values
            )

            report.update(
                {
                    "iterations": (
                        iteration
                    ),
                    "mode": mode,
                    "AA_to_RELAX": (
                        aa_to_relax
                    ),
                    "RELAX_to_AA": (
                        relax_to_aa
                    ),
                    "status": (
                        "ITERATING"
                    ),
                }
            )

            if values["converged"]:
                update_history(
                    history_lower
                )

                report["converged"] = True
                report["status"] = "OK"

                return report

            #----------------------------------;
            # Select mode for next iteration  ;
            #----------------------------------;

            if not relaxing:
                if (
                    len(residual_history) >= 2
                    and residual_history[-1]
                    > residual_history[-2]
                ):
                    relaxing = True
                    aa_to_relax += 1

                    S_history.clear()
                    delta_history.clear()

            else:
                number_required = (
                    N_RELAX_TO_ANDERSON
                    + 2
                )

                restart_ready = False

                if (
                    len(residual_history)
                    >= number_required
                ):
                    tail = (
                        residual_history[
                            -number_required:
                        ]
                    )

                    restart_ready = all(
                        tail[k]
                        <= tail[k - 1]
                        for k in range(
                            1,
                            len(tail),
                        )
                    )

                if restart_ready:
                    relaxing = False
                    relax_to_aa += 1

                    S_history.clear()
                    delta_history.clear()

        update_history(
            history_lower
        )

        report["iterations"] = (
            MAX_STAGGERED_ITERATIONS
        )

        report["AA_to_RELAX"] = (
            aa_to_relax
        )

        report["RELAX_to_AA"] = (
            relax_to_aa
        )

        report["status"] = (
            "MAX ITERATIONS"
        )

        return report

    #--------------;
    # Output files ;
    #--------------;

    phase_file = FieldWriter(os.path.join(case_directory, "phi.pvd"))
    displacement_file = FieldWriter(os.path.join(case_directory, "u_total.pvd"))
    stress_files = {
        "xx": FieldWriter(os.path.join(case_directory, "sigma_xx.pvd")),
        "yy": FieldWriter(os.path.join(case_directory, "sigma_yy.pvd")),
        "xy": FieldWriter(os.path.join(case_directory, "sigma_xy.pvd")),
    }
    interaction_file = FieldWriter(
        os.path.join(case_directory, "interaction_density.pvd")
    )
    virtual_file = FieldWriter(
        os.path.join(case_directory, "virtual_extension.pvd")
    )
    residual_stress_files = {
        "xx": FieldWriter(os.path.join(case_directory, "residual_sigma_xx.pvd")),
        "yy": FieldWriter(os.path.join(case_directory, "residual_sigma_yy.pvd")),
        "xy": FieldWriter(os.path.join(case_directory, "residual_sigma_xy.pvd")),
    }
    eigenstrain_files = {
        "xx": FieldWriter(os.path.join(case_directory, "eigenstrain_xx.pvd")),
        "yy": FieldWriter(os.path.join(case_directory, "eigenstrain_yy.pvd")),
        "xy": FieldWriter(os.path.join(case_directory, "eigenstrain_xy.pvd")),
    }
    inclusion_profile_file = FieldWriter(
        os.path.join(case_directory, "inclusion_profile.pvd")
    )

    residual_components = {
        "xx": residual_stress[0, 0],
        "yy": residual_stress[1, 1],
        "xy": residual_stress[0, 1],
    }
    for component, expression in residual_components.items():
        field = local_project(expression, Q0)
        field.name = f"T_r_{component}"
        residual_stress_files[component].write(field, 0.0)

    eigenstrain_components = {
        "xx": eigenstrain[0, 0],
        "yy": eigenstrain[1, 1],
        "xy": eigenstrain[0, 1],
    }
    for component, expression in eigenstrain_components.items():
        field = local_project(expression, Q0)
        field.name = f"E_r_{component}"
        eigenstrain_files[component].write(field, 0.0)

    inclusion_profile_output = local_project(inclusion_profile, Q0)
    inclusion_profile_output.name = "q_I"
    inclusion_profile_file.write(inclusion_profile_output, 0.0)

    history_csv_path = os.path.join(case_directory, "history.csv")
    csv_fieldnames = [
        "case",
        "step",
        "displacement",
        "reaction_force",
        "reaction_force_signed",
        "support_left_y",
        "support_right_y",
        "vertical_force_balance",
        "crack_extension",
        "gamma_integral",
        "tip_x",
        "tip_y",
        "tip_distance",
        "direction_x",
        "direction_y",
        "G_R",
        "G_F",
        "I_res",
        "S_l",
        "virtual_normalization",
        "configurational_active",
        "max_phi",
        "max_phi_support_load",
        "staggered_iterations",
        "accepted_increment",
        "solver_mode",
        "residual_abs",
        "residual_rel",
        "increment_abs",
        "increment_rel",
        "AA_to_RELAX",
        "RELAX_to_AA",
        "solver_status",
    ]

    directional_csv_path = os.path.join(
        case_directory,
        "directional_history.csv",
    )
    directional_fieldnames = [
        "case",
        "step",
        "displacement",
        "tip_x",
        "tip_y",
        "base_direction_x",
        "base_direction_y",
        "angle_offset_deg",
        "direction_x",
        "direction_y",
        "G_R",
        "G_F",
        "I_res",
        "S_l",
    ]

    if rank == 0:
        csv_stream = open(history_csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(csv_stream, fieldnames=csv_fieldnames)
        csv_writer.writeheader()

        directional_stream = open(
            directional_csv_path,
            "w",
            newline="",
            encoding="utf-8",
        )
        directional_writer = csv.DictWriter(
            directional_stream,
            fieldnames=directional_fieldnames,
        )
        directional_writer.writeheader()
    else:
        csv_stream = None
        csv_writer = None
        directional_stream = None
        directional_writer = None

    #----------------------------------------------;
    # Zero-load relaxation of the uncracked state ;
    #----------------------------------------------;

    phi_lower = fem.Function(V)
    assign_function(phi_lower, PHI_INITIAL)
    history_lower = fem.Function(Q0)
    assign_function(history_lower, history_committed)

    zero_solver = solve_accelerated_staggered_step(
        0.0,
        history_lower,
    )

    zero_load_converged = zero_solver["converged"]
    zero_iterations = zero_solver["iterations"]

    if not zero_load_converged:
        raise RuntimeError(
            f"Zero-load relaxation failed for case {case_name}. "
            f"status={zero_solver['status']}, "
            f"mode={zero_solver['mode']}, "
            f"Rabs={zero_solver['residual_abs']:.3e}, "
            f"Rrel={zero_solver['residual_rel']:.3e}"
        )

    assign_function(history_committed, history_work)
    apply_phase_dirichlet_bcs(phi)

    gamma_form = fem.form(crack_density(phi) * dx_measure)
    gamma_initial = assemble_scalar_global(gamma_form)
    phi_after_relaxation = phi.x.array.copy()
    initial_values = PHI_INITIAL.x.array
    zero_load_damage_increment = float(
        np.max(phi_after_relaxation - initial_values)
    )

    if zero_load_damage_increment > ZERO_LOAD_DAMAGE_LIMIT:
        raise RuntimeError(
            "Residual-only damage exceeded the accepted limit: "
            f"max delta phi={zero_load_damage_increment:.3e}, "
            f"limit={ZERO_LOAD_DAMAGE_LIMIT:.3e}"
        )

    #-----------------------------------------;
    # Helpers for output and directional maps ;
    #-----------------------------------------;

    u_total_output = fem.Function(W, name="u_total")
    sigma_outputs = {
        "xx": fem.Function(Q0, name="sigma_xx"),
        "yy": fem.Function(Q0, name="sigma_yy"),
        "xy": fem.Function(Q0, name="sigma_xy"),
    }
    interaction_output = fem.Function(Q0, name="i_res")
    virtual_output = fem.Function(W, name="V")
    virtual_expression = fem.Expression(
        virtual_extension, W.element.interpolation_points
    )

    def save_field_state(load_value):
        base_tip_data = estimate_crack_tip_and_direction(phi)
        base_diagnostic = evaluate_configurational_force(base_tip_data)

        assign_vector_sum(u_total_output, u_residual, u_external)
        stress_expressions = {
            "xx": stress_R[0, 0],
            "yy": stress_R[1, 1],
            "xy": stress_R[0, 1],
        }
        for component, expression in stress_expressions.items():
            local_project(expression, Q0, sigma_outputs[component])
            sigma_outputs[component].name = f"T_{component}"

        local_project(
            interaction_density_expression,
            Q0,
            interaction_output,
        )
        virtual_output.interpolate(virtual_expression)
        virtual_output.x.scatter_forward()

        phi.name = "phi"
        interaction_output.name = "i_res"

        phase_file.write(phi, load_value)
        displacement_file.write(u_total_output, load_value)
        for component, field in sigma_outputs.items():
            stress_files[component].write(field, load_value)
        interaction_file.write(interaction_output, load_value)
        virtual_file.write(virtual_output, load_value)

        return base_diagnostic

    def write_directional_map(step, load_value, base_tip_data):
        if (
            not ENABLE_DIRECTIONAL_DIAGNOSTICS
            or rank != 0
            or not configurational_diagnostic_is_active(base_tip_data)
        ):
            return

        _, _, base_dx, base_dy, _ = base_tip_data
        base_angle = math.atan2(base_dy, base_dx)

        for angle_offset_deg in DIRECTIONAL_ANGLE_OFFSETS_DEG:
            angle = base_angle + math.radians(float(angle_offset_deg))
            trial_direction = (math.cos(angle), math.sin(angle))
            directional = evaluate_configurational_force(
                base_tip_data,
                direction_override=trial_direction,
            )

            directional_writer.writerow(
                {
                    "case": case_name,
                    "step": step,
                    "displacement": load_value,
                    "tip_x": directional["tip_x"],
                    "tip_y": directional["tip_y"],
                    "base_direction_x": base_dx,
                    "base_direction_y": base_dy,
                    "angle_offset_deg": float(angle_offset_deg),
                    "direction_x": directional["direction_x"],
                    "direction_y": directional["direction_y"],
                    "G_R": directional["G_R"],
                    "G_F": directional["G_F"],
                    "I_res": directional["I_res"],
                    "S_l": directional["S_l"],
                }
            )

        directional_stream.flush()
        evaluate_configurational_force(base_tip_data)

    mechanics_reaction_form = fem.form(mechanical_residual)

    def raw_discrete_reactions():
        residual_vector = fem.petsc.assemble_vector(mechanics_reaction_form)
        residual_vector.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )
        residual_values = residual_vector.array_r
        top_signed = THICKNESS * float(np.sum(residual_values[loading_y_dofs]))
        left_signed = THICKNESS * float(np.sum(residual_values[support_left_y_dofs]))
        right_signed = THICKNESS * float(np.sum(residual_values[support_right_y_dofs]))
        residual_vector.destroy()
        return top_signed, left_signed, right_signed

    (
        top_force_at_zero_load,
        left_force_at_zero_load,
        right_force_at_zero_load,
    ) = raw_discrete_reactions()

    def reaction_force_values():
        top_raw, left_raw, right_raw = raw_discrete_reactions()
        top_signed = top_raw - top_force_at_zero_load
        left_signed = left_raw - left_force_at_zero_load
        right_signed = right_raw - right_force_at_zero_load
        applied_load = -top_signed
        vertical_balance = top_signed + left_signed + right_signed
        return (
            top_signed, applied_load, left_signed, right_signed, vertical_balance
        )

    #---------------------------;
    # Write the zero-load state ;
    #---------------------------;

    tip_data = estimate_crack_tip_and_direction(phi)
    diagnostic = evaluate_configurational_force(tip_data)
    (
        reaction_signed,
        reaction_force,
        support_left_y,
        support_right_y,
        vertical_force_balance,
    ) = reaction_force_values()
    gamma_current = assemble_scalar_global(gamma_form)
    crack_extension = max(0.0, gamma_current - gamma_initial)

    if rank == 0:
        csv_writer.writerow(
            {
                "case": case_name,
                "step": 0,
                "displacement": 0.0,
                "reaction_force": reaction_force,
                "reaction_force_signed": reaction_signed,
                "support_left_y": support_left_y,
                "support_right_y": support_right_y,
                "vertical_force_balance": vertical_force_balance,
                "crack_extension": crack_extension,
                "gamma_integral": gamma_current,
                "tip_x": diagnostic["tip_x"],
                "tip_y": diagnostic["tip_y"],
                "tip_distance": diagnostic["tip_distance"],
                "direction_x": diagnostic["direction_x"],
                "direction_y": diagnostic["direction_y"],
                "G_R": diagnostic["G_R"],
                "G_F": diagnostic["G_F"],
                "I_res": diagnostic["I_res"],
                "S_l": diagnostic["S_l"],
                "virtual_normalization": diagnostic["virtual_normalization"],
                "configurational_active": diagnostic.get(
                    "configurational_active",
                    False,
                ),
                "max_phi": float(np.max(phi.x.array)),
                "max_phi_support_load": float(
                    np.max(phi.x.array[BOUNDARY_MONITOR_DOFS])
                ),
                "staggered_iterations": zero_iterations,
                "accepted_increment": 0.0,
                "solver_mode": zero_solver["mode"],
                "residual_abs": zero_solver["residual_abs"],
                "residual_rel": zero_solver["residual_rel"],
                "increment_abs": zero_solver["increment_abs"],
                "increment_rel": zero_solver["increment_rel"],
                "AA_to_RELAX": zero_solver["AA_to_RELAX"],
                "RELAX_to_AA": zero_solver["RELAX_to_AA"],
                "solver_status": zero_solver["status"],
            }
        )
        csv_stream.flush()

    save_field_state(0.0)
    write_directional_map(0, 0.0, tip_data)

    accepted_displacement = 0.0
    displacement_increment_value = DU_INITIAL
    accepted_step = 0

    peak_reaction = reaction_force
    minimum_support_reaction = min(support_left_y, support_right_y)
    maximum_vertical_force_imbalance = abs(vertical_force_balance)
    maximum_boundary_phi = float(
        np.max(phi.x.array[BOUNDARY_MONITOR_DOFS])
    )
    initiation_displacement = None
    shielding_at_initiation = None
    initiation_direction = None
    first_configurational_displacement = None
    first_configurational_S_l = None

    configurational_was_active = bool(
        diagnostic.get("configurational_active", False)
    )

    final_diagnostic = diagnostic
    last_valid_diagnostic = (
        diagnostic
        if diagnostic.get("configurational_active", False)
        and math.isfinite(diagnostic["S_l"])
        else None
    )

    while accepted_displacement < U_MAX - 1.0e-15:

        #---------------------------------;
        # Adaptive displacement increment ;
        #---------------------------------;

        target_displacement = min(
            accepted_displacement + displacement_increment_value,
            U_MAX,
        )

        #---------------------------------;
        # Backup the last converged state ;
        #---------------------------------;

        u_backup = u_external.x.array.copy()
        phi_backup = phi.x.array.copy()
        history_backup = history_committed.x.array.copy()

        assign_function(phi_lower, phi)
        assign_function(history_lower, history_committed)

        #------------------------------------------------------------;
        # Solve the staggered problem at the prescribed displacement ;
        #------------------------------------------------------------;

        solver_info = solve_accelerated_staggered_step(
            target_displacement,
            history_lower,
        )

        converged = solver_info["converged"]
        iterations = solver_info["iterations"]


        if not converged:

            #----------------------------------;
            # Restore last converged solution ;
            #----------------------------------;

            u_external.x.array[:] = u_backup
            u_external.x.scatter_forward()

            phi.x.array[:] = phi_backup
            phi.x.scatter_forward()

            history_committed.x.array[:] = history_backup
            history_committed.x.scatter_forward()

            assign_function( history_work, history_committed,)

            assign_function( phase_candidate, phi,)

            #-- Restore the nonlinear-solver starting vector --;

            fem.petsc.assign( u_external, mechanical_problem.x, )

            enforce_displacement_bcs(
                accepted_displacement
            )

            #------------------------;
            # Reject and reduce step ;
            #------------------------;

            displacement_increment_value *= 0.5

            if rank == 0:
                print(
                    f"Rejected U = {target_displacement:.8e} mm; "
                    f"new increment = "
                    f"{displacement_increment_value:.8e} mm"
                )

            if displacement_increment_value < DU_MIN:

                if rank == 0:
                    print(
                        "Minimum displacement increment reached; "
                        "terminating this case"
                    )

                break

            continue

        accepted_step += 1

        accepted_increment = (
            target_displacement
            - accepted_displacement
        )

        accepted_displacement = target_displacement
        assign_function(history_committed, history_work)

        #-----------------------------------;
        # Reaction force and crack measures ;
        #-----------------------------------;

        (
            reaction_signed,
            reaction_force,
            support_left_y,
            support_right_y,
            vertical_force_balance,
        ) = reaction_force_values()
        peak_reaction = max(
            peak_reaction,
            reaction_force,
        )
        minimum_support_reaction = min(
            minimum_support_reaction, support_left_y, support_right_y
        )
        maximum_vertical_force_imbalance = max(
            maximum_vertical_force_imbalance, abs(vertical_force_balance)
        )

        gamma_current = assemble_scalar_global(gamma_form)
        crack_extension = max(
            0.0,
            gamma_current - gamma_initial,
        )

        tip_data = estimate_crack_tip_and_direction(phi)
        diagnostic = evaluate_configurational_force(tip_data)
        final_diagnostic = diagnostic
        if (
            diagnostic.get("configurational_active", False)
            and math.isfinite(diagnostic["S_l"])
        ):
            last_valid_diagnostic = diagnostic
        max_phi = float(np.max(phi.x.array))
        max_phi_support_load = float(
            np.max(phi.x.array[BOUNDARY_MONITOR_DOFS])
        )
        maximum_boundary_phi = max(
            maximum_boundary_phi, max_phi_support_load
        )

        #---------------------------------------;
        # Configurational diagnostic activation ;
        #---------------------------------------;

        configurational_active = bool(
            diagnostic.get(
                "configurational_active",
                False,
            )
        )

        just_configurationally_activated = (
            configurational_active
            and not configurational_was_active
        )

        if (
            configurational_active
            and first_configurational_displacement is None
        ):
            first_configurational_displacement = accepted_displacement
            first_configurational_S_l = diagnostic["S_l"]

        #------------------;
        # Crack initiation ;
        #------------------;

        just_initiated = False

        if (
            initiation_displacement is None
            and diagnostic["tip_distance"] >= CRACK_EXTENSION_INITIATION
        ):
            initiation_displacement = accepted_displacement
            shielding_at_initiation = (
                diagnostic["S_l"]
                if configurational_active
                else None
            )
            initiation_direction = (
                (
                    diagnostic["direction_x"],
                    diagnostic["direction_y"],
                )
                if configurational_active
                else None
            )
            just_initiated = True

        #---------------;
        # Write history ;
        #---------------;

        if rank == 0:
            csv_writer.writerow(
                {
                    "case": case_name,
                    "step": accepted_step,
                    "displacement": accepted_displacement,
                    "reaction_force": reaction_force,
                    "reaction_force_signed": reaction_signed,
                    "support_left_y": support_left_y,
                    "support_right_y": support_right_y,
                    "vertical_force_balance": vertical_force_balance,
                    "crack_extension": crack_extension,
                    "gamma_integral": gamma_current,
                    "tip_x": diagnostic["tip_x"],
                    "tip_y": diagnostic["tip_y"],
                    "tip_distance": diagnostic["tip_distance"],
                    "direction_x": diagnostic["direction_x"],
                    "direction_y": diagnostic["direction_y"],
                    "G_R": diagnostic["G_R"],
                    "G_F": diagnostic["G_F"],
                    "I_res": diagnostic["I_res"],
                    "S_l": diagnostic["S_l"],
                    "virtual_normalization": diagnostic[
                        "virtual_normalization"
                    ],
                    "configurational_active": diagnostic.get(
                        "configurational_active",
                        False,
                    ),
                    "max_phi": max_phi,
                    "max_phi_support_load": max_phi_support_load,
                    "staggered_iterations": iterations,
                    "accepted_increment": accepted_increment,
                    "solver_mode": solver_info["mode"],
                    "residual_abs": solver_info["residual_abs"],
                    "residual_rel": solver_info["residual_rel"],
                    "increment_abs": solver_info["increment_abs"],
                    "increment_rel": solver_info["increment_rel"],
                    "AA_to_RELAX": solver_info["AA_to_RELAX"],
                    "RELAX_to_AA": solver_info["RELAX_to_AA"],
                    "solver_status": solver_info["status"],
                }
            )
            csv_stream.flush()

            print(
                f"step={accepted_step:04d}  "
                f"U={accepted_displacement:.6f} mm  "
                f"dU={accepted_increment:.6f} mm  "
                f"F={1.0e-3 * reaction_force:.6f} kN  "
                f"da_l={crack_extension:.5f} mm  "
                f"S_l={diagnostic['S_l']:+.5e}  "
                f"tip=({diagnostic['tip_x']:+.4f}, "
                f"{diagnostic['tip_y']:+.4f}) mm  "
                f"d=({diagnostic['direction_x']:+.3f}, "
                f"{diagnostic['direction_y']:+.3f})  "
                f"iters={iterations:03d}  "
                f"mode={solver_info['mode']}  "
                f"Rrel={solver_info['residual_rel']:.2e}  "
                f"Irel={solver_info['increment_rel']:.2e}"
            )

        if (
            ENABLE_DIRECTIONAL_DIAGNOSTICS
            and (
                just_initiated
                or just_configurationally_activated
                or accepted_step % DIRECTIONAL_OUTPUT_EVERY == 0
            )
        ):
            write_directional_map(
                accepted_step, accepted_displacement, tip_data
            )

        if accepted_step % FIELD_OUTPUT_EVERY == 0:
            save_field_state(accepted_displacement)

        local_phi_change = float(
            np.max(np.maximum(phi.x.array - phi_lower.x.array, 0.0))
        )
        phi_change = comm.allreduce(local_phi_change, op=MPI.MAX)

        if iterations <= 5 and phi_change < 0.01:
            displacement_increment_value = min(
                1.20 * displacement_increment_value, DU_MAX
            )
        elif iterations >= 15 or phi_change > 0.03:
            displacement_increment_value = max(
                0.60 * displacement_increment_value, DU_MIN
            )

        configurational_was_active = configurational_active

        if (
            diagnostic["tip_distance"] > CONFIGURATIONAL_ACTIVATION_DISTANCE
            and (
                diagnostic["tip_x"] - 1.05 * VIRTUAL_SUPPORT_RADIUS <= X_MIN
                or diagnostic["tip_y"] + 1.05 * VIRTUAL_SUPPORT_RADIUS >= Y_MAX
                or diagnostic["tip_x"] + 1.05 * VIRTUAL_SUPPORT_RADIUS >= X_MAX
            )
        ):
            if rank == 0:
                print(
                    "Crack tip reached the configurational "
                    "post-processing boundary; terminating this case"
                )
            break

        if (
            peak_reaction > 0.0
            and accepted_displacement > 0.25 * U_MAX
            and reaction_force <= REACTION_DROP_STOP_RATIO * peak_reaction
            and diagnostic["tip_distance"] > CRACK_EXTENSION_INITIATION
        ):
            if rank == 0:
                print(
                    "Reaction force has collapsed; "
                    "terminating this case"
                )
            break

    save_field_state(accepted_displacement)
    write_directional_map(accepted_step, accepted_displacement, tip_data)

    if rank == 0:
        csv_stream.close()
        directional_stream.close()

    all_writers = [
        phase_file,
        displacement_file,
        interaction_file,
        virtual_file,
        inclusion_profile_file,
        *stress_files.values(),
        *residual_stress_files.values(),
        *eigenstrain_files.values(),
    ]
    for writer in all_writers:
        writer.close()

    runtime = time.time() - case_start
    reported_diagnostic = (
        final_diagnostic
        if (
            final_diagnostic.get("configurational_active", False)
            and math.isfinite(final_diagnostic["S_l"])
        )
        else (
            last_valid_diagnostic
            if last_valid_diagnostic is not None
            else final_diagnostic
        )
    )
    reported_diagnostic_uses_fallback = (
        not final_diagnostic.get("configurational_active", False)
        or not math.isfinite(final_diagnostic["S_l"])
    ) and last_valid_diagnostic is not None
    summary = {
        "case": case_name,
        "label": case_data["label"],
        "epsilon_star": float(case_data["epsilon_star"]),
        "center_x": float(case_data["center"][0]),
        "center_y": float(case_data["center"][1]),
        "residual_average_T_xx_tip_zone": residual_checks[
            "average_T_r_xx_tip_zone"
        ],
        "residual_average_T_xx_inclusion_zone": residual_checks[
            "average_T_r_xx_inclusion_zone"
        ],
        "residual_average_T_yy_inclusion_zone": residual_checks[
            "average_T_r_yy_inclusion_zone"
        ],
        "residual_minimum_T_xx": residual_checks["minimum_T_r_xx"],
        "residual_maximum_T_xx": residual_checks["maximum_T_r_xx"],
        "residual_minimum_T_yy": residual_checks["minimum_T_r_yy"],
        "residual_maximum_T_yy": residual_checks["maximum_T_r_yy"],
        "residual_minimum_T_xy": residual_checks["minimum_T_r_xy"],
        "residual_maximum_T_xy": residual_checks["maximum_T_r_xy"],
        "residual_resultant_x": residual_checks["resultant_x"],
        "residual_resultant_y": residual_checks["resultant_y"],
        "residual_resultant_moment": residual_checks["resultant_moment"],
        "zero_load_damage_increment": zero_load_damage_increment,
        "final_displacement": accepted_displacement,
        "peak_reaction": peak_reaction,
        "minimum_support_reaction": minimum_support_reaction,
        "maximum_vertical_force_imbalance": maximum_vertical_force_imbalance,
        "maximum_phi_support_load": maximum_boundary_phi,
        "initiation_displacement": initiation_displacement,
        "S_l_at_initiation": shielding_at_initiation,
        "first_configurational_displacement": first_configurational_displacement,
        "first_configurational_S_l": first_configurational_S_l,
        "initiation_direction_x": (
            initiation_direction[0] if initiation_direction is not None else None
        ),
        "initiation_direction_y": (
            initiation_direction[1] if initiation_direction is not None else None
        ),
        "final_G_R": reported_diagnostic["G_R"],
        "final_G_F": reported_diagnostic["G_F"],
        "final_I_res": reported_diagnostic["I_res"],
        "final_S_l": reported_diagnostic["S_l"],
        "final_tip_x": reported_diagnostic["tip_x"],
        "final_tip_y": reported_diagnostic["tip_y"],
        "final_direction_x": reported_diagnostic["direction_x"],
        "final_direction_y": reported_diagnostic["direction_y"],
        "reported_diagnostic_uses_fallback": reported_diagnostic_uses_fallback,
        "runtime_seconds": runtime,
    }

    write_json(os.path.join(case_directory, "summary.json"), summary)

    if rank == 0:
        print(f"Completed {case_name} in {runtime:.2f} s")

    return summary


#===========================;
# Paper-style summary plots ;
#===========================;


def read_history_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            rows.append({key: row[key] for key in row})
    return rows


def make_summary_plots(case_names):
    if rank != 0:
        return

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; summary plots were not created")
        return

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 1000,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    data = {}
    for case_name in case_names:
        path = os.path.join(RESULTS_ROOT, case_name, "history.csv")
        if not os.path.exists(path):
            continue
        rows = read_history_csv(path)
        data[case_name] = {
            "u": np.array(
                [float(row["displacement"]) for row in rows]
            ),
            "f": 1.0e-3 * np.array(
                [float(row["reaction_force"]) for row in rows]
            ),
            "da": np.array(
                [float(row["crack_extension"]) for row in rows]
            ),
            "tip_x": np.array([float(row["tip_x"]) for row in rows]),
            "tip_y": np.array([float(row["tip_y"]) for row in rows]),
            "i": np.array([float(row["I_res"]) for row in rows]),
            "s": np.array([float(row["S_l"]) for row in rows]),
        }

    if not data:
        return

    plot_directory = os.path.join(RESULTS_ROOT, "Paper_Plots")
    os.makedirs(plot_directory, exist_ok=True)

    def finish_plot(base_name, xlabel, ylabel):
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
            ncol=min(4, len(data)),
            frameon=False,
        )
        plt.tight_layout()
        plt.savefig(os.path.join(plot_directory, base_name + ".pdf"))
        plt.savefig(
            os.path.join(plot_directory, base_name + ".png"),
            bbox_inches="tight",
        )
        plt.close()

    plt.figure(figsize=(6.4, 4.4))
    for case_name, values in data.items():
        plt.plot(
            values["u"],
            values["f"],
            linewidth=1.5,
            label=CASES[case_name]["label"],
        )
    finish_plot(
        "load_displacement",
        "Applied displacement [mm]",
        "Reaction force [kN]",
    )

    plt.figure(figsize=(6.4, 4.4))
    for case_name, values in data.items():
        plt.plot(
            values["u"],
            values["da"],
            linewidth=1.5,
            label=CASES[case_name]["label"],
        )
    finish_plot(
        "crack_extension",
        "Applied displacement [mm]",
        r"Regularized crack extension $\Delta a_\ell$ [mm]",
    )

    plt.figure(figsize=(6.4, 4.4))
    for case_name, values in data.items():
        plt.plot(
            values["u"],
            values["s"],
            linewidth=1.5,
            label=CASES[case_name]["label"],
        )
    plt.axhline(0.0, linewidth=0.8)
    finish_plot(
        "shielding_index",
        "Applied displacement [mm]",
        r"Shielding index $S_\ell$",
    )

    plt.figure(figsize=(6.4, 4.4))
    for case_name, values in data.items():
        plt.plot(
            values["u"],
            values["i"],
            linewidth=1.5,
            label=CASES[case_name]["label"],
        )
    plt.axhline(0.0, linewidth=0.8)
    finish_plot(
        "residual_interaction",
        "Applied displacement [mm]",
        r"Residual interaction $\mathcal{I}^{\mathrm{res}}_\ell$ [N]",
    )

    plt.figure(figsize=(6.4, 4.4))
    for case_name, values in data.items():
        plt.plot(
            values["tip_x"],
            values["tip_y"],
            linewidth=1.5,
            label=CASES[case_name]["label"],
        )
    plt.gca().set_aspect("equal", adjustable="box")
    finish_plot(
        "crack_path",
        r"Crack-tip coordinate $x_1$ [mm]",
        r"Crack-tip coordinate $x_2$ [mm]",
    )


#==============;
# Main program ;
#==============;

def main():
    make_results_directory(RESULTS_ROOT)

    at2_strength_scale = (
        3.0
        * math.sqrt(3.0)
        / 16.0
        * math.sqrt(YOUNG_MODULUS * GC / ELL)
    )

    tdim = mesh.topology.dim
    mesh.topology.create_entities(0)
    num_cells = mesh.topology.index_map(tdim).size_global
    num_vertices = mesh.topology.index_map(0).size_global

    metadata = {
        "mesh_file": GENERATED_MSH_FILE,
        "mpi_size": size,
        "beam_length": BEAM_LENGTH,
        "beam_height": BEAM_HEIGHT,
        "support_span": SUPPORT_SPAN,
        "support_width": SUPPORT_WIDTH,
        "load_width": LOAD_WIDTH,
        "notch_length": NOTCH_LENGTH,
        "notch_mouth_width": NOTCH_MOUTH_WIDTH,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "h_min": h_min,
        "h_max": h_max,
        "h_crack_max": h_crack_max,
        "ell_over_h_crack": ELL / h_crack_max,
        "plane_stress": PLANE_STRESS,
        "plane_stress_model": "2D reduced spectral split",
        "thickness": THICKNESS,
        "E": YOUNG_MODULUS,
        "nu": POISSON_RATIO,
        "Gc": GC,
        "ell": ELL,
        "lambda": LAMBDA,
        "mu": MU,
        "eta": ETA,
        "AT2_scalar_strength_scale": at2_strength_scale,
        "u_max": U_MAX,
        "geometric_notch": True,
        "phase_field_precrack": False,
        "incremental_external_boundary_conditions": True,
        "contact_model": False,
        "configurational_activation_distance": CONFIGURATIONAL_ACTIVATION_DISTANCE,
        "virtual_support_radius": VIRTUAL_SUPPORT_RADIUS,
        "inclusion_length": INCLUSION_LENGTH,
        "inclusion_half_thickness": INCLUSION_HALF_THICKNESS,
        "mismatch_amplitude": MISMATCH_AMPLITUDE,
        "cases": CASES_TO_RUN,
        "dolfinx_version": dolfinx.__version__,
        "petsc_version": PETSc.Sys.getVersion(),
        "petsc_cuda": bool(PETSc.Sys.hasExternalPackage("cuda")),
        "gpu_matrix_type": str(GPU_MATRIX_TYPE),
        "gpu_vector_type": str(GPU_VECTOR_TYPE),
        "linear_ksp": GPU_LINEAR_OPTIONS["ksp_type"],
        "linear_pc": GPU_LINEAR_OPTIONS["pc_type"],
        "mechanics_ksp": GPU_NONLINEAR_OPTIONS["ksp_type"],
        "mechanics_pc": GPU_NONLINEAR_OPTIONS["pc_type"],
    }
    write_json(os.path.join(RESULTS_ROOT, "run_metadata.json"), metadata)

    if rank == 0:
        print("Residual-stress phase-field fracture: three-point-bending beam")
        print(f"  DOLFINx / PETSc   = {dolfinx.__version__} / {PETSc.Sys.getVersion()}")
        print(f"  mesh cells/verts  = {num_cells} / {num_vertices}")
        print(f"  h_min / h_max     = {h_min:.6e} / {h_max:.6e} mm")
        print(f"  crack-zone h_max  = {h_crack_max:.6e} mm")
        print(f"  ell / h_crack     = {ELL / h_crack_max:.3f}")
        print(f"  geometry L x H    = {BEAM_LENGTH:.3f} x {BEAM_HEIGHT:.3f} mm")
        print(f"  span / notch      = {SUPPORT_SPAN:.3f} / {NOTCH_LENGTH:.3f} mm")
        print(f"  plane stress      = {PLANE_STRESS}")
        print(f"  thickness         = {THICKNESS:.6e} mm")
        print(f"  E / nu            = {YOUNG_MODULUS:.6e} MPa / {POISSON_RATIO:.6f}")
        print(f"  lambda / mu       = {LAMBDA:.6e} / {MU:.6e} MPa")
        print(f"  Gc / ell          = {GC:.6e} N/mm / {ELL:.6e} mm")
        print(f"  AT2 scalar scale  = {at2_strength_scale:.6e} MPa")
        print(f"  load width check  = {load_width_measured:.6e} mm")
        print(f"  mismatch amplitude= {MISMATCH_AMPLITUDE:.3e}")
        print(f"  cases             = {', '.join(CASES_TO_RUN)}")
        if ELL / h_crack_max < TARGET_ELL_OVER_H:
            print(
                "  WARNING: measured ell/h is slightly below 3; "
                "reduce H_FINE before the final mesh-convergence run"
            )

    summaries = []
    for case_name in CASES_TO_RUN:
        if case_name not in CASES:
            raise KeyError(f"Unknown case: {case_name}")
        summaries.append(run_case(case_name, CASES[case_name]))

    if rank == 0 and summaries:
        summary_csv = os.path.join(RESULTS_ROOT, "case_summary.csv")
        fieldnames = sorted({key for item in summaries for key in item})
        with open(summary_csv, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summaries)

    make_summary_plots(CASES_TO_RUN)

    if rank == 0:
        print("\nAll selected cases completed")
        print(f"Results directory: {os.path.abspath(RESULTS_ROOT)}")

if __name__ == "__main__":
    main()
