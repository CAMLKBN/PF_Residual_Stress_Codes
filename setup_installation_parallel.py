
# CUDA-enabled PETSc / DOLFINx setup used by the residual-stress
# phase-field fracture examples.
#
# Repository files:
#   1. setup_installation_parallel.py
#   2. residual_stress_cases.py
#   3. phase_field_fracture.py
#
# Fresh Google Colab runtime:
#
#   python setup_installation_parallel.py --install
#
# Restart the runtime once after installation, then:
#
#   python setup_installation_parallel.py --verify
#   python phase_field_fracture.py
#
# Importing this module never launches an installation.

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


#======================================================================;
# USER DEFINED -- software / build / GPU configuration                 ;
#======================================================================;

PETSC_VERSION = "v3.25.4"
DOLFINX_VERSION = "v0.11.0"
BASIX_VERSION = "v0.11.0"

PETSC_SOURCE = Path("/content/petsc")
DOLFINX_SOURCE = Path("/content/dolfinx-src")
BASIX_SOURCE = Path("/content/basix-src")
INSTALL_PREFIX = Path("/usr/local")

BUILD_JOBS = 2

# The Colab OpenMPI stack used in the paper computations is not GPU-aware.
GPU_AWARE_MPI = False

# Paper calculations: one MPI rank on one NVIDIA GPU.
REQUIRE_CUDA = True
REQUIRE_SINGLE_MPI_RANK = True


#======================================================================;
# USER DEFINED -- PETSc algebraic backend                              ;
#======================================================================;

LINEAR_KSP_TYPE = "cg"
LINEAR_PC_TYPE = "gamg"
LINEAR_KSP_RTOL = 1.0e-10
LINEAR_KSP_ATOL = 1.0e-12
LINEAR_KSP_MAX_IT = 5000

NONLINEAR_KSP_TYPE = "gmres"
NONLINEAR_PC_TYPE = "gamg"
NONLINEAR_GMRES_RESTART = 100
NONLINEAR_KSP_RTOL = 1.0e-10
NONLINEAR_KSP_ATOL = 1.0e-12
NONLINEAR_KSP_MAX_IT = 5000


def _bash(script: str) -> None:
    '''Run one installation stage and stop on the first error.'''
    subprocess.run(
        ["bash", "-lc", "set -e\n" + script],
        check=True,
    )


def install_colab_stack() -> None:
    '''Build the CUDA PETSc + DOLFINx stack used by the examples.'''

    #------------------------------;
    # Base Colab dependencies     ;
    #------------------------------;

    _bash(
        r'''
nvidia-smi
nvcc --version

apt-get update -qq
apt-get install -y -qq \
    git cmake ninja-build make gcc g++ \
    libopenblas-dev liblapack-dev libglu1-mesa

wget -q \
    "https://fem-on-colab.github.io/releases/fenicsx-install-release-real.sh" \
    -O /tmp/fenicsx-install.sh

bash /tmp/fenicsx-install.sh
'''
    )

    #------------------------------;
    # PETSc + CUDA                ;
    #------------------------------;

    _bash(
        f'''
rm -rf "{PETSC_SOURCE}"

git clone \
    --depth 1 \
    --branch "{PETSC_VERSION}" \
    https://github.com/petsc/petsc.git \
    "{PETSC_SOURCE}"

cd "{PETSC_SOURCE}"

OPENBLAS_LIB=$(ldconfig -p | awk '/libopenblas\\.so/{{print $NF; exit}}')

python3 ./configure \
    PETSC_ARCH=arch-colab-cuda \
    --prefix="{INSTALL_PREFIX}" \
    --with-debugging=0 \
    --with-shared-libraries=1 \
    --with-scalar-type=real \
    --with-precision=double \
    --with-cuda \
    --with-cc="$(which mpicc)" \
    --with-cxx="$(which mpicxx)" \
    --with-fc=0 \
    --with-blaslapack-lib="${{OPENBLAS_LIB}}"

make \
    PETSC_DIR="{PETSC_SOURCE}" \
    PETSC_ARCH=arch-colab-cuda \
    all \
    -j{BUILD_JOBS}

make \
    PETSC_DIR="{PETSC_SOURCE}" \
    PETSC_ARCH=arch-colab-cuda \
    install

ldconfig

python -m pip uninstall -y petsc4py slepc4py || true

export PETSC_DIR="{INSTALL_PREFIX}"
unset PETSC_ARCH

cd "{PETSC_SOURCE}"

python -m pip install \
    --no-build-isolation \
    --no-deps \
    src/binding/petsc4py
'''
    )

    #------------------------------;
    # DOLFINx C++                 ;
    #------------------------------;

    _bash(
        f'''
rm -rf "{DOLFINX_SOURCE}"

git clone \
    --depth 1 \
    --branch "{DOLFINX_VERSION}" \
    https://github.com/FEniCS/dolfinx.git \
    "{DOLFINX_SOURCE}"

export PETSC_DIR="{INSTALL_PREFIX}"
unset PETSC_ARCH
unset SLEPC_DIR

export CMAKE_PREFIX_PATH="{INSTALL_PREFIX}:${{CMAKE_PREFIX_PATH:-}}"
export PKG_CONFIG_PATH="{INSTALL_PREFIX}/lib/pkgconfig:${{PKG_CONFIG_PATH:-}}"
export PETSC_OPTIONS="-use_gpu_aware_mpi 0"

cmake \
    -G Ninja \
    -S "{DOLFINX_SOURCE}/cpp" \
    -B "{DOLFINX_SOURCE}/cpp/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="{INSTALL_PREFIX}" \
    -DDOLFINX_ENABLE_PETSC=ON \
    -DDOLFINX_ENABLE_SLEPC=OFF

cmake --build "{DOLFINX_SOURCE}/cpp/build" -j{BUILD_JOBS}
cmake --install "{DOLFINX_SOURCE}/cpp/build"

ldconfig
'''
    )

    #------------------------------;
    # Python layer                ;
    #------------------------------;

    _bash(
        f'''
export PETSC_DIR="{INSTALL_PREFIX}"
unset PETSC_ARCH
unset SLEPC_DIR

export CMAKE_PREFIX_PATH="{INSTALL_PREFIX}:${{CMAKE_PREFIX_PATH:-}}"
export PKG_CONFIG_PATH="{INSTALL_PREFIX}/lib/pkgconfig:${{PKG_CONFIG_PATH:-}}"
export PETSC_OPTIONS="-use_gpu_aware_mpi 0"
export MPICC=/usr/local/bin/mpicc
export MPICXX=/usr/local/bin/mpicxx
export PYTHONNOUSERSITE=1

python -m pip install \
    "scikit-build-core[pyproject]>=0.11" \
    "nanobind>=2.5.0" \
    cffi

python -m pip install \
    --no-deps \
    "fenics-ufl==2026.1.0" \
    "fenics-ffcx==0.11.0"

python -m pip install \
    --force-reinstall \
    --no-cache-dir \
    --no-binary=mpi4py \
    mpi4py

rm -rf "{BASIX_SOURCE}"

git clone \
    --depth 1 \
    --branch "{BASIX_VERSION}" \
    https://github.com/FEniCS/basix.git \
    "{BASIX_SOURCE}"

cd "{BASIX_SOURCE}/python"

python -m pip install \
    --force-reinstall \
    --no-deps \
    --no-cache-dir \
    --no-build-isolation \
    .

python - <<'PY'
from pathlib import Path

path = Path("/content/dolfinx-src/python/dolfinx/fem/forms.py")

old = 'module.ffi.cast("uintptr_t", module.ffi.addressof(ufcx_form))'
new = 'int(module.ffi.cast("uintptr_t", module.ffi.addressof(ufcx_form)))'

if path.exists():
    text = path.read_text()

    if old in text:
        path.write_text(text.replace(old, new))
        print("Applied DOLFINx forms.py compatibility edit.")
    else:
        print("DOLFINx forms.py compatibility edit not required.")
PY

cd "{DOLFINX_SOURCE}/python"

python -m pip install \
    --force-reinstall \
    --no-deps \
    --no-cache-dir \
    --check-build-dependencies \
    --no-build-isolation \
    .

python -m pip install -q gmsh pyvista imageio

echo "-use_gpu_aware_mpi 0" > "$HOME/.petscrc"
'''
    )

    print()
    print("Installation completed.")
    print("Restart the Colab runtime once, then run:")
    print("  python setup_installation_parallel.py --verify")


def configure_runtime() -> dict:
    '''
    Configure the PETSc backend.

    Newton/staggered convergence is controlled by phase_field_fracture.py.
    This function only selects MPI/CUDA object types and KSP/PC settings.
    '''

    os.environ["PETSC_DIR"] = str(INSTALL_PREFIX)
    os.environ.pop("PETSC_ARCH", None)
    os.environ["PETSC_OPTIONS"] = (
        "-use_gpu_aware_mpi 1"
        if GPU_AWARE_MPI
        else "-use_gpu_aware_mpi 0"
    )

    from mpi4py import MPI
    from petsc4py import PETSc

    PETSc.Options().setValue(
        "use_gpu_aware_mpi",
        "1" if GPU_AWARE_MPI else "0",
    )

    comm = MPI.COMM_WORLD

    if REQUIRE_SINGLE_MPI_RANK and comm.size != 1:
        raise RuntimeError(
            "This configuration expects one MPI rank on one GPU."
        )

    has_cuda = bool(PETSc.Sys.hasExternalPackage("cuda"))

    if REQUIRE_CUDA and not has_cuda:
        raise RuntimeError(
            "CUDA-enabled PETSc is required. "
            "Run this file with --install first."
        )

    matrix_type = (
        PETSc.Mat.Type.AIJCUSPARSE
        if has_cuda
        else PETSc.Mat.Type.AIJ
    )

    vector_type = (
        PETSc.Vec.Type.CUDA
        if has_cuda
        else PETSc.Vec.Type.STANDARD
    )

    linear_options = {
        "ksp_type": LINEAR_KSP_TYPE,
        "pc_type": LINEAR_PC_TYPE,
        "ksp_rtol": LINEAR_KSP_RTOL,
        "ksp_atol": LINEAR_KSP_ATOL,
        "ksp_max_it": LINEAR_KSP_MAX_IT,
        "ksp_error_if_not_converged": True,
    }

    # SNES convergence is replaced by the residual-controlled criterion
    # in phase_field_fracture.py.
    nonlinear_options = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "basic",
        "snes_error_if_not_converged": False,
        "ksp_type": NONLINEAR_KSP_TYPE,
        "pc_type": NONLINEAR_PC_TYPE,
        "ksp_gmres_restart": NONLINEAR_GMRES_RESTART,
        "ksp_rtol": NONLINEAR_KSP_RTOL,
        "ksp_atol": NONLINEAR_KSP_ATOL,
        "ksp_max_it": NONLINEAR_KSP_MAX_IT,
        "ksp_error_if_not_converged": True,
    }

    return {
        "MPI": MPI,
        "PETSc": PETSc,
        "comm": comm,
        "rank": comm.rank,
        "size": comm.size,
        "has_cuda": has_cuda,
        "matrix_type": matrix_type,
        "vector_type": vector_type,
        "linear_options": linear_options,
        "nonlinear_options": nonlinear_options,
        "form_compiler_options": {},
    }


def set_cuda_types(problem, label: str, runtime: dict) -> None:
    '''Move DOLFINx/PETSc algebra to the configured CUDA types.'''

    PETSc = runtime["PETSc"]

    problem.A.setType(runtime["matrix_type"])

    if getattr(problem, "P_mat", None) is not None:
        problem.P_mat.setType(runtime["matrix_type"])

    problem.b.setType(runtime["vector_type"])
    problem.x.setType(runtime["vector_type"])

    if isinstance(problem.solver, PETSc.KSP):
        if getattr(problem, "P_mat", None) is None:
            problem.solver.setOperators(problem.A)
        else:
            problem.solver.setOperators(problem.A, problem.P_mat)

        problem.solver.setFromOptions()
        ksp = problem.solver

    else:
        ksp = problem.solver.getKSP()
        ksp.setFromOptions()

    if runtime["has_cuda"]:
        if "cusparse" not in problem.A.getType().lower():
            raise RuntimeError(
                f"{label}: PETSc matrix is not CUDA AIJ."
            )

        if "cuda" not in problem.x.getType().lower():
            raise RuntimeError(
                f"{label}: PETSc vector is not CUDA."
            )

    if runtime["rank"] == 0:
        print(
            f"{label}: "
            f"A={problem.A.getType()}, "
            f"x={problem.x.getType()}, "
            f"KSP={ksp.getType()}, "
            f"PC={ksp.getPC().getType()}"
        )


def verify() -> None:
    '''One concise DOLFINx/PETSc/CUDA verification.'''

    runtime = configure_runtime()

    import basix
    import dolfinx
    import ufl
    from dolfinx import fem
    from dolfinx import mesh as dmesh

    MPI = runtime["MPI"]
    PETSc = runtime["PETSc"]

    mesh = dmesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    V = fem.functionspace(mesh, ("Lagrange", 1))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    a = fem.form(
        ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    )

    L = fem.form(1.0 * v * ufl.dx)

    A = fem.petsc.assemble_matrix(a)
    A.assemble()

    b = fem.petsc.assemble_vector(L)

    cuda_vector = PETSc.Vec().create(comm=PETSc.COMM_SELF)
    cuda_vector.setSizes(1000)
    cuda_vector.setType("seqcuda")
    cuda_vector.setUp()
    cuda_vector.set(2.0)

    cuda_matrix = PETSc.Mat().create(comm=PETSc.COMM_SELF)
    cuda_matrix.setSizes([1000, 1000])
    cuda_matrix.setType("seqaijcusparse")
    cuda_matrix.setPreallocationNNZ(1)
    cuda_matrix.setUp()

    for i in range(1000):
        cuda_matrix.setValue(i, i, 3.0)

    cuda_matrix.assemblyBegin()
    cuda_matrix.assemblyEnd()

    y = cuda_vector.duplicate()
    cuda_matrix.mult(cuda_vector, y)

    print("=" * 72)
    print("DOLFINx / PETSc / CUDA verification")
    print("=" * 72)
    print("DOLFINx :", dolfinx.__version__)
    print("Basix   :", basix.__version__)
    print("PETSc   :", PETSc.Sys.getVersion())
    print("CUDA    :", PETSc.Sys.hasExternalPackage("cuda"))
    print("Vec     :", cuda_vector.getType())
    print("Mat     :", cuda_matrix.getType())
    print("||Av||  :", y.norm())
    print("=" * 72)

    A.destroy()
    b.destroy()
    cuda_vector.destroy()
    cuda_matrix.destroy()
    y.destroy()


def main() -> None:
    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument(
        "--install",
        action="store_true",
        help="Install/build CUDA PETSc and DOLFINx.",
    )

    group.add_argument(
        "--verify",
        action="store_true",
        help="Verify DOLFINx, PETSc, and CUDA.",
    )

    args = parser.parse_args()

    if args.install:
        install_colab_stack()
    else:
        verify()


if __name__ == "__main__":
    main()
