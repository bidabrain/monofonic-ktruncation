<a href="https://ascl.net/2008.024"><img src="https://img.shields.io/badge/ascl-2008.024-blue.svg?colorB=262255" alt="ascl:2008.024" /></a>
[![Test Suite (Regression & MPI)](https://github.com/ohahn/monofonIC/actions/workflows/cmake-multi-platform.yml/badge.svg)](https://github.com/ohahn/monofonIC/actions/workflows/cmake-multi-platform.yml)

# MUSIC2 - monofonIC
Modular high-precision IC generator for cosmological simulations. MUSIC2-monofonIC is for non-zoom full box ICs (use [MUSIC](https://github.com/cosmo-sims/MUSIC2) for zooms).

Note that this program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY.

[The full manual is available here as a wiki](https://github.com/cosmo-sims/monofonIC/wiki). Quick instructions can be found below.

Currently supported features (the list is growing, so check back):

- Support for up to 3rd order Lagrangian perturbation theory (i.e. 1,2, and 3LPT)

- Support for PPT (Semiclassical PT for Eulerian grids) up to 2nd order

- Support for mixed CDM+baryon sims 

- Multiple Einstein-Boltzmann modules: direct interface with [CLASS](https://lesgourg.github.io/class_public/class.html), file input from CAMB, and fitting formulae (Eisenstein&Hu).

- Multiple output modules for RAMSES, Arepo, Gadget-2/3, SWIFT, and HACC via plugins.

- Multiple random number modules (MUSIC1,NGenIC,Panphasia,...) (A new MUSIC2 module is in development)

- Multiple pre-IC modules (various Bravais lattices, glass)

- Hybrid parallelization with MPI+OpenMP/threads.

- **`GridRes_out`: boundary-region particle generation for zoom-in simulations** (see below)
    
- Requires FFTW v3, GSL (and HDF5 for output for some codes), as well as a CMake build system and a reasonably new C++17 compliant compiler.


## GridRes_out: coarse boundary particles for zoom-in simulations

The optional `GridRes_out` config parameter generates a coarse N_lo^3 particle
set whose large-scale displacements are phase-consistent with a full N_hi^3 run
using the same random seed. This is intended for the boundary region of zoom-in
simulations: the zoom-in region keeps its N_hi^3 particles untouched, while the
surrounding volume uses the N_lo^3 boundary particles produced here.

### How it works

Given `GridRes=256` and `GridRes_out=128` (ratio = 2):

1. White noise and **all LPT potentials** (phi, phi2, phi3) are computed at the
   full 256^3 resolution. The nonlinear 2LPT and 3LPT terms therefore include
   high-k × high-k → low-k mode coupling that a native 128^3 run would miss.

2. At output time each displacement/velocity component is processed in k-space:
   - **Per-order normalisation corrections** rescale each LPT order to the
     native N_lo convention before truncation:
     - 1LPT: multiply by `1/ratio^1.5`
     - 2LPT: multiply by `1/ratio^3`
     - 3LPT: multiply by `1/ratio^4.5`
   - A **Hann taper** is applied: flat for `k < 0.75·k_Ny_lo`, cosine rolloff
     to zero at `k_Ny_lo`. This suppresses Gibbs ringing at the boundary
     between the zoom-in and coarse regions (at the cost of slightly reduced
     power near `k_Ny_lo` for the boundary particles).
   - The windowed k-space field is copied into a 128^3 grid via
     `FourierInterpolateCopyTo` and IFFTed to give real-space displacements
     for the 128^3 boundary-particle lattice.

3. For baryon simulations, a k-truncated `wnoise_lo` at N_lo (with a
   `1/ratio^1.5` normalisation correction) is separately prepared and used
   only for computing the baryon density field (`rho`) at N_lo resolution.
   This is a linear field independent of the LPT truncation above.

**Memory:** all LPT grids live at N_hi^3, so peak memory is ~(N_hi/N_lo)^3
times that of a native N_lo run. For ratio=2 this is 8×.

### Config file usage

```ini
[setup]
GridRes     = 256    ; white noise + LPT resolution (zoom-in particles)
GridRes_out = 128    ; boundary-particle output resolution
BoxLength   = 100.0
zstart      = 99.0
```

Rules:
- `GridRes_out` must be ≤ `GridRes` and must divide `GridRes` exactly.
- Omitting `GridRes_out` (or setting it equal to `GridRes`) gives identical
  behaviour to the original code.
- fNL / gNL primordial non-Gaussianity is not supported when
  `GridRes_out != GridRes`.

New modules/plugins can be easily added (see how to contribute in CONTRIBUTING.md file)

## Contributors
- HACC file format plugin: Michael Buehlmann
- SWIFT file format plugin: Matthieu Schaller
- primordial non-Gaussianity support: Thomas Montandon, Adrian Gutierrez Adame
- PANPHASIA2 module: Adrian Jenkins

## Contributing and Licensing

See file CONTRIBUTING.md on how to contribute to the development. 

The software is licensed under GPL v3 (see file LICENSE). 

Please note the separate licensing for Panphasia (see external/panphasia/LICENSE).


## Citing in scientific publications or presentations

If you use MUSIC2-monofonIC in your scientific work, you are required to acknowledge this by linking to this repository and citing the relevant papers:

- For total matter sims, or 3LPT/PLT related aspects: Michaux et al. 2020 [arXiv:2008.09588](https://arxiv.org/abs/2008.09588)

- For baryon+CDM sims, or PPT numerics related aspects: Hahn et al. 2020 [arXiv:2008.09124](https://arxiv.org/abs/2008.09124)

You can find the respective BibTeX entries in the enclosed CITATION.bib file.

## Acknowledgments

We acknowledge support from the European Research Council (ERC) under the European Union's Horizon 2020 research and innovation programmes during the development of this software (Grant agreement No. 679145).


## Build Instructions
Clone code including submodules (currently only CLASS is used as a submodule):

```
  git clone git@github.com:cosmo-sims/monofonIC.git
```

Create build directory, configure, and build:

```
  mkdir monofonic/build; cd monofonic/build
  ccmake ..
  make
```

this should create an executable in the build directory. 

If you run into problems with CMake not being able to find your local FFTW3 or HDF5 installation, it is best to give the path directly as

```
  FFTW3_ROOT=<path> HDF5_ROOT=<path> ccmake ..
```

make sure to delete previous files generated by CMake before reconfiguring like this.

If you want to build on macOS, then it is strongly recommended to use GNU (or Intel) compilers instead of Apple's Clang. Install them e.g. 
via homebrew and then configure cmake to use them instead of the macOS default compiler via

```
  CC=gcc-13 CXX=g++-13 ccmake ..
```

This is necessary since Apple's compilers haven't supported OpenMP for years.

## Running

There is an example parameter file 'example.conf' in the main directory. Possible options are explained in it, it can be run
as a simple argument, e.g. from within the build directory:

```
  ./monofonIC ../example.conf
```

If you want to run with MPI, you need to enable MPI support via ccmake. Then you can launch in hybrid MPI+threads mode by
specifying the desired number of threads per task in the config file, and the number of tasks to be launched via

```
  mpirun -np 16 ./monofonIC <path to config file>
```

It will then run with 16 tasks times the number of threads per task specified in the config file.

## Test Suite

monofonIC includes a basic regression testing framework to catch breaking changes and ensure code reliability.

**Test Coverage:**
- **5 Regression Tests**: Cover different LPT orders (1LPT, 2LPT, 3LPT), particle loads (sc, bcc), output formats (Generic, Gadget, SWIFT), and baryon physics
- **1 MPI Consistency Test**: Verifies identical results across 1, 2, and 4 MPI tasks to catch parallelization bugs
- **All tests run automatically** in GitHub Actions CI on every push and pull request

**Running Tests Locally:**

```bash
# From build directory
cd build

# Generate reference files (first time only)
bash ../tests/scripts/generate_references.sh

# Run all tests
ctest --output-on-failure

# Run specific test category
ctest -R test_mpi_consistency --verbose
ctest -L regression -LE mpi
```

Tests use small 32³ grids and complete in ~2.5 seconds total. Comparisons use hybrid tolerance: exact for integers, 1e-9 relative tolerance for floats. See `tests/README.md` for detailed documentation on adding new tests and regenerating references.
