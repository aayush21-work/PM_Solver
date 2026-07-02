# 2D Particle-Mesh Cosmological N-body Solver

A from-scratch 2D Particle-Mesh (PM) gravity solver in C++ that simulates
cosmic structure formation in an expanding universe. Starting from
Zel'dovich initial conditions on a Gaussian random field, it evolves dark
matter under self-gravity in a comoving Einstein–de Sitter cosmology and
reproduces the growth of the cosmic web — filaments, halos, and voids.

![Structure formation from z=49 to z=0](pm_cosmo_evolution.png)

*Structure formation from z = 49 (a = 0.02) to z = 0 (a = 1.0). Particles
begin on a near-uniform grid, stream into Zel'dovich pancakes, and collapse
hierarchically into halos connected by filaments.*

## What it does

The code implements the full PM loop, with every stage validated against
analytic solutions:

1. **Zel'dovich initial conditions** : a Gaussian random density field is
   generated in Fourier space with a power-law spectrum, converted to a
   displacement field via the Poisson equation, and used to perturb a
   uniform particle grid (positions *and* growth-consistent velocities).
2. **Mass assignment (CIC)** : particles are deposited onto a mesh using
   Cloud-In-Cell interpolation to build the density contrast field δ.
3. **Poisson solve (FFT)** : the comoving Poisson equation ∇²φ = (3/2)Ωₘδ/a
   is solved spectrally: a forward FFT, a division by −k² in Fourier space,
   giving the gravitational potential.
4. **Force (spectral gradient)** : the force **g** = −∇φ is computed directly
   in Fourier space by multiplying by −i**k**, avoiding a separate
   finite-difference step, then transformed back.
5. **Force interpolation (gather)** : the mesh force is interpolated back to
   each particle using the same CIC weights as the deposit, which conserves
   momentum.
6. **Time integration** : a Kick-Drift-Kick leapfrog integrator in
   scale-factor time, with the exact Einstein–de Sitter drift/kick operators,
   advances the system from a = 0.02 to a = 1.0.

## Physics

- **Cosmology:** Einstein–de Sitter (Ωₘ = 1, flat, matter only),
  H = H₀a^(−3/2), growth factor D(a) = a.
- **Coordinates:** comoving, with the scale factor `a` as the time variable.
- **Boundary conditions:** periodic (enforced consistently in the FFT and
  the particle wrapping).
- **Integrator:** symplectic KDK leapfrog using the closed-form EdS operator
  integrals, ∫da/(a·ȧ) = 2√a and ∫da/(a²·ȧ) = −2/√a, evaluated as exact
  differences across each substep.



## Building

Requires a C++17 compiler and [FFTW3](http://www.fftw.org/).

```bash
g++ -O3 -march=native PM_solver_v1.cpp -o pm -lfftw3 -lm
```


## Output and visualization

The simulation writes all snapshots to a single `output.dat`, with
`# step S  a A` header lines separating frames. Python scripts are included
to:

- plot the six-panel structure-formation figure (`plot_test.py`),
- render a glowing "cosmic web" image with dense halos lit against a black
  void background (`glow_cosmos.py`),
- encode the full evolution as a 1080p MP4 (`make_movie.py`),
- animate interactively on the GPU via VisPy (`vispy_movie.py`).

```bash
python make_movie.py --out cosmos.mp4 --fps 60
```


## Notes and limitations

- **2D**, single-mesh PM: the gravitational force is softened at the grid
  scale, so halo cores are under-resolved. Sharper cores would require higher
  resolution or a short-range force correction (P³M / TreePM).
- The initial power spectrum is a toy power law (P(k) ∝ k^n); a physically
  realistic run would use a transfer-function-derived P(k) (e.g. from CLASS
  or CAMB).
- Initial conditions use the Zel'dovich (first-order Lagrangian)
  approximation; 2LPT would give more accurate early evolution.

## Possible extensions

- 3D (r2c_3d, 8-point CIC, three force components).
- Short-range force via a Barnes-Hut tree → TreePM architecture.
- Adaptive / individual particle timesteps.
- MPI domain decomposition for distributed-memory scaling.
- On-the-fly power spectrum P(k) and halo-finder analysis.

## License

MIT
