GridRes_out Feature
===================

Overview
--------
This modification adds a new optional config parameter `GridRes_out` to
monofonIC (MUSIC2). It allows the initial conditions to be generated at a
higher internal resolution for the white noise field and all LPT potentials,
while producing output fields at a lower resolution via k-space truncation
of the displacement/velocity fields.

The primary use case is zoom-in simulations: the zoom-in region keeps all
N_hi^3 particles with full-resolution displacements, while the boundary
region uses N_lo^3 coarser particles whose displacements are the large-scale
(k < k_Nyquist_out) part of the hi-res displacement field.


How It Works (Option B: velocity-level truncation)
---------------------------------------------------
Given GridRes=256 and GridRes_out=128 (ratio = 256/128 = 2):

  1. White noise is generated at the full 256^3 grid (as usual for
     GridRes=256).  After generation, wnoise(k) is divided by
     volfac_hi = (L/N_hi/2pi)^1.5 (the standard monofonIC normalisation).

  2. ALL LPT potentials (phi, phi2, phi3a, phi3b, A3) are computed at
     the full 256^3 resolution.  This means the nonlinear 2LPT/3LPT
     terms include contributions from high-k modes coupling into low-k
     modes (e.g. k' + k'' = k_lo where k', k'' ~ k_Ny_hi).  These
     contributions would be absent in a native 128^3 run.

  3. At output time, for each displacement and velocity component:

     a. The k-space gradient of the combined LPT potential is computed
        at 256^3, with per-order normalisation corrections applied:

          s_1LPT(k) *= 1/ratio^1.5   (phi  ∝ 1/volfac_hi)
          s_2LPT(k) *= 1/ratio^3     (phi2 ∝ 1/volfac_hi^2)
          s_3LPT(k) *= 1/ratio^4.5   (phi3 ∝ 1/volfac_hi^3)

        These corrections rescale each LPT order to match the native
        128^3 normalisation convention before truncation.

     b. A Hann taper window is applied in k-space:

          w(k) = 1                                       for k <= 0.75 * k_Ny_lo
          w(k) = 0.5*(1 + cos(pi*(k-k_t)/(k_Ny_lo-k_t))) for k_t < k <= k_Ny_lo
          w(k) = 0                                       for k > k_Ny_lo

        where k_t = 0.75 * k_Ny_lo (taper onset).  This smoothly
        suppresses power near k_Ny_lo to reduce Gibbs ringing at the
        boundary between the zoom-in and boundary regions.  Note: the
        taper does modify the power spectrum near k_Ny_lo for the
        boundary particles (it was not applied to the zoom-in particles).

     c. FourierInterpolateCopyTo copies the windowed k-space values for
        k < k_Ny_lo from the 256^3 tmp array into a 128^3 tmp_lo array.

     d. IFFT of tmp_lo at 128^3 gives the real-space displacement for
        the 128^3 boundary-particle lattice.

  4. For baryon simulations, a k-truncated wnoise_lo at 128^3 (with the
     1/ratio^1.5 correction) is separately prepared and used only for
     computing the baryon density (rho) at N_lo resolution.  This is a
     linear field independent of the LPT displacement truncation.
     The baryon-CDM relative velocity (vbc) correction in the velocity
     loop uses wnoise (N_hi) directly with the corr1 factor applied.

Memory note: ALL LPT grids (phi, phi2, phi3a/b, A3, tmp) are allocated at
ngrid (256^3).  The extra tmp_lo (128^3) is small.  Peak memory is therefore
dominated by the full hi-res LPT grids -- roughly 8x more than a native
128^3 run.  This is the tradeoff for capturing high-k mode coupling in the
2LPT/3LPT boundary-region displacements.


Why velocity-level (Option B) vs delta-level (Option A) truncation
-------------------------------------------------------------------
                         Option A (delta truncation)   Option B (velocity truncation)
1LPT displacement        identical                     identical
2LPT displacement        from phi_lo x phi_lo only     from phi_hi x phi_hi (includes
                         (no high-k coupling)           high-k->low-k coupling)
3LPT displacement        similarly, no coupling         includes coupling
Memory (LPT stage)       ~128^3                         ~256^3
CPU time                 faster                          slower

Option B is more physically accurate for the boundary region: the 2LPT and
3LPT corrections at low k receive contributions from nonlinear coupling of
high-k modes, which is real physics present in the hi-res run.


Config File Usage
-----------------
Add GridRes_out to the [setup] section of your .conf file:

    [setup]
    GridRes     = 256       ; internal (white noise + LPT) resolution
    GridRes_out = 128       ; output (boundary particle) resolution
    BoxLength   = 100.0
    zstart      = 99.0
    ...

Rules:
  - GridRes_out must be <= GridRes.
  - GridRes must be exactly divisible by GridRes_out
    (i.e. GridRes / GridRes_out must be a positive integer).
  - If GridRes_out is omitted, it defaults to GridRes (no downsampling,
    identical behaviour to the original code).
  - fNL / gNL primordial non-Gaussianity is not supported when
    GridRes_out != GridRes; the code will exit with an error.


Normalisation Derivation
------------------------
In monofonIC's convention:

    wnoise_hi(k) = FFT(z_rand) / (sqrt(N_hi^3) * volfac_hi)

where the sqrt(N_hi^3) comes from the symmetric FFT normalisation
(fft_norm_fac_ = 1/sqrt(N^3) applied at both forward and backward
transforms) and volfac_hi = (L/N_hi/2pi)^1.5.

For a native N_lo run: wnoise_lo_native(k) = FFT(z_rand) / (sqrt(N_lo^3) * volfac_lo).

The ratio:

    wnoise_hi(k) / wnoise_lo_native(k)
      = (sqrt(N_lo^3) * volfac_lo) / (sqrt(N_hi^3) * volfac_hi)
      = (1/ratio)^1.5 * ratio^1.5  =  1    [for 1LPT]

Wait -- in monofonIC's symmetric-norm convention the wnoise k-space values
are grid-independent for a given random seed.  The 1/ratio^1.5 per-LPT-order
corrections arise purely from the nonlinear phi^n scaling:

    phi_hi(k)  = wnoise_hi(k) * amplitude(k) / k^2
    phi2_hi(k) ~ [phi_hi * phi_hi]  (real-space product -> k-space convolution)

Because phi_hi(k) = ratio^1.5 * phi_lo_native(k) (they have the same
wnoise k-values but different volfac):

    phi2_hi(k) ~ ratio^3 * phi2_lo_native(k)
    phi3_hi(k) ~ ratio^4.5 * phi3_lo_native(k)

Multiplying the displacement by 1/ratio^(1.5*n) for the n-th LPT order
corrects this back to the native ngrid_out normalisation before the
FourierInterpolateCopyTo + IFFT at ngrid_out.


Modified Files
--------------
src/ic_generator.cc

  1. New parameter reading (after GridRes):
       const size_t ngrid_out = the_config.get_value_safe<size_t>(
           "setup", "GridRes_out", ngrid);
     with validation (divisibility, ordering).

  2. LPT grid declarations kept at ngrid (not ngrid_out):
       Grid_FFT phi, phi2, phi3a, phi3b, A3x, A3y, A3z, delta_power, tmp
     all at ngrid^3.

  3. tmp_lo allocated at ngrid_out^3 (unique_ptr, only when ngrid_out != ngrid).

  4. wnoise_lo prepared at ngrid_out for baryon density (rho) only:
     - FourierInterpolateCopyTo from wnoise.
     - 1/ratio^1.5 correction applied.
     - wnoise_ptr points to wnoise_lo (used only for rho, not for LPT).

  5. phi computed from wnoise (ngrid) directly; no ngrid_out branching.

  6. Convolver and gradient operators kept at ngrid.

  7. Output loops (displacement and velocity):
     - Per-order corrections corr1/corr2/corr3 applied in k-space.
     - Hann taper applied (k_taper = 0.75 * k_Ny_lo).
     - FourierInterpolateCopyTo -> tmp_lo -> IFFT when ngrid_out != ngrid.
     - out_grid reference selects tmp_lo or tmp for set_positions/set_velocities.

  8. lattice_generator and set_positions/set_velocities use out_grid.

  9. vbc correction uses wnoise (ngrid) directly in the N_hi k-space loop.

include/operators.hh, include/particle_plt.hh
  - No changes from upstream (reverted to original signatures).


Limitations
-----------
  - fNL / gNL is not supported with GridRes_out != GridRes.
  - Peak memory is dominated by the full ngrid^3 LPT grids.
  - The Hann taper modifies the power spectrum for k > 0.75*k_Ny_lo in
    the boundary-particle displacement/velocity fields.
  - Glass lattice type with GridRes_out != GridRes is not tested.
