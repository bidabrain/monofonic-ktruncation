# snapshot_analysis.py

Diagnostic tool for cosmological snapshots evolved from multi-resolution ICs.
Designed for the left/right split-type pipeline: **PartType1** (left half, high-res or same-res) and **PartType2** (right half, lower-res or same-res), where the initial midplane sits at **x = BoxSize / 2**.

---

## Usage

```bash
python3 tools/snapshot_analysis.py <snapshot.hdf5> [options]
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--grid N` | 256 | CIC grid resolution (N³ cells) |
| `--z-slice Z` | box/2 | Physical z coordinate of the 2-D slice |
| `--n-neighbors K` | 32 | Number of KD-tree neighbours for dispersion fields |
| `--nbins N` | 256 | x-bins for the particle distribution histogram |
| `--vcomp x\|y\|z\|mag` | mag | Velocity component to plot (Figs 3 & 5) |
| `--output-dir DIR` | snapshot directory | Where to save the PNG figures |
| `--no-dispersion` | off | Skip KD-tree step (skip Figs 4 & 5) |

---

## Output figures

All five figures include a **dashed vertical line at x = BoxSize/2** marking the initial left/right midplane.

---

### Fig 1 — Particle distribution along x

Histogram of particle counts as a function of x, plotted separately for each PartType.  Shows how each particle type has migrated across the initial midplane over time due to gravitational dynamics.

---

### Fig 2 — Density contrast δ (CIC)

**Top panel:** x-y colour map of the density contrast field δ = ρ/ρ̄ − 1 at the chosen z-slice.

**Bottom panel:** y-averaged profile ⟨δ⟩_y at the same z-slice, plotted as a function of x.

**How δ is computed:**
All particles (all types) are deposited onto an N³ grid using Cloud-in-Cell (CIC) interpolation, weighted by particle mass.  Because low-resolution particles carry higher mass, they contribute proportionally more to the density — consistent with their physical mass in the simulation.  δ = ρ/ρ̄ − 1, where ρ̄ is the mean over the full grid.

---

### Fig 3 — Velocity field (CIC, mass-weighted)

**Top panel:** x-y colour map of the mass-weighted velocity at the chosen z-slice.

**Bottom panel:** y-averaged velocity profile at the same z-slice vs x.

**Which component:** controlled by `--vcomp`.  Default is the 3-D magnitude |v|; use `--vcomp x` to isolate the x-component (most diagnostic for the left/right split).

**How velocity is computed:**
For each grid cell, the velocity is the mass-weighted mean of all CIC-deposited particles:  v_cell = Σ(m·v) / Σ(m).

---

### Fig 4 — Position dispersion σ_r (KD-tree)

**Top panel:** x-y colour map of the local position dispersion at the chosen z-slice.

**Bottom panel:** y-averaged σ_r profile at the same z-slice vs x.

**How σ_r is computed:**

1. A periodic KD-tree is built over all particles (all types combined).
2. For each particle i, the k nearest neighbours are found (k = `--n-neighbors`).
3. The per-particle dispersion is:
   σ_r,i = sqrt( (1/k) Σ_j |r_j − r_i|² )
   This is the RMS distance to the k neighbours — small in dense regions, large in voids.
4. Each particle's σ_r,i is deposited onto the CIC grid with mass weighting.
5. The grid value is the mass-weighted average σ_r of all particles in that cell.

---

### Fig 5 — Velocity dispersion σ_v (KD-tree)

Same layout as Fig 4 but for velocity dispersion.

**How σ_v is computed:**

Steps 1–2 are identical to Fig 4 (same KD-tree query is reused).

3. The per-particle velocity dispersion is **mass-weighted** over the k neighbours:
   σ_v,i = sqrt( Σ_j m_j|v_j − v_i|² / Σ_j m_j )
   This ensures that a high-mass (low-res) neighbour contributes proportionally
   more than a low-mass (high-res) neighbour — physically correct for
   multi-resolution simulations.
4–5. Same CIC mass-weighted deposition as Fig 4.

---

## Notes

- **Periodic boundaries** are respected in the KD-tree query (`boxsize=box`).
- **Memory / runtime:** The KD-tree step scales as O(N log N) and queries all particles at once.  For N > 10M particles, `--no-dispersion` can be used to skip Figs 4 & 5 and save significant time.
- **Units:** Coordinates, velocities, and dispersions are all in simulation code units as read from the HDF5 file.  If a `Units` group is present, the box size is printed in Mpc.
