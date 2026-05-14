#!/usr/bin/env python3
"""
snapshot_analysis.py
Snapshot diagnostics for multi-resolution cosmological simulations.

Given a SWIFT/Gadget HDF5 snapshot (evolved from split-type ICs), produces:

  Fig 1 — particle number distribution along x, by type
  Fig 2 — CIC density contrast δ  (x-y slice + y-averaged profile)
  Fig 3 — mass-weighted velocity  (x-y slice + y-averaged profile)
  Fig 4 — local position-dispersion σ_r  (x-y slice + y-averaged profile)
  Fig 5 — local velocity-dispersion σ_v  (x-y slice + y-averaged profile)

For Figs 2–5 the lower sub-panel shows the quantity averaged over y at the
chosen z-slice, plotted as a function of x.  A dashed vertical line marks the
initial left/right midplane (x = box/2) in every panel.

Usage:
    python3 tools/snapshot_analysis.py snapshot.hdf5 [options]

Options:
    --grid N          CIC grid resolution  (default: 256)
    --z-slice Z       z coordinate for the 2-D slice  (default: box/2)
    --n-neighbors K   KD-tree neighbours for dispersion  (default: 32)
    --nbins N         x-bins for the particle distribution figure  (default: 256)
    --vcomp COMP      velocity component: x | y | z | mag  (default: mag)
    --output-dir DIR  directory for saved PNGs  (default: same as snapshot)
    --no-dispersion   skip KD-tree step (Figs 4 & 5)
"""

import argparse
import os
import sys

import h5py
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────

def read_snapshot(path):
    """
    Read positions, velocities, and masses for all PartType groups present.

    Returns
    -------
    data : dict  {ptype_int -> {'pos': (N,3), 'vel': (N,3), 'mass': (N,)}}
    box  : float  box length (same units as Coordinates)
    redshift : float  snapshot redshift (z = 1/a − 1 if not stored directly)
    unit_label : str  human-readable length unit, e.g. '500 Mpc'
    """
    data = {}
    with h5py.File(path, 'r') as f:
        hdr        = dict(f['Header'].attrs)
        box_raw    = np.atleast_1d(np.array(hdr['BoxSize'], dtype=float))
        box        = float(box_raw[0])
        mass_table = np.array(hdr.get('MassTable', np.zeros(6)), dtype=float)

        # redshift: use stored value if present, otherwise derive from scale factor
        if 'Redshift' in hdr:
            redshift = float(hdr['Redshift'])
        elif 'Time' in hdr:
            a = float(hdr['Time'])
            redshift = 1.0 / a - 1.0 if a > 0 else 0.0
        else:
            redshift = 0.0
            print('  WARNING: no Redshift or Time in header, assuming z=0')

        # human-readable unit
        unit_label = 'code units'
        if 'Units' in f:
            cm_per = f['Units'].attrs.get('UnitLength_in_cm', None)
            if cm_per is not None:
                val = float(cm_per) / 3.085677581491367e24   # → Mpc
                unit_label = f'{val * box:.4g} Mpc (box)'

        for pt in range(6):
            key = f'PartType{pt}'
            if key not in f:
                continue
            grp = f[key]
            pos = np.array(grp['Coordinates'], dtype=np.float64)
            vel = np.array(grp['Velocities'],  dtype=np.float64)
            if 'Masses' in grp:
                mass = np.array(grp['Masses'], dtype=np.float64)
            elif mass_table[pt] > 0.0:
                mass = np.full(len(pos), mass_table[pt], dtype=np.float64)
            else:
                mass = np.ones(len(pos), dtype=np.float64)
            data[pt] = {'pos': pos, 'vel': vel, 'mass': mass}
            print(f'  PartType{pt}: {len(pos):>10,} particles   '
                  f'mass = {mass.mean():.4g}')

    return data, box, redshift, unit_label


# ─────────────────────────────────────────────────────────────────────────────
# CIC (Cloud-in-Cell) helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cic_deposit(pos, weights, ngrid, box):
    """
    Deposit scalar weights onto an ngrid³ CIC grid.
    Periodic boundaries.  Grid axes → (x, y, z).
    Returns float64 array of shape (ngrid, ngrid, ngrid).
    """
    cell = box / ngrid
    g    = np.zeros((ngrid, ngrid, ngrid), dtype=np.float64)

    xyz  = (pos % box) / cell           # fractional grid coords ∈ [0, ngrid)
    i0   = np.floor(xyz).astype(np.int32)
    d    = xyz - i0                     # offsets ∈ [0, 1)
    t    = 1.0 - d                      # complement offsets

    for sx, wx in ((0, t[:, 0]), (1, d[:, 0])):
        ix = (i0[:, 0] + sx) % ngrid
        for sy, wy in ((0, t[:, 1]), (1, d[:, 1])):
            iy = (i0[:, 1] + sy) % ngrid
            for sz, wz in ((0, t[:, 2]), (1, d[:, 2])):
                iz = (i0[:, 2] + sz) % ngrid
                np.add.at(g, (ix, iy, iz), wx * wy * wz * weights)
    return g


# ─────────────────────────────────────────────────────────────────────────────
# Field builders
# ─────────────────────────────────────────────────────────────────────────────

def build_density_field(data, ngrid, box):
    """
    CIC density contrast  δ = ρ/ρ̄ − 1.
    All particle types deposited with their physical masses so that
    low-resolution (high-mass) particles contribute proportionally.
    Returns (ngrid, ngrid, ngrid) float64.
    """
    rho = np.zeros((ngrid, ngrid, ngrid), dtype=np.float64)
    for d in data.values():
        rho += _cic_deposit(d['pos'], d['mass'], ngrid, box)
    rho_mean = rho.mean()
    return rho / rho_mean - 1.0


def build_velocity_field(data, ngrid, box, component='mag'):
    """
    Mass-weighted velocity on an ngrid³ CIC grid.
    component : 'x' | 'y' | 'z' | 'mag'
    Returns (ngrid, ngrid, ngrid) float64.
    """
    rho = np.zeros((ngrid, ngrid, ngrid), dtype=np.float64)
    gv  = [np.zeros((ngrid, ngrid, ngrid), dtype=np.float64) for _ in range(3)]

    for d in data.values():
        m = d['mass']
        rho += _cic_deposit(d['pos'], m, ngrid, box)
        for k in range(3):
            gv[k] += _cic_deposit(d['pos'], m * d['vel'][:, k], ngrid, box)

    mask = rho > 0.0
    safe = np.where(mask, rho, 1.0)
    vk   = [np.where(mask, gv[k] / safe, 0.0) for k in range(3)]

    if component == 'x':
        return vk[0]
    elif component == 'y':
        return vk[1]
    elif component == 'z':
        return vk[2]
    else:   # 'mag'
        return np.sqrt(vk[0]**2 + vk[1]**2 + vk[2]**2)


def build_dispersion_fields(data, ngrid, box, k=32):
    """
    Per-particle KD-tree dispersions, then deposited onto CIC grids.

    For each particle i, the k nearest neighbours (periodic box) are found.
    Position dispersion  σ_r,i = sqrt( mean_j |r_j − r_i|² )
    Velocity dispersion  σ_v,i = sqrt( Σ_j m_j|v_j−v_i|² / Σ_j m_j )
                                 mass-weighted over the k neighbours.

    Grid value = mass-weighted average of per-particle dispersions.

    Returns
    -------
    pd_grid : (ngrid, ngrid, ngrid)  position dispersion
    vd_grid : (ngrid, ngrid, ngrid)  velocity dispersion
    """
    all_pos  = np.concatenate([d['pos']  for d in data.values()], axis=0)
    all_vel  = np.concatenate([d['vel']  for d in data.values()], axis=0)
    all_mass = np.concatenate([d['mass'] for d in data.values()], axis=0)

    # Wrap positions into [0, box) for periodic KD-tree
    all_pos_w = all_pos % box

    N_total = len(all_pos_w)
    print(f'  Building KD-tree for {N_total:,} particles …')
    tree = cKDTree(all_pos_w, boxsize=box)

    print(f'  Querying k={k} nearest neighbours (workers=-1) …')
    # k+1 because index 0 is the particle itself (distance 0)
    dists, idx = tree.query(all_pos_w, k=k + 1, workers=-1)

    # Position dispersion: rms distance to neighbours (exclude self at col 0)
    pos_disp = np.sqrt(np.mean(dists[:, 1:]**2, axis=1))

    # Velocity dispersion: mass-weighted rms |v_j − v_i| over neighbours
    dv          = all_vel[idx[:, 1:]] - all_vel[:, np.newaxis, :]  # (N, k, 3)
    dv2         = np.sum(dv**2, axis=2)                             # (N, k)
    neigh_mass  = all_mass[idx[:, 1:]]                              # (N, k)
    sum_mj      = neigh_mass.sum(axis=1)                            # (N,)
    vel_disp    = np.sqrt((neigh_mass * dv2).sum(axis=1) / sum_mj)

    # Deposit as mass-weighted CIC fields
    rho    = _cic_deposit(all_pos_w, all_mass,              ngrid, box)
    g_pd   = _cic_deposit(all_pos_w, all_mass * pos_disp,  ngrid, box)
    g_vd   = _cic_deposit(all_pos_w, all_mass * vel_disp,  ngrid, box)

    mask   = rho > 0.0
    safe   = np.where(mask, rho, 1.0)
    pd_grid = np.where(mask, g_pd / safe, 0.0)
    vd_grid = np.where(mask, g_vd / safe, 0.0)

    return pd_grid, vd_grid


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

_MIDPLANE_KW = dict(ls='--', lw=1.4)


def _z_to_index(z_coord, ngrid, box):
    """Convert a physical z coordinate to the nearest grid index."""
    cell = box / ngrid
    return int(z_coord / cell) % ngrid


def plot_distribution(data, box, redshift, nbins, outdir, snap_name):
    """Fig 1 — particle count along x, by PartType."""
    bins   = np.linspace(0, box, nbins + 1)
    xc     = 0.5 * (bins[:-1] + bins[1:])
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(8, 4))
    for pt, d in sorted(data.items()):
        counts, _ = np.histogram(d['pos'][:, 0], bins=bins)
        ax.plot(xc, counts, label=f'PartType{pt}',
                color=colors[pt % 10], lw=1.5)

    ax.axvline(box / 2, color='k', **_MIDPLANE_KW, label='initial midplane')
    ax.set_xlim(0, box)
    ax.set_xlabel('x  [code units]')
    ax.set_ylabel('particle count per bin')
    ax.set_title(f'{snap_name}  —  particle distribution along x')
    ax.legend()
    ax.text(0.98, 0.97, f'z = {redshift:.4f}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10, bbox=dict(boxstyle='round,pad=0.3',
                                   fc='white', ec='0.7', alpha=0.8))
    fig.tight_layout()

    path = os.path.join(outdir, f'{snap_name}_fig1_distribution.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {path}')


def plot_field_figure(field, box, z_coord, ngrid, unit_label, redshift,
                      fig_num, title_main, cbar_label,
                      outdir, snap_name,
                      cmap='viridis', symlog=False, linthresh=1.0,
                      log_scale=False):
    """
    Two-panel figure:
      Top    — x-y colour-mesh slice at the specified z
      Bottom — y-averaged profile at that z-slice vs x
               (dashed midplane line in both panels)

    field     : (ngrid, ngrid, ngrid)  axes = (x, y, z)
    log_scale : if True, use LogNorm (all-positive field) or SymLogNorm
                (field with negative values); overrides symlog
    """
    iz     = _z_to_index(z_coord, ngrid, box)
    edges  = np.linspace(0, box, ngrid + 1)
    xc     = 0.5 * (edges[:-1] + edges[1:])

    # ── slice and profile ─────────────────────────────────────────────────────
    # field[ix, iy, iz] → slice2d shape (ngrid_x, ngrid_y)
    slice2d  = field[:, :, iz]
    # pcolormesh needs (ny, nx) when x is the horizontal axis
    img      = slice2d.T                    # shape (ngrid_y, ngrid_x)
    # y-average at this z-slice → 1-D profile along x
    profile  = slice2d.mean(axis=1)         # shape (ngrid_x,)

    # ── layout ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(9, 9))
    gs  = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.38)
    ax_img  = fig.add_subplot(gs[0])
    ax_prof = fig.add_subplot(gs[1])

    # ── colour-mesh ───────────────────────────────────────────────────────────
    if log_scale:
        if img.min() >= 0.0:
            # all-positive field: pure log scale, clip zeros to small positive
            vmin = img[img > 0].min() if (img > 0).any() else 1e-10
            norm = mcolors.LogNorm(vmin=vmin, vmax=img.max())
        else:
            # field has negative values: symmetric log
            vabs = max(abs(img.min()), abs(img.max()))
            lt   = max(abs(img[img != 0]).min(), 1e-10) if (img != 0).any() else 1e-10
            norm = mcolors.SymLogNorm(linthresh=lt,
                                      vmin=-vabs, vmax=vabs, base=10)
    elif symlog:
        vabs = max(abs(img.min()), abs(img.max()))
        norm = mcolors.SymLogNorm(linthresh=linthresh,
                                  vmin=-vabs, vmax=vabs, base=10)
    else:
        norm = None

    im = ax_img.pcolormesh(edges, edges, img,
                           cmap=cmap, norm=norm, rasterized=True)
    plt.colorbar(im, ax=ax_img, label=cbar_label, fraction=0.046, pad=0.04)
    ax_img.set_xlabel(f'x  [{unit_label}]')
    ax_img.set_ylabel(f'y  [{unit_label}]')
    ax_img.set_aspect('equal')
    z_phys = (iz + 0.5) * box / ngrid
    ax_img.set_title(f'{title_main}\n'
                     f'x-y slice at z ≈ {z_phys:.3g}  (iz = {iz})')
    ax_img.axvline(box / 2, color='white', **_MIDPLANE_KW,
                   label='initial midplane')
    ax_img.legend(fontsize=8, loc='upper left',
                  facecolor='0.2', labelcolor='white')
    ax_img.text(0.98, 0.97, f'z = {redshift:.4f}',
                transform=ax_img.transAxes, ha='right', va='top',
                fontsize=10, color='white',
                bbox=dict(boxstyle='round,pad=0.3',
                          fc='0.2', ec='0.5', alpha=0.8))

    # ── profile ───────────────────────────────────────────────────────────────
    ax_prof.plot(xc, profile, color='steelblue', lw=1.5)
    ax_prof.axvline(box / 2, color='k', **_MIDPLANE_KW, label='initial midplane')
    ax_prof.set_xlim(0, box)
    ax_prof.set_xlabel(f'x  [{unit_label}]')
    ax_prof.set_ylabel(f'⟨{cbar_label}⟩_y')
    ax_prof.set_title(f'y-averaged profile at iz = {iz}')
    ax_prof.legend(fontsize=8)

    fig.suptitle(f'{snap_name}  —  Fig {fig_num}', fontsize=11)

    # derive a safe filename token from the title (use first two words)
    words = title_main.lower().split()[:2]
    token = '_'.join(w.strip('|/σ ') for w in words if w.strip('|/σ '))
    path  = os.path.join(outdir,
                         f'{snap_name}_fig{fig_num}_{token}.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {path}')


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('snapshot',
                   help='HDF5 snapshot file')
    p.add_argument('--grid', type=int, default=256, metavar='N',
                   help='CIC grid resolution  (default: 256)')
    p.add_argument('--z-slice', type=float, default=None, metavar='Z',
                   help='z coordinate for the 2-D slice  (default: box/2)')
    p.add_argument('--n-neighbors', type=int, default=32, metavar='K',
                   help='KD-tree neighbours for dispersion  (default: 32)')
    p.add_argument('--nbins', type=int, default=256, metavar='N',
                   help='x-bins for particle distribution  (default: 256)')
    p.add_argument('--vcomp', choices=['x', 'y', 'z', 'mag'], default='mag',
                   help='velocity component to plot  (default: mag)')
    p.add_argument('--output-dir', default=None, metavar='DIR',
                   help='output directory  (default: snapshot directory)')
    p.add_argument('--no-dispersion', action='store_true',
                   help='skip KD-tree step (Figs 4 & 5)')
    p.add_argument('--log-velocity', action='store_true',
                   help='use log colour scale for velocity figures (Figs 3 & 5)')
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.snapshot):
        sys.exit(f'ERROR: file not found: {args.snapshot}')

    snap_name = os.path.splitext(os.path.basename(args.snapshot))[0]
    outdir    = args.output_dir or os.path.dirname(os.path.abspath(args.snapshot))
    os.makedirs(outdir, exist_ok=True)

    # ── load ──────────────────────────────────────────────────────────────────
    print(f'\n=== Reading {args.snapshot} ===')
    data, box, redshift, unit_label = read_snapshot(args.snapshot)
    if not data:
        sys.exit('ERROR: no particle data found in snapshot.')

    ngrid   = args.grid
    z_slice = args.z_slice if args.z_slice is not None else box / 2.0
    print(f'\nbox = {box:.4g}  [{unit_label}]   z = {redshift:.4f}   '
          f'grid = {ngrid}³   z-slice = {z_slice:.4g}   '
          f'vcomp = {args.vcomp}')

    # ── Fig 1 ─────────────────────────────────────────────────────────────────
    print('\n--- Fig 1: particle distribution along x ---')
    plot_distribution(data, box, redshift, nbins=args.nbins,
                      outdir=outdir, snap_name=snap_name)

    # ── CIC fields ────────────────────────────────────────────────────────────
    print(f'\n--- CIC density field ({ngrid}³) ---')
    delta = build_density_field(data, ngrid, box)

    print(f'\n--- CIC velocity field ({args.vcomp}) ---')
    vfield      = build_velocity_field(data, ngrid, box, component=args.vcomp)
    vcomp_label = {'x': 'vx', 'y': 'vy', 'z': 'vz', 'mag': '|v|'}[args.vcomp]

    # ── Fig 2 — δ ─────────────────────────────────────────────────────────────
    print('\n--- Fig 2: density contrast δ ---')
    plot_field_figure(delta, box, z_slice, ngrid, unit_label, redshift,
                      fig_num=2,
                      title_main='density contrast δ',
                      cbar_label='δ',
                      outdir=outdir, snap_name=snap_name,
                      cmap='RdBu_r', symlog=True, linthresh=0.1)

    # ── Fig 3 — velocity ──────────────────────────────────────────────────────
    print(f'\n--- Fig 3: velocity {vcomp_label} ---')
    plot_field_figure(vfield, box, z_slice, ngrid, unit_label, redshift,
                      fig_num=3,
                      title_main=f'velocity  {vcomp_label}',
                      cbar_label=vcomp_label,
                      outdir=outdir, snap_name=snap_name,
                      cmap='coolwarm',
                      log_scale=args.log_velocity)

    # ── KD-tree dispersion fields ─────────────────────────────────────────────
    if not args.no_dispersion:
        print(f'\n--- KD-tree dispersion fields (k = {args.n_neighbors}) ---')
        pd_grid, vd_grid = build_dispersion_fields(
            data, ngrid, box, k=args.n_neighbors)

        # ── Fig 4 — position dispersion ───────────────────────────────────────
        print('\n--- Fig 4: position dispersion σ_r ---')
        plot_field_figure(pd_grid, box, z_slice, ngrid, unit_label, redshift,
                          fig_num=4,
                          title_main='position dispersion  σ_r',
                          cbar_label='σ_r  [code units]',
                          outdir=outdir, snap_name=snap_name,
                          cmap='plasma')

        # ── Fig 5 — velocity dispersion ───────────────────────────────────────
        print('\n--- Fig 5: velocity dispersion σ_v ---')
        plot_field_figure(vd_grid, box, z_slice, ngrid, unit_label, redshift,
                          fig_num=5,
                          title_main='velocity dispersion  σ_v',
                          cbar_label='σ_v  [code units]',
                          outdir=outdir, snap_name=snap_name,
                          cmap='plasma',
                          log_scale=args.log_velocity)

    print(f'\nDone.  All figures saved to: {outdir}')


if __name__ == '__main__':
    main()
