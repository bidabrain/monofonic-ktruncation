#!/usr/bin/env python3
"""
snapshot_compare.py
Side-by-side comparison of two cosmological snapshots.

For each diagnostic from snapshot_analysis.py, produces a comparison figure:

  Fig 1 — particle distribution along x  (both snapshots on same axes)
  Fig 2 — density contrast δ             (snap1 | snap2 | diff, + profiles)
  Fig 3 — mass-weighted velocity         (snap1 | snap2 | diff, + profiles)
  Fig 4 — position dispersion σ_r        (snap1 | snap2 | diff, + profiles)
  Fig 5 — velocity dispersion σ_v        (snap1 | snap2 | diff, + profiles)

Layout for Figs 2–5:
  ┌─────────────┬─────────────┬──────────────┐
  │  snap1 map  │  snap2 map  │  diff map    │  ← x-y slice at chosen z
  ├─────────────┴─────────────┴──────────────┤
  │   profiles: snap1 and snap2 on same axes │  ← y-averaged at same z
  └──────────────────────────────────────────┘

The difference map shows  field2 − field1  with a diverging colormap.
A dashed vertical line marks the initial midplane (x = box/2) in every panel.

Usage:
    python3 tools/snapshot_compare.py snap1.hdf5 snap2.hdf5 [options]

Options:
    --labels A B      legend labels for the two snapshots  (default: filenames)
    --grid N          CIC grid resolution  (default: 256)
    --z-slice Z       z coordinate for the 2-D slice  (default: box/2)
    --n-neighbors K   KD-tree neighbours for dispersion  (default: 32)
    --nbins N         x-bins for the particle distribution figure  (default: 256)
    --vcomp COMP      velocity component: x | y | z | mag  (default: mag)
    --output-dir DIR  directory for saved PNGs  (default: current directory)
    --no-dispersion   skip KD-tree step (Figs 4 & 5)
    --log-velocity    use log colour scale for velocity figures (Figs 3 & 5)
"""

import argparse
import os
import sys

# ── import computation functions from snapshot_analysis ──────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from snapshot_analysis import (
    read_snapshot,
    build_density_field,
    build_velocity_field,
    build_dispersion_fields,
    _z_to_index,
    _MIDPLANE_KW,
)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ─────────────────────────────────────────────────────────────────────────────
# Colour-norm helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_norm(img, symlog=False, linthresh=1.0, log_scale=False):
    """Return a matplotlib Normalize instance for the given image array."""
    if log_scale:
        if img.min() >= 0.0:
            vmin = img[img > 0].min() if (img > 0).any() else 1e-10
            return mcolors.LogNorm(vmin=vmin, vmax=img.max())
        else:
            vabs = max(abs(img.min()), abs(img.max()))
            lt   = max(abs(img[img != 0]).min(), 1e-10) if (img != 0).any() else 1e-10
            return mcolors.SymLogNorm(linthresh=lt, vmin=-vabs, vmax=vabs, base=10)
    elif symlog:
        vabs = max(abs(img.min()), abs(img.max()))
        return mcolors.SymLogNorm(linthresh=linthresh,
                                  vmin=-vabs, vmax=vabs, base=10)
    return None


def _diff_norm(diff):
    """Symmetric norm centred at 0 for the difference map."""
    vabs = max(abs(diff.min()), abs(diff.max()))
    if vabs == 0:
        return None
    return mcolors.TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 — distribution comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_distribution_compare(data1, data2, box, z1, z2,
                               nbins, label1, label2, outdir, out_base):
    bins   = np.linspace(0, box, nbins + 1)
    xc     = 0.5 * (bins[:-1] + bins[1:])
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(9, 4))

    ptypes = sorted(set(data1) | set(data2))
    for pt in ptypes:
        c = colors[pt % 10]
        if pt in data1:
            counts, _ = np.histogram(data1[pt]['pos'][:, 0], bins=bins)
            ax.plot(xc, counts, color=c, ls='-',  lw=1.5,
                    label=f'{label1}  PartType{pt}')
        if pt in data2:
            counts, _ = np.histogram(data2[pt]['pos'][:, 0], bins=bins)
            ax.plot(xc, counts, color=c, ls='--', lw=1.5,
                    label=f'{label2}  PartType{pt}')

    ax.axvline(box / 2, color='k', **_MIDPLANE_KW, label='initial midplane')
    ax.set_xlim(0, box)
    ax.set_xlabel('x  [code units]')
    ax.set_ylabel('particle count per bin')
    ax.set_title('particle distribution along x  —  comparison\n'
                 f'{label1} (solid, z={z1:.4f})   vs   '
                 f'{label2} (dashed, z={z2:.4f})')
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()

    path = os.path.join(outdir, f'{out_base}_fig1_distribution.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved  {path}')


# ─────────────────────────────────────────────────────────────────────────────
# Figs 2–5 — field comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_field_compare(field1, field2, box, z_coord, ngrid, unit_label,
                       z1, z2, label1, label2,
                       fig_num, title_main, cbar_label,
                       outdir, out_base,
                       cmap='viridis', symlog=False, linthresh=1.0,
                       log_scale=False):
    """
    Three-column top row (snap1 | snap2 | diff) + one-row profile panel.

    field1, field2 : (ngrid, ngrid, ngrid)  axes = (x, y, z)
    """
    iz      = _z_to_index(z_coord, ngrid, box)
    edges   = np.linspace(0, box, ngrid + 1)
    xc      = 0.5 * (edges[:-1] + edges[1:])
    z_phys  = (iz + 0.5) * box / ngrid

    # ── slices ────────────────────────────────────────────────────────────────
    img1    = field1[:, :, iz].T          # (ny, nx)
    img2    = field2[:, :, iz].T
    diff    = (field2[:, :, iz] - field1[:, :, iz]).T

    prof1   = field1[:, :, iz].mean(axis=1)   # y-averaged profile (nx,)
    prof2   = field2[:, :, iz].mean(axis=1)

    # ── norms ─────────────────────────────────────────────────────────────────
    # Use shared norm across snap1 and snap2 so colours are comparable
    combined   = np.concatenate([img1.ravel(), img2.ravel()])
    norm_share = _make_norm(combined, symlog=symlog, linthresh=linthresh,
                            log_scale=log_scale)
    norm_diff  = _diff_norm(diff)

    # ── layout ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 8))
    gs  = fig.add_gridspec(2, 3, height_ratios=[3, 1], hspace=0.38, wspace=0.35)

    ax1   = fig.add_subplot(gs[0, 0])
    ax2   = fig.add_subplot(gs[0, 1])
    axd   = fig.add_subplot(gs[0, 2])
    axp   = fig.add_subplot(gs[1, :])       # profile spans all 3 columns

    _MIDPLANE_KW_W = dict(ls='--', lw=1.4)  # white version for colour maps

    def _draw_map(ax, img, norm, cmap_, title, ztext):
        im = ax.pcolormesh(edges, edges, img,
                           cmap=cmap_, norm=norm, rasterized=True)
        plt.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
        ax.set_xlabel(f'x  [{unit_label}]')
        ax.set_ylabel(f'y  [{unit_label}]')
        ax.set_aspect('equal')
        ax.set_title(title)
        ax.axvline(box / 2, color='white', **_MIDPLANE_KW_W)
        ax.text(0.98, 0.97, ztext, transform=ax.transAxes,
                ha='right', va='top', fontsize=9, color='white',
                bbox=dict(boxstyle='round,pad=0.3', fc='0.2', ec='0.5', alpha=0.8))

    _draw_map(ax1, img1, norm_share, cmap,
              f'{label1}', f'z = {z1:.4f}')
    _draw_map(ax2, img2, norm_share, cmap,
              f'{label2}', f'z = {z2:.4f}')
    _draw_map(axd, diff, norm_diff, 'RdBu_r',
              f'diff  ({label2} − {label1})', f'z-slice ≈ {z_phys:.3g}')

    # ── profiles ──────────────────────────────────────────────────────────────
    axp.plot(xc, prof1, color='steelblue', lw=1.5, label=f'{label1}  (z={z1:.4f})')
    axp.plot(xc, prof2, color='tomato',    lw=1.5, ls='--',
             label=f'{label2}  (z={z2:.4f})')
    axp.axvline(box / 2, color='k', **_MIDPLANE_KW)
    axp.set_xlim(0, box)
    axp.set_xlabel(f'x  [{unit_label}]')
    axp.set_ylabel(f'⟨{cbar_label}⟩_y')
    axp.set_title(f'y-averaged profile at iz = {iz}')
    axp.legend(fontsize=8)

    fig.suptitle(f'{title_main}  —  comparison  (Fig {fig_num})', fontsize=12)

    words  = title_main.lower().split()[:2]
    token  = '_'.join(w.strip('|/σ ') for w in words if w.strip('|/σ '))
    path   = os.path.join(outdir, f'{out_base}_fig{fig_num}_{token}.png')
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
    p.add_argument('snapshot1', help='first HDF5 snapshot')
    p.add_argument('snapshot2', help='second HDF5 snapshot')
    p.add_argument('--labels', nargs=2, metavar=('A', 'B'), default=None,
                   help='legend labels for the two snapshots')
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
                   help='output directory  (default: current directory)')
    p.add_argument('--no-dispersion', action='store_true',
                   help='skip KD-tree step (Figs 4 & 5)')
    p.add_argument('--log-velocity', action='store_true',
                   help='use log colour scale for velocity figures (Figs 3 & 5)')
    return p.parse_args()


def main():
    args = parse_args()

    for path in (args.snapshot1, args.snapshot2):
        if not os.path.isfile(path):
            sys.exit(f'ERROR: file not found: {path}')

    label1 = (args.labels[0] if args.labels
               else os.path.splitext(os.path.basename(args.snapshot1))[0])
    label2 = (args.labels[1] if args.labels
               else os.path.splitext(os.path.basename(args.snapshot2))[0])
    out_base = f'compare_{label1}_vs_{label2}'
    outdir   = args.output_dir or os.getcwd()
    os.makedirs(outdir, exist_ok=True)

    # ── load ──────────────────────────────────────────────────────────────────
    print(f'\n=== Reading {args.snapshot1}  [{label1}] ===')
    data1, box1, z1, unit1 = read_snapshot(args.snapshot1)

    print(f'\n=== Reading {args.snapshot2}  [{label2}] ===')
    data2, box2, z2, unit2 = read_snapshot(args.snapshot2)

    if abs(box1 - box2) / box1 > 1e-4:
        print(f'WARNING: box sizes differ ({box1:.4g} vs {box2:.4g}); '
              f'using box1 = {box1:.4g}')
    box      = box1
    unit_label = unit1

    ngrid   = args.grid
    z_slice = args.z_slice if args.z_slice is not None else box / 2.0
    print(f'\nbox = {box:.4g}  grid = {ngrid}³  '
          f'z-slice = {z_slice:.4g}  vcomp = {args.vcomp}')
    print(f'z1 = {z1:.4f}   z2 = {z2:.4f}')

    # ── Fig 1 ─────────────────────────────────────────────────────────────────
    print('\n--- Fig 1: particle distribution ---')
    plot_distribution_compare(data1, data2, box, z1, z2,
                               nbins=args.nbins,
                               label1=label1, label2=label2,
                               outdir=outdir, out_base=out_base)

    # ── CIC fields ────────────────────────────────────────────────────────────
    print(f'\n--- CIC density fields ({ngrid}³) ---')
    delta1 = build_density_field(data1, ngrid, box)
    delta2 = build_density_field(data2, ngrid, box)

    vcomp_label = {'x': 'vx', 'y': 'vy', 'z': 'vz', 'mag': '|v|'}[args.vcomp]
    print(f'\n--- CIC velocity fields ({args.vcomp}) ---')
    vel1 = build_velocity_field(data1, ngrid, box, component=args.vcomp)
    vel2 = build_velocity_field(data2, ngrid, box, component=args.vcomp)

    # ── Fig 2 — δ ─────────────────────────────────────────────────────────────
    print('\n--- Fig 2: density contrast δ ---')
    plot_field_compare(delta1, delta2, box, z_slice, ngrid, unit_label,
                       z1, z2, label1, label2,
                       fig_num=2,
                       title_main='density contrast δ',
                       cbar_label='δ',
                       outdir=outdir, out_base=out_base,
                       cmap='RdBu_r', symlog=True, linthresh=0.1)

    # ── Fig 3 — velocity ──────────────────────────────────────────────────────
    print(f'\n--- Fig 3: velocity {vcomp_label} ---')
    plot_field_compare(vel1, vel2, box, z_slice, ngrid, unit_label,
                       z1, z2, label1, label2,
                       fig_num=3,
                       title_main=f'velocity  {vcomp_label}',
                       cbar_label=vcomp_label,
                       outdir=outdir, out_base=out_base,
                       cmap='coolwarm',
                       log_scale=args.log_velocity)

    # ── KD-tree dispersion fields ─────────────────────────────────────────────
    if not args.no_dispersion:
        print(f'\n--- KD-tree dispersion fields snap1 (k={args.n_neighbors}) ---')
        pd1, vd1 = build_dispersion_fields(data1, ngrid, box, k=args.n_neighbors)

        print(f'\n--- KD-tree dispersion fields snap2 (k={args.n_neighbors}) ---')
        pd2, vd2 = build_dispersion_fields(data2, ngrid, box, k=args.n_neighbors)

        # ── Fig 4 — position dispersion ───────────────────────────────────────
        print('\n--- Fig 4: position dispersion σ_r ---')
        plot_field_compare(pd1, pd2, box, z_slice, ngrid, unit_label,
                           z1, z2, label1, label2,
                           fig_num=4,
                           title_main='position dispersion  σ_r',
                           cbar_label='σ_r  [code units]',
                           outdir=outdir, out_base=out_base,
                           cmap='plasma')

        # ── Fig 5 — velocity dispersion ───────────────────────────────────────
        print('\n--- Fig 5: velocity dispersion σ_v ---')
        plot_field_compare(vd1, vd2, box, z_slice, ngrid, unit_label,
                           z1, z2, label1, label2,
                           fig_num=5,
                           title_main='velocity dispersion  σ_v',
                           cbar_label='σ_v  [code units]',
                           outdir=outdir, out_base=out_base,
                           cmap='plasma',
                           log_scale=args.log_velocity)

    print(f'\nDone.  All figures saved to: {outdir}')


if __name__ == '__main__':
    main()
