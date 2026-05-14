#!/usr/bin/env python3
"""
check_ics.py — quick projection plots of a SWIFT HDF5 ICS file.

Reads particle coordinates directly with h5py and produces 2-D histogram
(density) projection plots for the xy, yz, and xz planes.

Usage:
    python3 check_ics.py ics.hdf5
    python3 check_ics.py ics.hdf5 -t 1
    python3 check_ics.py ics.hdf5 -t 1,2
    python3 check_ics.py ics.hdf5 -t 2 --width 0.5 --center 0.25 0.25 0.25
    python3 check_ics.py ics.hdf5 --list-types
"""

import argparse
import os
import sys

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


# ── argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(
        description='Quick projection plots of a SWIFT HDF5 ICS file')
    ap.add_argument('filename',
                    help='Input SWIFT HDF5 ICS file')
    ap.add_argument('-t', '--type', default='1',
                    help='Particle type(s), comma-separated (default: 1). '
                         'e.g.  -t 1   or   -t 1,2')
    ap.add_argument('-w', '--width', type=float, default=1.0,
                    help='Plot width as fraction of box size, 0 < w <= 1 '
                         '(default: 1.0 = full box)')
    ap.add_argument('-c', '--center', nargs=3, type=float, default=None,
                    metavar=('X', 'Y', 'Z'),
                    help='Plot centre as fractions of box size '
                         '(default: 0.5 0.5 0.5 = box centre)')
    ap.add_argument('--bins', type=int, default=512,
                    help='Number of histogram bins per axis (default: 512)')
    ap.add_argument('--cmap', default='inferno',
                    help='Matplotlib colormap (default: inferno)')
    ap.add_argument('--zlim', nargs=2, type=float, default=None,
                    metavar=('ZMIN', 'ZMAX'),
                    help='Colorbar (count) limits, e.g. --zlim 1 1000 '
                         '(default: auto)')
    ap.add_argument('-o', '--output', default='.',
                    help='Output directory for PNG files (default: .)')
    ap.add_argument('--list-types', action='store_true',
                    help='Print available PartType groups and particle counts, then exit')
    return ap.parse_args()


# ── helpers ───────────────────────────────────────────────────────────────────

def read_header(f):
    """Return (box_size, length_unit_label) from the HDF5 file."""
    hdr = f['Header'].attrs
    box = np.array(hdr.get('BoxSize', [1.0, 1.0, 1.0]))
    if box.ndim == 0:
        box = np.array([float(box)] * 3)

    # try to get a human-readable unit label from the Units group
    unit_label = 'code units'
    if 'Units' in f:
        u = f['Units'].attrs
        # monofonIC writes UnitLength_in_cm
        cm_per_unit = u.get('UnitLength_in_cm', None)
        if cm_per_unit is not None:
            mpc_in_cm = 3.085677581491367e24
            val = float(cm_per_unit) / mpc_in_cm
            if abs(val - round(val)) < 0.01:
                unit_label = f'{round(val):.0f} Mpc'
            else:
                unit_label = f'{val:.4g} Mpc'

    return box, unit_label


def list_types(f):
    """Print available PartType groups and their particle counts."""
    hdr = f['Header'].attrs
    npart = np.array(hdr.get('NumPart_Total', []))
    print(f"  {'Group':<12}  {'N particles':>14}")
    print(f"  {'-'*12}  {'-'*14}")
    for key in sorted(f.keys()):
        if not key.startswith('PartType'):
            continue
        idx = int(key[8:])
        n = int(npart[idx]) if idx < len(npart) else '?'
        print(f"  {key:<12}  {n:>14,}")


CHUNK = 10_000_000   # particles per read — ~120 MB at float32 xyz


def npart_in_file(f, ptype):
    """Return number of particles for PartTypeN, or 0 if not present."""
    key = f'PartType{ptype}/Coordinates'
    if key not in f:
        return 0
    return f[key].shape[0]


def build_histogram(dset, axis_idx, lo, hi, bins, chunk=CHUNK):
    """
    Build a 2-D histogram by streaming the coordinate dataset in chunks.
    Never holds more than `chunk` particles in RAM at once.

    dset     : open h5py dataset, shape (N, 3)
    axis_idx : axis to project ALONG (0=x, 1=y, 2=z)
    lo, hi   : 3-element arrays — window bounds in code units
    bins     : number of bins per axis
    """
    plot_axes = [a for a in range(3) if a != axis_idx]
    ax0, ax1 = plot_axes

    edges_x = np.linspace(lo[ax0], hi[ax0], bins + 1)
    edges_y = np.linspace(lo[ax1], hi[ax1], bins + 1)
    H = np.zeros((bins, bins), dtype=np.float64)

    N = dset.shape[0]
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        coords = dset[start:end, :]           # read one chunk

        # apply window filter on both plot axes
        mask = np.ones(end - start, dtype=bool)
        for a in plot_axes:
            mask &= (coords[:, a] >= lo[a]) & (coords[:, a] <= hi[a])
        c = coords[mask]

        if len(c) == 0:
            continue

        h, _, _ = np.histogram2d(c[:, ax0], c[:, ax1],
                                 bins=[edges_x, edges_y])
        H += h

    return H, edges_x, edges_y


def make_projection(dset, axis_idx, lo, hi, bins,
                    cmap, zlim, xlabel, ylabel, title, out_path):
    """
    Build and save one 2-D projection plot.

    axis_idx : axis to project ALONG (0=x, 1=y, 2=z)
    """
    plot_axes = [a for a in range(3) if a != axis_idx]
    ax0, ax1 = plot_axes

    H, edges_x, edges_y = build_histogram(dset, axis_idx, lo, hi, bins)

    if H.max() == 0:
        print(f"  WARNING: no particles in window for {title}, skipping.")
        return

    vmin = zlim[0] if zlim else max(H[H > 0].min(), 1)
    vmax = zlim[1] if zlim else H.max()

    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(
        H.T,
        origin='lower',
        extent=[edges_x[0], edges_x[-1], edges_y[0], edges_y[-1]],
        norm=LogNorm(vmin=vmin, vmax=vmax),
        cmap=cmap,
        interpolation='nearest',
        aspect='equal',
    )
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label('particle count per pixel')

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if not os.path.exists(args.filename):
        print(f"ERROR: file not found: {args.filename}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.filename))[0]

    with h5py.File(args.filename, 'r') as f:

        print(f"File    : {args.filename}")
        box, unit_label = read_header(f)
        print(f"  Box   : {box[0]:.4g} x {box[1]:.4g} x {box[2]:.4g}  [{unit_label}]")

        if args.list_types:
            list_types(f)
            return

        ptypes = [t.strip() for t in args.type.split(',')]

        # validate
        for pt in ptypes:
            if f'PartType{pt}' not in f:
                print(f"ERROR: PartType{pt} not in file.")
                list_types(f)
                sys.exit(1)

        # centre and half-width in code units
        if args.center is not None:
            cen = np.array([args.center[i] * box[i] for i in range(3)])
        else:
            cen = box / 2.0
        half_w = args.width * box / 2.0

        axis_info = [
            # (project_along, horiz_axis, vert_axis, plane_label)
            (2, 'x', 'y', 'xy'),
            (0, 'y', 'z', 'yz'),
            (1, 'x', 'z', 'xz'),
        ]
        axis_labels = ['x', 'y', 'z']

        for pt in ptypes:
            print(f"\n  [PartType{pt}]")
            coord_key = f'PartType{pt}/Coordinates'
            if coord_key not in f:
                print(f"    no coordinates found, skipping.")
                continue
            dset = f[coord_key]
            N = dset.shape[0]
            mem_mb = N * 3 * dset.dtype.itemsize / 1024**2
            print(f"    {N:,} particles  "
                  f"(coords {mem_mb:.0f} MB if loaded at once; "
                  f"reading in {CHUNK//1_000_000}M-particle chunks)")

            lo = cen - half_w
            hi = cen + half_w

            for proj_axis, hlabel, vlabel, plane in axis_info:
                print(f"    {plane} plane ...", end='', flush=True)

                title = (f"PartType{pt}  —  {plane} projection\n"
                         f"N={N:,}   w={args.width:.2f} box")
                xlabel = f"{hlabel}  [{unit_label}]"
                ylabel = f"{vlabel}  [{unit_label}]"

                fname = f"{base}_PartType{pt}_{plane}.png"
                fpath = os.path.join(args.output, fname)

                make_projection(
                    dset, proj_axis, lo, hi,
                    args.bins, args.cmap, args.zlim,
                    xlabel, ylabel, title, fpath)

                print(f"  →  {fpath}")

    print(f"\nDone.")


if __name__ == '__main__':
    main()
