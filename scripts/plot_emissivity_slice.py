"""Plot native emissivity slices with a temperature-selected close-up.

Usage: python3 scripts/plot_emissivity_slice.py [slice.h5]
"""
from pathlib import Path
import argparse
import hashlib
import json

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
import numpy as np
from scipy import ndimage as ndi

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', nargs='?', type=Path, default=REPO / 'results/emission/512_eta2e-3/slices/emissivity_midplane_schure_fi_00010.h5')
    args = parser.parse_args()
    with h5py.File(args.cache) as f:
        meta = {k: v.decode() if isinstance(v, bytes) else v.item() if isinstance(v, np.generic) else v for k, v in f.attrs.items()}
        x, y = f['x_kpc'][:], f['y_kpc'][:]
        T, H, X = (f[k][:] for k in ('temperature_K', 'halpha_erg_cm3_s', 'xray_erg_cm3_s'))
    assert meta['array_axes_h5py'] == 'y,x'
    assert T.shape == H.shape == X.shape == (len(y), len(x))
    dx = float(np.diff(x)[0]); assert np.allclose(np.diff(x), dx) and np.allclose(np.diff(y), dx)
    cold = T < meta['T_cold_cut_K']
    labels, count = ndi.label(cold, structure=ndi.generate_binary_structure(2, 1))
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    label = int(sizes.argmax()); component = labels == label
    # Largest displayed 4-connected cold component; deepest interior cell.
    distance = ndi.distance_transform_edt(component)
    cy, cx = map(int, np.unravel_index(np.argmax(distance), distance.shape))
    spans = []
    for axis, center, row in [('x', cx, cold[cy, :]), ('y', cy, cold[:, cx])]:
        lo = hi = center
        while lo > 0 and row[lo - 1]: lo -= 1
        while hi + 1 < len(row) and row[hi + 1]: hi += 1
        spans.append((hi - lo + 1, axis, lo, hi))
    _, axis, lo, hi = min(spans, key=lambda v: (v[0], v[1]))
    # Select the positive boundary of the shorter crossing using temperature alone.
    if axis == 'x': edge_x, edge_y = hi + 1, cy
    else: edge_x, edge_y = cx, hi + 1
    half = 16
    assert half <= edge_x <= len(x) - half and half <= edge_y <= len(y) - half, 'Selected boundary requires a periodic crop; do not substitute a different filament.'
    xs = slice(edge_x - half, edge_x + half)
    ys = slice(edge_y - half, edge_y + half)
    extent = [x[0] - dx/2, x[-1] + dx/2, y[0] - dx/2, y[-1] + dx/2]
    zoom_extent = [x[xs.start] - dx/2, x[xs.stop-1] + dx/2, y[ys.start] - dx/2, y[ys.stop-1] + dx/2]
    limits = [np.log10(np.percentile(a, meta['percentile_hi'])) for a in (H, X)]
    lows = [v - meta['stretch_dex'] for v in limits]
    ha_color, xr_color = '#ee6148', '#159fd0'
    cmaps = [LinearSegmentedColormap.from_list('ha', ['#070709', '#6b1027', '#ea503b', '#ffe3c5']),
             LinearSegmentedColormap.from_list('xr', ['#070709', '#103e75', '#16a9cc', '#d5ffff'])]
    log_fields = [np.log10(np.maximum(a, np.finfo(float).tiny)) for a in (H, X)]
    stretch = [np.clip((a - low) / meta['stretch_dex'], 0, 1) for a, low in zip(log_fields, lows)]
    rgb = np.clip(stretch[0][..., None] * np.array([1., .18, .10]) + stretch[1][..., None] * np.array([0., .72, 1.]), 0, 1)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10, 'savefig.facecolor': 'white'})
    title = f"{meta['job']}  |  snapshot {meta['snapshot_index']:05d}  |  z = {meta['slice_coordinate_kpc']:.7f} kpc  |  native cells = {meta['dx_pc']:.3f} pc"
    root = args.cache.parent
    stem = f"emissivity_slice_schure_fi_{meta['snapshot_index']:05d}"
    outputs = []

    fig, axs = plt.subplots(1, 3, figsize=(14.8, 5.9))
    fig.subplots_adjust(left=.055, right=.975, bottom=.22, top=.83, wspace=.27)
    fig.suptitle('Matched intrinsic emissivity slices', y=.99, fontsize=17)
    fig.text(.5, .905, title, ha='center', fontsize=10)
    for i, (ax, field, ttl) in enumerate(zip(axs, log_fields + [T], [r'H$\alpha$', 'Soft X-ray (0.5–2 keV)', 'Temperature'])):
        if i < 2:
            im = ax.imshow(field, origin='lower', extent=extent, cmap=cmaps[i], vmin=lows[i], vmax=limits[i], interpolation='nearest')
            label_cb = r'$\log_{10}\,\epsilon$  [erg cm$^{-3}$ s$^{-1}$]'
        else:
            im = ax.imshow(field, origin='lower', extent=extent, cmap='coolwarm', norm=LogNorm(1e2, 1e8), interpolation='nearest')
            label_cb = 'Temperature [K]'
        ax.add_patch(Rectangle((zoom_extent[0], zoom_extent[2]), zoom_extent[1]-zoom_extent[0], zoom_extent[3]-zoom_extent[2], fill=False, edgecolor='white' if i<2 else 'black', linewidth=1.5))
        ax.set(title=ttl, xlabel='x [kpc]', ylabel='y [kpc]', xlim=extent[:2], ylim=extent[2:])
        cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.055, pad=.14)
        cb.set_label(label_cb)
    fig.text(.055, .055, 'White/black box: the same temperature-selected interface shown in the close-up. Single cell layer; no line-of-sight integration or smoothing.\n'
             'Fiducial schure_fi. Each emissivity scale spans 3 dex below its full-plane 99.5th percentile. Coefficients clamp below 10⁴ K.', fontsize=9, va='bottom')
    dest = root / f'{stem}_overview.png'; fig.savefig(dest, dpi=190); plt.close(fig); outputs.append(dest)

    # Native-cell line samples through the selected interface, no interpolation.
    if axis == 'x':
        indices = np.arange(xs.start, xs.stop); h, q, t = H[cy, xs], X[cy, xs], T[cy, xs]
        d = (x[xs] - (x[hi] + dx/2)) * 1000
        line_x, line_y = [zoom_extent[0], zoom_extent[1]], [y[cy], y[cy]]
    else:
        indices = np.arange(ys.start, ys.stop); h, q, t = H[ys, cx], X[ys, cx], T[ys, cx]
        d = (y[ys] - (y[hi] + dx/2)) * 1000
        line_x, line_y = [x[cx], x[cx]], [zoom_extent[2], zoom_extent[3]]
    ih, ix = int(np.argmax(h)), int(np.argmax(q))
    fig = plt.figure(figsize=(14.8, 9.0))
    grid = fig.add_gridspec(2, 3, left=.065, right=.935, bottom=.20, top=.865, hspace=.61, wspace=.30, height_ratios=[1.15, .8])
    fig.suptitle('Hα and soft X-rays across one filament boundary', y=.978, fontsize=18)
    fig.text(.5, .937, title, ha='center', fontsize=10)
    fig.text(.5, .904, '32 × 32 native cells (500 × 500 pc)  •  white contour: boundary of T < 30,000 K cells  •  dashed line: profile below', ha='center', fontsize=10)
    for i, ttl in enumerate([r'H$\alpha$ emissivity', 'Soft X-ray emissivity', 'Hα (orange) + X-ray (cyan)']):
        ax = fig.add_subplot(grid[0, i])
        field = log_fields[i][ys, xs] if i < 2 else rgb[ys, xs]
        kwargs = dict(cmap=cmaps[i], vmin=lows[i], vmax=limits[i]) if i < 2 else {}
        im = ax.imshow(field, origin='lower', extent=zoom_extent, interpolation='nearest', **kwargs)
        ax.contour(x[xs], y[ys], cold[ys, xs].astype(float), levels=[.5], colors='white', linewidths=.85)
        ax.plot(line_x, line_y, color='white', linestyle=(0,(4,3)), linewidth=1.05)
        ax.set(title=ttl, xlabel='x [kpc]', ylabel='y [kpc]', xlim=zoom_extent[:2], ylim=zoom_extent[2:])
        ax.tick_params(labelsize=9)
        if i < 2:
            cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.05, pad=.19)
            cb.set_label(r'$\log_{10}\,\epsilon$  [erg cm$^{-3}$ s$^{-1}$]', fontsize=9)
        else:
            # Reserve the same colorbar space so all three image boxes match.
            cb = fig.colorbar(matplotlib.cm.ScalarMappable(), ax=ax, orientation='horizontal', fraction=.05, pad=.19)
            cb.ax.set_visible(False)
            ax.text(.5, -.27, 'Same full-plane stretches as the separate maps.\nColour compares position, not Hα/X-ray power.', transform=ax.transAxes, ha='center', va='top', fontsize=9)
    ax = fig.add_subplot(grid[1, :])
    ax.axvspan(d[0]-meta['dx_pc']/2, 0, color='#e8e9ed', zorder=0)
    ax.axvline(0, color='#737a87', linestyle='--', linewidth=1)
    ax.step(d, h/h.max(), where='mid', color=ha_color, linewidth=2.2, label='Hα / its line maximum')
    ax.step(d, q/q.max(), where='mid', color=xr_color, linewidth=2.2, label='X-ray / its line maximum')
    ax.scatter([d[ih]], [1], color=ha_color, s=35, zorder=5)
    ax.scatter([d[ix]], [1], color=xr_color, s=35, zorder=5)
    ax.set(yscale='log', ylim=(1e-5, 4), xlim=(d[0]-meta['dx_pc']/2, d[-1]+meta['dx_pc']/2),
           xlabel=f'Distance along +{axis} from the cold/hot cell face [pc]', ylabel='Emissivity / line maximum')
    ax.set_title('Native-cell profile along the dashed line', loc='left', fontsize=12, pad=12)
    ax.text(.02, .92, 'Cold interior', transform=ax.transAxes, fontsize=10, va='top')
    ax.text(.98, .92, 'Hot exterior', transform=ax.transAxes, fontsize=10, va='top', ha='right')
    tax = ax.twinx()
    tax.step(d, t, where='mid', color='#555c65', linewidth=1.2, linestyle=':', label='Temperature')
    tax.set(yscale='log', ylim=(1e2, 4e8), ylabel='Temperature [K]')
    handles, labels1 = ax.get_legend_handles_labels(); ht, lt = tax.get_legend_handles_labels()
    ax.legend(handles+ht, labels1+lt, loc='lower right', framealpha=.96, fontsize=9)
    fig.text(.065, .04, f'Line peaks: Hα at {d[ih]:+.2f} pc (T = {t[ih]:.2e} K); X-ray at {d[ix]:+.2f} pc (T = {t[ix]:.2e} K). '
             f'Separation = {abs(d[ix]-d[ih]):.3f} pc = {abs(int(indices[ix])-int(indices[ih]))} cells.\n'
             'This local ordering is visible at native resolution; the cell-scale offset is not a converged skin thickness. '
             'Below-10⁴ K coefficients remain clamped.\n'
             'Selection uses temperature geometry only: largest cold component, deepest interior cell, shorter Cartesian crossing, positive-direction boundary.', fontsize=9, va='bottom', linespacing=1.55)
    dest = root / f'{stem}_closeup.png'; fig.savefig(dest, dpi=190); plt.close(fig); outputs.append(dest)

    profile = np.column_stack([indices, d, t, h, q])
    np.savetxt(root/f'{stem}_profile.tsv', profile, delimiter='\t', header=f'{axis}_index_zero_based\tdistance_pc\ttemperature_K\thalpha_erg_cm3_s\txray_erg_cm3_s', comments='', fmt=['%d','%.9g','%.12e','%.12e','%.12e'])
    result = {'input':meta, 'cache_sha256':hashlib.sha256(args.cache.read_bytes()).hexdigest(),
              'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'selection':'largest displayed 4-connected cold component; deepest interior cell; shorter Cartesian crossing; positive-direction boundary',
              'periodicity_note':'Components are labelled within this displayed 2-D plane without edge wrapping; this is an illustrative section, not a 3-D structure catalogue.',
              'cold_component_area_cells':int(sizes[label]), 'core_xy_zero_based':[int(cx),int(cy)],
              'line_axis':axis, 'core_cold_interval_zero_based':[int(lo),int(hi)],
              'zoom_x_index_range_zero_based':[xs.start,xs.stop-1], 'zoom_y_index_range_zero_based':[ys.start,ys.stop-1],
              'emissivity_log10_display_ranges':{'halpha':[lows[0],limits[0]],'xray':[lows[1],limits[1]]},
              'line_peaks':{'halpha_distance_pc':float(d[ih]),'xray_distance_pc':float(d[ix]),
                            'halpha_temperature_K':float(t[ih]),'xray_temperature_K':float(t[ix]),
                            'halpha_erg_cm3_s':float(h[ih]),'xray_erg_cm3_s':float(q[ix]),
                            'separation_pc':float(abs(d[ix]-d[ih])),'separation_cells':int(abs(indices[ix]-indices[ih]))},
              'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs}}
    (root/f'{stem}_metadata.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['line_peaks'],indent=2))
    for p in outputs: print(p)


if __name__ == '__main__':
    main()
