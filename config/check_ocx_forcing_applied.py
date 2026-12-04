"""Was the OCX 'vary' ocean forcing actually applied in the historical runs? (paper TODO, worklog 6.34)

Streams the outbins of a historical run and its climatological twin record by record (seeking past fields it does not
need; the files are 27 GB), and compares, per output step:
  floating-ice volume in the Amundsen Sea Embayment box, the Getz/Dotson box and the Aurora (Totten) box, where the
  'vary' pathway carries its thermocline oscillation, and everywhere (the runs saved no melt field).
Identical series = forcing not applied.

usage: python check_ocx_forcing_applied.py [tag]   (default hm4000_p3_flotN: run _<tag>_ocxvary vs _<tag>)
"""
import sys
import numpy as np
import netCDF4

ROOT = '/g/data/au88/jh7060/ACCESS-AIS3'
tag = sys.argv[1] if len(sys.argv) > 1 else 'hm4000_p3_flotN'
YTS = 365.0 * 24 * 3600
RHO_I = 917.0
BOXES = {'Amundsen (PIG/Thwaites)': (-1750e3, -1450e3, -700e3, -150e3),
         'Getz/Dotson': (-1550e3, -1100e3, -1250e3, -650e3),
         'Totten/Aurora': (2100e3, 2450e3, -1300e3, -900e3)}


def scan(path, want):
    """Yield (name, time_yr, step, array-or-None) for every record; arrays only for names in `want`."""
    with open(path, 'rb') as f:
        while True:
            b = f.read(4)
            if len(b) < 4:
                return
            n = int(np.frombuffer(b, '<i4')[0])
            name = f.read(n).rstrip(b'\x00').decode()
            t = float(np.frombuffer(f.read(8), '<f8')[0])
            step = int(np.frombuffer(f.read(4), '<i4')[0])
            typ = int(np.frombuffer(f.read(4), '<i4')[0])
            M = int(np.frombuffer(f.read(4), '<i4')[0])
            if typ == 1:
                cnt, dt = M, '<f8'
            elif typ == 2:
                cnt, dt = M, 'S1'
            elif typ in (3, 4):
                N = int(np.frombuffer(f.read(4), '<i4')[0])
                cnt, dt = M * N, ('<f8' if typ == 3 else '<i4')
            else:
                raise TypeError(f'{path}: datatype {typ} in record {name}')
            size = cnt * np.dtype(dt).itemsize
            if name in want:
                yield name, t / YTS, step, np.frombuffer(f.read(size), dt).copy()
            else:
                f.seek(size, 1)
                yield name, t / YTS, step, None


nc = netCDF4.Dataset(f'{ROOT}/models/AIS3_SSA_inverted.nc')
x, y = nc['mesh/x'][:].astype(float), nc['mesh/y'][:].astype(float)
el = nc['mesh/elements'][:].astype(int) - 1
nc.close()
ex, ey = x[el], y[el]
area_el = 0.5 * np.abs((ex[:, 1] - ex[:, 0]) * (ey[:, 2] - ey[:, 0]) - (ex[:, 2] - ex[:, 0]) * (ey[:, 1] - ey[:, 0]))
va = np.zeros(x.size)
for k in range(3):
    np.add.at(va, el[:, k], area_el / 3)           # lumped vertex area
masks = {k: (x >= b[0]) & (x <= b[1]) & (y >= b[2]) & (y <= b[3]) for k, b in BOXES.items()}
masks['all'] = np.ones(x.size, bool)

MASK, THK = 'MaskOceanLevelset', 'Thickness'
# The historical runs save no melt field (outputs: geometry, velocity, SMB), so compare its effect: floating-ice volume
# per box (km^3) and the speed of the fastest ice in each box. Thickness precedes the mask within a step.
series = {}
for run in (f'{tag}_ocxvary', tag):
    p = f'{ROOT}/execution_SSA/AIS3_historical_1995_2019_SSA_{run}/AIS3_historical_1995_2019_SSA_{run}.outbin'
    rows, names, H, t_H = [], set(), None, None
    for name, t, step, a in scan(p, {MASK, THK}):
        names.add(name)
        if name == THK:
            H, t_H = a, t
        elif name == MASK and H is not None and t == t_H:
            fl = a < 0
            rows.append([t] + [float((H * va)[masks[k] & fl].sum() / 1e9) for k in masks])
            H = None
    series[run] = np.array(rows)
    print(f'{run}: {len(rows)} outputs; fields: {sorted(names)}')

keys = list(masks)
a, b = series[f'{tag}_ocxvary'], series[tag]
n = min(len(a), len(b))
print(f'\nfloating-ice volume (km^3): vary, and vary - climatology (n={n}):')
print('   year  ' + '  '.join(f'{k[:22]:>22s}' for k in keys))
for i in sorted(set(np.linspace(0, n - 1, 14).astype(int))):
    print(f'{a[i, 0]:7.2f}  ' + '  '.join(f'{a[i, j + 1]:10.1f} {a[i, j + 1] - b[i, j + 1]:+10.2f}' for j in range(len(keys))))
for j, k in enumerate(keys):
    d = a[:n, j + 1] - b[:n, j + 1]
    print(f'{k:24s} max |vary - clim| {np.max(np.abs(d)):9.2f} km^3 ({100 * np.max(np.abs(d)) / np.mean(b[:n, j + 1]):.2f} %)')
np.savez(f'{ROOT}/models/check_ocx_forcing_{tag}.npz', keys=np.array(keys), vary=a, clim=b)  # time + box volumes
print(f'saved models/check_ocx_forcing_{tag}.npz')
