import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Helvetica', 'Arial', 'sans-serif']
d = pd.read_csv('Six-Axes.csv')
fig, ax = plt.subplots(figsize=(14.5, 17.2))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 14.5), ylim=(47.5, 0))
ax.axis('off')

def text(x, y, s, color='#173550', size=11.5, h='center', weight='normal'):
    ax.text(x, y, s, ha=h, va='center', color=color, fontsize=size, fontweight=weight)

text(0.4, 1.0, 'CRFM · CR-Loop Six-Direction Training Comparison / 3D Coordinate Prediction', size=19.5, h='left', weight='bold')
text(0.4, 2.18, 'Standard E10 -> Six-Direction E10   ·   84 Rigid Bodies Equal-Weighted   ·   2.0s Window (k=8)   ·   Teal = Improved, Rust = Regressed', size=11.8, h='left')

fields = ['pos', 'coord_dir', 'coord_amp', 'aux_dir', 'aux_amp']
cols_x = [0.88, 1.96, 3.65, 6.02, 8.38, 10.74, 13.10]
col_headers = ['Dom. Turn', 'Axis', 'Position MAE', 'Coord-Diff Dir %', 'Coord-Diff Amp MAE', 'Aux-Head Dir %', 'Aux-Head Amp MAE']

for j, (m, title) in enumerate([('object', 'Object Self-Rotation'), ('camera', 'Camera Motion')]):
    top = 3.6 + j * 20.65
    text(0.4, top, title, size=15, h='left', weight='bold')
    ax.add_patch(Rectangle((0.26, top + 0.62), 13.98, 1.0, color='#1d405e'))
    for x, t in zip(cols_x, col_headers):
        text(x, top + 1.13, t, 'white', 10.8, weight='bold')
    for i, turn in enumerate(['X+', 'X-', 'Y+', 'Y-', 'Z+', 'Z-']):
        y0 = top + 2.19 + 2.88 * i
        if not i % 2:
            ax.add_patch(Rectangle((0.26, y0 - 0.48), 13.98, 2.88, color='#eef4f8'))
        text(0.88, y0 + 0.96, turn.replace('-', '−'), size=13.5, weight='bold')
        for l, a in enumerate('XYZ'):
            y = y0 + 0.96 * l
            r = d[(d.motion == m) & (d.turn == turn) & (d.axis == a)].iloc[0]
            text(1.96, y, a, size=11.5, weight='bold')
            for x, key in zip(cols_x[2:], fields):
                fmt = '.2f' if key.endswith('dir') else '.5f'
                text(x - 0.58, y, format(r[key + '_old'], fmt), '#4e6577', 10.5)
                text(x, y, '->', '#718997', 9.5)
                text(x + 0.58, y, format(r[key + '_new'], fmt), '#007465' if r[key + '_gain'] > 0 else '#a3421d', 10.5, weight='bold')

text(0.38, 44.52, 'Position and step amplitude report normalized Mean Absolute Error (lower is better). Direction reports sign-match percentage (higher is better).', size=11.0, h='left')
text(0.38, 45.61, 'Dominant turn denotes the axis and sign of the largest relative rotation-vector component; multi-axis coupling remains active.', size=11.0, h='left')
text(0.38, 46.70, 'Columns 3–5 evaluate final 3D coordinates; Columns 6–7 evaluate the standalone auxiliary motion head. Coloring follows unrounded gains.', size=11.0, h='left')
fig.savefig('Six-Axes.png', dpi=160)
