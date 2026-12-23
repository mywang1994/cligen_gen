from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator

ROOT = Path(__file__).resolve().parent
TARGETS = {'SARS': 'SARS-CoV-2 Mpro', 'ROCK1': 'ROCK1', 'AA2AR': 'AA2AR'}
METHODS = ['REAL', 'ClickGen', 'ClickGen-inpainting']
COLORS = ['#dbdb8d', '#7f7f7f', '#c49c94', '#9467bd']
ORDINALS = ['1st', '2nd', '3rd', '4th']
MW = [f'synthon_{i}_mw' for i in range(1, 5)]
BANDWIDTH = 5.0


def density(x, masses):
    centers, counts = np.unique(masses, return_counts=True)
    y = np.zeros_like(x)
    for i in range(0, len(centers), 500):
        z = (x[:, None] - centers[i:i + 500]) / BANDWIDTH
        y += np.exp(-0.5 * z**2) @ counts[i:i + 500]
    return y / (len(masses) * BANDWIDTH * np.sqrt(2 * np.pi))


def plot(fig, section, target, letters):
    df = pd.read_csv(ROOT / 'molecules' / f'{target}.csv',
                     usecols=['target', 'method', 'step_count', *MW])
    steps = pd.crosstab(df.method, df.step_count).reindex(index=METHODS, columns=range(1, 5), fill_value=0)
    if len(df) != 30000 or not df.target.eq(target).all() or not steps.sum(axis=1).eq(10000).all():
        raise ValueError(f'{target} requires 10,000 molecules per method with 1–4 steps.')
    expected = np.arange(1, 5) <= df.step_count.to_numpy()[:, None]
    if not np.array_equal(df[MW].notna(), expected):
        raise ValueError(f'{target} has inconsistent step and synthon counts.')

    grid = section.subgridspec(2, 3, height_ratios=[.95, 1], hspace=.46, wspace=.28)
    top = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    for letter, ax in zip(letters, [top, *axes]):
        ax.set_axisbelow(True)
        ax.grid(color='white', linewidth=1.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.text(-.015, 1.052, letter, ha='right', va='baseline', transform=ax.transAxes,
                fontsize=21, weight='bold')

    top.text(.002, 1.052, TARGETS[target], transform=top.transAxes, size=18, weight='bold')
    pct = 100 * steps.div(steps.sum(axis=1), axis=0).to_numpy()
    x = np.arange(3)
    for i, color in enumerate(COLORS):
        offset = .195 * (i - ((pct > 0).sum(axis=1) - 1) / 2)
        visible = pct[:, i] > 0
        top.bar((x + offset)[visible], pct[visible, i], width=.195, color=color,
                edgecolor='white', linewidth=1.1, label='1 step' if i == 0 else f'{i+1} steps')
    top.set_xticks(x, METHODS, fontsize=14)
    top.set(xlim=(-.5, 2.5), ylim=(0, 72), ylabel='Molecules (%)')
    top.yaxis.set_major_locator(MultipleLocator(20))
    top.legend(loc='lower right', bbox_to_anchor=(1, 1.018), ncols=4, frameon=False,
               borderaxespad=0, columnspacing=1.25, handlelength=1.65, handletextpad=.5)

    for ax, method in zip(axes, METHODS):
        masses = df.loc[df.method == method, MW]
        left = max(0, np.floor((masses.min().min() - 4 * BANDWIDTH) / 10) * 10)
        right = np.ceil((masses.max().max() + 4 * BANDWIDTH) / 10) * 10
        grid_x = np.linspace(left, right, 1001)
        for field, color in zip(MW, COLORS):
            values = masses[field].dropna().to_numpy()
            if len(values):
                ax.plot(grid_x, density(grid_x, values), color=color, lw=1.9)
        ax.set_title(method, pad=10, size=14)
        ax.set(xlim=(left, right), xlabel='Molecular weight (Da)')
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axes[0].set_ylabel('Density')


def main():
    fig = Figure(figsize=(13.6, 22.8))
    sections = fig.add_gridspec(3, 1, left=.079, right=.978, top=.969, bottom=.055, hspace=.25)
    for i, (target, letters) in enumerate(zip(TARGETS, ('abcd', 'efgh', 'ijkl'))):
        plot(fig, sections[i], target, letters)

    lines = [Line2D([], [], color=c, lw=2.8, label=f'{s} synthon') for s, c in zip(ORDINALS, COLORS)]
    fig.legend(handles=lines, loc='center', bbox_to_anchor=(.53, .016), ncols=4,
               frameon=False, handlelength=2.2, handletextpad=.6, columnspacing=2.6)
    fig.savefig(ROOT / 'figure5.png', dpi=300, metadata={'Software': None}, pil_kwargs={'dpi': None})


if __name__ == '__main__':
    with rc_context({'font.size': 12, 'axes.labelsize': 13, 'axes.labelpad': 6,
                     'axes.facecolor': '#eaeaf2', 'axes.labelcolor': '#262626',
                     'text.color': '#262626', 'xtick.color': '#262626', 'ytick.color': '#262626'}):
        main()
