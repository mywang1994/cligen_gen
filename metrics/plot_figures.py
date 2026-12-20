import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import gaussian_kde

from docking import docking_metrics
from molecules import properties, synthesis_scores, pose_rmsd

OUT = Path(__file__).resolve().parent / "figures"
GROUPS = ["BBAR", "SynNet", "ClickGen", "ClickGen-inpainting"]
ORANGE = "#DD8452"
plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "lines.linewidth": 2.3,
                     "figure.constrained_layout.w_pad": .16, "figure.constrained_layout.h_pad": .16,
                     "xtick.major.pad": 6, "ytick.major.pad": 6})


def kde(ax, data, limits, color, width=None, label=None, adjust=1):
    values = np.asarray(data, dtype=float)
    factor = width / values.std(ddof=1) if width else adjust * len(values) ** (-0.2)
    x = np.linspace(*limits, 1000)
    y = gaussian_kde(values, bw_method=factor)(x)
    ax.plot(x, y, color=color, label=label)
    ax.set_xlim(limits)
    return x, y


def draw02(columns):
    labels = ["Fragment molecular weight", "Molecular weight", "logP", "QED",
              "Chiral centers", "Rotatable bonds", "H-bond donors", "H-bond acceptors"]
    limits = [(97, 222), (-45, 625), (-4.6, 9.6), (-.05, .98),
              (-.46, 4.46), (-1.4, 12.4), (-.88, 6.88), (-1.55, 12.55)]
    scales = [1, 1, 1, 1, .5, .9, 1, 1]
    fig, axes = plt.subplots(2, 4, figsize=(15.6, 8.6), layout="constrained")
    for ax, data, label, span, scale in zip(axes.flat, columns, labels, limits, scales):
        kde(ax, data, span, ORANGE, adjust=scale)
        ax.set(xlabel=label, ylim=(0, None))
        ax.yaxis.set_major_locator(MaxNLocator(6))
    for ax in axes[1]:
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    for ax in axes[:, 0]:
        ax.set_ylabel("Density")
    return fig


def draw03(df):
    names = ["SynNet", "BBAR", "ClickGen", "ClickGen-inpainting"]
    keys = ["synnet", "bbar", "clickgen", "clickgen_inpainting"]
    colors = ["#CECB64", "#777777", "#C69085", "#9161C8"]
    fig, ((sc, ra), (gasa, syba)) = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    for ax, metric, span, bw in [(sc, "SC-score", (1, 5), .12), (syba, "SYBA", (-215, 255), 6)]:
        for key, name, color in zip(keys, names, colors):
            kde(ax, df.loc[df.model == key, metric], span, color, bw, name)
        ax.set(title=metric, ylabel="Density", ylim=(0, None))
        ax.legend(loc="upper left", fontsize=10)
    for ax, metric, title in [(ra, "RA-SCORE", "RA-score"), (gasa, "GASA-SCORE", "GASA")]:
        rates = df.groupby("model")[metric].value_counts(normalize=True).unstack(fill_value=0)
        x = np.arange(len(names))
        for code in (0, 1):
            ax.bar(x + (code - .5) * .34, 100 * rates.loc[keys, code], width=.34,
                   color=colors[code], edgecolor=colors[1], label=f"score_{code}")
        ax.set_xticks(x, [name.replace("-inpainting", "-\ninpainting") for name in names])
        ax.set(title=title, ylabel="%", ylim=(0, 85))
        ax.legend(loc="upper center", ncols=2, fontsize=10)
    return fig


def draw06(df):
    targets = {"SARS": "SARS-CoV-2 Mpro", "ROCK1": "ROCK1", "AA2AR": "AA2AR"}
    panels = [
        ("score", "Docking score (kcal/mol)", (-16, 1), .22, range(-15, 1, 3), GROUPS),
        ("le", "Ligand efficiency", (-.05, .95), .012, np.arange(0, 1, .2), GROUPS),
        ("similarity", "Max. similarity", (0, 1), .017, np.linspace(0, 1, 6), GROUPS[2:]),
    ]
    grouped = df.groupby(["target", "model"])
    fig = plt.figure(figsize=(14, 15.8))
    blocks = fig.subfigures(3, 1, height_ratios=[4, 4, 2], hspace=.04)
    for block, (key, label, span, bw, ticks, groups) in zip(blocks, panels):
        axes = block.subplots(len(groups), 3, sharex=True)
        block.subplots_adjust(left=.166, right=.975, top=.91 if key == "score" else .98,
                              bottom=.26 / len(groups), hspace=.23, wspace=.12)
        block.supylabel(label, x=.02, fontsize=13, weight="bold")
        for j, (target, name) in enumerate(targets.items()):
            if key == "score":
                axes[0, j].set_title(name, weight="bold", pad=10)
            for i, group in enumerate(groups):
                ax = axes[i, j]
                data = grouped.get_group((target, group))[key]
                x, y = kde(ax, data, span, "#E46D33", bw)
                ax.fill_between(x, y, color=ORANGE, alpha=.13)
                ax.set(facecolor="white", yticks=[], xticks=ticks, ylim=(0, 1.12 * y.max()))
                ax.grid(axis="x", color="#E5EBF1")
                if j == 0:
                    ax.set_ylabel(group.replace("-inpainting", "-\ninpainting"), rotation=0,
                                  ha="right", va="center", labelpad=12, fontsize=11)
    return fig


def draw07(df):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), layout="constrained")
    for ax, name, color, span, bw in zip(axes, GROUPS[2:], ["#DDA31B", "#008485"],
                                         [(.12, 1.33), (.32, 1.67)], [.02364619, .03124958]):
        data = df.loc[df.method == name, "rmsd"]
        ax.hist(data, bins=np.arange(-.015, span[1] + .021, .02), density=True,
                color=color, alpha=.42, edgecolor="white", label=name)
        kde(ax, data, span, color, bw)
        ax.axvline(data.mean(), color="red", linestyle="--")
        ax.set(xlabel="RMSD (Å)", ylabel="Density", ylim=(0, None))
        ax.legend(loc="upper right", fontsize=11)
    return fig


def save(fig, number):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"figure{number}.png", dpi=240, facecolor="white")
    plt.close(fig)


class SilentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2)


def main():
    parser = SilentParser(add_help=False)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    jobs = parser.parse_args().jobs
    if jobs < 1:
        parser.exit(2)

    save(draw02(properties(jobs)), "02")
    save(draw03(synthesis_scores(jobs)), "03")
    save(draw06(docking_metrics(jobs)), "06")
    save(draw07(pose_rmsd()), "07")


if __name__ == "__main__":
    main()
