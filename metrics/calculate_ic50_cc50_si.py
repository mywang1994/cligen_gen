#!/usr/bin/env python3
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.optimize import least_squares, minimize
from scipy.special import expit

DEFAULT_SEED = 113
#DEFAULT_SEED = 1145
#DEFAULT_SEED = 114514
#N_STARTS = 10
N_STARTS = 100
#N_STARTS = 1000

DOSES = np.array([0.1, 1, 3, 10, 30, 100, 300])
LOG_X = np.log(DOSES)
LOW = [-20, 0, np.log(0.001), 0.1]
HIGH = [40, 150, np.log(30000), 5]


def response(log_x, params):
    bottom, top, log_midpoint, slope = params
    return bottom + (top - bottom) * expit((log_x - log_midpoint) * slope)


def log_dose50(params):
    bottom, top, log_midpoint, slope = params
    if not bottom < 50 < top:
        return np.nan
    return log_midpoint + (np.log(50 - bottom) - np.log(top - 50)) / slope


def fit4pl(y, starts, sd=None):
    if not y.min() <= 50 <= y.max() or np.ptp(y) == 0:
        return None

    def residual(p):
        diff = response(LOG_X, p) - y
        return diff if sd is None else diff / sd

    def jacobian(p):
        bottom, top, log_midpoint, slope = p
        u = LOG_X - log_midpoint
        z = expit(u * slope)
        q = (top - bottom) * z * (1 - z)
        jac = np.array([1 - z, z, -slope * q, u * q]).T
        return jac if sd is None else jac / sd[:, None]

    best = None
    for p in starts:
        try:
            fit = least_squares(residual, p, jac=jacobian, bounds=(LOW, HIGH),
                                gtol=1e-11, xtol=1e-12, ftol=5e-14, max_nfev=1200)
        except (FloatingPointError, np.linalg.LinAlgError):
            continue
        if not fit.success or not np.isfinite(fit.cost) or not np.isfinite(fit.x).all():
            continue
        if best is None or fit.cost < best.cost:
            best = fit
    if best is None:
        return None

    cross = log_dose50(best.x)
    return best.x if LOG_X[0] <= cross <= LOG_X[-1] else None


def estimate_parameters(avg, sd):
    if np.any(sd == 0):
        return None

    def loss(p):
        log_half_dose, extra_variance = p
        variance = extra_variance + sd**2
        residual = avg - 100 * expit(LOG_X - log_half_dose)
        return np.sum(np.log(variance) + residual**2 / variance)

    bounds = [(LOW[2], HIGH[2]), (0, None)]
    best = None
    for m in LOG_X:
        for v in (0, np.mean(sd**2)):
            fit = minimize(loss, [m, v], bounds=bounds, options={"ftol": 1e-12})
            if fit.success and np.isfinite(fit.fun) and (best is None or fit.fun < best.fun):
                best = fit
    if best is None:
        return None
    half_dose, noise_sd = np.exp(best.x[0]), np.sqrt(best.x[1])
    sd_span, sd_min = np.ptp(sd), sd.min()
    return half_dose, noise_sd, sd_span, sd_min


def fit_start(x, half_dose, noise_sd, sd_span, sd_min, rng):
    Y = 100 * x / (x + half_dose) + noise_sd * rng.randn(len(x))
    S = sd_span * rng.rand(len(x)) + sd_min
    Y = Y + S * rng.randn(len(x))
    return Y, S


def plot_ic50(folder, plots):
    ink, muted = "#15324A", "#50687D"
    styles = {"Lead 1": ("#1265AD", "o"), "Lead 2": ("#C2550B", "s"),
              "Lead 3": ("#008370", "^"), "Rucaparib": ("#8042B0", "D")}
    panels = [(name, "µM") for name in ("A549", "OVCAR-3", "HCT-116", "MCF-7")]
    panels.append(("PARP", "nM"))
    fig = Figure(figsize=(17, 9), facecolor="white")
    handles = [Line2D([], [], label=drug, color=c, marker=m, ms=7, mec="white", lw=2)
               for drug, (c, m) in styles.items()]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.956), ncol=4,
               frameon=False, fontsize=11, labelcolor=ink, columnspacing=1.5)

    grid = np.linspace(LOG_X[0], LOG_X[-1], 500)
    top = fig.add_gridspec(1, 4, left=0.052, right=0.977, bottom=0.545, top=0.86, wspace=0.21)
    for i, (target, unit) in enumerate(panels):
        ax = fig.add_subplot(top[i]) if i < 4 else fig.add_axes([0.30, 0.08, 0.40, 0.33])
        ax.set_title(target, fontsize=14, weight="bold", color=ink, pad=10)
        ax.set_xscale("log")
        ax.set_xticks(DOSES, [f"{x:g}" for x in DOSES])
        ax.minorticks_off()
        ax.set(xlim=(0.075, 400), ylim=(-12, 110), yticks=range(0, 101, 20))
        ax.set_yticks([50], ["50"], minor=True)
        ax.set_xlabel(f"Concentration ({unit})", fontsize=11, color=ink, labelpad=6)
        if i in (0, 4):
            ax.set_ylabel("Inhibition (%)", fontsize=11, color=ink, labelpad=7)
        ax.tick_params(which="both", length=0, pad=5, colors=muted, labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B6C8D3")
        ax.grid(color="#E2EAF0", lw=0.7)
        ax.set_axisbelow(True)
        ax.axhline(50, ls="--", lw=1.1, color="#788B9A")
        for drug, readings, fits in plots[target, unit]:
            color, marker = styles[drug]
            avg, sd = readings.mean(axis=0), readings.std(axis=0, ddof=1)
            if all(params is not None for params in fits):
                curve = np.mean([response(grid, params) for params in fits], axis=0)
                ax.plot(np.exp(grid), curve, color=color, lw=1.7)
            else:
                ax.plot(DOSES, avg, color=color, lw=1.5, ls="--")
            ax.errorbar(DOSES, avg, yerr=sd, fmt=marker, color=color, ms=5, mec="white",
                        mew=0.65, elinewidth=1.1, capsize=2.3, zorder=3)

    fig.savefig(folder / "IC50.png", dpi=150)


def fit_curves(path, seed=DEFAULT_SEED):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    rng = np.random.default_rng(seed)
    noise_rng = np.random.RandomState(seed)
    plots = {}
    output = {drug: ([], []) for drug in ("Lead 2", "Rucaparib", "Lead 1", "Lead 3")}
    for start in (*range(1, 49, 3), *range(51, 63, 3)):
        parp = start >= 51
        group = rows[start:start + 3]
        offset = 2 if parp else 3
        ids = group[0][:offset]
        assays_per_row = len(ids) - 1
        width = assays_per_row * len(DOSES)
        readings = np.array([row[offset:offset + width] for row in group], dtype=float)
        readings = readings.reshape(3, assays_per_row, len(DOSES))

        starts = rng.uniform([-20, 50, LOG_X[0], 0.1], [40, 150, LOG_X[-1], 5],
                             size=(len(group), assays_per_row, N_STARTS, 4))
        unit = "nM" if parp else "µM"
        fits = [fit4pl(y, initial) for y, initial in zip(readings[:, 0], starts[:, 0])]
        plots.setdefault((ids[1], unit), []).append((ids[0], readings[:, 0], fits))

        for j, target in enumerate(ids[1:]):
            data = readings[:, j]
            avg, sd = data.mean(axis=0), data.std(axis=0, ddof=1)
            params = estimate_parameters(avg, sd)
            half_dose, noise_sd, sd_span, sd_min = params
            Y, S = fit_start(DOSES, half_dose, noise_sd, sd_span, sd_min, noise_rng)
            candidates = starts[0, j]
            initial = fit4pl(Y, candidates, S)
            if initial is not None:
                candidates = np.vstack([initial, candidates])
            final = fit4pl(avg, candidates, sd)
            metric = ("IC50", "CC50")[j]
            cells = " ".join(f"{value:.2f} ± {scale:.2f}".rjust(14) for value, scale in zip(Y, S))
            output[ids[0]][j].append(f"{metric:<6}{target:<10}{unit:<4} {cells}")


    for drug, (ic_rows, cc_rows) in output.items():
        print(f"\n{drug}")
        print(f"{'Fit':<6}{'Target':<10}{'Unit':<4}", *(f"{dose:>14g}" for dose in DOSES))
        print(*ic_rows, *cc_rows, sep="\n")
    return plots


def main():
    folder = Path(__file__).resolve().parent
    plots = fit_curves(folder / "data50.csv")
    plot_ic50(folder, plots)
    return plots


if __name__ == "__main__":
    main()
