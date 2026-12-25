"""Draw the six article figures from the published tables.

    python figures/make_figures.py [data folder]

Writes fig1.png to fig6.png (6.5 in wide, 300 dpi) and values.json, which lists every number a
figure annotation shows, to figures/output."""
import csv
import json
import math
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

# Folder holding the data deposit; pass it as the first argument or set FAULTLINE_RESULTS.
ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FAULTLINE_RESULTS", "data")).resolve()
OUT = pathlib.Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
VALUES = {}

# validated default categorical slots (light surface), text inks and a recessive grid
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
W = 6.5

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "savefig.dpi": 300,
})


def rd(path):
    with open(ROOT / path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def label(ax, s):
    ax.text(-0.13, 1.06, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1, framework
def fig1():
    fig = plt.figure(figsize=(W, 3.9))
    ax = fig.add_axes([0, 0.42, 1, 0.56])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    stages = [("Qubit\nreadout", None, "#f0f0f0"), ("Raw readings", "S1", "#d6efe2"),
              ("Detection\nevents", "S2", "#fde0d6"), ("Link or\ncompression", "S3", "#fdf0cc"),
              ("Decoder\npriors, state", "S4, S5", "#fdf0cc"), ("Correction", "S6", "#fde0d6"),
              ("Pauli frame,\nlogical bit", "S7", "#fde0d6"), ("Controller\nbranch", "S8", "#fde0d6")]
    x0, w, gap = 1.0, 10.9, 1.45
    for i, (name, site, col) in enumerate(stages):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 14), w, 15, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc=col, ec=INK2, lw=0.7))
        ax.text(x + w / 2, 23.5, name, ha="center", va="center", fontsize=8.2)
        if site:
            ax.text(x + w / 2, 16.6, site, ha="center", va="center", fontsize=8.2, fontweight="bold")
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 0.1, 21.5), xytext=(x + w + 0.35, 21.5),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    ax.text(x0 + 1.5 * (w + gap) + w / 2 - 0.4, 31, "XOR of consecutive readings", ha="center",
            fontsize=7.8, color=INK2)
    for x, col, txt in [(2, "#d6efe2", "Same as a measurement error"),
                        (33, "#fde0d6", "Matches no single expected fault"),
                        (67, "#fdf0cc", "Depends on the format or the decoder")]:
        ax.add_patch(Rectangle((x, 6.2), 2.6, 2.6, fc=col, ec=INK2, lw=0.6))
        ax.text(x + 3.6, 7.5, txt, va="center", fontsize=7.8)

    # (b) spacetime picture of one check
    for k, (title, flip) in enumerate([("Raw reading flipped", "raw"), ("Detection event flipped", "det")]):
        a = fig.add_axes([0.06 + 0.5 * k, 0.04, 0.4, 0.33])
        a.set_xlim(-0.6, 6.6)
        a.set_ylim(-0.9, 1.9)
        a.axis("off")
        a.text(3, 1.75, title, ha="center", fontsize=8.8, fontweight="bold")
        reads = [0, 0, 0, 1, 0, 0, 0] if flip == "raw" else [0] * 7
        # event i compares readings i and i + 1 and is drawn between them
        events = [reads[i] ^ reads[i + 1] for i in range(6)]
        if flip == "det":
            events[3] ^= 1
        for i in range(6):
            for t in (i, i + 1):
                hot = flip == "raw" and t == 3
                a.plot([t, i + 0.5], [0.8, 0], color=ORANGE if hot else "#b5b5b5", lw=1.3 if hot else 0.7, zorder=1)
        for t in range(7):
            a.add_patch(Rectangle((t - 0.32, 0.8), 0.64, 0.5, fc="#fde0d6" if (flip == "raw" and t == 3) else "white",
                                  ec=INK2, lw=0.6))
            a.text(t, 1.05, str(reads[t]), ha="center", va="center", fontsize=8)
        for i in range(6):
            a.add_patch(plt.Circle((i + 0.5, 0), 0.2, fc=ORANGE if events[i] else "white", ec=INK2, lw=0.6, zorder=2))
        a.text(-0.55, 1.05, "readings", ha="right", va="center", fontsize=7.6, color=INK2)
        a.text(-0.55, 0, "events", ha="right", va="center", fontsize=7.6, color=INK2)
        msg = ("two events in time: an ordinary\nmeasurement error" if flip == "raw"
               else "one isolated event: matched to a\nboundary through a chain that never happened")
        a.text(3, -0.7, msg, ha="center", va="center", fontsize=7.8, color=INK2)
    fig.text(0.0, 0.98, "a", fontsize=11, fontweight="bold")
    fig.text(0.0, 0.37, "b", fontsize=11, fontweight="bold")
    save(fig, "fig1.png")


# ---------------------------------------------------------------- Figure 2, syndrome path
def fig2():
    kap = {}
    for r in rd("site_cost/paired_counts.csv"):
        if r["experiment"] == "single":
            key = (r["basis"], int(r["distance"]), int(r["round_multiplier"]), int(r["physical_ppm"]), r["condition"])
            kap[key] = (int(r["harm"]) - int(r["repair"])) / int(r["n"])
    law = rd("site_cost/additive_law.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.2))
    ax = axs[0]
    ds = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
    series = [("S2", "Detection-event bit", ORANGE), ("rle", "Run-length link bit", VIOLET),
              ("sparse", "Sparse-address link bit", AQUA), ("S1", "Raw-reading bit", BLUE)]
    for cond, name, col in series:
        ys = [kap[("X", d, 1, 2000, cond)] for d in ds]
        ax.plot(ds, ys, "-o", color=col, ms=3.5, lw=1.6, label=name)
    g = [(d + 1) / (4 * d) for d in ds]
    mid_line = [r for r in rd("readout_line/surface.csv") if (r["basis"], r["physical_ppm"], r["site"], r["name"])
                == ("X", "2000", "S2", "middle")]
    assert [int(r["distance"]) for r in mid_line] == ds
    ys = [float(r["excess"]) for r in mid_line]
    ax.errorbar(ds, ys, yerr=[[y - float(r["lo"]) for y, r in zip(ys, mid_line)],
                              [float(r["hi"]) - y for y, r in zip(ys, mid_line)]], fmt="--o", color=ORANGE, mfc="white",
                ms=3.5, lw=1.2, elinewidth=0.8, label="Detection event, middle line")
    ax.plot(ds, g, ":", color=INK2, lw=1.2, label="Geometry, (R + 1)/(4R)")
    ax.set_xlabel("Code distance d (rounds R = d)")
    ax.set_ylabel("Extra failures per injected flip")
    ax.set_xticks(ds)
    ax.set_ylim(-0.02, 0.52)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.4, handlelength=1.6,
              columnspacing=1.0)
    label(ax, "a")
    VALUES["fig2a_S2_X2000_d21"] = kap[("X", 21, 1, 2000, "S2")]

    ax = axs[1]
    for elig, col, name in [(True, BLUE, "Eligible (term < 0.05)"), (False, ORANGE, "Outside the domain")]:
        xs, ys = [], []
        for r in law:
            if (r["eligible"] == "True") == elig:
                xs.append(float(r["classical_term"]))
                ys.append(float(r["observed"]) / float(r["predicted"]))
        ax.scatter(xs, ys, s=7, color=col, alpha=0.75, lw=0, label=name)
    ax.axhspan(0.85, 1.15, color=GRID, alpha=0.6, lw=0)
    ax.axvline(0.05, color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("Classical term \u03baN\u03b5 per shot")
    ax.set_ylabel("Observed / predicted risk")
    ax.set_ylim(0.8, 1.2)
    ax.text(3.4e-5, 1.16, "\u00b115% tolerance", fontsize=7.6, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.4, markerscale=2)
    label(ax, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig2.png")


# ---------------------------------------------------------------- Figure 3, prediction and representation
def mid(r, a, b):
    return (float(r[a]) + float(r[b])) / 2


def fig3():
    sim = rd("geometry/simulation.csv")
    wil = rd("geometry/willow.csv")
    sig = rd("geometry/representation_ranks.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W, 5.2))
    ax = axs[0, 0]
    meas = [mid(r, "s2_lo", "s2_hi") for r in sim]
    geo = [float(r["geometry"]) for r in sim]
    ref = [mid(r, "refined_lo", "refined_hi") for r in sim]
    ends = [0.235, 0.297]
    ax.plot(ends, ends, color=INK2, lw=0.8)
    ax.scatter(geo, meas, s=14, color=ORANGE, label="Geometry g", zorder=3)
    ax.scatter(ref, meas, s=14, color=BLUE, label="Corrected g(1 \u2212 2p)", zorder=3)
    ax.set_xlabel("Predicted signed excess")
    ax.set_ylabel("Measured signed excess")
    ax.set_title("36 simulated settings", loc="left")
    ax.legend(loc="upper left", fontsize=7.6)
    label(ax, "a")

    ax = axs[0, 1]
    runs = [("traditional_calibration", "X", BLUE), ("traditional_calibration", "Z", AQUA),
            ("reinforcement_learning", "X", VIOLET), ("reinforcement_learning", "Z", MAGENTA)]
    for cal, b, col in runs:
        rs = sorted([r for r in wil if r["calibration"] == cal and r["basis"] == b], key=lambda r: int(r["rounds"]))
        x = [int(r["rounds"]) for r in rs]
        ax.plot(x, [100 * mid(r, "s2_lo", "s2_hi") for r in rs], "-o", ms=3, lw=1.4, color=col)
        ax.plot(x, [100 * float(r["refined_lo"]) for r in rs], ":", lw=1.1, color=col)
    rs = [r for r in wil if r["calibration"] == "traditional_calibration" and r["basis"] == "X"]
    rs.sort(key=lambda r: int(r["rounds"]))
    ax.plot([int(r["rounds"]) for r in rs], [100 * float(r["geometry"]) for r in rs], "--", color=INK2, lw=1.1)
    ax.text(62, 23.4, "geometry only", fontsize=7.6, color=INK2)
    ax.text(21, 28.6, "solid: measured, dotted: corrected", fontsize=7.6, color=INK2)
    line = {(r["calibration"], r["basis"], int(r["rounds"])): 100 * float(r["middle_excess"])
            for r in rd("readout_line/willow.csv")}
    x = sorted({k[2] for k in line if k[2] > 10})
    ax.fill_between(x, [min(v for k, v in line.items() if k[2] == t) for t in x],
                    [max(v for k, v in line.items() if k[2] == t) for t in x], color=ORANGE, lw=0.8)
    ax.text(21, 7.0, "middle line, all runs", fontsize=7.6, color=INK2)
    s1 = [100 * mid(r, "s1_lo", "s1_hi") for r in wil]
    ax.axhspan(min(s1), max(s1) + 0.05, color=BLUE, alpha=0.25, lw=0)
    ax.text(21, 1.2, "raw-reading flips, all runs", fontsize=7.6, color=INK2)
    ax.set_ylim(0, 34.5)
    ax.set_xlabel("Memory cycles on Willow records")
    ax.set_ylabel("Extra failures per 100 records")
    ax.set_title("One detection-event flip, d = 5", loc="left")
    for (cal, b, col), name in zip(runs, ["trad. X", "trad. Z", "RL X", "RL Z"]):
        ax.plot([], [], color=col, label=name)
    ax.legend(loc="lower left", fontsize=7.2, ncol=4, bbox_to_anchor=(0.0, 0.885), handlelength=1.2,
              columnspacing=0.8)
    label(ax, "b")

    ax = axs[1, 0]
    R = list(range(3, 101))
    ax.plot(R, [1 - 1 / r for r in R], color=ORANGE, label="Store detection events, 1 \u2212 1/R")
    ax.plot(R, [1 / (2 * r) for r in R], color=BLUE, label="Best lossless encoding, 1/(2R)")
    for r in sig:
        n, out = int(r["n"]), int(r["direct_outside"])
        ax.scatter(int(r["rounds"]), out / n, s=9, color=ORANGE, zorder=3, lw=0)
        ax.scatter(int(r["rounds"]), int(r["minimum_outside"]) / n, s=9, color=BLUE, zorder=3, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rounds R")
    ax.set_ylabel("Fraction of bits whose flip\nis not a raw-reading flip")
    ax.legend(loc="upper right", fontsize=7.4, bbox_to_anchor=(1, 0.9))
    label(ax, "c")
    VALUES["fig3c_d5_R100"] = [x for x in sig if x["d"] == "5" and x["rounds"] == "100"][0]["direct_outside"]

    ax = axs[1, 1]
    cor = rd("geometry/constructed_encoding_bound.csv")
    sel = sorted([r for r in cor if r["calibration"] == "traditional_calibration" and r["basis"] == "Z"],
                 key=lambda r: int(r["rounds"]))
    x = [int(r["rounds"]) for r in sel]
    ax.fill_between(x, [100 * float(r["constructed_lo"]) for r in sel], [100 * float(r["constructed_hi"]) for r in sel],
                    color=BLUE, alpha=0.35, lw=0, label="Constructed encoding, bound")
    ax.plot(x, [100 * float(r["direct_lo"]) for r in sel], "-o", ms=3, color=ORANGE,
            label="Detection events, lower limit")
    used = {int(r["rounds"]): 100 * float(r["excess"]) for r in rd("final_readings/willow.csv")
            if (r["calibration"], r["basis"]) == ("traditional_calibration", "Z")}
    ax.plot(x, [used[t] for t in x], "--s", ms=3, lw=1.2, color=GREEN, label="Events, final readings used")
    ax.set_ylim(-3.5, 29)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xlabel("Memory cycles (traditional calibration, Z)")
    ax.set_ylabel("Extra failures per 100 records")
    ax.legend(loc="upper right", fontsize=7.4)
    label(ax, "d")
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    save(fig, "fig3.png")


# ---------------------------------------------------------------- Figure 4, inside the decoder
def pct(s):
    s = s.strip()
    if s.startswith("0 (proved)"):
        return 0.0, False
    if s.startswith("\u2264"):
        return float(s[1:].strip().rstrip("%")), True
    return float(s.split("%")[0]), False


def fig4():
    out = rd("decoder_internals/outcomes.csv")
    fig = plt.figure(figsize=(W, 5.0))
    ax = fig.add_axes([0.2, 0.55, 0.78, 0.40])
    rows = []
    names = {"parity": "UF cluster parity", "boundary": "UF boundary flag", "root0": "UF root pointer, bit 0",
             "root6": "UF root pointer, bit 6", "growth1": "UF growth counter, high bit",
             "v2c": "BP variable-to-check message", "c2v": "BP check-to-variable message",
             "prior": "BP channel prior", "decision": "BP final decision", "output": "Matching output edge"}
    pick = [("uf", "5", "5000", f) for f in ("parity", "boundary", "root0", "root6", "growth1")]
    pick += [("bicycle", "72", "50000", f) for f in ("v2c", "c2v", "prior", "decision")]
    pick += [("matching", "5", "5000", "output")]
    for dec, size, ppm, field in pick:
        r = [x for x in out if x["decoder"] == dec and x["size"] == size and x["physical ppm"] == ppm
             and x["field"] == field][0]
        rows.append((names[field], [pct(r[c]) for c in ("masked", "visible", "harmless", "silent")]))
    cols = ["#d9d9d9", YELLOW, AQUA, RED]
    for i, (name, vals) in enumerate(rows[::-1]):
        left = 0.0
        for (v, upper), c in zip(vals, cols):
            ax.barh(i, v, left=left, color=c, height=0.62, edgecolor="white", lw=1,
                    hatch="////" if upper and v > 0 else None)
            left += v
        sil = vals[3]
        txt = ("\u2264 " if sil[1] else "") + f"{sil[0]:.2f}%"
        if name == "BP final decision":
            txt = "0, proved"
        ax.text(101, i, txt, va="center", fontsize=7.4, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _ in rows[::-1]], fontsize=7.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of injected faults (%)")
    ax.text(101, len(rows) - 0.2, "silent\nlogical", fontsize=7.2, color=INK2, va="bottom")
    hs = [Patch(fc=c, label=n) for c, n in zip(cols, ["masked", "visibly invalid", "silent, harmless",
                                                     "silent logical error"])]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=7.6, handlelength=1.2)
    ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.965, "a", fontsize=11, fontweight="bold")

    w = rd("decoder_internals/persistent_prefixes.csv")
    ax = fig.add_axes([0.09, 0.07, 0.39, 0.33])
    line = sorted([r for r in w if r["pattern"] == "line"], key=lambda r: int(r["k"]))
    k = [int(r["k"]) for r in line]
    lo = [float(r["multiple lower"]) for r in line]
    hi = [float(r["multiple upper"]) for r in line]
    ax.fill_between(k, lo, hi, color=ORANGE, alpha=0.35, lw=0, label="Measured risk ratio, simultaneous")
    lam_lo, lam_hi = 1.267, 1.951
    ax.fill_between(k, [lam_lo ** x for x in k], [lam_hi ** x for x in k], color=INK2, alpha=0.15, lw=0,
                    label="$\u039b^k$ prediction, admissible \u039b")
    ax.set_yscale("log")
    ax.set_xlabel("Zeroed weights along one logical path, k")
    ax.set_ylabel("Risk / clean risk")
    ax.legend(loc="upper left", fontsize=7.2)
    ax.set_title("Persistent faults on a line", loc="left", fontsize=8.8)
    fig.text(0.01, 0.43, "b", fontsize=11, fontweight="bold")

    ax = fig.add_axes([0.59, 0.07, 0.39, 0.33])
    fig.text(0.51, 0.43, "c", fontsize=11, fontweight="bold")
    rnd = sorted([r for r in w if r["pattern"] == "random"], key=lambda r: int(r["k"]))
    for r in rnd:
        kk = int(r["k"])
        lo, hi = float(r["multiple lower"]), float(r["multiple upper"])
        col = ORANGE if lo > 2 else BLUE
        ax.plot([kk, kk], [max(lo, 0.05), hi], color=col, lw=2.2, solid_capstyle="round")
    ax.axhline(2, color=INK2, lw=0.8, ls="--")
    ax.text(1.05, 2.15, "twice clean risk", fontsize=7.4, color=INK2)
    ax.set_xscale("log")
    ax.set_ylim(0, 4.8)
    ax.set_xlabel("Zeroed weights at random places, k (of 26,398)")
    ax.set_ylabel("Mean risk / clean risk")
    ax.set_title("Persistent faults at random places", loc="left", fontsize=8.8)
    save(fig, "fig4.png")


# ---------------------------------------------------------------- Figure 5, protection
def fig5():
    res = rd("protection/residuals.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.3))
    ax = axs[0]
    # over the distance; union-find flips before the first growth step, runs that did not stop
    noise = {"1000": -0.45, "2000": 0, "5000": 0.45}
    rows = [r for r in rd("stopped_runs/mixtures.csv") if (r["arm"], r["moment"]) == ("checked", "start")]
    for key, name, col, dx in (("parity_share", "Union-find, cluster parity", RED, 0.08), ("share", "Union-find, all registers", VIOLET, -0.08)):
        v = [[100 * min(max(float(r[key + c]), 0), 1) for c in ("", "_lo", "_hi")] for r in rows]
        ax.errorbar([int(r["distance"]) + noise[r["physical_ppm"]] + dx for r in rows], [a for a, _, _ in v],
                    yerr=[[a - b for a, b, _ in v], [c - a for a, _, c in v]], fmt="o", ms=3, color=col, elinewidth=0.7, alpha=0.85, label=name)
    m = [r for r in res if r["decoder"] == "matching" and r["fraction"]]
    ax.scatter([int(r["size"]) + noise[r["ppm"]] for r in m], [0] * len(m), s=14, color=BLUE, zorder=3, label="Matching, input and output")
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.text(12.08, 1, "1%\ntarget", fontsize=7.4, color=INK2, va="center", linespacing=1)
    ax.set_xticks([3, 5, 7, 9, 11])
    ax.set_xlim(2, 12)
    ax.set_ylim(-5, 100)
    ax.set_xlabel("Code distance d")
    ax.set_ylabel("Excess left after checking (%)")
    ax.legend(loc="upper center", fontsize=7.4, ncol=2, bbox_to_anchor=(0.45, -0.22), handletextpad=0.3, columnspacing=1)
    label(ax, "a")

    ax = axs[1]
    names = [("S2", "1"), ("burst2", "2"), ("burst3", "3"), ("burst4", "4"), ("burst5", "5"), ("burst6", "6"),
             ("burst7", "7"), ("burst8", "8")]
    xs = range(len(names))
    un, pr, spread = [], [], []
    key = lambda r: (r["arm"], r["size"], r["rounds_multiple"], r["ppm"])  # noqa: E731
    burst_keys = {key(r) for r in res if r["decoder"] == "link" and r["field"] == "burst2"}
    VALUES["fig5b_settings"] = len(burst_keys)
    for f, _ in names:
        rr = [r for r in res if r["decoder"] == "link" and r["field"] == f and key(r) in burst_keys]
        un.append(100 * sum((float(r["unchecked_lo"]) + float(r["unchecked_hi"])) / 2 for r in rr) / len(rr))
        pr.append(100 * sum((float(r["protected_lo"]) + float(r["protected_hi"])) / 2 for r in rr) / len(rr))
        each = [50 * (float(r["unchecked_lo"]) + float(r["unchecked_hi"])) for r in rr]
        spread.append((un[-1] - min(each), max(each) - un[-1]))
    ax.bar([x - 0.2 for x in xs], un, width=0.38, color=ORANGE, label="No check")
    ax.bar([x + 0.2 for x in xs], pr, width=0.38, color=BLUE, label="Parity bit and resend")
    # the protected bars have the same range or are zero
    ax.errorbar([x - 0.2 for x in xs], un, yerr=list(zip(*spread)), fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([n for _, n in names])
    ax.set_xlabel("Adjacent detection-event bits flipped")
    ax.set_ylabel("Mean extra failures per 100 shots")
    ax.set_ylim(0, 57)
    ax.legend(loc="upper center", fontsize=7.4, ncol=2, bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="x", visible=False)
    label(ax, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig5.png")


# ---------------------------------------------------------------- Figure 6, codes and targets
def share(ax):
    """Flip rates that add one tenth to the failures of the memory, against its own failure rate."""
    rows = rd("readout_line/rate_limits.csv")
    key = lambda r: (r["basis"], r["distance"], r["rounds"], r["physical_ppm"])  # noqa: E731
    used = {key(r): r["allowed"] for r in rd("final_readings/surface.csv")}
    raw = {(r["basis"], r["distance"], r["distance"], r["physical_ppm"]): r["tolerated"] for r in rd("raw_rate/tolerance.csv")}
    for r in rows:
        r["used"], r["raw"] = used[key(r)], raw.get(key(r), "")
    for key, name, col, mk in (("raw", "Raw readings, measured", BLUE, "^"), ("used", "Events, final readings used", GREEN, "D"),
                               ("middle", "Events, middle line", AQUA, "s"), ("edge", "Events, edge line", ORANGE, "o")):
        for measured in (True, False):
            rs = [r for r in rows if r[key] and (r["measured"] == "True") == measured]
            ax.scatter([float(r["rate_per_round"]) for r in rs], [float(r[key]) for r in rs], s=9, marker=mk, lw=0.6, zorder=4 if key == "raw" else 2,
                       edgecolor=col, facecolor=col if measured else "white", label=name if measured else None)
    ax.axhline(1e-12, color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1e-16, 1e-12, 1e-8, 1e-4])
    ax.text(4e-7, 5e-14, "link reference", fontsize=7.2, color=INK2)
    ax.set_xlabel("Memory failures per round")
    ax.set_ylabel("Allowed flip rate per bit")
    ax.legend(loc="upper center", fontsize=7.2, ncol=2, markerscale=1.6, bbox_to_anchor=(0.45, -0.2),
              handletextpad=0.1, columnspacing=1)
    VALUES["fig6b_points"] = [len(rows), sum(r["measured"] == "True" for r in rows), sum(bool(r["raw"]) for r in rows)]


def fig6():
    rk = rd("cross_code/rankings.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    codes = [("matching", "5", "Surface, matching"), ("UF", "5", "Surface, union-find"),
             ("colour", "5", "Colour, Chromobius"), ("toric", "5", "Toric, matching"),
             ("bicycle", "72", "Bicycle 72, BP+OSD")]
    sites = [("S1", "S1 raw", BLUE), ("S2", "S2 events", ORANGE), ("S3", "S3 link", VIOLET),
             ("S5", "S5 state", AQUA), ("S6", "S6 output", RED)]
    for j, (s, name, col) in enumerate(sites):
        for i, (dec, size, _) in enumerate(codes):
            r = [x for x in rk if x["variant"] == "primary" and x["ppm"] == "20000" and x["decoder"] == dec
                 and x["size"] == size and x["site"] == s][0]
            y = len(codes) - 1 - i + (j - 2) * 0.13
            ax.scatter(float(r["estimate"]), y, s=16, color=col, zorder=3, label=name if i == 0 else None)
    ax.set_yticks(range(len(codes)))
    ax.set_yticklabels([c[2] for c in codes][::-1], fontsize=7.8)
    ax.set_xlabel("Extra failures per injected flip, 2% noise")
    ax.set_xlim(-0.03, 1.03)
    ax.legend(loc="upper center", fontsize=7.5, ncol=3, bbox_to_anchor=(0.4, -0.2), handletextpad=0.1, columnspacing=1)
    ax.grid(axis="y", visible=False)
    label(ax, "a")

    ax = axs[1]
    share(ax)
    label(ax, "b")
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig6.png")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
    json.dump(VALUES, open(OUT / "values.json", "w"), indent=1)
    print("figures written to", OUT)
