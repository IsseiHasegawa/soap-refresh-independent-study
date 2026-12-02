"""Figures of the paper, drawn from the result files only (no number typed by hand).

Sources: results/regression_r2/R2_numbers.json (the frozen analysis of R2/R3), the run records of
results/regression_r2/ (for the basis movement), results/explore_mult_2026-11-27/X1b_registered_numbers.json
(the registered analysis applied to the new seeds of exploration X1b).
Usage (from the repo root): python3 paper/scripts/make_figures.py
Writes paper/figures/*.pdf (for LaTeX) and *.png (for viewing) and prints a text-overlap check per figure."""
import gzip
import itertools
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"
R2 = ROOT / "results" / "regression_r2"
r2 = json.loads((R2 / "R2_numbers.json").read_text())["conditions"]
xb = json.loads((ROOT / "results" / "explore_mult_2026-11-27" / "X1b_registered_numbers.json").read_text())["conditions"]
SPECS, TAUS = ["S1", "S2"], [200, 600, 1500]
SPEC_EN = {"S1": "S1 (primary task; degenerate $H$)", "S2": "S2 (secondary task; distinct eigenvalues)"}
WIDTH = 6.5  # \textwidth of the TMLR style (paper/tmlr.sty)
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#E69F00", "#009E73", "#7f7f7f"  # Okabe-Ito; one colour per quantity
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left",
    "axes.titleweight": "normal", "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})


def ci(s):
    return s["mean"], s["mean"] - s["lo"], s["hi"] - s["mean"]


def interval(ax, x, s, color, marker="o", filled=True, label=None):
    m, lo, hi = ci(s)
    ax.errorbar([x], [m], yerr=[[lo], [hi]], fmt=marker, ms=4.5, color=color, mfc=color if filled else "white",
                mec=color, ecolor=color, elinewidth=1.1, capsize=2, label=label, zorder=3)


def delta_marks(ax, spec, label=True, width=0.32):
    for i, tau in enumerate(TAUS):
        ax.hlines(r2[f"{spec}|{tau}"]["margin"], i - width, i + width, colors="black", linestyles=(0, (3, 2)),
                  linewidth=0.9, zorder=2, label=r"tolerance $\delta$ (fixed in the pilot)" if (label and i == 0) else None)


def tau_axis(ax):
    ax.axhline(0, color=GREY, linewidth=0.6, zorder=1)
    ax.set_xticks(range(3), [f"$\\tau = {t}$" for t in TAUS])
    ax.set_xlim(-0.55, 2.55)


def overlaps(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    return [(a, b) for (a, ba), (b, bb) in itertools.combinations(boxes, 2) if ba.overlaps(bb)]


def save(fig, name):
    for ext in ("pdf", "png"):
        # no creation date in the PDF, so that rerunning the script without changes leaves the files unchanged
        fig.savefig(OUT / f"{name}.{ext}", **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
    print(name, "overlapping texts:", overlaps(fig) or "none")
    plt.close(fig)


def two_panels():
    return plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, layout="constrained")


# ---- Figure 1: the design (schematic; no data)
def fig_design():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.2, 4.1)
    ax.axis("off")
    x0, xc = 0.1, 2.1
    ax.plot([x0, xc], [2.1, 2.1], color="black", lw=1.4)
    ax.text((x0 + xc) / 2, 2.25, "SOAP (refresh\nevery 10 steps)", ha="center", va="bottom", fontsize=8)
    ax.text((x0 + xc) / 2, 1.95, r"updates 1 … $\tau$", ha="center", va="top", fontsize=8, color=GREY)
    ax.plot([xc], [2.1], "o", color="black", ms=6, zorder=4)
    ax.text((x0 + xc) / 2, 1.45, r"checkpoint after $\tau$:" "\nparameters and the\nfull optimizer state", ha="center",
            va="top", fontsize=7.5)
    arms = [(3.6, "A: refresh every 10 steps", BLUE), (2.9, "A′: null pair", GREY),
            (2.2, r"B: basis frozen at $\tau$", BLUE), (1.35, r"B$_\mathrm{id}$: identity basis (sets $\delta$)", GREY)]
    for y, text, col in arms:
        ax.plot([xc, 2.7, 5.2], [2.1, y, y], color=col, lw=1.1)
        ax.text(2.8, y + 0.08, text, ha="left", va="bottom", fontsize=7.5)
    boxes = [(2.35, r"$H$ fixed after $\tau$", r"$\Delta_{BA} = M_B - M_A < \delta$ ?   (H4)", BLUE),
             (0.45, r"$H$ rotates after $\tau$ (two speeds)",
              r"$E = \Delta_{BA}(H$ rotating$) - \Delta_{BA}(H$ fixed$)$" "\n" r"$E > \delta$ ?   (H3; positive control for H4)", ORANGE)]
    for y, head, body, col in boxes:
        ax.add_patch(FancyBboxPatch((5.7, y), 4.25, 1.4, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=col, lw=1.2))
        ax.text(5.85, y + 1.27, head, ha="left", va="top", fontsize=8, color=col, weight="bold")
        ax.text(5.85, y + 0.8, body, ha="left", va="top", fontsize=7.5)
    save(fig, "fig1_design")


# ---- Figure 2: how much the basis of arm A moves at each refresh (descriptive)
def records(folder):
    plain, packed = R2 / folder / "results.jsonl", R2 / folder / "results.jsonl.gz"
    fh = open(plain) if plain.exists() else gzip.open(packed, "rt")
    with fh:
        for line in fh:
            yield json.loads(line)


def movement(folder, spec, tau, mult):
    by_call = {}
    for r in records(folder):
        if r["job"]["spec"] != spec:
            continue
        for b in r["result"][1:]:
            if b["tau"] == tau and b["arm"] == "A" and abs(b["lr_mult"] / mult - 1) < 1e-3:  # labels are rounded
                for p in b["series"]:
                    if p["refresh_overlap"] is not None:
                        by_call.setdefault(p["call"], []).append(1.0 - p["refresh_overlap"])
    calls = sorted(by_call)
    q = [st.quantiles(by_call[c], n=10) for c in calls]
    return calls, [st.median(by_call[c]) for c in calls], [x[0] for x in q], [x[-1] for x in q], len(by_call[calls[0]])


MOVE = {}


def write_movement_macros():
    """paper/tables/movement.tex: medians quoted in section 2.2 (median over calls >= tau + 500 of the per-call
    median over seeds of the change of the basis per refresh, tau = 200)."""
    tag = {"S1": "SI", "S2": "SII"}
    lines = ["% Written by paper/scripts/make_figures.py from the run records of results/regression_r2. Do not edit."]
    for (spec, kind), v in sorted(MOVE.items()):
        lines.append(f"\\newcommand{{\\Move{kind}{tag[spec]}}}{{\\ensuremath{{{v:.2f}}}}}")
    (ROOT / "paper" / "tables" / "movement.tex").write_text("\n".join(lines) + "\n")
    print("movement macros", MOVE)


def mult_of(text):
    return float(text.lstrip("x"))


def fig_movement():
    tau = 200
    fig, axes = two_panels()
    top = []
    for ax, spec in zip(axes, SPECS):
        c = r2[f"{spec}|{tau}"]
        rot_folder = f"02_rot_{spec}_w{c['omega']['rot']:g}"
        for folder, mult, col, label in (
                ("01_static", mult_of(c["main"]["H4"]["multipliers"]["static A"]), BLUE, r"$H$ fixed"),
                (rot_folder, mult_of(c["main"]["H3"]["multipliers"]["rot A"]), ORANGE,
                 f"$H$ rotating (primary speed, $\\omega = {c['omega']['rot']:g}$)")):
            calls, med, lo, hi, n = movement(folder, spec, tau, mult)
            late = [x for c_, x in zip(calls, med) if c_ >= tau + 500]  # after the transient that follows the branch
            MOVE[(spec, "Fixed" if folder == "01_static" else "Rot")] = st.median(late)
            ax.fill_between(calls, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(calls, med, color=col, lw=1.4, label=label)
        top.append(max(hi))
        ax.set_xlabel(r"call (branch point $\tau = 200$)")
        ax.set_title(SPEC_EN[spec])
        ax.legend(loc="lower right", fontsize=7.5)
    axes[0].set_ylim(0, 1.05 * max(top))
    axes[0].set_ylabel("change of the basis per refresh\n(1 − overlap with the previous basis)")
    save(fig, "fig2_basis_movement")
    return n


# ---- Figure 3: H4 (H fixed) and H3 (rotating H, primary speed) at the tuned multipliers
def fig_h3_h4():
    fig, axes = two_panels()
    for ax, spec in zip(axes, SPECS):
        delta_marks(ax, spec, label=spec == "S1")
        for i, tau in enumerate(TAUS):
            c = r2[f"{spec}|{tau}"]["main"]
            first = spec == "S1" and i == 0
            interval(ax, i - 0.12, c["H4"]["stats"], BLUE, label=r"$\Delta_{BA}$ with $H$ fixed (H4)" if first else None)
            interval(ax, i + 0.12, c["H3"]["stats"], ORANGE, "s",
                     label=r"rotation effect $E$, primary speed (H3)" if first else None)
        tau_axis(ax)
        ax.set_title(SPEC_EN[spec])
    axes[0].set_ylabel("difference in $M$ ($\\log_{10}$)\npositive = stopping costs")
    fig.legend(loc="outside lower center", ncol=3)
    save(fig, "fig3_h3_h4")


# ---- Figure 4: manipulation check
def fig_check():
    fig, axes = two_panels()
    for ax, spec in zip(axes, SPECS):
        for i, tau in enumerate(TAUS):
            mc = r2[f"{spec}|{tau}"]["manipulation_check"]
            first = spec == "S1" and i == 0
            interval(ax, i - 0.18, mc["static"]["stats"], GREY, "D", label=r"$H$ fixed (reference)" if first else None)
            interval(ax, i, mc["rot"]["stats"], ORANGE, "s", label="primary speed" if first else None)
            if "rot2" in mc:
                interval(ax, i + 0.18, mc["rot2"]["stats"], GREEN, "^", label="secondary speed" if first else None)
        tau_axis(ax)
        ax.set_title(SPEC_EN[spec])
    axes[1].text(2.18, 0.12, "no secondary\nspeed", ha="center", va="bottom", fontsize=7, color=GREY)
    axes[0].set_ylabel(r"$d = \log_{10}\kappa_B - \log_{10}\kappa_A$" "\n" r"positive = A's basis fits $H_t$ better")
    fig.legend(loc="outside lower center", ncol=3)
    save(fig, "fig4_manipulation_check")


# ---- Figure 5: Delta_BA at the tuned multipliers and at multiplier 1
def fig_multiplier_one():
    fig, axes = two_panels()
    for ax, spec in zip(axes, SPECS):
        delta_marks(ax, spec, label=spec == "S1")
        for i, tau in enumerate(TAUS):
            c = r2[f"{spec}|{tau}"]
            first = spec == "S1" and i == 0
            interval(ax, i - 0.12, c["main"]["H4"]["stats"], BLUE,
                     label="post-branch learning rate tuned per arm" if first else None)
            interval(ax, i + 0.12, c["at_multiplier_1"]["d_ba"]["stats"], BLUE, "o", filled=False,
                     label="post-branch learning rate not changed (multiplier 1)" if first else None)
        tau_axis(ax)
        ax.set_title(SPEC_EN[spec])
    axes[0].set_ylabel(r"$\Delta_{BA}$ (difference in $M$, $\log_{10}$)" "\n" "positive = stopping costs")
    fig.legend(loc="outside lower center", ncol=3)
    save(fig, "fig5_multiplier_one")


# ---- Figure 6 (appendix): the registered analysis on the new seeds of X1b against the confirmatory seeds
def fig_new_seeds():
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    kinds = [("H4", r"$\Delta_{BA}$ (H4)", BLUE, "o"), ("H3", r"$E$, primary speed (H3)", ORANGE, "s"),
             ("H3s", r"$E$, secondary speed (H3)", GREEN, "^")]
    lo = hi = 0.0
    for h, name, color, marker in kinds:
        for spec in SPECS:
            for tau in TAUS:
                k = f"{spec}|{tau}"
                if h not in r2[k]["hyps"]:
                    continue
                a, b = r2[k]["main"][h]["stats"], xb[k]["main"][h]["stats"]
                ax.errorbar([a["mean"]], [b["mean"]], xerr=[[a["mean"] - a["lo"]], [a["hi"] - a["mean"]]],
                            yerr=[[b["mean"] - b["lo"]], [b["hi"] - b["mean"]]], fmt=marker, ms=4, color=color,
                            mfc=color if spec == "S1" else "white", mec=color, elinewidth=0.8, capsize=1.5,
                            zorder=3, label=f"{name}, {spec}" if tau == TAUS[0] else None)
                lo, hi = min(lo, a["lo"], b["lo"]), max(hi, a["hi"], b["hi"])
    pad = 0.04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GREY, linewidth=0.6, zorder=1)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("mean, confirmatory seeds 1000–1179")
    ax.set_ylabel("mean, new seeds 200–379 (exploratory)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=7, handletextpad=0.3, borderaxespad=0.0)
    save(fig, "figA1_new_seeds")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_design()
    n = fig_movement()
    print("figure 2: seeds per point", n)
    write_movement_macros()
    fig_h3_h4()
    fig_check()
    fig_multiplier_one()
    fig_new_seeds()
