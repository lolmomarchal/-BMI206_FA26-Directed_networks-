"""
Main manuscript figure: conservation of metabolic metaprograms across species.

Builds ONE four-panel figure from existing pipeline outputs (no recomputation):
  A  How each module was classified: best cross-species cosine vs permutation FDR,
     with the two thresholds drawn and the "conserved" region shaded.
  B  Number of conserved vs divergent modules per species.
  C  Metabolic categories over-/under-represented in divergent modules (Delta CLR).
  D  FBA essentiality of divergent vs conserved modules (forest plot, odds ratios).

Inputs, all in one mode folder (e.g. cnmf_bigg_targeted_fba_results/unfiltered):
  module_cross_species_conservation.csv                  (cnmf_pipeline.py)
  divergent_vs_conserved_category_share_clr.csv          (cnmf_pipeline.py)
  fba_figures/fba_divergent_vs_conserved_tests.csv       (fba_essentiality_figures.py)

Also writes module_conservation_calls.csv: every module with its explicit call and reason.

Usage:
  python make_main_figure.py cnmf_bigg_targeted_fba_results/unfiltered
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.stats.contingency import odds_ratio

# Must match cnmf_pipeline.py
COSINE_THRESHOLD = 0.35
FDR_ALPHA = 0.05
SPECIES_ORDER = ["E. coli", "B. subtilis", "K. pneumoniae", "S. cerevisiae"]
SPECIES_COLORS = dict(zip(SPECIES_ORDER, ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]))
CONS_COLOR, DIV_COLOR = "#2c6e9e", "#c0392b"

# BiGG subsystem names with typos that escaped canonicalisation
NAME_FIXES = [
    (r"^tranpsort|^tranport$", "Transport (Non-Ion / General)"),
    (r"^glycolysisgluconeogenesis$", "Oxidative Phosphorylation & Energy"),
]

sns.set_theme(style="white", context="paper", font_scale=1.05)
plt.rcParams.update({
    "savefig.dpi": 300, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42,
})


def panel_label(ax, letter):
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom")


def classify(cons):
    """Explicit, reproducible conserved/divergent call for every module."""
    c = cons.copy()
    c["Similar"] = c["Max_CrossSpecies_Cosine"] >= COSINE_THRESHOLD
    c["Significant"] = c["FDR"] < FDR_ALPHA
    c["Call"] = np.where(c["Similar"] & c["Significant"], "Conserved", "Divergent")
    c["Reason"] = np.select(
        [c["Similar"] & c["Significant"], ~c["Similar"] & ~c["Significant"], ~c["Similar"], ~c["Significant"]],
        ["passes both tests",
         "no similar module and not above chance",
         f"best match cosine < {COSINE_THRESHOLD}",
         f"similarity not above chance (FDR >= {FDR_ALPHA})"],
        default="",
    )
    return c


def panel_a(ax, c):
    y = -np.log10(c["FDR"].clip(lower=1e-4))
    x = c["Max_CrossSpecies_Cosine"]
    ymax = max(4.2, y.max() + 0.3)
    ax.add_patch(plt.Rectangle((COSINE_THRESHOLD, -np.log10(FDR_ALPHA)), 1.1 - COSINE_THRESHOLD,
                               ymax, color=CONS_COLOR, alpha=0.08, lw=0))
    ax.axvline(COSINE_THRESHOLD, color="#555555", ls="--", lw=1)
    ax.axhline(-np.log10(FDR_ALPHA), color="#555555", ls="--", lw=1)
    for sp in SPECIES_ORDER:
        m = c["Species"] == sp
        cons_m = m & (c["Call"] == "Conserved")
        div_m = m & (c["Call"] == "Divergent")
        ax.scatter(x[cons_m], y[cons_m], s=34, color=SPECIES_COLORS[sp], edgecolor="white", lw=0.5)
        ax.scatter(x[div_m], y[div_m], s=34, facecolor="white", edgecolor=SPECIES_COLORS[sp], lw=1.4)
    ax.text(1.08, ymax - 0.15, "CONSERVED\nsimilar and\nabove chance", ha="right", va="top",
            fontsize=8, color=CONS_COLOR, fontweight="bold")
    ax.text(0.02, ymax - 0.15, "DIVERGENT\n(species-specific)", ha="left", va="top",
            fontsize=8, color=DIV_COLOR, fontweight="bold")
    ax.text(COSINE_THRESHOLD + 0.01, ymax * 0.6, f"cosine = {COSINE_THRESHOLD}", fontsize=7, color="#555555",
            rotation=90, va="center")
    ax.text(0.02, -np.log10(FDR_ALPHA) + 0.06, f"FDR = {FDR_ALPHA}", fontsize=7, color="#555555")
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Best-match cosine similarity in another species")
    ax.set_ylabel("-log10 permutation FDR")
    ax.set_title("Each metaprogram classified by two tests", loc="left")
    handles = [Line2D([], [], marker="o", ls="", color=SPECIES_COLORS[s], label=s, markersize=6)
               for s in SPECIES_ORDER]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor="#777777", markeredgecolor="white",
                       label="filled = conserved", markersize=6),
                Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#777777",
                       label="hollow = divergent", markersize=6)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8,
              handletextpad=0.2, columnspacing=1.2)


def panel_b(ax, c):
    counts = c.groupby(["Species", "Call"]).size().unstack(fill_value=0).reindex(SPECIES_ORDER).fillna(0)
    yy = np.arange(len(counts))[::-1]
    ax.barh(yy, counts.get("Conserved", 0), color=CONS_COLOR, label="Conserved", height=0.6)
    ax.barh(yy, counts.get("Divergent", 0), left=counts.get("Conserved", 0), color=DIV_COLOR,
            label="Divergent", height=0.6)
    for yi, (sp, r) in zip(yy, counts.iterrows()):
        tot = r.sum()
        ax.text(tot + 0.4, yi, f"{int(r.get('Divergent', 0))}/{int(tot)} divergent", va="center", fontsize=8)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"$\\it{{{s.split()[0]}}}$ $\\it{{{s.split()[1]}}}$" for s in counts.index])
    ax.set_xlim(0, counts.sum(axis=1).max() * 1.9)
    ax.set_xlabel("Number of cNMF modules")
    ax.set_title("Modules per species", loc="left")
    ax.legend(loc="upper right", fontsize=8)


def panel_c(ax, cax, diff):
    d = diff.copy()
    for pat, new in NAME_FIXES:
        d.loc[d["Subsystem"].str.contains(pat, flags=re.IGNORECASE, regex=True), "Subsystem"] = new
    d = d.groupby(["Subsystem", "Species"], as_index=False)["Delta_CLR_Divergent_Minus_Conserved"].mean()
    piv = d.pivot(index="Subsystem", columns="Species", values="Delta_CLR_Divergent_Minus_Conserved")
    piv = piv.reindex(columns=[s for s in SPECIES_ORDER if s in piv.columns])
    piv = piv[piv.notna().sum(axis=1) >= 2]  # categories comparable in >= 2 species
    piv = piv.loc[piv.abs().mean(axis=1).sort_values(ascending=False).index[:9]]
    vmax = np.nanmax(np.abs(piv.to_numpy()))
    ax.set_facecolor("#e9e9e9")
    sns.heatmap(piv, mask=piv.isna(), cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
                annot=True, fmt=".1f", annot_kws={"fontsize": 7}, linewidths=1, linecolor="white",
                cbar_ax=cax, cbar_kws={"label": "Delta CLR (divergent - conserved)"}, ax=ax)
    ax.set_xticklabels([t.get_text().replace(" ", "\n", 1) for t in ax.get_xticklabels()],
                       rotation=0, fontsize=8, style="italic")
    ax.set_yticklabels([t.get_text() for t in ax.get_yticklabels()], fontsize=8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("What divergent modules are made of", loc="left")


def panel_d(ax, tests):
    rows, tabs = [], []
    for r in tests.set_index("Species").reindex(SPECIES_ORDER).dropna(subset=["Div_Total"]).itertuples():
        a, b = int(r.Div_Essential), int(r.Div_Total - r.Div_Essential)
        cc, dd = int(r.Cons_Essential), int(r.Cons_Total - r.Cons_Essential)
        t = np.array([[a, b], [cc, dd]])
        tabs.append(t.astype(float))
        o = odds_ratio(t, kind="conditional")
        lo, hi = o.confidence_interval(0.95)
        rows.append(dict(sp=r.Index, OR=o.statistic, lo=lo, hi=hi, p=r.Fisher_P,
                         txt=f"{a}/{a + b} vs {cc}/{cc + dd}"))
    # Mantel-Haenszel pooled OR, Robins-Breslow-Greenland CI
    n_ = [t.sum() for t in tabs]
    Rk = [t[0, 0] * t[1, 1] / n for t, n in zip(tabs, n_)]
    Sk = [t[0, 1] * t[1, 0] / n for t, n in zip(tabs, n_)]
    Pk = [(t[0, 0] + t[1, 1]) / n for t, n in zip(tabs, n_)]
    Qk = [(t[0, 1] + t[1, 0]) / n for t, n in zip(tabs, n_)]
    R, S = sum(Rk), sum(Sk)
    mh = R / S
    var = (sum(p * r for p, r in zip(Pk, Rk)) / (2 * R ** 2)
           + sum(p * s + q * r for p, q, r, s in zip(Pk, Qk, Rk, Sk)) / (2 * R * S)
           + sum(q * s for q, s in zip(Qk, Sk)) / (2 * S ** 2))
    mlo, mhi = mh * np.exp(-1.96 * np.sqrt(var)), mh * np.exp(1.96 * np.sqrt(var))

    floor, ceil = 0.1, 10
    n = len(rows)
    for i, r in enumerate(rows):
        y = n - i + 0.5
        col = DIV_COLOR if r["p"] < 0.05 else "#555555"
        ax.plot([max(r["lo"], floor), min(r["hi"], ceil)], [y, y], color=col, lw=2)
        if r["OR"] > 0:
            ax.plot(r["OR"], y, "s", color=col, ms=7)
        else:
            ax.annotate("", xy=(floor, y), xytext=(floor * 1.5, y), arrowprops=dict(arrowstyle="->", color=col))
            ax.text(floor * 1.1, y + 0.22, "0 essential", fontsize=7, color=col)
        ptxt = "p < 0.001" if r["p"] < 0.001 else f"p = {r['p']:.2f}"
        ax.text(ceil * 1.15, y, f"{r['OR']:.2f}   {ptxt}\n{r['txt']}", va="center", fontsize=7)
    ax.fill([mlo, mh, mhi, mh], [0, 0.22, 0, -0.22], color="#2c3e50")
    ax.text(ceil * 1.15, 0, f"{mh:.2f} [{mlo:.2f}-{mhi:.2f}]", va="center", fontsize=7.5, fontweight="bold")
    ax.axvline(1, color="#999999", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(floor, ceil)
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 10])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "10"])
    ax.set_yticks([n - i + 0.5 for i in range(n)] + [0])
    ax.set_yticklabels([r["sp"] for r in rows] + ["Pooled (MH)"], fontsize=8)
    for t in ax.get_yticklabels()[:-1]:
        t.set_style("italic")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(-0.6, n + 1.1)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Odds ratio of FBA essentiality\n(divergent vs conserved; log scale)")
    ax.set_title("Divergent modules are not dispensable", loc="left")
    return dict(MH_OR=mh, CI_low=mlo, CI_high=mhi)


def panel_loss(ax, info):
    info = info.set_index("Species").reindex([x for x in SPECIES_ORDER if x in set(info["Species"])])
    x = np.arange(len(info))
    w = 0.38
    ax.bar(x - w / 2, info["Pct_Reactions_Removed"], w, color="#95a5a6", label="All reactions")
    ax.bar(x + w / 2, info["Pct_Essential_Removed"], w, color=DIV_COLOR, label="FBA-essential")
    for xi, (_, r) in zip(x, info.iterrows()):
        ax.text(xi + w / 2, r["Pct_Essential_Removed"] + 1, f"{int(r['Essential_Removed'])}/{int(r['Essential_Total'])}",
                ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" ", "\n", 1) for s in info.index], style="italic", fontsize=8)
    ax.set_ylabel("Removed by filtering (%)")
    ax.set_ylim(0, info["Pct_Reactions_Removed"].max() * 1.3)
    ax.set_title("Filtering removes essential reactions", loc="left")
    ax.legend(loc="upper left", fontsize=8)


def panel_auc(ax, comp):
    auc = comp.drop_duplicates("Species").set_index("Species")
    auc = auc.reindex([x for x in SPECIES_ORDER if x in auc.index])
    feats = [("AUC_Centrality", "Centrality", "#b9770e"), ("AUC_cNMF loadings", "cNMF loadings", CONS_COLOR),
             ("AUC_Both", "Both", "#1b2631")]
    x = np.arange(len(auc))
    w = 0.8 / len(feats)
    for i, (col, lab, c) in enumerate(feats):
        ax.bar(x - 0.4 + w * (i + 0.5), auc[col], w, color=c, label=lab)
    ax.axhline(0.5, color="#555555", ls="--", lw=1)
    ax.set_ylim(0.4, 0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" ", "\n", 1) for s in auc.index], style="italic", fontsize=8)
    ax.set_ylabel("Cross-validated ROC AUC")
    ax.set_title("Predicting FBA essentiality\n(full, unfiltered network)", loc="left")
    ax.legend(loc="upper left", fontsize=8, ncol=3, handlelength=1, columnspacing=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode_dir")
    ap.add_argument("--method-dir", default=None,
                    help="method_comparison folder (default: <mode_dir>/../method_comparison)")
    ap.add_argument("--out", default=None, help="output file stem (default: <mode_dir>/Figure_conservation)")
    args = ap.parse_args()
    d = args.mode_dir
    cons = pd.read_csv(os.path.join(d, "module_cross_species_conservation.csv"))
    diff = pd.read_csv(os.path.join(d, "divergent_vs_conserved_category_share_clr.csv"))
    tests = pd.read_csv(os.path.join(d, "fba_figures", "fba_divergent_vs_conserved_tests.csv"))

    mdir = args.method_dir or os.path.join(os.path.dirname(os.path.normpath(d)), "method_comparison")
    info = pd.read_csv(os.path.join(mdir, "information_loss.csv"))
    comp = pd.read_csv(os.path.join(mdir, "method_comparison.csv"))
    c = classify(cons)
    c[["Species", "Component", "Max_CrossSpecies_Cosine", "Best_Match_Component", "Perm_PValue", "FDR",
       "Similar", "Significant", "Call", "Reason"]].to_csv(os.path.join(d, "module_conservation_calls.csv"),
                                                          index=False)

    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1, 1.15, 1.15], hspace=0.45, wspace=0.75)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])
    sub = gs[1, 1].subgridspec(1, 2, width_ratios=[1, 0.05], wspace=0.05)
    ax_e, cax = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    ax_f = fig.add_subplot(gs[1, 2])

    panel_loss(ax_a, info)
    panel_auc(ax_b, comp)
    panel_a(ax_c, c)
    panel_b(ax_d, c)
    panel_c(ax_e, cax, diff)
    pooled = panel_d(ax_f, tests)
    for ax, L in zip([ax_a, ax_b, ax_c, ax_d, ax_e, ax_f], "ABCDEF"):
        panel_label(ax, L)

    stem = args.out or os.path.join(d, "Figure_conservation")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)

    print(c.groupby(["Species", "Call"]).size().unstack(fill_value=0))
    print(c.groupby(["Call", "Reason"]).size())
    print(f"Pooled MH OR = {pooled['MH_OR']:.2f} [{pooled['CI_low']:.2f}-{pooled['CI_high']:.2f}]")
    print(f"Wrote {stem}.png/.pdf and module_conservation_calls.csv")


if __name__ == "__main__":
    main()
