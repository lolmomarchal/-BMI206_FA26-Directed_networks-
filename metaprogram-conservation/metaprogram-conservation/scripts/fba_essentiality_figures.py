"""
FBA essentiality figures from existing pipeline outputs (no pipeline rerun).

Reads, from a mode folder (e.g. cnmf_bigg_targeted_fba_results/filtered):
  - module_cross_species_conservation.csv
  - {species}_cnmf_loadings_k*.csv
  - cnmf_reaction_category_percentages_and_clr.csv
  - fba_targeted_checkpoints/{species}_targeted_fba.csv   (if present)

If FBA results are missing for some top reactions (e.g. conserved modules, which the
pipeline never ran FBA on), it runs ONLY those knockouts, resuming from the existing
checkpoint. Use --no-fba to just plot what is already there.

Usage:
  python fba_essentiality_figures.py cnmf_bigg_targeted_fba_results/filtered
  python fba_essentiality_figures.py cnmf_bigg_targeted_fba_results/filtered --no-fba
Standalone: does not need cnmf_pipeline.py. Edit SBML_DIR / SPECIES_META below if needed.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import fisher_exact, mannwhitneyu, chi2

import re
import textwrap
import time
from types import SimpleNamespace

# ------------------------------------------------------------------------------
# Settings (copied from cnmf_pipeline.py so this script runs on its own)
# ------------------------------------------------------------------------------
SBML_DIR = os.environ.get("SBML_DIR", "data")
SPECIES_META = [
    {"key": "E_coli",       "label": "E. coli",       "bigg": "iJO1366"},
    {"key": "B_subtilis",   "label": "B. subtilis",   "bigg": "iYO844"},
    {"key": "K_pneumoniae", "label": "K. pneumoniae", "bigg": "iYL1228"},
    {"key": "S_cerevisiae", "label": "S. cerevisiae", "bigg": "iMM904"},
]
TOP_N_RXNS = 50
FBA_RELATIVE_GROWTH_THRESHOLD = 0.05
FBA_CHECKPOINT_EVERY = 25

sns.set_theme(style="white", context="paper", font_scale=1.1)
plt.rcParams.update({
    "savefig.dpi": 300, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})


def wrap(text, width=45):
    return "\n".join(textwrap.wrap(str(text), width)) if text is not None else ""


def save_fig(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)


def normalize_id(raw_id):
    clean = re.sub(r"^R_", "", str(raw_id).strip())
    return re.sub(r"^__[^_]+__", "", clean)


def find_model_file(sbml_dir, bigg_id):
    if not os.path.isdir(sbml_dir):
        return None
    hits = [os.path.join(sbml_dir, f) for f in sorted(os.listdir(sbml_dir))
            if bigg_id.lower() in f.lower() and f.endswith((".xml", ".sbml", ".gz"))]
    return hits[0] if hits else None


def run_targeted_fba(sp, reactions, mode_dir):
    """Knock out each reaction once; resumes from / appends to the pipeline's checkpoint CSV."""
    from cobra.io import read_sbml_model, load_model

    ckpt_dir = os.path.join(mode_dir, "fba_targeted_checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = os.path.join(ckpt_dir, f"{sp['key']}_targeted_fba.csv")
    cols = ["Reaction", "WT_Growth", "KO_Growth", "FBA_Essential", "Status", "Solver_Status", "Detail"]
    old = pd.read_csv(ckpt) if os.path.exists(ckpt) else pd.DataFrame(columns=cols)
    results = {str(r["Reaction"]): dict(r) for _, r in old.iterrows()}

    path = find_model_file(SBML_DIR, sp["bigg"])
    print(f"{sp['key']}: loading {path or sp['bigg'] + ' from BiGG'}")
    model = read_sbml_model(path) if path else load_model(sp["bigg"])
    rmap = {normalize_id(r.id): r for r in model.reactions}
    wt = model.slim_optimize()
    todo = [r for r in reactions if r in rmap and results.get(r, {}).get("Status") != "success"]
    t0 = time.perf_counter()
    for i, rid in enumerate(todo, 1):
        try:
            with model:
                rmap[rid].knock_out()
                ko = model.slim_optimize(error_value=np.nan)
                st = str(model.solver.status)
            status = "success" if np.isfinite(ko) else "solver_nonoptimal"
            detail = ""
        except Exception as exc:
            ko, st, status, detail = np.nan, "exception", "solver_error", repr(exc)
        results[rid] = {
            "Reaction": rid, "WT_Growth": wt, "KO_Growth": ko,
            "FBA_Essential": bool(ko < FBA_RELATIVE_GROWTH_THRESHOLD * wt) if status == "success" else np.nan,
            "Status": status, "Solver_Status": st, "Detail": detail,
        }
        if i % FBA_CHECKPOINT_EVERY == 0 or i == len(todo):
            pd.DataFrame(list(results.values()), columns=cols).to_csv(ckpt, index=False)
            print(f"  {i}/{len(todo)} knockouts done ({time.perf_counter() - t0:.0f} s)")


pipe = SimpleNamespace(
    SPECIES_META=SPECIES_META, TOP_N_RXNS=TOP_N_RXNS,
    FBA_RELATIVE_GROWTH_THRESHOLD=FBA_RELATIVE_GROWTH_THRESHOLD, wrap=wrap, save_fig=save_fig,
)

GROUP_COLORS = {"Divergent": "#c0392b", "Conserved": "#2c6e9e"}


def load_inputs(mode_dir):
    cons = pd.read_csv(os.path.join(mode_dir, "module_cross_species_conservation.csv"))
    loadings = {}
    for sp in pipe.SPECIES_META:
        files = sorted(glob.glob(os.path.join(mode_dir, f"{sp['key']}_cnmf_loadings_k*.csv")))
        if files:
            loadings[sp["key"]] = pd.read_csv(files[-1], index_col=0)
    prof_path = os.path.join(mode_dir, "cnmf_reaction_category_percentages_and_clr.csv")
    prof = pd.read_csv(prof_path) if os.path.exists(prof_path) else None
    return cons, loadings, prof


def top_reactions_table(cons, loadings, top_n):
    """One row per (species, module, reaction) for the top-N loaded reactions of every module."""
    rows = []
    for r in cons.itertuples(index=False):
        df_w = loadings.get(r.Species_Key)
        if df_w is None or r.Component not in df_w.columns:
            continue
        top = df_w[r.Component].abs().sort_values(ascending=False).head(top_n)
        for rxn, load in top.items():
            rows.append({
                "Species_Key": r.Species_Key,
                "Species": r.Species,
                "Component": r.Component,
                "Group": "Divergent" if r.Is_Divergent else "Conserved",
                "Reaction": str(rxn),
                "Loading": float(load),
            })
    return pd.DataFrame(rows)


def load_or_run_fba(top_df, mode_dir, run_missing):
    frames = []
    for sp in pipe.SPECIES_META:
        key = sp["key"]
        wanted = sorted(top_df.loc[top_df["Species_Key"] == key, "Reaction"].unique())
        if not wanted:
            continue
        ckpt = os.path.join(mode_dir, "fba_targeted_checkpoints", f"{key}_targeted_fba.csv")
        have = pd.read_csv(ckpt) if os.path.exists(ckpt) else pd.DataFrame(columns=["Reaction"])
        done = set(have.loc[have.get("Status", pd.Series(dtype=str)) == "success", "Reaction"].astype(str)) \
            if "Status" in have.columns else set(have["Reaction"].astype(str))
        missing = [r for r in wanted if r not in done]
        print(f"{key}: {len(wanted)} top reactions, {len(done & set(wanted))} have FBA, {len(missing)} missing")
        if missing and run_missing:
            run_targeted_fba(sp, wanted, mode_dir)
            have = pd.read_csv(ckpt)
        if len(have):
            have = have.copy()
            have["Species_Key"] = key
            frames.append(have)
    if not frames:
        raise SystemExit("No FBA results found. Run without --no-fba (needs cobra + the SBML files).")
    fba = pd.concat(frames, ignore_index=True)
    fba["Reaction"] = fba["Reaction"].astype(str)
    fba = fba[fba["Status"] == "success"] if "Status" in fba.columns else fba
    fba["Growth_Ratio"] = fba["KO_Growth"] / fba["WT_Growth"]
    fba["FBA_Essential"] = fba["FBA_Essential"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return fba[["Species_Key", "Reaction", "KO_Growth", "WT_Growth", "Growth_Ratio", "FBA_Essential"]]


def test_divergent_vs_conserved(df, out):
    """
    Is essentiality different between divergent and conserved modules?
      - Reaction level, per species: Fisher's exact test on unique reactions
        (reactions that are top reactions in BOTH groups are dropped so each counts once).
      - Reaction level, all species: Cochran-Mantel-Haenszel test (stratified by species).
      - Module level, per species: Mann-Whitney U on each module's % essential
        (treats the module as the unit, so it is not inflated by 50 reactions per module).
    """
    rows, tables = [], []
    for sp, g in df.groupby("Species"):
        groups_per_rxn = g.groupby("Reaction")["Group"].nunique()
        clean = g[g["Reaction"].isin(groups_per_rxn[groups_per_rxn == 1].index)]
        clean = clean.drop_duplicates(["Reaction"])
        d = clean[clean["Group"] == "Divergent"]["FBA_Essential"]
        c = clean[clean["Group"] == "Conserved"]["FBA_Essential"]
        a, b = int(d.sum()), int(len(d) - d.sum())
        cc, dd = int(c.sum()), int(len(c) - c.sum())
        row = {"Species": sp, "Div_Essential": a, "Div_Total": len(d), "Cons_Essential": cc,
               "Cons_Total": len(c), "Shared_Reactions_Dropped": int((groups_per_rxn > 1).sum())}
        if len(d) and len(c):
            orr, p = fisher_exact([[a, b], [cc, dd]])
            row.update(Pct_Div=100 * a / len(d), Pct_Cons=100 * cc / len(c), Odds_Ratio=orr, Fisher_P=p)
            tables.append(np.array([[a, b], [cc, dd]], dtype=float))
        else:
            row.update(Pct_Div=np.nan, Pct_Cons=np.nan, Odds_Ratio=np.nan, Fisher_P=np.nan)

        mod = g.groupby(["Component", "Group"])["FBA_Essential"].mean().reset_index()
        md = mod[mod["Group"] == "Divergent"]["FBA_Essential"]
        mc = mod[mod["Group"] == "Conserved"]["FBA_Essential"]
        row["N_Div_Modules"], row["N_Cons_Modules"] = len(md), len(mc)
        row["Module_MWU_P"] = (float(mannwhitneyu(md, mc, alternative="two-sided").pvalue)
                               if len(md) >= 2 and len(mc) >= 2 else np.nan)
        rows.append(row)

    res = pd.DataFrame(rows)

    # Cochran-Mantel-Haenszel across species
    if tables:
        num = sum(t[0, 0] - t[0].sum() * t[:, 0].sum() / t.sum() for t in tables)
        var = sum(t[0].sum() * t[1].sum() * t[:, 0].sum() * t[:, 1].sum() / (t.sum() ** 2 * (t.sum() - 1))
                  for t in tables if t.sum() > 1)
        stat = (abs(num) - 0.5) ** 2 / var if var > 0 else np.nan
        cmh_p = float(chi2.sf(stat, 1)) if np.isfinite(stat) else np.nan
        mh_or = (sum(t[0, 0] * t[1, 1] / t.sum() for t in tables)
                 / max(sum(t[0, 1] * t[1, 0] / t.sum() for t in tables), 1e-12))
    else:
        cmh_p, mh_or = np.nan, np.nan

    res.to_csv(os.path.join(out, "fba_divergent_vs_conserved_tests.csv"), index=False)
    with open(os.path.join(out, "fba_divergent_vs_conserved_tests.txt"), "w") as fh:
        fh.write("Divergent vs conserved essentiality\n")
        fh.write("Reaction level (Fisher, per species) and module level (Mann-Whitney, per species)\n\n")
        for r in res.itertuples(index=False):
            fh.write(f"{r.Species}: divergent {r.Div_Essential}/{r.Div_Total} "
                     f"({r.Pct_Div:.1f}%) vs conserved {r.Cons_Essential}/{r.Cons_Total} ({r.Pct_Cons:.1f}%) | "
                     f"OR={r.Odds_Ratio:.2f}, Fisher p={r.Fisher_P:.3g} | "
                     f"module MWU p={r.Module_MWU_P:.3g} ({r.N_Div_Modules} vs {r.N_Cons_Modules} modules)\n")
        fh.write(f"\nAll species (Cochran-Mantel-Haenszel): common OR={mh_or:.2f}, p={cmh_p:.3g}\n")
    print(open(os.path.join(out, "fba_divergent_vs_conserved_tests.txt")).read())
    return res, mh_or, cmh_p


def fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def fig_forest(res, out):
    """Forest plot: odds ratio (divergent vs conserved essentiality) with 95% CI per species + pooled MH."""
    from scipy.stats.contingency import odds_ratio as _or
    rows, tabs = [], []
    for r in res.itertuples(index=False):
        a, b = r.Div_Essential, r.Div_Total - r.Div_Essential
        c, d = r.Cons_Essential, r.Cons_Total - r.Cons_Essential
        if r.Div_Total == 0 or r.Cons_Total == 0:
            continue
        t = np.array([[a, b], [c, d]], dtype=float)
        tabs.append(t)
        o = _or(t.astype(int), kind="conditional")
        lo, hi = o.confidence_interval(0.95)
        rows.append(dict(label=f"{r.Species}", sub=f"{a}/{a + b} vs {c}/{c + d}",
                         OR=o.statistic, lo=lo, hi=hi, p=r.Fisher_P))
    if not rows:
        return
    # Mantel-Haenszel pooled OR with Robins-Breslow-Greenland CI
    R = sum(t[0, 0] * t[1, 1] / t.sum() for t in tabs)
    S = sum(t[0, 1] * t[1, 0] / t.sum() for t in tabs)
    P = [(t[0, 0] + t[1, 1]) / t.sum() for t in tabs]
    Q = [(t[0, 1] + t[1, 0]) / t.sum() for t in tabs]
    Rk = [t[0, 0] * t[1, 1] / t.sum() for t in tabs]
    Sk = [t[0, 1] * t[1, 0] / t.sum() for t in tabs]
    mh = R / S
    var = (sum(p * r for p, r in zip(P, Rk)) / (2 * R ** 2)
           + sum(p * s_ + q * r for p, q, r, s_ in zip(P, Q, Rk, Sk)) / (2 * R * S)
           + sum(q * s_ for q, s_ in zip(Q, Sk)) / (2 * S ** 2))
    se = np.sqrt(var)
    pooled = dict(OR=mh, lo=mh * np.exp(-1.96 * se), hi=mh * np.exp(1.96 * se))
    pd.DataFrame(rows + [dict(label="Pooled (MH)", **pooled)]).to_csv(
        os.path.join(out, "fba_forest_plot_values.csv"), index=False)

    floor, ceil = 0.05, 20
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.5, 0.75 * (n + 2) + 1.2))
    for i, r in enumerate(rows):
        y = n - i + 1
        lo, hi = max(r["lo"], floor), min(r["hi"], ceil)
        sig = np.isfinite(r["p"]) and r["p"] < 0.05
        col = "#c0392b" if sig else "#555555"
        ax.plot([lo, hi], [y, y], color=col, lw=2)
        if r["lo"] < floor:
            ax.annotate("", xy=(floor, y), xytext=(floor * 1.6, y),
                        arrowprops=dict(arrowstyle="->", color=col, lw=2))
        if r["OR"] > 0:
            ax.plot(r["OR"], y, "s", color=col, ms=9)
        else:
            ax.text(floor * 1.15, y + 0.22, "OR = 0", fontsize=8, color=col)
        ax.text(ceil * 1.25, y, f"{r['OR']:.2f} [{r['lo']:.2f}-{r['hi']:.2f}]   {fmt_p(r['p'])}",
                va="center", fontsize=9)
    yd = 0.6
    ax.fill([pooled["lo"], pooled["OR"], pooled["hi"], pooled["OR"]],
            [yd, yd + 0.25, yd, yd - 0.25], color="#2c3e50")
    ax.text(ceil * 1.25, yd, f"{pooled['OR']:.2f} [{pooled['lo']:.2f}-{pooled['hi']:.2f}]",
            va="center", fontsize=9, fontweight="bold")
    ax.axvline(1, color="#999999", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(floor, ceil)
    ticks = [0.1, 0.25, 0.5, 1, 2, 4, 10]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_yticks([n - i + 1 for i in range(n)] + [yd])
    ax.set_yticklabels([f"{r['label']}\n{r['sub']}" for r in rows] + ["All species\n(Mantel-Haenszel)"])
    for t in ax.get_yticklabels()[-1:]:
        t.set_fontweight("bold")
    ax.set_ylim(0, n + 1.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Odds ratio of essentiality (log scale)")
    ax.text(0.98, -0.2, "more essential in divergent \u2192", transform=ax.transAxes, ha="right",
            fontsize=9, color="#c0392b")
    ax.text(0.02, -0.2, "\u2190 more essential in conserved", transform=ax.transAxes, ha="left",
            fontsize=9, color="#2c6e9e")
    ax.set_title("Divergent vs conserved module essentiality (FBA)", pad=12)
    pipe.save_fig(fig, os.path.join(out, "fba_essentiality_forest_plot.png"))


def fig_bar_by_group(df, out, tests=None):
    """Main figure: % essential among top reactions, divergent vs conserved, per species."""
    # A reaction can sit in several modules; count it once per species & group
    uniq = df.drop_duplicates(["Species", "Group", "Reaction"])
    summ = (uniq.groupby(["Species", "Group"])["FBA_Essential"]
            .agg(n_ess="sum", n="count").reset_index())
    summ["Pct"] = 100 * summ["n_ess"] / summ["n"]
    summ.to_csv(os.path.join(out, "fba_essential_by_group.csv"), index=False)

    species = [s["label"] for s in pipe.SPECIES_META if s["label"] in summ["Species"].values]
    groups = ["Divergent", "Conserved"]
    x = np.arange(len(species))
    w = 0.38
    fig, ax = plt.subplots(figsize=(1.9 * len(species) + 3, 5))
    for i, g in enumerate(groups):
        sub = summ[summ["Group"] == g].set_index("Species").reindex(species)
        bars = ax.bar(x + (i - 0.5) * w, sub["Pct"].fillna(0), w, label=g,
                      color=GROUP_COLORS[g], edgecolor="white")
        for b, (_, r) in zip(bars, sub.iterrows()):
            txt = "no data" if pd.isna(r["n"]) else f"{int(r['n_ess'])}/{int(r['n'])}"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, txt,
                    ha="center", va="bottom", fontsize=8, color="#333333")
    ymax = max(10, summ["Pct"].max() * 1.35)
    if tests is not None:
        res, mh_or, cmh_p = tests
        pmap = res.set_index("Species")["Fisher_P"]
        for xi, sp in zip(x, species):
            top = summ.loc[summ["Species"] == sp, "Pct"].max()
            y = top + ymax * 0.09
            ax.plot([xi - w / 2, xi - w / 2, xi + w / 2, xi + w / 2],
                    [y - ymax * 0.015, y, y, y - ymax * 0.015], color="#333333", lw=0.8)
            ax.text(xi, y + ymax * 0.01, fmt_p(pmap.get(sp, np.nan)), ha="center", va="bottom", fontsize=8)
        ax.text(0.0, -0.14, f"Fisher's exact test per species; all species combined (CMH): "
                f"OR = {mh_or:.2f}, {fmt_p(cmh_p)}", transform=ax.transAxes, fontsize=8, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(species)
    ax.set_ylabel("Top module reactions essential in FBA (%)")
    ax.set_ylim(0, ymax)
    ax.set_title("Are divergent metaprograms functionally important?", pad=12)
    ax.legend(title="Module type", bbox_to_anchor=(1.01, 1), loc="upper left")
    pipe.save_fig(fig, os.path.join(out, "fba_essential_divergent_vs_conserved.png"))
    return summ


def fig_per_module(df, prof, out):
    """Stacked bars: % essential vs non-essential among each module's top reactions, one panel per species."""
    per_mod = (df.groupby(["Species", "Species_Key", "Component", "Group"])["FBA_Essential"]
               .agg(n_ess="sum", n="count").reset_index())
    per_mod["Pct_Essential"] = 100 * per_mod["n_ess"] / per_mod["n"]
    per_mod["Pct_Nonessential"] = 100 - per_mod["Pct_Essential"]
    if prof is not None:
        dom = (prof.sort_values("Percentage", ascending=False)
               .drop_duplicates(["Species_Key", "Component"])[["Species_Key", "Component", "Subsystem"]])
        per_mod = per_mod.merge(dom, on=["Species_Key", "Component"], how="left")
    per_mod.to_csv(os.path.join(out, "fba_essential_per_module.csv"), index=False)

    species = [s["label"] for s in pipe.SPECIES_META if s["label"] in per_mod["Species"].values]
    n_max = max(per_mod.groupby("Species").size())
    fig, axes = plt.subplots(len(species), 1, figsize=(max(9, 0.45 * n_max + 3), 2.8 * len(species)),
                             sharey=True, squeeze=False)
    for ax, sp in zip(axes[:, 0], species):
        sub = per_mod[per_mod["Species"] == sp].sort_values(["Group", "Pct_Essential"], ascending=[False, False])
        x = np.arange(len(sub))
        ax.bar(x, sub["Pct_Essential"], color="#c0392b", edgecolor="white", width=0.8, label="Essential")
        ax.bar(x, sub["Pct_Nonessential"], bottom=sub["Pct_Essential"], color="#d5d8dc",
               edgecolor="white", width=0.8, label="Non-essential")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Component"], rotation=45, ha="right", fontsize=8)
        for tick, grp in zip(ax.get_xticklabels(), sub["Group"]):
            if grp == "Divergent":
                tick.set_color("#c0392b")
                tick.set_fontweight("bold")
        for xi, (_, r) in zip(x, sub.iterrows()):
            ax.text(xi, 101, f"{int(r['n_ess'])}/{int(r['n'])}", ha="center", va="bottom", fontsize=6.5,
                    color="#444444")
        ax.set_ylim(0, 110)
        ax.set_xlim(-0.6, n_max - 0.4)
        ax.set_ylabel("% of top reactions")
        ax.set_title(sp, loc="left", fontsize=11)
    axes[0, 0].legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.suptitle("Essential vs non-essential reactions per module\n(bold red module names = divergent)",
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    pipe.save_fig(fig, os.path.join(out, "fba_essential_per_module.png"))


def fig_loading_vs_growth(df, out):
    """Each reaction: NMF loading vs knockout growth (fraction of wild type)."""
    species = [s["label"] for s in pipe.SPECIES_META if s["label"] in df["Species"].values]
    fig, axes = plt.subplots(1, len(species), figsize=(3.6 * len(species), 4), sharey=True, squeeze=False)
    for ax, sp in zip(axes[0], species):
        sub = df[df["Species"] == sp]
        for g, c in GROUP_COLORS.items():
            s = sub[sub["Group"] == g]
            ax.scatter(s["Loading"], s["Growth_Ratio"].clip(0, 1.05), s=14, alpha=0.6, color=c, label=g, lw=0)
        ax.axhline(pipe.FBA_RELATIVE_GROWTH_THRESHOLD, ls="--", lw=0.8, color="#555555")
        ax.set_title(sp, fontsize=11)
        ax.set_xlabel("NMF loading")
    axes[0][0].set_ylabel("Knockout growth / wild type")
    axes[0][-1].legend(loc="center right", fontsize=8)
    fig.suptitle("Are a module's most central reactions also the most essential?\n"
                 "(dashed line = essentiality cutoff)", fontweight="bold", y=1.04)
    pipe.save_fig(fig, os.path.join(out, "fba_loading_vs_knockout_growth.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode_dir", help="e.g. cnmf_bigg_targeted_fba_results/filtered")
    ap.add_argument("--top-n", type=int, default=pipe.TOP_N_RXNS)
    ap.add_argument("--no-fba", action="store_true", help="only plot existing FBA results")
    args = ap.parse_args()

    out = os.path.join(args.mode_dir, "fba_figures")
    os.makedirs(out, exist_ok=True)
    cons, loadings, prof = load_inputs(args.mode_dir)
    top = top_reactions_table(cons, loadings, args.top_n)
    fba = load_or_run_fba(top, args.mode_dir, run_missing=not args.no_fba)
    df = top.merge(fba, on=["Species_Key", "Reaction"], how="inner")
    df.to_csv(os.path.join(out, "fba_top_reactions_merged.csv"), index=False)
    print(f"{len(df)} module-reaction rows with FBA results")

    tests = test_divergent_vs_conserved(df, out)
    fig_bar_by_group(df, out, tests)
    fig_forest(tests[0], out)
    fig_per_module(df, prof, out)
    fig_loading_vs_growth(df, out)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
