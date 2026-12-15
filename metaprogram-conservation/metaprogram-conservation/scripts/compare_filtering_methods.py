"""
Does the preprocessing used by Kim, Ashlock & Yoon (2019) throw away essential biology,
and is the PPR + consensus NMF approach robust without it?

Standalone. Needs: cobra, networkx, numpy, pandas, scipy, scikit-learn, matplotlib, seaborn.
Uses the cNMF loadings already written by cnmf_pipeline.py (filtered/ and unfiltered/ folders).

What it computes, per species:
  1. Information loss from filtering
     - reactions removed, essential reactions removed (FBA on ALL reactions, cached),
       subsystems of removed essential reactions, reactions left isolated
  2. Robustness to the filtering choice (filtered vs unfiltered, on shared reactions)
     - Louvain communities (graph-community approach, as in the paper's modularity analysis): ARI
     - cNMF modules (argmax of consensus loadings): ARI
     - centrality ranks (betweenness, bridging centrality): Spearman correlation
     - Louvain seed-to-seed stability (ARI across seeds) for context
  3. Biological coherence: NMI between modules and BiGG subsystems
  4. Predicting FBA essentiality (5-fold cross-validated ROC AUC, logistic regression)
     - centrality features vs cNMF loadings vs both

Outputs in <results_dir>/method_comparison/:
  fba_all_reactions_<species>.csv   (cache; delete to recompute)
  information_loss.csv, removed_essential_by_subsystem.csv, method_comparison.csv
  Figure_filtering_vs_cnmf.png/.pdf

Usage:
  python compare_filtering_methods.py cnmf_bigg_targeted_fba_results
  python compare_filtering_methods.py cnmf_bigg_targeted_fba_results --species E_coli B_subtilis
"""
import argparse
import glob
import os
import re
import time

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------------------------
# Settings (match cnmf_pipeline.py)
# ------------------------------------------------------------------------------
SBML_DIR = os.environ.get("SBML_DIR", "data")
SPECIES_META = [
    {"key": "E_coli",       "label": "E. coli",       "bigg": "iJO1366"},
    {"key": "B_subtilis",   "label": "B. subtilis",   "bigg": "iYO844"},
    {"key": "K_pneumoniae", "label": "K. pneumoniae", "bigg": "iYL1228"},
    {"key": "S_cerevisiae", "label": "S. cerevisiae", "bigg": "iMM904"},
]
CURRENCY_PERCENTILE = 98.5
CANONICAL_CURRENCY = {
    "atp", "adp", "amp", "gtp", "gdp", "gmp", "ctp", "cdp", "cmp", "utp", "udp", "ump",
    "nad", "nadh", "nadp", "nadph", "fad", "fadh2", "fmn", "fmnh2",
    "h2o", "h", "pi", "ppi", "co2", "o2", "nh4", "hco3", "coa", "acp",
}
ESSENTIAL_THRESHOLD = 0.05      # KO growth < 5% of wild type
LOUVAIN_SEEDS = 10
BETWEENNESS_SAMPLES = 500        # approximate betweenness for speed (None = exact)
FBA_PROCESSES = max(1, (os.cpu_count() or 2) - 1)

FILT_COLOR, UNF_COLOR = "#c0392b", "#2c6e9e"
METHOD_COLORS = {"Louvain communities": "#7f8c8d", "Centrality (betweenness)": "#b9770e",
                 "Centrality (bridging)": "#d4ac0d", "cNMF modules": "#2c6e9e"}

sns.set_theme(style="white", context="paper", font_scale=1.05)
plt.rcParams.update({
    "savefig.dpi": 300, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
})


# ------------------------------------------------------------------------------
# Network construction (same rules as cnmf_pipeline.py)
# ------------------------------------------------------------------------------
def normalize_id(raw_id, is_met=False):
    clean = re.sub(r"^M_" if is_met else r"^R_", "", str(raw_id).strip())
    return re.sub(r"^__[^_]+__", "", clean)


def base_met(met_id):
    clean = normalize_id(met_id, is_met=True)
    return clean.rsplit("_", 1)[0].lower() if "_" in clean else clean.lower()


def is_transport_or_exchange(rxn):
    rid = normalize_id(rxn.id)
    if rxn.boundary or rid.startswith(("EX_", "DM_", "SK_", "BIOMASS", "biomass")):
        return True
    if len(rxn.compartments) > 1:
        if {base_met(m.id) for m in rxn.reactants} == {base_met(m.id) for m in rxn.products}:
            return True
    return False


def build_graph(model, filtered):
    rxns = [r for r in model.reactions if not is_transport_or_exchange(r)] if filtered else list(model.reactions)
    excluded = set()
    if filtered and rxns:
        part = {}
        for r in rxns:
            for m in r.metabolites:
                part[m.id] = part.get(m.id, 0) + 1
        cutoff = np.percentile(list(part.values()), CURRENCY_PERCENTILE)
        excluded = {m for m, c in part.items() if c >= cutoff or base_met(m) in CANONICAL_CURRENCY}
    prod, cons = {}, {}
    for r in rxns:
        rid = normalize_id(r.id)
        rev = r.lower_bound < 0 < r.upper_bound
        for m, coeff in r.metabolites.items():
            if m.id in excluded:
                continue
            if coeff < 0 or rev:
                cons.setdefault(m.id, set()).add(rid)
            if coeff > 0 or rev:
                prod.setdefault(m.id, set()).add(rid)
    G = nx.DiGraph()
    G.add_nodes_from(normalize_id(r.id) for r in rxns)  # keep isolated ones so we can count them
    for m in prod.keys() & cons.keys():
        for u in prod[m]:
            for v in cons[m]:
                if u != v:
                    G.add_edge(u, v)
    return G, len(excluded)


def connected_part(G):
    """The pipeline only keeps reactions with at least one edge."""
    return G.subgraph([n for n in G if G.degree(n) > 0]).copy()


# ------------------------------------------------------------------------------
# FBA on every reaction (cached)
# ------------------------------------------------------------------------------
def fba_all_reactions(model, sp, out_dir):
    cache = os.path.join(out_dir, f"fba_all_reactions_{sp['key']}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    from cobra.flux_analysis import single_reaction_deletion
    t0 = time.perf_counter()
    print(f"  {sp['key']}: FBA knockout of all {len(model.reactions)} reactions "
          f"({FBA_PROCESSES} processes; cached afterwards)")
    wt = model.slim_optimize()
    res = single_reaction_deletion(model, processes=FBA_PROCESSES)
    res["Reaction"] = res["ids"].map(lambda s: normalize_id(next(iter(s))))
    res["KO_Growth"] = res["growth"].astype(float)
    res["WT_Growth"] = wt
    # infeasible knockout (NaN) = cannot grow = essential
    res["Essential"] = res["KO_Growth"].fillna(0.0) < ESSENTIAL_THRESHOLD * wt
    res = res[["Reaction", "WT_Growth", "KO_Growth", "Essential"]]
    res.to_csv(cache, index=False)
    print(f"  {sp['key']}: {int(res['Essential'].sum())} essential reactions "
          f"({time.perf_counter() - t0:.0f} s)")
    return res


# ------------------------------------------------------------------------------
# Methods being compared
# ------------------------------------------------------------------------------
def louvain_labels(G, seed):
    comms = nx.community.louvain_communities(G.to_undirected(), seed=seed)
    return {n: i for i, c in enumerate(comms) for n in c}


def centralities(G):
    U = G.to_undirected()
    k = None if BETWEENNESS_SAMPLES is None or BETWEENNESS_SAMPLES >= len(G) else BETWEENNESS_SAMPLES
    btw = nx.betweenness_centrality(G, k=k, seed=0)
    deg = dict(U.degree())
    # Bridging coefficient (Hwang et al.): (1/deg(v)) / sum over neighbours of 1/deg(u)
    bc = {}
    for v in U:
        nb = list(U.neighbors(v))
        denom = sum(1.0 / deg[u] for u in nb if deg[u] > 0)
        bc[v] = (1.0 / deg[v]) / denom if deg[v] > 0 and denom > 0 else 0.0
    bridging = {v: btw[v] * bc[v] for v in G}
    return pd.DataFrame({
        "In_Degree": dict(G.in_degree()), "Out_Degree": dict(G.out_degree()),
        "Betweenness": btw, "Bridging": bridging,
    })


def load_cnmf(results_dir, mode, key):
    files = sorted(glob.glob(os.path.join(results_dir, mode, f"{key}_cnmf_loadings_k*.csv")))
    if not files:
        return None
    W = pd.read_csv(files[-1], index_col=0)
    W.index = W.index.astype(str)
    return W


def ari_on_shared(lab_a, lab_b):
    shared = sorted(set(lab_a) & set(lab_b))
    if len(shared) < 10:
        return np.nan, len(shared)
    return adjusted_rand_score([lab_a[r] for r in shared], [lab_b[r] for r in shared]), len(shared)


def nmi_with_subsystem(labels, subsys):
    rs = [r for r in labels if subsys.get(r)]
    if len(rs) < 10:
        return np.nan
    return normalized_mutual_info_score([subsys[r] for r in rs], [labels[r] for r in rs])


def cv_auc(X, y, seed=0):
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        return np.nan
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, prob)


# ------------------------------------------------------------------------------
# Per-species analysis
# ------------------------------------------------------------------------------
def analyse_species(sp, model, results_dir, out_dir):
    subsys = {normalize_id(r.id): (r.subsystem or "Unassigned") for r in model.reactions}
    fba = fba_all_reactions(model, sp, out_dir)
    ess = dict(zip(fba["Reaction"].astype(str), fba["Essential"].astype(bool)))

    G_unf_full, _ = build_graph(model, filtered=False)
    G_filt_full, n_currency = build_graph(model, filtered=True)
    G_unf, G_filt = connected_part(G_unf_full), connected_part(G_filt_full)

    all_rxns = {normalize_id(r.id) for r in model.reactions}
    kept = set(G_filt.nodes)
    removed = all_rxns - kept
    ess_all = {r for r in all_rxns if ess.get(r, False)}
    ess_removed = ess_all & removed
    removed_transport = {normalize_id(r.id) for r in model.reactions if is_transport_or_exchange(r)}
    isolated = set(G_filt_full.nodes) - kept  # lost only because currency edges were cut

    info = {
        "Species": sp["label"],
        "Reactions_Total": len(all_rxns),
        "Reactions_Kept_Filtered": len(kept),
        "Reactions_Removed": len(removed),
        "Pct_Reactions_Removed": 100 * len(removed) / len(all_rxns),
        "Removed_As_Transport_Exchange": len(removed_transport & removed),
        "Removed_Isolated_By_Currency_Filter": len(isolated),
        "Currency_Metabolites_Removed": n_currency,
        "Essential_Total": len(ess_all),
        "Essential_Removed": len(ess_removed),
        "Pct_Essential_Removed": 100 * len(ess_removed) / max(1, len(ess_all)),
        "Pct_Removed_That_Are_Essential": 100 * len(ess_removed) / max(1, len(removed)),
        "Pct_Kept_That_Are_Essential": 100 * len(ess_all & kept) / max(1, len(kept)),
        "Edges_Unfiltered": G_unf.number_of_edges(),
        "Edges_Filtered": G_filt.number_of_edges(),
    }
    lost_subsys = pd.Series([subsys.get(r, "Unassigned") for r in ess_removed]).value_counts()
    lost_df = lost_subsys.rename_axis("Subsystem").reset_index(name="Essential_Reactions_Removed")
    lost_df.insert(0, "Species", sp["label"])

    rows = []
    # --- Louvain ---
    lv_unf = louvain_labels(G_unf, 0)
    lv_filt = louvain_labels(G_filt, 0)
    seed_aris = [ari_on_shared(louvain_labels(G_filt, s), lv_filt)[0] for s in range(1, LOUVAIN_SEEDS)]
    ari, n_sh = ari_on_shared(lv_filt, lv_unf)
    rows.append(dict(Species=sp["label"], Method="Louvain communities", Robustness=ari,
                     Robustness_Metric="ARI filtered vs unfiltered", N_Shared=n_sh,
                     Seed_Stability_ARI=float(np.nanmean(seed_aris)),
                     NMI_Subsystem_Unfiltered=nmi_with_subsystem(lv_unf, subsys),
                     NMI_Subsystem_Filtered=nmi_with_subsystem(lv_filt, subsys)))

    # --- Centrality ---
    c_unf, c_filt = centralities(G_unf), centralities(G_filt)
    shared = c_unf.index.intersection(c_filt.index)
    for col, name in [("Betweenness", "Centrality (betweenness)"), ("Bridging", "Centrality (bridging)")]:
        rho = spearmanr(c_unf.loc[shared, col], c_filt.loc[shared, col]).statistic if len(shared) > 10 else np.nan
        rows.append(dict(Species=sp["label"], Method=name, Robustness=rho,
                         Robustness_Metric="Spearman rank filtered vs unfiltered", N_Shared=len(shared)))

    # --- cNMF (from pipeline outputs) ---
    W_unf, W_filt = load_cnmf(results_dir, "unfiltered", sp["key"]), load_cnmf(results_dir, "filtered", sp["key"])
    nmf_unf = {r: int(i) for r, i in zip(W_unf.index, np.argmax(W_unf.to_numpy(), axis=1))} if W_unf is not None else {}
    nmf_filt = {r: int(i) for r, i in zip(W_filt.index, np.argmax(W_filt.to_numpy(), axis=1))} if W_filt is not None else {}
    ari, n_sh = ari_on_shared(nmf_filt, nmf_unf) if nmf_unf and nmf_filt else (np.nan, 0)
    rows.append(dict(Species=sp["label"], Method="cNMF modules", Robustness=ari,
                     Robustness_Metric="ARI filtered vs unfiltered", N_Shared=n_sh,
                     NMI_Subsystem_Unfiltered=nmi_with_subsystem(nmf_unf, subsys) if nmf_unf else np.nan,
                     NMI_Subsystem_Filtered=nmi_with_subsystem(nmf_filt, subsys) if nmf_filt else np.nan))

    # --- Predicting essentiality on the unfiltered network (the full picture) ---
    auc_rows = []
    feat = c_unf.copy()
    feat["Essential"] = [ess.get(r, False) for r in feat.index]
    y = feat["Essential"].to_numpy(dtype=int)
    cent_cols = ["In_Degree", "Out_Degree", "Betweenness", "Bridging"]
    auc_rows.append(("Centrality", cv_auc(np.log1p(feat[cent_cols].to_numpy()), y)))
    if W_unf is not None:
        common = feat.index.intersection(W_unf.index)
        y_c = feat.loc[common, "Essential"].to_numpy(dtype=int)
        auc_rows.append(("cNMF loadings", cv_auc(W_unf.loc[common].to_numpy(), y_c)))
        both = np.hstack([np.log1p(feat.loc[common, cent_cols].to_numpy()), W_unf.loc[common].to_numpy()])
        auc_rows.append(("Both", cv_auc(both, y_c)))
    auc_df = pd.DataFrame([dict(Species=sp["label"], Features=f, CV_AUC=a) for f, a in auc_rows])

    return info, lost_df, pd.DataFrame(rows), auc_df


# ------------------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------------------
def make_figure(info, comp, auc, lost, out):
    species = list(info["Species"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
    (ax_a, ax_b), (ax_c, ax_d) = axes
    x = np.arange(len(species))
    w = 0.38

    # A: what filtering removes
    ax_a.bar(x - w / 2, info["Pct_Reactions_Removed"], w, color="#95a5a6", label="All reactions")
    ax_a.bar(x + w / 2, info["Pct_Essential_Removed"], w, color=FILT_COLOR, label="FBA-essential reactions")
    for xi, r in zip(x, info.itertuples()):
        ax_a.text(xi + w / 2, r.Pct_Essential_Removed + 1, f"{r.Essential_Removed}/{r.Essential_Total}",
                  ha="center", fontsize=8)
        ax_a.text(xi - w / 2, r.Pct_Reactions_Removed + 1, f"{r.Reactions_Removed}/{r.Reactions_Total}",
                  ha="center", fontsize=8, color="#555555")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(species, style="italic")
    ax_a.set_ylabel("Removed by the filtering step (%)")
    ax_a.set_ylim(0, max(info["Pct_Reactions_Removed"].max(), info["Pct_Essential_Removed"].max()) * 1.25 + 5)
    ax_a.set_title("Filtering removes essential reactions", loc="left")
    ax_a.legend(loc="upper right")

    # B: robustness to filtering
    order = ["Louvain communities", "Centrality (betweenness)", "Centrality (bridging)", "cNMF modules"]
    rb = comp.pivot(index="Species", columns="Method", values="Robustness").reindex(index=species, columns=order)
    bw = 0.8 / len(order)
    for i, m in enumerate(order):
        ax_b.bar(x - 0.4 + bw * (i + 0.5), rb[m], bw, color=METHOD_COLORS[m], label=m)
    ax_b.axhline(1, color="#aaaaaa", ls=":", lw=1)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(species, style="italic")
    ax_b.set_ylim(0, 1.1)
    ax_b.set_ylabel("Agreement, filtered vs unfiltered\n(ARI for modules, Spearman for centrality)")
    ax_b.set_title("Which results survive the filtering choice?", loc="left")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)

    # C: biological coherence
    nm = comp[comp["Method"].isin(["Louvain communities", "cNMF modules"])]
    nm = nm.melt(id_vars=["Species", "Method"], value_vars=["NMI_Subsystem_Unfiltered", "NMI_Subsystem_Filtered"],
                 var_name="Network", value_name="NMI")
    nm["Network"] = nm["Network"].str.replace("NMI_Subsystem_", "")
    nm["Group"] = nm["Method"].str.replace(" communities", "").str.replace(" modules", "") + " (" + nm["Network"].str.lower() + ")"
    groups = ["Louvain (filtered)", "Louvain (unfiltered)", "cNMF (filtered)", "cNMF (unfiltered)"]
    gcol = ["#bdc3c7", "#7f8c8d", "#85b7eb", "#2c6e9e"]
    for i, (g, c) in enumerate(zip(groups, gcol)):
        sub = nm[nm["Group"] == g].set_index("Species").reindex(species)
        ax_c.bar(x - 0.4 + bw * (i + 0.5), sub["NMI"], bw, color=c, label=g)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(species, style="italic")
    ax_c.set_ylabel("NMI with BiGG subsystems")
    ax_c.set_title("Do modules match known pathways?", loc="left")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)

    # D: predicting essentiality
    feats = ["Centrality", "cNMF loadings", "Both"]
    fcol = ["#b9770e", "#2c6e9e", "#1b2631"]
    ap = auc.pivot(index="Species", columns="Features", values="CV_AUC").reindex(index=species, columns=feats)
    fw = 0.8 / len(feats)
    for i, (f, c) in enumerate(zip(feats, fcol)):
        ax_d.bar(x - 0.4 + fw * (i + 0.5), ap[f], fw, color=c, label=f)
    ax_d.axhline(0.5, color="#555555", ls="--", lw=1)
    ax_d.text(len(species) - 0.5, 0.51, "chance", ha="right", fontsize=8, color="#555555")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(species, style="italic")
    ax_d.set_ylim(0.4, 1.0)
    ax_d.set_ylabel("Cross-validated ROC AUC")
    ax_d.set_title("Predicting FBA essentiality (unfiltered network)", loc="left")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)

    for ax, L in zip([ax_a, ax_b, ax_c, ax_d], "ABCD"):
        ax.text(-0.1, 1.06, L, transform=ax.transAxes, fontsize=16, fontweight="bold")
    fig.tight_layout(h_pad=3.5, w_pad=3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"Figure_filtering_vs_cnmf.{ext}"), bbox_inches="tight",
                    pad_inches=0.3, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------
def load_model(sp):
    from cobra.io import read_sbml_model, load_model as cobra_load
    if sp.get("cobra_builtin"):
        return cobra_load(sp["cobra_builtin"])
    files = [os.path.join(SBML_DIR, f) for f in sorted(os.listdir(SBML_DIR))
             if sp["bigg"].lower() in f.lower() and f.endswith((".xml", ".sbml", ".gz"))] \
        if os.path.isdir(SBML_DIR) else []
    return read_sbml_model(files[0]) if files else cobra_load(sp["bigg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", help="folder holding filtered/ and unfiltered/ (e.g. cnmf_bigg_targeted_fba_results)")
    ap.add_argument("--species", nargs="*", help="species keys to run (default: all)")
    ap.add_argument("--test", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    species = SPECIES_META
    if args.test:
        species = [{"key": "Test", "label": "E. coli core", "bigg": "textbook", "cobra_builtin": "textbook"}]
    if args.species:
        species = [s for s in species if s["key"] in args.species]

    out = os.path.join(args.results_dir, "method_comparison")
    os.makedirs(out, exist_ok=True)
    infos, losts, comps, aucs = [], [], [], []
    for sp in species:
        print(f"== {sp['label']}")
        model = load_model(sp)
        info, lost, comp, auc = analyse_species(sp, model, args.results_dir, out)
        infos.append(info), losts.append(lost), comps.append(comp), aucs.append(auc)

    info_df = pd.DataFrame(infos)
    lost_df = pd.concat(losts, ignore_index=True)
    comp_df = pd.concat(comps, ignore_index=True)
    auc_df = pd.concat(aucs, ignore_index=True)
    info_df.to_csv(os.path.join(out, "information_loss.csv"), index=False)
    lost_df.to_csv(os.path.join(out, "removed_essential_by_subsystem.csv"), index=False)
    comp_df.merge(auc_df.pivot(index="Species", columns="Features", values="CV_AUC").add_prefix("AUC_"),
                  left_on="Species", right_index=True, how="left") \
        .to_csv(os.path.join(out, "method_comparison.csv"), index=False)
    make_figure(info_df, comp_df, auc_df, lost_df, out)

    pd.set_option("display.width", 160)
    print("\nInformation loss:")
    print(info_df[["Species", "Pct_Reactions_Removed", "Essential_Removed", "Essential_Total",
                   "Pct_Essential_Removed", "Pct_Removed_That_Are_Essential", "Pct_Kept_That_Are_Essential"]]
          .round(1).to_string(index=False))
    print("\nRobustness and coherence:")
    print(comp_df[["Species", "Method", "Robustness", "Seed_Stability_ARI", "NMI_Subsystem_Unfiltered",
                   "NMI_Subsystem_Filtered"]].round(3).to_string(index=False))
    print("\nEssentiality prediction (CV AUC):")
    print(auc_df.pivot(index="Species", columns="Features", values="CV_AUC").round(3).to_string())
    print("\nTop essential subsystems lost to filtering:")
    print(lost_df.groupby("Species").head(5).to_string(index=False))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
