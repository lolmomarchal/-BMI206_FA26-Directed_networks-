# Conservation of metabolic metaprograms across species

Code for the analysis *"Consensus NMF of the full metabolic network reveals conserved and divergent metaprograms."*

We decompose reaction-centric metabolic networks of four organisms into **metaprograms** with consensus non-negative matrix factorisation (cNMF) of network proximity, and ask:

1. Does the network filtering used by Kim, Ashlock & Yoon (2019, *BMC Bioinformatics* 20:328) remove essential metabolism?
2. Does cNMF on the full network capture essentiality better than centrality?
3. How conserved are metaprograms across species, what distinguishes divergent ones, and are they essential for growth?

Species: *E. coli* (iJO1366), *B. subtilis* (iYO844), *K. pneumoniae* (iYL1228), *S. cerevisiae* (iMM904).

## Method in brief

| Step | What it does |
|---|---|
| Reaction network | Nodes are reactions; edge A→B if a product of A is a substrate of B. Built **full** (all reactions) and **filtered** (transport/exchange reactions and currency metabolites removed, as in Kim et al.). |
| Bidirectional PPR | Personalised PageRank (restart 0.15) on the graph and its reverse gives each reaction a downstream + upstream proximity profile (n × 2n matrix). |
| Consensus NMF | 100 perturbed NMF runs, combined by co-clustering consensus and Hungarian-aligned averaging. K (≥ 10) chosen at the elbow of cophenetic stability, else the reconstruction-error knee. |
| Conserved vs divergent | A metaprogram is **conserved** only if **(1)** its best match in another species has cosine similarity ≥ 0.35 (over shared reactions) **and (2)** that similarity beats a 999-permutation null at FDR < 0.05. Otherwise it is **divergent**. Every call and its reason is written to `module_conservation_calls.csv`. |
| Composition | Share of each metabolic category in a metaprogram's squared loadings, compared as centred log-ratios (ΔCLR, divergent − conserved). |
| Essentiality | FBA single-reaction knockouts (COBRApy); essential = growth < 5% of wild type. Fisher's exact test per species, Cochran–Mantel–Haenszel pooled. |

## Installation

```bash
git clone <this repo>
cd metaprogram-conservation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the four BiGG SBML files in `data/` (see `data/README.md`), or set `SBML_DIR=/path/to/models`.

## Reproduce everything

```bash
./run_all.sh
```

Or step by step:

| # | Script | Output (under `cnmf_bigg_targeted_fba_results/`) |
|---|---|---|
| 1 | `scripts/cnmf_pipeline.py` | `filtered/` and `unfiltered/`: cNMF loadings, K selection, conservation table, ΔCLR tables, correlation heatmaps, adaptation tree |
| 2 | `scripts/fba_essentiality_figures.py <results>/unfiltered` | `unfiltered/fba_figures/`: essentiality per module, divergent-vs-conserved tests, forest plot |
| 3 | `scripts/compare_filtering_methods.py <results>` | `method_comparison/`: essential reactions lost to filtering, robustness (ARI/Spearman), NMI vs subsystems, essentiality AUC (Table S1) |
| 4 | `scripts/make_main_figure.py <results>/unfiltered` | `unfiltered/Figure_conservation.png/.pdf` (Figure 1) and `module_conservation_calls.csv` |

FBA results are cached and checkpointed, so interrupted runs resume where they stopped (use `--no-fba` on step 2 to only redraw figures).

## Settings

Set as environment variables before running `cnmf_pipeline.py`:

| Variable | Default | Meaning |
|---|---|---|
| `SBML_DIR` | `data` | folder with the SBML models |
| `N_CNMF_RUNS` | 100 | NMF runs per K |
| `MIN_K` | 10 | smallest number of metaprograms allowed |
| `CONSERVATION_COSINE_THRESHOLD` | 0.35 | similarity cut-off for "conserved" |
| `N_PERM_CONSERVATION` | 999 | permutations for the conservation null |
| `N_JOBS` | CPUs − 1 | parallel workers |

## Main results

- The published filters remove 37–42% of reactions, including **6–18% of FBA-essential reactions**.
- On the full network, cNMF loadings predict essentiality better than centrality (cross-validated AUC **0.65–0.75 vs 0.55–0.61**).
- **67 of 85 metaprograms (79%) are conserved**; divergence tracks phylogeny (*E. coli* 2/20, *K. pneumoniae* 1/25, *B. subtilis* 8/20, *S. cerevisiae* 7/20).
- Divergent metaprograms are depleted for nucleotide and energy metabolism and enriched for lifestyle-specific functions (transport, cell envelope, glycoproteins).
- Their top reactions are **more often essential** than those of conserved metaprograms (pooled OR 1.65, 95% CI 1.16–2.33, p = 0.006).

## Reference

Kim H, Ashlock D, Yoon S. *Directed centrality and cascade number identify essential reactions and functional modules in metabolic networks.* BMC Bioinformatics 20, 328 (2019). https://doi.org/10.1186/s12859-019-2897-z
