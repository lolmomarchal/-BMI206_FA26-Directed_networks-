#!/usr/bin/env bash
# Reproduce every result and figure. Run from the repository root.
set -euo pipefail
export SBML_DIR="${SBML_DIR:-data}"
RES=cnmf_bigg_targeted_fba_results

# 1. Reaction networks, bidirectional PPR, consensus NMF, cross-species conservation
#    (runs both the filtered and the full/unfiltered network)
python scripts/cnmf_pipeline.py

# 2. FBA knockouts of the top reactions of every metaprogram + divergent-vs-conserved tests
python scripts/fba_essentiality_figures.py "$RES/unfiltered"

# 3. Filtering vs cNMF comparison (FBA on all reactions, robustness, NMI, essentiality AUC)
python scripts/compare_filtering_methods.py "$RES"

# 4. Figure 1 (six panels) + module_conservation_calls.csv
python scripts/make_main_figure.py "$RES/unfiltered"

echo "Done. Figure 1: $RES/unfiltered/Figure_conservation.png"
