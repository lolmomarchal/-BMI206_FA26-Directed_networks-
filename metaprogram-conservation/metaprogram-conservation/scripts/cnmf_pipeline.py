import os

# Prevent OpenBLAS/MKL thread oversubscription inside multiprocessing workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
import warnings
import logging
import time
import multiprocessing as mp
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from scipy.cluster.hierarchy import linkage, dendrogram, cophenet
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from scipy.stats import false_discovery_control, fisher_exact, mannwhitneyu
from joblib import Parallel, delayed
from sklearn.decomposition import NMF
from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=UserWarning)

import textwrap

sns.set_theme(style="white", context="paper", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "font.family": "DejaVu Sans",
})


def wrap(text, width=45):
    """Wrap long labels/titles so they never run off the figure."""
    return "\n".join(textwrap.wrap(str(text), width)) if text is not None else ""


def save_fig(fig, path):
    """Save with a tight bounding box so titles, tick labels and legends are never clipped."""
    fig.savefig(path, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)

# ==============================================================================
# Configuration
# ==============================================================================
SBML_DIR = os.environ.get("SBML_DIR", "data")
OUT_DIR = "cnmf_bigg_targeted_fba_results"
LOG_FILE = os.path.join(OUT_DIR, "pipeline.log")

SPECIES_META = [
    {"key": "E_coli",       "label": "E. coli",            "bigg": "iJO1366"},
    {"key": "B_subtilis",   "label": "B. subtilis",        "bigg": "iYO844"},
    # {"key": "G_metallired", "label": "G. metallireducens", "bigg": "iAF987"},
    {"key": "K_pneumoniae", "label": "K. pneumoniae",      "bigg": "iYL1228"},
    {"key": "S_cerevisiae", "label": "S. cerevisiae",      "bigg": "iMM904"},
]

CURRENCY_PERCENTILE = 98.5  # Upper participation percentile treated as currency metabolites
K_GRID = [2, 3, 4, 5, 10, 15, 20, 25, 30]
DEFAULT_K = int(os.environ.get("DEFAULT_K", "15"))
MIN_K = int(os.environ.get("MIN_K", "10"))  # never pick fewer modules than this
N_CNMF_RUNS = int(os.environ.get("N_CNMF_RUNS", "100"))
NMF_MAX_ITER = int(os.environ.get("NMF_MAX_ITER", "2000"))
N_PERM_CONSERVATION = int(os.environ.get("N_PERM_CONSERVATION", "999"))  # set to 99 for a quick pilot
N_ATTR_BOOTS = int(os.environ.get("N_ATTR_BOOTS", "50"))
TOP_N_RXNS = 50
FDR_ALPHA = 0.05
CONSERVATION_COSINE_THRESHOLD = float(os.environ.get("CONSERVATION_COSINE_THRESHOLD", "0.35"))
CLR_PSEUDOCOUNT = float(os.environ.get("CLR_PSEUDOCOUNT", "1e-4"))
N_JOBS = int(os.environ.get("N_JOBS", min(11, max(1, (os.cpu_count() or 4) - 1))))
PPR_ALPHA = 0.15
PPR_TOL = 1e-8
PPR_MAX_ITER = 200
FBA_PROGRESS_EVERY = 10
FBA_CHECKPOINT_EVERY = 25
FBA_RELATIVE_GROWTH_THRESHOLD = 0.05
FBA_KO_TIMEOUT_SECONDS = float(os.environ.get("FBA_KO_TIMEOUT_SECONDS", "120"))
FBA_WORKER_STARTUP_TIMEOUT_SECONDS = float(os.environ.get("FBA_WORKER_STARTUP_TIMEOUT_SECONDS", "300"))
RUN_TARGETED_FBA = os.environ.get("RUN_TARGETED_FBA", "0") == "1"


# ==============================================================================
# Consensus Subsystem Naming
# ==============================================================================
CANONICAL_SUBSYSTEM_RULES = [
    (
        "Oxidative Phosphorylation & Energy",
        [
            r"\boxidative phosphorylation\b",
            r"\batp synthase\b",
            r"\belectron transport\b",
            r"\btca\b|\bcitric acid cycle\b|\bkreb",
            r"\bglycolysis\b|\bgluconeogenesis\b|\bpentose phosphate\b",
            r"\balternate carbon\b|\bcarbohydrate\b|\bpyruvate\b",
        ],
    ),
    (
        "Inorganic Ion Transport & Homeostasis",
        [
            r"\binorganic ion\b",
            r"\bion transport\b",
            r"\bheavy metal\b",
            r"\biron\b|\bcopper\b|\bzinc\b|\bmanganese\b|\bmagnesium\b|\bpotassium\b|\bsodium\b|\bphosphate\b|\bsulfate\b|\bammonia\b",
        ],
    ),
    (
        "Lipid & Cell Envelope Metabolism",
        [
            r"\blipids?\b",
            r"\bsphingolipid\b",
            r"\bphospholipid\b",
            r"\bfatty acid\b",
            r"\bsterol\b|\bergosterol\b|\bcholesterol\b",
            r"\bcell wall\b|\bcell envelope\b|\bpeptidoglycan\b|\bmurein\b|\blps\b|\blipopolysaccharide\b|\bteichoic\b|\bglycerophospholipid\b",
        ],
    ),
    (
        "Nucleotide & Nucleic Acid Metabolism",
        [
            r"\bnucleotides?\b|\bnucleic acids?\b",
            r"\bpurine\b|\bpyrimidine\b",
            r"\bnucleotide salvage\b",
        ],
    ),
    (
        "Amino Acid & Nitrogen Metabolism",
        [
            r"\bamino acid\b|\barginine\b|\bproline\b|\bthreonine\b|\blysine\b|\bglutamate\b|\bglutamine\b|\bserine\b|\bglycine\b|\balanine\b|\bvaline\b|\bleucine\b|\bisoleucine\b|\bmethionine\b|\bcysteine\b|\bhistidine\b|\btryptophan\b|\btyrosine\b|\bphenylalanine\b|\burea\b|\bnitrogen\b",
        ],
    ),
    (
        "Cofactor, Vitamin & Redox Metabolism",
        [
            r"\bnad\b|\bfad\b|\bfmn\b|\bcoa\b|\bfolate\b|\bthiamin\b|\briboflavin\b|\bpyridoxal\b|\bheme\b|\bporphyrin\b|\bquinone\b|\bubiquinone\b|\bmenaquinone\b|\bcofactor\b|\bprosthetic\b|\bvitamin\b",
        ],
    ),
    (
        "Transport (Non-Ion / General)",
        [
            r"\btransport\b",
        ],
    ),
]


def canonicalize_subsystem_name(raw_subsys):
    """Maps heterogeneous BiGG subsystem strings onto a consensus category taxonomy."""
    if raw_subsys is None or (isinstance(raw_subsys, float) and np.isnan(raw_subsys)):
        return "Unassigned"
    s = str(raw_subsys).strip()
    if not s or s.lower() in {"unassigned", "none", "nan", "other"}:
        return "Unassigned"

    norm = re.sub(r"^s_+", "", s, flags=re.IGNORECASE)
    norm = re.sub(r"[_\-/]+", " ", norm)
    norm = re.sub(r"\s+", " ", norm).strip().lower()

    for consensus_label, patterns in CANONICAL_SUBSYSTEM_RULES:
        for pat in patterns:
            if re.search(pat, norm):
                return consensus_label

    return norm.title()


# ==============================================================================
# Logging
# ==============================================================================
def configure_logging(log_file=LOG_FILE):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger = logging.getLogger("bigg_cnmf")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(processName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    sh = logging.StreamHandler()
    fh.setFormatter(formatter)
    sh.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


LOGGER = logging.getLogger("bigg_cnmf")


def log_print(*args):
    LOGGER.info(" ".join(str(x) for x in args))


# ==============================================================================
# Helper Functions (Top-Level for Pickling in Multiprocessing)
# ==============================================================================
def normalize_id(raw_id, is_met=False):
    clean = str(raw_id).strip()
    prefix = r"^M_" if is_met else r"^R_"
    clean = re.sub(prefix, "", clean)
    clean = re.sub(r"^__[^_]+__", "", clean)
    return clean


def get_base_met_id(met_id):
    clean = normalize_id(met_id, is_met=True)
    return clean.rsplit("_", 1)[0].lower() if "_" in clean else clean.lower()


def is_transport_or_exchange(rxn):
    rid = normalize_id(rxn.id)
    if rxn.boundary or rid.startswith(("EX_", "DM_", "SK_", "BIOMASS", "biomass")):
        return True
    if len(rxn.compartments) > 1:
        r_bases = {get_base_met_id(m.id) for m in rxn.reactants}
        p_bases = {get_base_met_id(m.id) for m in rxn.products}
        if r_bases == p_bases:
            return True
    return False


def _configure_organism_logger(species_key, out_dir):
    """Create a process-safe, per-organism build log for Joblib workers."""
    log_dir = os.path.join(out_dir, "organism_logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(f"bigg_cnmf.organism.{species_key}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    handler = logging.FileHandler(
        os.path.join(log_dir, f"{species_key}_build.log"),
        mode="w",
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(processName)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    return logger


def _find_local_model_file(sbml_dir, bigg_id):
    if not sbml_dir or not os.path.isdir(sbml_dir):
        return None
    matches = [
        os.path.join(sbml_dir, f)
        for f in sorted(os.listdir(sbml_dir))
        if bigg_id.lower() in f.lower() and f.endswith((".xml", ".sbml", ".gz"))
    ]
    return matches[0] if matches else None


def build_organism_from_bigg(
        sp_meta,
        sbml_dir,
        currency_pct=98.5,
        filter_reactions_and_currency=True,
        out_dir=OUT_DIR,
):
    """
    Loads a BiGG SBML model, builds the reaction-centric graph, and computes PPR.
    When filter_reactions_and_currency=False, keeps all model reactions (excluding
    empty/isolated reactions if any) and skips currency/high-degree metabolite filtering.
    """
    from cobra.io import read_sbml_model, load_model

    worker_log = _configure_organism_logger(sp_meta["key"], out_dir)
    build_started = time.perf_counter()
    bigg_id = sp_meta["bigg"]
    mode_tag = "filtered" if filter_reactions_and_currency else "unfiltered"
    worker_log.info("Starting organism build (%s) for %s (%s)", mode_tag, sp_meta["label"], bigg_id)
    local_file = _find_local_model_file(sbml_dir, bigg_id)
    worker_log.info("Loading model from %s", local_file if local_file else f"BiGG API: {bigg_id}")
    model = read_sbml_model(local_file) if local_file else load_model(bigg_id)
    worker_log.info(
        "Model loaded: %d reactions, %d metabolites (%.1f s)",
        len(model.reactions),
        len(model.metabolites),
        time.perf_counter() - build_started,
        )

    if filter_reactions_and_currency:
        valid_rxns = [r for r in model.reactions if not is_transport_or_exchange(r)]
    else:
        valid_rxns = list(model.reactions)
    worker_log.info("Reaction selection complete: %d/%d retained", len(valid_rxns), len(model.reactions))

    if filter_reactions_and_currency and valid_rxns:
        met_participation = {}
        for rxn in valid_rxns:
            for met in rxn.metabolites:
                met_participation[met.id] = met_participation.get(met.id, 0) + 1

        counts = np.array(list(met_participation.values()))
        cutoff = np.percentile(counts, currency_pct)
        canonical_currency = {
            "atp", "adp", "amp", "gtp", "gdp", "gmp", "ctp", "cdp", "cmp", "utp", "udp", "ump",
            "nad", "nadh", "nadp", "nadph", "fad", "fadh2", "fmn", "fmnh2",
            "h2o", "h", "pi", "ppi", "co2", "o2", "nh4", "hco3", "coa", "acp",
        }
        excluded_mets = {
            m_id
            for m_id, cnt in met_participation.items()
            if cnt >= cutoff or get_base_met_id(m_id) in canonical_currency
        }
    else:
        excluded_mets = set()

    worker_log.info(
        "Currency metabolite filtering (%s): %d excluded",
        mode_tag,
        len(excluded_mets),
    )

    producers, consumers = {}, {}
    rxn_obj_map = {}
    for rxn in valid_rxns:
        rid = normalize_id(rxn.id)
        rxn_obj_map[rid] = rxn
        reversible = (rxn.lower_bound < 0) and (rxn.upper_bound > 0)
        for met, coeff in rxn.metabolites.items():
            if met.id in excluded_mets:
                continue
            if coeff < 0:
                consumers.setdefault(met.id, set()).add(rid)
                if reversible:
                    producers.setdefault(met.id, set()).add(rid)
            elif coeff > 0:
                producers.setdefault(met.id, set()).add(rid)
                if reversible:
                    consumers.setdefault(met.id, set()).add(rid)

    edges = set()
    for m_id in producers.keys() & consumers.keys():
        for u in producers[m_id]:
            for v in consumers[m_id]:
                if u != v:
                    edges.add((u, v))

    nodes = sorted({u for u, _ in edges} | {v for _, v in edges})
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    worker_log.info("Reaction graph built: %d nodes, %d directed edges", len(nodes), len(edges))

    A = nx.to_scipy_sparse_array(G, nodelist=nodes, dtype=np.float64, format="csr")
    out_deg = np.asarray(A.sum(axis=1)).ravel()
    inv_deg = np.divide(1.0, out_deg, out=np.zeros_like(out_deg), where=out_deg > 0)
    W = sparse.diags(inv_deg, format="csr") @ sparse.csr_matrix(A)
    n_nodes = len(nodes)
    term = np.eye(n_nodes, dtype=np.float64)
    P = PPR_ALPHA * term
    beta = 1.0 - PPR_ALPHA
    ppr_started = time.perf_counter()
    worker_log.info(
        "Starting PPR: n=%d, alpha=%g, tolerance=%g, max_iter=%d",
        n_nodes,
        PPR_ALPHA,
        PPR_TOL,
        PPR_MAX_ITER,
    )
    for iteration in range(1, PPR_MAX_ITER + 1):
        term = (W.T @ term.T).T
        contribution = PPR_ALPHA * (beta ** iteration) * term
        P += contribution
        max_contribution = float(np.max(np.abs(contribution)))
        if iteration == 1 or iteration % 10 == 0:
            worker_log.info(
                "PPR iteration %d/%d | max contribution %.3e | elapsed %.1f s",
                iteration,
                PPR_MAX_ITER,
                max_contribution,
                time.perf_counter() - ppr_started,
                )
        if max_contribution < PPR_TOL:
            break
    worker_log.info(
        "PPR finished after %d iterations (%.1f s)",
        iteration,
        time.perf_counter() - ppr_started,
        )
    X = np.clip(np.hstack((P, P.T)), 0.0, None)
    del A, W, term, P
    worker_log.info(
        "Organism build complete: X shape=%s | total %.1f s",
        X.shape,
        time.perf_counter() - build_started,
        )

    subsys_map = {
        rid: canonicalize_subsystem_name(
            rxn_obj_map[rid].subsystem if getattr(rxn_obj_map[rid], "subsystem", None) else "Unassigned"
        )
        for rid in nodes
    }
    rxn_name_map = {
        rid: (rxn_obj_map[rid].name if getattr(rxn_obj_map[rid], "name", None) else rid)
        for rid in nodes
    }

    return {
        "key": sp_meta["key"],
        "label": sp_meta["label"],
        "bigg": bigg_id,
        "G": G,
        "nodes": nodes,
        "X": X,
        "ess_map": {},
        "subsys_map": subsys_map,
        "rxn_name_map": rxn_name_map,
        "n_excluded_mets": len(excluded_mets),
        "ppr_iterations": iteration,
        "filtered": bool(filter_reactions_and_currency),
    }


def _targeted_fba_worker(connection, model_path, bigg_id):
    """Persistent isolated GLPK worker. The parent can kill it on timeout."""
    try:
        from cobra.io import read_sbml_model, load_model

        model = read_sbml_model(model_path) if model_path else load_model(bigg_id)
        connection.send(("READY", len(model.reactions), len(model.metabolites)))
        while True:
            message = connection.recv()
            if message is None:
                break
            rid, cobra_id = message
            try:
                rxn = model.reactions.get_by_id(cobra_id)
                with model:
                    rxn.knock_out()
                    growth = model.slim_optimize(error_value=np.nan)
                    solver_status = str(getattr(model.solver, "status", "unknown"))
                connection.send(("RESULT", rid, float(growth), solver_status, None))
            except Exception as exc:
                connection.send(("ERROR", rid, np.nan, "exception", repr(exc)))
    except BaseException as exc:
        try:
            connection.send(("STARTUP_ERROR", repr(exc)))
        except Exception:
            pass
    finally:
        connection.close()


def _start_targeted_fba_worker(ctx, model_path, bigg_id):
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(
        target=_targeted_fba_worker,
        args=(child_conn, model_path, bigg_id),
        name=f"FBA-{bigg_id}",
        daemon=True,
    )
    proc.start()
    child_conn.close()
    if not parent_conn.poll(FBA_WORKER_STARTUP_TIMEOUT_SECONDS):
        proc.terminate()
        proc.join(timeout=10)
        parent_conn.close()
        raise TimeoutError(
            f"FBA worker did not load {bigg_id} within "
            f"{FBA_WORKER_STARTUP_TIMEOUT_SECONDS:.0f} seconds"
        )
    message = parent_conn.recv()
    if not message or message[0] != "READY":
        proc.join(timeout=2)
        parent_conn.close()
        detail = message[1] if message and len(message) > 1 else "unknown startup error"
        raise RuntimeError(f"FBA worker failed to load model {bigg_id}: {detail}")
    return proc, parent_conn, message[1], message[2]


def _terminate_targeted_fba_worker(proc, connection):
    if connection is not None:
        try:
            connection.close()
        except Exception:
            pass
    if proc is not None and proc.is_alive():
        proc.terminate()
        proc.join(timeout=10)
        if proc.is_alive() and hasattr(proc, "kill"):
            proc.kill()
            proc.join(timeout=5)


def _write_fba_checkpoint(results, checkpoint_file, unresolved_file):
    columns = ["Reaction", "WT_Growth", "KO_Growth", "FBA_Essential", "Status", "Solver_Status", "Detail"]
    frame = pd.DataFrame([results[r] for r in sorted(results)], columns=columns)
    tmp_file = checkpoint_file + ".tmp"
    frame.to_csv(tmp_file, index=False)
    os.replace(tmp_file, checkpoint_file)
    unresolved = frame[frame["Status"] != "success"]
    tmp_unresolved = unresolved_file + ".tmp"
    unresolved.to_csv(tmp_unresolved, index=False)
    os.replace(tmp_unresolved, unresolved_file)


def run_targeted_fba_for_organism(
        sp_meta,
        sbml_dir,
        target_reactions,
        out_dir,
        progress_every=10,
        checkpoint_every=25,
):
    """Run targeted knockouts with a killable, persistent solver subprocess."""
    from cobra.io import read_sbml_model, load_model

    key = sp_meta["key"]
    bigg_id = sp_meta["bigg"]
    checkpoint_dir = os.path.join(out_dir, "fba_targeted_checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{key}_targeted_fba.csv")
    unresolved_file = os.path.join(checkpoint_dir, f"{key}_targeted_fba_unresolved.csv")

    model_path = _find_local_model_file(sbml_dir, bigg_id)
    LOGGER.info("%s: loading parent model for targeted FBA (%s)", key, bigg_id)
    model = read_sbml_model(model_path) if model_path else load_model(bigg_id)

    rxn_obj_map = {normalize_id(r.id): r for r in model.reactions}
    targets = sorted({str(r) for r in target_reactions if str(r) in rxn_obj_map})
    missing = sorted(set(map(str, target_reactions)) - set(targets))
    if missing:
        LOGGER.warning(
            "%s: %d requested FBA reactions not found in model (first 10: %s)",
            key,
            len(missing),
            missing[:10],
        )

    results = {}
    if os.path.exists(checkpoint_file):
        try:
            old = pd.read_csv(checkpoint_file)
            for row in old.itertuples(index=False):
                rid = str(row.Reaction)
                if rid not in targets:
                    continue
                status = getattr(row, "Status", "success")
                ko_growth = float(row.KO_Growth)
                if status == "success" and np.isfinite(ko_growth):
                    results[rid] = {
                        "Reaction": rid,
                        "WT_Growth": float(row.WT_Growth),
                        "KO_Growth": ko_growth,
                        "FBA_Essential": bool(row.FBA_Essential),
                        "Status": "success",
                        "Solver_Status": str(getattr(row, "Solver_Status", "legacy_checkpoint")),
                        "Detail": "",
                    }
            LOGGER.info(
                "%s: resuming %d/%d successful targeted FBA results from checkpoint",
                key,
                len(results),
                len(targets),
            )
        except Exception as exc:
            LOGGER.warning("%s: could not read FBA checkpoint (%s); recomputing", key, exc)
            results = {}

    wt_growth = model.slim_optimize()
    if not np.isfinite(wt_growth):
        raise RuntimeError(f"{key}: wild-type FBA did not return a finite growth value: {wt_growth}")
    LOGGER.info("%s: WT growth=%.8g; targeted knockouts=%d", key, wt_growth, len(targets))

    pending = [rid for rid in targets if rid not in results]
    started = time.perf_counter()
    LOGGER.info(
        "%s: isolated FBA worker | completed=%d | pending=%d | timeout=%.0f s | checkpoint_every=%d",
        key,
        len(results),
        len(pending),
        FBA_KO_TIMEOUT_SECONDS,
        checkpoint_every,
    )

    ctx = mp.get_context("spawn")
    worker = None
    worker_conn = None
    worker_restarts = 0
    try:
        if pending:
            worker, worker_conn, n_rxns, n_mets = _start_targeted_fba_worker(ctx, model_path, bigg_id)
            LOGGER.info(
                "%s: isolated solver worker ready (%d reactions, %d metabolites)",
                key,
                n_rxns,
                n_mets,
            )

        for i, rid in enumerate(pending, start=1):
            rxn = rxn_obj_map[rid]
            knockout_started = time.perf_counter()
            LOGGER.info(
                "%s: START knockout %d/%d | reaction=%s | cobra_id=%s",
                key,
                i,
                len(pending),
                rid,
                rxn.id,
            )
            try:
                worker_conn.send((rid, rxn.id))
                if not worker_conn.poll(FBA_KO_TIMEOUT_SECONDS):
                    raise TimeoutError(f"solver exceeded {FBA_KO_TIMEOUT_SECONDS:.0f} seconds")
                message = worker_conn.recv()
                elapsed = time.perf_counter() - knockout_started
                if message[0] == "RESULT":
                    _, returned_rid, ko_growth, solver_status, detail = message
                    if returned_rid != rid:
                        raise RuntimeError(f"worker returned {returned_rid} while waiting for {rid}")
                    status = "success" if np.isfinite(ko_growth) else "solver_nonoptimal"
                elif message[0] == "ERROR":
                    _, returned_rid, ko_growth, solver_status, detail = message
                    status = "solver_error"
                else:
                    raise RuntimeError(f"unexpected worker response: {message!r}")
                LOGGER.info(
                    "%s: %s knockout %d/%d | reaction=%s | KO_growth=%s | solver_status=%s | elapsed=%.2f s",
                    key,
                    status.upper(),
                    i,
                    len(pending),
                    rid,
                    f"{ko_growth:.8g}" if np.isfinite(ko_growth) else str(ko_growth),
                    solver_status,
                    elapsed,
                )
            except TimeoutError as exc:
                elapsed = time.perf_counter() - knockout_started
                status, ko_growth, solver_status, detail = "timed_out", np.nan, "timeout", str(exc)
                LOGGER.error(
                    "%s: TIMEOUT knockout %d/%d | reaction=%s | elapsed=%.1f s; terminating solver worker",
                    key,
                    i,
                    len(pending),
                    rid,
                    elapsed,
                )
                _terminate_targeted_fba_worker(worker, worker_conn)
                worker, worker_conn = None, None
            except (EOFError, BrokenPipeError, OSError, RuntimeError) as exc:
                elapsed = time.perf_counter() - knockout_started
                status, ko_growth, solver_status, detail = "worker_error", np.nan, "worker_error", repr(exc)
                LOGGER.exception("%s: worker failure on reaction=%s after %.2f s", key, rid, elapsed)
                _terminate_targeted_fba_worker(worker, worker_conn)
                worker, worker_conn = None, None

            essential = (
                bool(ko_growth < FBA_RELATIVE_GROWTH_THRESHOLD * wt_growth)
                if status == "success"
                else np.nan
            )
            results[rid] = {
                "Reaction": rid,
                "WT_Growth": float(wt_growth),
                "KO_Growth": float(ko_growth),
                "FBA_Essential": essential,
                "Status": status,
                "Solver_Status": str(solver_status),
                "Detail": str(detail or ""),
            }

            if (i % checkpoint_every == 0 or i == len(pending) or status != "success"):
                _write_fba_checkpoint(results, checkpoint_file, unresolved_file)
                LOGGER.info(
                    "%s: checkpoint saved (%d successful; %d unresolved)",
                    key,
                    sum(v["Status"] == "success" for v in results.values()),
                    sum(v["Status"] != "success" for v in results.values()),
                )

            if i % progress_every == 0 or i == len(pending):
                elapsed_total = time.perf_counter() - started
                completed = sum(v["Status"] == "success" for v in results.values())
                rate = i / elapsed_total if elapsed_total > 0 else 0.0
                eta = (len(pending) - i) / rate if rate > 0 else float("inf")
                LOGGER.info(
                    "%s: FBA progress %d/%d | successful=%d | unresolved=%d | elapsed=%.1f min | ETA=%.1f min",
                    key,
                    i,
                    len(pending),
                    completed,
                    sum(v["Status"] != "success" for v in results.values()),
                    elapsed_total / 60.0,
                    eta / 60.0,
                    )

            if i < len(pending) and worker is None:
                worker_restarts += 1
                LOGGER.warning("%s: restarting isolated solver worker (restart %d)", key, worker_restarts)
                worker, worker_conn, n_rxns, n_mets = _start_targeted_fba_worker(ctx, model_path, bigg_id)

    finally:
        if worker is not None:
            try:
                worker_conn.send(None)
                worker.join(timeout=5)
            except Exception:
                pass
            _terminate_targeted_fba_worker(worker, worker_conn)

    _write_fba_checkpoint(results, checkpoint_file, unresolved_file)
    result_df = pd.DataFrame([results[r] for r in sorted(results)])
    successful = result_df[result_df["Status"] == "success"] if len(result_df) else result_df
    unresolved = result_df[result_df["Status"] != "success"] if len(result_df) else result_df
    LOGGER.info(
        "%s: targeted FBA finished | successful=%d | unresolved=%d | essential=%d | worker_restarts=%d | elapsed=%.1f min",
        key,
        len(successful),
        len(unresolved),
        int(successful["FBA_Essential"].sum()) if len(successful) else 0,
        worker_restarts,
        (time.perf_counter() - started) / 60.0,
        )
    return {
        row.Reaction: (bool(row.FBA_Essential) if row.Status == "success" else np.nan)
        for row in result_df.itertuples(index=False)
    }


# ==============================================================================
# Consensus NMF (cNMF) Functions
# ==============================================================================
def _single_nmf_run(X_nn, k, seed, max_iter=NMF_MAX_ITER):
    """Single perturbed NMF realization returning L2-normalized basis W and hard module assignment."""
    rng = np.random.default_rng(seed)
    noise_scale = 1e-4 * (np.mean(X_nn) if np.mean(X_nn) > 0 else 1.0)
    X_pert = np.clip(X_nn + rng.normal(0.0, noise_scale, size=X_nn.shape), 0.0, None)
    try:
        model = NMF(
            n_components=k,
            init="nndsvda",
            random_state=seed,
            max_iter=max_iter,
            tol=1e-4,
        )
        W = model.fit_transform(X_pert)
        norms = np.linalg.norm(W, axis=0, keepdims=True)
        W_norm = np.divide(W, norms, out=np.zeros_like(W), where=norms > 0)
        assign = np.argmax(W_norm, axis=1)
        return W_norm, assign, float(model.reconstruction_err_)
    except Exception:
        return None


def _compute_cophenetic_from_consensus(cons_mat, k):
    """Computes cophenetic correlation coefficient and mean within-cluster consensus."""
    n = cons_mat.shape[0]
    if n < 3 or k < 2:
        return np.nan, np.nan
    dist_mat = np.clip(1.0 - cons_mat, 0.0, 1.0)
    np.fill_diagonal(dist_mat, 0.0)
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="average")
    coph_corr, _ = cophenet(Z, condensed)

    labels = AgglomerativeClustering(
        n_clusters=k, metric="precomputed", linkage="average"
    ).fit_predict(dist_mat)

    within_vals = []
    for cid in range(k):
        idx = np.where(labels == cid)[0]
        if len(idx) > 1:
            sub = cons_mat[np.ix_(idx, idx)]
            off = sub[~np.eye(len(idx), dtype=bool)]
            within_vals.append(float(np.mean(off)))

    mean_within = float(np.mean(within_vals)) if within_vals else np.nan
    return float(coph_corr) if np.isfinite(coph_corr) else np.nan, mean_within


def evaluate_consensus_nmf_for_k(sp_key, X, k, n_runs=N_CNMF_RUNS, base_seed=42):
    """Runs all n_runs NMF fits for (species, K) in parallel and computes consensus stability."""
    X_nn = np.clip(np.asarray(X, dtype=np.float64), 0.0, None)
    max_k = max(1, min(X_nn.shape) - 1)
    if k > max_k:
        return {
            "Species_Key": sp_key,
            "K": k,
            "Cophenetic_Corr": np.nan,
            "Mean_Within_Consensus": np.nan,
            "Stability_Score": np.nan,
            "Recon_Error_Mean": np.nan,
        }

    run_results = Parallel(n_jobs=N_JOBS, backend="loky", batch_size="auto", verbose=0)(
        delayed(_single_nmf_run)(X_nn, k, base_seed + r) for r in range(n_runs)
    )
    valid_runs = [res for res in run_results if res is not None]
    if len(valid_runs) < 3:
        return {
            "Species_Key": sp_key,
            "K": k,
            "Cophenetic_Corr": np.nan,
            "Mean_Within_Consensus": np.nan,
            "Stability_Score": np.nan,
            "Recon_Error_Mean": np.nan,
        }

    n_samples = X_nn.shape[0]
    cons_sum = np.zeros((n_samples, n_samples), dtype=np.float64)
    recon_errs = []
    for _, assign, err in valid_runs:
        cons_sum += (assign[:, None] == assign[None, :]).astype(np.float64)
        recon_errs.append(err)

    cons_mat = cons_sum / float(len(valid_runs))
    coph_corr, mean_within = _compute_cophenetic_from_consensus(cons_mat, k)
    stability_score = (
            0.5 * (coph_corr if np.isfinite(coph_corr) else 0.0)
            + 0.5 * (mean_within if np.isfinite(mean_within) else 0.0)
    )

    return {
        "Species_Key": sp_key,
        "K": k,
        "Cophenetic_Corr": coph_corr,
        "Mean_Within_Consensus": mean_within,
        "Stability_Score": float(stability_score),
        "Recon_Error_Mean": float(np.mean(recon_errs)) if recon_errs else np.nan,
    }


def choose_k_elbow(sp_df, min_k=10, fallback_k=15, label=""):
    """
    Picks K at the elbow instead of the largest or most stable K.
    1) Brunet rule: the K just before the biggest drop in cophenetic correlation.
    2) If cophenetic is flat (no drop > 0.01), the knee of the reconstruction-error
       curve: the K farthest from the straight line joining the first and last points.
    Only K >= min_k are considered.
    """
    d = sp_df[sp_df["K"] >= min_k].sort_values("K").reset_index(drop=True)
    if len(d) == 0:
        return int(fallback_k)
    if len(d) < 3:
        return int(d.loc[d["Cophenetic_Corr"].idxmax(), "K"])

    coph = d["Cophenetic_Corr"].to_numpy(dtype=float)
    drops = coph[:-1] - coph[1:]
    if np.isfinite(drops).any() and np.nanmax(drops) > 0.01:
        k = int(d["K"].iloc[int(np.nanargmax(drops))])
        log_print(f"{label}: K={k} chosen by cophenetic drop ({np.nanmax(drops):.3f})")
        return k

    err = d["Recon_Error_Mean"].to_numpy(dtype=float)
    ks = d["K"].to_numpy(dtype=float)
    if np.isfinite(err).all() and err[0] != err[-1]:
        x = (ks - ks[0]) / (ks[-1] - ks[0])
        y = (err - err[-1]) / (err[0] - err[-1])
        dist = np.abs(y - (1 - x))
        k = int(ks[int(np.argmax(dist))])
        log_print(f"{label}: cophenetic flat; K={k} chosen at reconstruction-error knee")
        return k
    return int(fallback_k)


def select_best_k_per_organism(organisms, k_grid=K_GRID, n_runs=N_CNMF_RUNS, default_k=DEFAULT_K):
    """Selects optimal K per organism maximizing Consensus NMF stability, with fallback to default_k."""
    cnmf_rows = []
    best_k_map = {}
    for idx, org in enumerate(organisms):
        sp_key = org["key"]
        X = org["X"]
        max_k = max(1, min(X.shape) - 1)
        valid_grid = [k for k in k_grid if k <= max_k] or [min(default_k, max_k)]
        sp_rows = []
        for k in valid_grid:
            row = evaluate_consensus_nmf_for_k(sp_key, X, k, n_runs=n_runs, base_seed=1000 + idx * 100 + k)
            sp_rows.append(row)
            cnmf_rows.append(row)
        sp_df = pd.DataFrame(sp_rows).dropna(subset=["Stability_Score"])
        if len(sp_df) > 0:
            best_k = choose_k_elbow(sp_df, min_k=MIN_K, fallback_k=min(default_k, max_k), label=org["label"])
        else:
            best_k = int(min(default_k, max_k))
        best_k_map[sp_key] = best_k
        log_print(f"Selected best K via Consensus NMF for {org['label']} ({sp_key}): K={best_k}")

    return best_k_map, pd.DataFrame(cnmf_rows)


def fit_consensus_nmf_loadings(nodes, X, k, n_runs=N_CNMF_RUNS, seed=42):
    """
    Fits Consensus NMF at selected K by running n_runs realizations, building the
    co-clustering consensus matrix, extracting reference consensus clusters, and
    aligning each run's basis columns via Hungarian matching to average into W_consensus.
    """
    X_nn = np.clip(np.asarray(X, dtype=np.float64), 0.0, None)
    k_eff = min(int(k), max(1, min(X_nn.shape) - 1))

    run_results = Parallel(n_jobs=N_JOBS, backend="loky", batch_size="auto", verbose=0)(
        delayed(_single_nmf_run)(X_nn, k_eff, seed + r) for r in range(n_runs)
    )
    valid_runs = [res for res in run_results if res is not None]
    cols = [f"M_{i + 1:02d}" for i in range(k_eff)]
    if not valid_runs:
        model = NMF(n_components=k_eff, init="nndsvda", random_state=seed, max_iter=NMF_MAX_ITER)
        W = model.fit_transform(X_nn)
        return pd.DataFrame(W, index=list(nodes), columns=cols)

    n_samples = X_nn.shape[0]
    cons_sum = np.zeros((n_samples, n_samples), dtype=np.float64)
    for _, assign, _ in valid_runs:
        cons_sum += (assign[:, None] == assign[None, :]).astype(np.float64)
    cons_mat = cons_sum / float(len(valid_runs))

    if k_eff > 1 and n_samples >= k_eff:
        dist_mat = np.clip(1.0 - cons_mat, 0.0, 1.0)
        np.fill_diagonal(dist_mat, 0.0)
        ref_labels = AgglomerativeClustering(
            n_clusters=k_eff, metric="precomputed", linkage="average"
        ).fit_predict(dist_mat)
    else:
        ref_labels = np.zeros(n_samples, dtype=int)

    ref_oh = np.eye(k_eff, dtype=np.float64)[ref_labels]
    r_norms = np.linalg.norm(ref_oh, axis=0, keepdims=True)
    R_u = np.divide(ref_oh, r_norms, out=np.zeros_like(ref_oh), where=r_norms > 0)

    aligned_W_list = []
    for W_run, _, _ in valid_runs:
        w_norms = np.linalg.norm(W_run, axis=0, keepdims=True)
        W_u = np.divide(W_run, w_norms, out=np.zeros_like(W_run), where=w_norms > 0)
        sim_mat = W_u.T @ R_u
        row_ind, col_ind = linear_sum_assignment(-sim_mat)
        W_aligned = np.zeros_like(W_run)
        for r_i, c_i in zip(row_ind, col_ind):
            W_aligned[:, c_i] = W_run[:, r_i]
        aligned_W_list.append(W_aligned)

    W_consensus = np.mean(aligned_W_list, axis=0)
    return pd.DataFrame(W_consensus, index=list(nodes), columns=cols)


# ==============================================================================
# Cross-Species & Within-Species Module Correlation
# ==============================================================================
def _shared_cosine_arrays(rxns_a, vals_a, rxns_b, vals_b):
    """Fast array-based shared-reaction cosine similarity."""
    common, idx_a, idx_b = np.intersect1d(rxns_a, rxns_b, assume_unique=True, return_indices=True)
    if len(common) < 5:
        return 0.0
    u = vals_a[idx_a]
    v = vals_b[idx_b]
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.dot(u, v) / denom) if denom > 0 else 0.0


def _shared_pearson_arrays(rxns_a, vals_a, rxns_b, vals_b):
    """Pearson correlation over shared reactions; returns np.nan if degenerate."""
    common, idx_a, idx_b = np.intersect1d(rxns_a, rxns_b, assume_unique=True, return_indices=True)
    if len(common) < 5:
        return np.nan
    u = vals_a[idx_a] - np.mean(vals_a[idx_a])
    v = vals_b[idx_b] - np.mean(vals_b[idx_b])
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    if denom == 0:
        return np.nan
    return float(np.dot(u, v) / denom)


def compute_module_correlation_matrices(organisms, loadings_map, out_dir):
    """Computes full all-module correlation matrix and species-level within/cross summary."""
    os.makedirs(out_dir, exist_ok=True)
    all_labels = []
    mod_series = []
    for org in organisms:
        sp_key = org["key"]
        df_s = loadings_map[sp_key]
        for col in df_s.columns:
            all_labels.append(f"{org['label']}::{col}")
            mod_series.append((sp_key, df_s.index.to_numpy(), df_s[col].to_numpy(dtype=np.float64)))

    n_total = len(mod_series)
    corr_mat = np.eye(n_total, dtype=np.float64)
    for i in range(n_total):
        sp_i, rxns_i, vals_i = mod_series[i]
        for j in range(i + 1, n_total):
            sp_j, rxns_j, vals_j = mod_series[j]
            if sp_i == sp_j:
                u = vals_i - np.mean(vals_i)
                v = vals_j - np.mean(vals_j)
                denom = np.linalg.norm(u) * np.linalg.norm(v)
                c = float(np.dot(u, v) / denom) if denom > 0 else 0.0
            else:
                c = _shared_pearson_arrays(rxns_i, vals_i, rxns_j, vals_j)
                if np.isnan(c):
                    c = 0.0
            corr_mat[i, j] = c
            corr_mat[j, i] = c

    corr_df = pd.DataFrame(corr_mat, index=all_labels, columns=all_labels)
    corr_df.to_csv(os.path.join(out_dir, "cnmf_module_all_vs_all_correlation.csv"))

    sp_keys = [o["key"] for o in organisms]
    sp_labels = [o["label"] for o in organisms]
    sp_summary = pd.DataFrame(index=sp_labels, columns=sp_labels, dtype=float)
    for a_i, k_a in enumerate(sp_keys):
        idx_a = [idx for idx, item in enumerate(mod_series) if item[0] == k_a]
        for b_i, k_b in enumerate(sp_keys):
            idx_b = [idx for idx, item in enumerate(mod_series) if item[0] == k_b]
            sub = np.abs(corr_mat[np.ix_(idx_a, idx_b)])
            if k_a == k_b:
                if len(idx_a) > 1:
                    off_diag = sub[~np.eye(len(idx_a), dtype=bool)]
                    sp_summary.iloc[a_i, b_i] = float(np.mean(off_diag))
                else:
                    sp_summary.iloc[a_i, b_i] = 0.0
            else:
                sp_summary.iloc[a_i, b_i] = float(np.mean(sub))
    sp_summary.to_csv(os.path.join(out_dir, "species_cnmf_mean_abs_correlation.csv"))

    fig_size = max(10, 0.28 * n_total + 3)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    sns.heatmap(
        corr_df,
        cmap="RdBu_r",
        linewidths=0.2,
        linecolor="white",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        xticklabels=True,
        yticklabels=True,
        square=True,
        cbar_kws={"label": "Pearson r", "shrink": 0.5},
        ax=ax,
    )
    # Outline each species block so within- vs cross-species regions are easy to read
    pos = 0
    for org in organisms:
        n_mod = len(loadings_map[org["key"]].columns)
        ax.add_patch(plt.Rectangle((pos, pos), n_mod, n_mod, fill=False, edgecolor="black", lw=1.2))
        pos += n_mod
    ax.set_title("Consensus NMF module correlation\n(within and across organisms, optimal K)", pad=12)
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelrotation=0, labelsize=7)
    save_fig(fig, os.path.join(out_dir, "cnmf_correlation_within_and_across_organisms.png"))

    fig, ax = plt.subplots(figsize=(1.4 * len(sp_labels) + 3, 1.2 * len(sp_labels) + 2))
    sns.heatmap(
        sp_summary.astype(float),
        linewidths=1,
        linecolor="white",
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0.0,
        xticklabels=True,
        yticklabels=True,
        square=True,
        cbar_kws={"label": "Mean |Pearson r|\n(diagonal = off-diagonal within species)", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Within- vs cross-organism\nmodule correlation", pad=12)
    ax.tick_params(axis="x", labelrotation=30)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.tick_params(axis="y", labelrotation=0)
    save_fig(fig, os.path.join(out_dir, "species_cnmf_correlation_summary.png"))

    return corr_df, sp_summary


def evaluate_component_conservation(
        sp_meta,
        col_name,
        rxns,
        vals,
        other_species_data,
        n_perms=1000,
        seed=42,
):
    """Computes observed cross-species cosine similarity and permutation p-value."""
    rng = np.random.default_rng(seed)

    best_per_other = {}
    for o_key, o_rxns, o_cols, o_mat in other_species_data:
        sims = [_shared_cosine_arrays(rxns, vals, o_rxns, o_mat[:, j]) for j in range(len(o_cols))]
        b_idx = int(np.argmax(sims))
        best_per_other[o_key] = (sims[b_idx], o_cols[b_idx])

    max_sim = max(v[0] for v in best_per_other.values()) if best_per_other else 0.0
    mean_top_sim = float(np.mean([v[0] for v in best_per_other.values()])) if best_per_other else 0.0
    best_match_comp = (
        max(best_per_other.items(), key=lambda x: x[1][0])[1][1] if best_per_other else "None"
    )

    null_max = np.zeros(n_perms)
    for p in range(n_perms):
        shuffled_rxns = rng.permutation(rxns)
        best_p = 0.0
        for _, o_rxns, _, o_mat in other_species_data:
            common, idx_a, idx_b = np.intersect1d(shuffled_rxns, o_rxns, return_indices=True)
            if len(common) >= 5:
                u = vals[idx_a]
                u_norm = np.linalg.norm(u)
                if u_norm > 0:
                    V_sub = o_mat[idx_b, :]
                    v_norms = np.linalg.norm(V_sub, axis=0)
                    valid = v_norms > 0
                    if np.any(valid):
                        sims_p = (u @ V_sub[:, valid]) / (u_norm * v_norms[valid])
                        m_p = float(np.max(sims_p))
                        if m_p > best_p:
                            best_p = m_p
        null_max[p] = best_p

    p_val = float((1.0 + np.sum(null_max >= max_sim)) / (n_perms + 1.0))
    return {
        "Species": sp_meta["label"],
        "Species_Key": sp_meta["key"],
        "Component": col_name,
        "Max_CrossSpecies_Cosine": round(float(max_sim), 4),
        "Mean_4Species_Best_Cosine": round(float(mean_top_sim), 4),
        "Best_Match_Component": best_match_comp,
        "Perm_PValue": p_val,
        **{f"BestCos__{o_key}": round(float(v[0]), 4) for o_key, v in best_per_other.items()},
    }


def attribute_single_divergent_component(
        sp_key,
        comp_col,
        rxns,
        vals,
        other_species_data,
        ess_map,
        subsys_map,
        rxn_name_map=None,
        n_boots=200,
        seed=42,
):
    """Bootstrap-with-replacement + leave-one-out reaction attribution for one divergent module."""
    rng = np.random.default_rng(seed)
    rxns = np.asarray(rxns)
    vals = np.asarray(vals, dtype=np.float64)
    n_rxns = len(rxns)
    rxn_name_map = rxn_name_map or {}

    aligned_foreign_mats = []
    for _, o_rxns, _, o_mat in other_species_data:
        common, idx_a, idx_b = np.intersect1d(rxns, o_rxns, return_indices=True)
        V_sub = o_mat[idx_b, :]
        v_norms = np.linalg.norm(V_sub, axis=0)
        valid = v_norms > 0
        aligned_foreign_mats.append((idx_a, V_sub[:, valid], v_norms[valid]))

    def fast_max_sim(vec_w):
        best_s = 0.0
        for idx_a, V_sub, v_norms in aligned_foreign_mats:
            if len(idx_a) < 5 or V_sub.shape[1] == 0:
                continue
            u = vec_w[idx_a]
            u_norm = np.linalg.norm(u)
            if u_norm == 0:
                continue
            s = float(np.max((u @ V_sub) / (u_norm * v_norms)))
            if s > best_s:
                best_s = s
        return best_s

    baseline_sim = fast_max_sim(vals)

    boot_div_contrib = np.zeros((n_boots, n_rxns), dtype=np.float64)
    for b in range(n_boots):
        sample_idx = rng.choice(n_rxns, size=n_rxns, replace=True)
        uniq, cnts = np.unique(sample_idx, return_counts=True)
        w_vec = np.zeros(n_rxns, dtype=np.float64)
        w_vec[uniq] = vals[uniq] * np.sqrt(cnts)
        norm = np.linalg.norm(w_vec)
        if norm > 0:
            w_vec /= norm
        b_sim = fast_max_sim(w_vec)
        boot_div_contrib[b] = (w_vec ** 2) * (1.0 - b_sim)

    delta_sim_loo = np.zeros(n_rxns, dtype=np.float64)
    for i in range(n_rxns):
        w_minus = vals.copy()
        w_minus[i] = 0.0
        delta_sim_loo[i] = fast_max_sim(w_minus) - baseline_sim

    boot_mean = boot_div_contrib.mean(axis=0)
    abs_loading = np.abs(vals)
    max_boot = boot_mean.max() if boot_mean.max() > 0 else 1.0
    max_loo = np.abs(delta_sim_loo).max() if np.abs(delta_sim_loo).max() > 0 else 1.0
    max_load = abs_loading.max() if abs_loading.max() > 0 else 1.0

    composite_score = (
            0.5 * (boot_mean / max_boot)
            + 0.3 * (np.abs(delta_sim_loo) / max_loo)
            + 0.2 * (abs_loading / max_load)
    )

    df_out = pd.DataFrame({
        "Species_Key": sp_key,
        "Component": comp_col,
        "Reaction": rxns,
        "Reaction_Name": [rxn_name_map.get(r, r) for r in rxns],
        "Subsystem": [canonicalize_subsystem_name(subsys_map.get(r, "Unassigned")) for r in rxns],
        "FBA_Essential": [ess_map.get(r, np.nan) for r in rxns],
        "NMF_Loading": vals,
        "Abs_Loading": abs_loading,
        "Boot_Divergence_Score": boot_mean,
        "Boot_CI_Lower": np.percentile(boot_div_contrib, 2.5, axis=0),
        "Boot_CI_Upper": np.percentile(boot_div_contrib, 97.5, axis=0),
        "Delta_Sim_If_Removed": delta_sim_loo,
        "Composite_Divergence_Score": composite_score,
    })
    df_out = df_out.sort_values("Composite_Divergence_Score", ascending=False).reset_index(drop=True)
    df_out["Divergence_Rank"] = np.arange(1, len(df_out) + 1)
    return df_out


# ==============================================================================
# Consensus Category Barplots & CLR Compositional-Aware Divergence Analysis
# ==============================================================================
def compute_clr_module_profiles(organisms, loadings_map, pseudocount=CLR_PSEUDOCOUNT):
    """Computes consensus subsystem shares and Centered Log-Ratio (CLR) scores per cNMF module."""
    rows = []
    for org in organisms:
        sp_key = org["key"]
        label = org["label"]
        subsys_map = org["subsys_map"]
        df_w = loadings_map[sp_key]

        mod_cat_mass = {}
        for col in df_w.columns:
            weights = np.clip(df_w[col].to_numpy(dtype=np.float64), 0.0, None) ** 2
            cat_sums = {}
            for rxn, w in zip(df_w.index, weights):
                cat = canonicalize_subsystem_name(subsys_map.get(rxn, "Unassigned"))
                cat_sums[cat] = cat_sums.get(cat, 0.0) + float(w)
            mod_cat_mass[col] = cat_sums

        mass_df = pd.DataFrame(mod_cat_mass).fillna(0.0)
        col_totals = mass_df.sum(axis=0).replace(0.0, np.nan)
        pct_df = (mass_df.div(col_totals, axis=1) * 100.0).fillna(0.0)

        log_shifted = np.log((pct_df / 100.0) + pseudocount)
        clr_df = log_shifted.sub(log_shifted.mean(axis=0), axis=1)

        for cat in pct_df.index:
            for col in pct_df.columns:
                rows.append({
                    "Species_Key": sp_key,
                    "Species": label,
                    "Component": col,
                    "Subsystem": cat,
                    "Raw_Mass": float(mass_df.loc[cat, col]),
                    "Percentage": float(pct_df.loc[cat, col]),
                    "CLR_Score": float(clr_df.loc[cat, col]),
                })

    return pd.DataFrame(rows)


def plot_reaction_category_barplots_per_module(organisms, profile_df, out_dir, top_n_subsys=10):
    """Stacked percentage barplot of consensus reaction categories within each cNMF module."""
    os.makedirs(out_dir, exist_ok=True)
    for org in organisms:
        sp_key = org["key"]
        label = org["label"]
        sub_df = profile_df[profile_df["Species_Key"] == sp_key]
        if len(sub_df) == 0:
            continue

        pct_df = sub_df.pivot(index="Subsystem", columns="Component", values="Percentage").fillna(0.0)
        top_cats = pct_df.mean(axis=1).sort_values(ascending=False).head(top_n_subsys).index.tolist()
        plot_df = pct_df.loc[top_cats].copy()
        if len(pct_df) > len(top_cats):
            plot_df.loc["Other"] = pct_df.drop(index=top_cats).sum(axis=0)

        stacked = plot_df.T
        n_mods = len(stacked)
        fig, ax = plt.subplots(figsize=(max(9, 0.55 * n_mods + 5), 6))
        palette = sns.color_palette("tab20", n_colors=len(stacked.columns))
        bottom = np.zeros(n_mods, dtype=np.float64)

        for idx, cat in enumerate(stacked.columns):
            vals = stacked[cat].to_numpy(dtype=np.float64)
            ax.bar(stacked.index, vals, bottom=bottom, label=wrap(cat, 32), color=palette[idx],
                   width=0.75, edgecolor="white", linewidth=0.5)
            bottom += vals

        ax.set_ylim(0, 100)
        ax.set_ylabel("Share of module squared loading (%)")
        ax.set_xlabel("Consensus NMF module")
        ax.set_title(f"{label} ({org['bigg']}): reaction categories per module (K={n_mods})", pad=10)
        ax.tick_params(axis="x", rotation=45)
        plt.setp(ax.get_xticklabels(), ha="right")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", title="Category", fontsize=8,
                  title_fontsize=9, frameon=False)
        save_fig(fig, os.path.join(out_dir, f"{sp_key}_cnmf_reaction_category_barplot.png"))

    profile_df.to_csv(os.path.join(out_dir, "cnmf_reaction_category_percentages_and_clr.csv"), index=False)
    return profile_df


def analyze_divergent_metabolic_processes(
        organisms,
        conservation_df,
        attr_df,
        profile_df,
        out_dir,
):
    """
    Compositional-aware evaluation of divergent vs. conserved cNMF modules,
    explicitly including ALL configured species in the drivers table and heatmap.
    """
    os.makedirs(out_dir, exist_ok=True)
    div_set = set()
    if conservation_df is not None and len(conservation_df) > 0:
        for row in conservation_df.itertuples(index=False):
            if getattr(row, "Is_Divergent", False):
                div_set.add((row.Species_Key, row.Component))

    all_species_labels = [o["label"] for o in organisms]
    all_subsystems = sorted(profile_df["Subsystem"].unique().tolist()) if len(profile_df) > 0 else []

    comp_rows = []
    for org in organisms:
        sp_key = org["key"]
        label = org["label"]
        sub_df = profile_df[profile_df["Species_Key"] == sp_key].copy()
        sub_df["Module_Group"] = sub_df["Component"].apply(
            lambda c: "Divergent" if (sp_key, c) in div_set else "Conserved"
        )

        for cat in all_subsystems:
            cg = sub_df[sub_df["Subsystem"] == cat]
            div_clr = cg[cg["Module_Group"] == "Divergent"]["CLR_Score"].to_numpy(dtype=np.float64)
            con_clr = cg[cg["Module_Group"] == "Conserved"]["CLR_Score"].to_numpy(dtype=np.float64)
            div_pct = cg[cg["Module_Group"] == "Divergent"]["Percentage"].to_numpy(dtype=np.float64)
            con_pct = cg[cg["Module_Group"] == "Conserved"]["Percentage"].to_numpy(dtype=np.float64)

            if len(div_clr) > 0 and len(con_clr) > 0:
                delta_clr = float(np.mean(div_clr) - np.mean(con_clr))
                try:
                    _, p_mw = mannwhitneyu(div_clr, con_clr, alternative="two-sided")
                    p_mw = float(p_mw)
                except ValueError:
                    p_mw = 1.0
            else:
                # No contrast possible (all modules divergent or all conserved): record NaN, not 0
                delta_clr = np.nan
                p_mw = np.nan

            comp_rows.append({
                "Species_Key": sp_key,
                "Species": label,
                "Subsystem": cat,
                "N_Divergent_Modules": int(len(div_clr)),
                "N_Conserved_Modules": int(len(con_clr)),
                "Mean_Pct_Divergent_Module": float(np.mean(div_pct)) if len(div_pct) else 0.0,
                "Mean_Pct_Conserved_Module": float(np.mean(con_pct)) if len(con_pct) else 0.0,
                "Mean_CLR_Divergent_Module": float(np.mean(div_clr)) if len(div_clr) else np.nan,
                "Mean_CLR_Conserved_Module": float(np.mean(con_clr)) if len(con_clr) else np.nan,
                "Delta_CLR_Divergent_Minus_Conserved": delta_clr,
                "MWU_PValue": p_mw,
            })

    diff_df = pd.DataFrame(comp_rows)
    if len(diff_df) > 0:
        diff_df["MWU_FDR"] = np.nan
        tested = diff_df["MWU_PValue"].notna()
        if tested.any():
            diff_df.loc[tested, "MWU_FDR"] = false_discovery_control(
                diff_df.loc[tested, "MWU_PValue"].to_numpy(), method="bh"
            )
        for sp_label, g in diff_df.groupby("Species"):
            if g["Delta_CLR_Divergent_Minus_Conserved"].isna().all():
                LOGGER.warning(
                    "%s: no divergent-vs-conserved contrast (divergent=%d, conserved=%d modules); "
                    "shown as grey 'n/a' in the drivers heatmap",
                    sp_label, int(g["N_Divergent_Modules"].max()), int(g["N_Conserved_Modules"].max()),
                )
    diff_df.to_csv(os.path.join(out_dir, "divergent_vs_conserved_category_share_clr.csv"), index=False)

    enrich_rows = []
    if attr_df is not None and len(attr_df) > 0:
        df_a = attr_df.copy()
        df_a["Subsystem"] = df_a["Subsystem"].apply(canonicalize_subsystem_name)
        df_a["Is_Top_Divergent_Rxn"] = df_a.groupby(["Species_Key", "Component"])[
            "Composite_Divergence_Score"
        ].transform(lambda s: s >= np.quantile(s, 0.85))

        for sp_key, g in df_a.groupby("Species_Key"):
            sp_label = next((o["label"] for o in organisms if o["key"] == sp_key), sp_key)
            total_top = int(g["Is_Top_Divergent_Rxn"].sum())
            total_bg = int((~g["Is_Top_Divergent_Rxn"]).sum())
            for subsys, sg in g.groupby("Subsystem"):
                a = int(sg["Is_Top_Divergent_Rxn"].sum())
                b = total_top - a
                c = int((~sg["Is_Top_Divergent_Rxn"]).sum())
                d = total_bg - c
                if total_top > 0 and total_bg > 0:
                    odds_ratio, p_val = fisher_exact([[a, b], [c, d]], alternative="greater")
                else:
                    odds_ratio, p_val = np.nan, 1.0
                enrich_rows.append({
                    "Species_Key": sp_key,
                    "Species": sp_label,
                    "Subsystem": subsys,
                    "Top_Divergent_Count": a,
                    "Background_Count": c,
                    "Top_Divergent_Share": a / total_top if total_top > 0 else 0.0,
                    "Background_Share": c / total_bg if total_bg > 0 else 0.0,
                    "Odds_Ratio": float(odds_ratio) if np.isfinite(odds_ratio) else np.nan,
                    "P_Value": float(p_val),
                })

    enrich_df = pd.DataFrame(enrich_rows)
    if len(enrich_df) > 0:
        enrich_df["FDR"] = false_discovery_control(enrich_df["P_Value"].fillna(1.0).to_numpy(), method="bh")
        enrich_df = enrich_df.sort_values(["FDR", "Odds_Ratio"], ascending=[True, False]).reset_index(drop=True)
    enrich_df.to_csv(os.path.join(out_dir, "divergent_process_enrichment.csv"), index=False)

    if len(diff_df) > 0:
        top_drivers = (
            diff_df.groupby("Subsystem")["Delta_CLR_Divergent_Minus_Conserved"]
            .apply(lambda s: float(np.nanmean(np.abs(s))) if s.notna().any() else -1.0)
            .sort_values(ascending=False)
            .head(15)
            .index.tolist()
        )
        piv = diff_df[diff_df["Subsystem"].isin(top_drivers)].pivot(
            index="Subsystem", columns="Species", values="Delta_CLR_Divergent_Minus_Conserved"
        )
        # Keep NaN (no contrast) so it shows as grey 'n/a' rather than a misleading 0
        piv = piv.reindex(index=top_drivers, columns=all_species_labels)
        counts = (
            diff_df.groupby("Species")[["N_Divergent_Modules", "N_Conserved_Modules"]].max()
            .reindex(all_species_labels).fillna(0).astype(int)
        )
        col_labels = [
            f"{sp}\n({counts.loc[sp, 'N_Divergent_Modules']} div / {counts.loc[sp, 'N_Conserved_Modules']} cons)"
            for sp in all_species_labels
        ]
        annot = piv.map(lambda v: "n/a" if pd.isna(v) else f"{v:.2f}")
        vmax = float(np.nanmax(np.abs(piv.to_numpy()))) if piv.notna().any().any() else 1.0
        fig, ax = plt.subplots(figsize=(1.9 * len(all_species_labels) + 5, 0.45 * len(top_drivers) + 2.5))
        ax.set_facecolor("#e6e6e6")
        sns.heatmap(
            piv, mask=piv.isna(), cmap="RdBu_r", center=0.0, vmin=-vmax, vmax=vmax,
            annot=annot, fmt="", annot_kws={"fontsize": 8}, linewidths=1, linecolor="white",
            cbar_kws={"label": "Delta CLR\n(divergent - conserved)", "shrink": 0.8}, ax=ax,
        )
        for (r, c), v in np.ndenumerate(piv.to_numpy()):
            if pd.isna(v):
                ax.text(c + 0.5, r + 0.5, "n/a", ha="center", va="center", fontsize=8, color="#666666")
        ax.set_xticklabels(col_labels, rotation=0)
        ax.set_yticklabels([wrap(t, 38) for t in top_drivers], rotation=0)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("Metabolic categories enriched in divergent vs conserved modules", pad=12)
        save_fig(fig, os.path.join(out_dir, "divergent_metabolic_process_drivers.png"))

        # Always-informative companion: composition of divergent modules (no conserved group needed)
        div_mean = diff_df.pivot(index="Subsystem", columns="Species", values="Mean_Pct_Divergent_Module")
        div_mean = div_mean.reindex(columns=all_species_labels).fillna(0.0)
        div_mean = div_mean.loc[div_mean.mean(axis=1).sort_values(ascending=False).index[:15]]
        fig, ax = plt.subplots(figsize=(1.6 * len(all_species_labels) + 5, 0.45 * len(div_mean) + 2.5))
        sns.heatmap(
            div_mean, cmap="mako_r", annot=True, fmt=".1f", annot_kws={"fontsize": 8},
            linewidths=1, linecolor="white",
            cbar_kws={"label": "Mean share of divergent\nmodule loading (%)", "shrink": 0.8}, ax=ax,
        )
        ax.set_yticklabels([wrap(t.get_text(), 38) for t in ax.get_yticklabels()], rotation=0)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("What divergent modules are made of, per species", pad=12)
        save_fig(fig, os.path.join(out_dir, "divergent_module_composition_by_species.png"))

    return diff_df, enrich_df


# ==============================================================================
# Phylogenetic / Adaptation Tree + Split-Driving Metabolic Functions
# ==============================================================================
def _annotate_tree_splits_with_metabolism(
        Z,
        sp_labels,
        species_subsys_profiles,
        subsys_names,
):
    """
    For each internal merge node (row i in Z, creating cluster id n + i), identifies
    the consensus metabolic categories with the largest absolute difference between
    the two merging child clades (left vs. right).
    """
    n = len(sp_labels)
    # Map cluster_id -> list of leaf indices
    members = {idx: [idx] for idx in range(n)}
    split_annotations = []

    for row_idx in range(n - 1):
        left_id = int(Z[row_idx, 0])
        right_id = int(Z[row_idx, 1])
        merge_dist = float(Z[row_idx, 2])
        new_id = n + row_idx

        left_leaves = members[left_id]
        right_leaves = members[right_id]
        members[new_id] = left_leaves + right_leaves

        left_mean = np.mean([species_subsys_profiles[sp_labels[i]] for i in left_leaves], axis=0)
        right_mean = np.mean([species_subsys_profiles[sp_labels[i]] for i in right_leaves], axis=0)
        diff = left_mean - right_mean
        order = np.argsort(-np.abs(diff))

        top_items = []
        for s_i in order[:3]:
            d_val = float(diff[s_i])
            if abs(d_val) > 1e-4:
                top_items.append(f"{subsys_names[s_i]} ({d_val:+.2f})")
        summary_text = ", ".join(top_items) if top_items else "Uniform profile"

        left_str = ", ".join(sp_labels[i] for i in left_leaves)
        right_str = ", ".join(sp_labels[i] for i in right_leaves)
        split_annotations.append({
            "Split_Node_ID": int(new_id),
            "Merge_Distance": round(merge_dist, 4),
            "Left_Clade": left_str,
            "Right_Clade": right_str,
            "Top_Driving_Functions": summary_text,
        })

    return pd.DataFrame(split_annotations)


def build_adaptation_tree_from_divergent_modules(
        organisms,
        loadings_map,
        conservation_df,
        profile_df,
        out_dir,
):
    """
    Constructs a species adaptation tree from divergent Consensus NMF module profiles
    AND annotates each internal clade split with the consensus metabolic functions
    driving the divergence between the two merging child clades.
    """
    os.makedirs(out_dir, exist_ok=True)
    div_set = set()
    if conservation_df is not None and len(conservation_df) > 0:
        for row in conservation_df.itertuples(index=False):
            if getattr(row, "Is_Divergent", False):
                div_set.add((row.Species_Key, row.Component))

    all_rxns = sorted({r for org in organisms for r in org["nodes"]})
    rxn_to_idx = {r: i for i, r in enumerate(all_rxns)}
    n_rxns = len(all_rxns)

    species_profiles = {}
    for org in organisms:
        sp_key = org["key"]
        df_w = loadings_map[sp_key]
        div_cols = [c for c in df_w.columns if (sp_key, c) in div_set]
        use_cols = div_cols if len(div_cols) > 0 else list(df_w.columns)

        prof = np.zeros(n_rxns, dtype=np.float64)
        for col in use_cols:
            vec = np.clip(df_w[col].to_numpy(dtype=np.float64), 0.0, None)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            idxs = [rxn_to_idx[r] for r in df_w.index]
            prof[idxs] += vec

        p_norm = np.linalg.norm(prof)
        if p_norm > 0:
            prof = prof / p_norm
        species_profiles[sp_key] = prof

    sp_keys = [o["key"] for o in organisms]
    sp_labels = [o["label"] for o in organisms]
    n_sp = len(sp_keys)
    dist_mat = np.zeros((n_sp, n_sp), dtype=np.float64)

    for i, ka in enumerate(sp_keys):
        pa = species_profiles[ka]
        for j, kb in enumerate(sp_keys):
            if i == j:
                dist_mat[i, j] = 0.0
            else:
                pb = species_profiles[kb]
                denom = np.linalg.norm(pa) * np.linalg.norm(pb)
                cos_sim = float(np.dot(pa, pb) / denom) if denom > 0 else 0.0
                dist_mat[i, j] = float(np.clip(1.0 - cos_sim, 0.0, 2.0))

    dist_df = pd.DataFrame(dist_mat, index=sp_labels, columns=sp_labels)
    dist_df.to_csv(os.path.join(out_dir, "divergent_adaptation_distance_matrix.csv"))

    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="average")

    # Build per-species consensus subsystem profile over divergent modules
    subsys_names = sorted(profile_df["Subsystem"].unique().tolist()) if len(profile_df) > 0 else ["Unassigned"]
    species_subsys_profiles = {}
    for org in organisms:
        sp_key = org["key"]
        label = org["label"]
        df_w = loadings_map[sp_key]
        div_cols = [c for c in df_w.columns if (sp_key, c) in div_set]
        use_cols = div_cols if len(div_cols) > 0 else list(df_w.columns)
        sub_p = profile_df[
            (profile_df["Species_Key"] == sp_key) & (profile_df["Component"].isin(use_cols))
            ]
        if len(sub_p) > 0:
            mean_pct = sub_p.groupby("Subsystem")["Percentage"].mean()
            vec_s = np.array([float(mean_pct.get(s, 0.0)) for s in subsys_names], dtype=np.float64)
            s_norm = np.linalg.norm(vec_s)
            if s_norm > 0:
                vec_s = vec_s / s_norm
        else:
            vec_s = np.zeros(len(subsys_names), dtype=np.float64)
        species_subsys_profiles[label] = vec_s

    splits_df = _annotate_tree_splits_with_metabolism(Z, sp_labels, species_subsys_profiles, subsys_names)
    splits_df.to_csv(os.path.join(out_dir, "divergent_adaptation_tree_splits.csv"), index=False)

    def _linkage_to_newick(Z_mat, labels, node_id=None):
        n = len(labels)
        if node_id is None:
            node_id = 2 * n - 2
        if node_id < n:
            safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", labels[node_id])
            return safe_name, 0.0
        row_idx = node_id - n
        left = int(Z_mat[row_idx, 0])
        right = int(Z_mat[row_idx, 1])
        dist = float(Z_mat[row_idx, 2])
        left_str, _ = _linkage_to_newick(Z_mat, labels, left)
        right_str, _ = _linkage_to_newick(Z_mat, labels, right)
        left_h = 0.0 if left < n else float(Z_mat[left - n, 2])
        right_h = 0.0 if right < n else float(Z_mat[right - n, 2])
        b_left = max(0.0, dist - left_h)
        b_right = max(0.0, dist - right_h)
        return f"({left_str}:{b_left:.4f},{right_str}:{b_right:.4f})", dist

    newick_str, _ = _linkage_to_newick(Z, sp_labels)
    newick_str += ";"
    with open(os.path.join(out_dir, "divergent_adaptation_tree.nwk"), "w", encoding="utf-8") as fh:
        fh.write(newick_str + "\n")

    fig, ax = plt.subplots(figsize=(13, 1.1 * len(sp_labels) + 2.5))
    ddata = dendrogram(Z, labels=sp_labels, orientation="right", ax=ax,
                       color_threshold=0, above_threshold_color="#3b4a6b")
    for coll in ax.collections:
        coll.set_linewidth(2)

    # Place split metabolic labels near internal node y-coordinates (icoord / dcoord)
    icoords = np.asarray(ddata["icoord"])
    dcoords = np.asarray(ddata["dcoord"])
    # In horizontal dendrogram (orientation="right"), y is icoord[:, 1:3].mean(axis=1) and x is dcoord[:, 1]
    split_y_positions = np.mean(icoords[:, 1:3], axis=1)
    split_x_positions = dcoords[:, 1]
    # dendrogram() draws links in its own order; match each split to its link by merge height
    order_by_height = np.argsort(split_x_positions)
    split_rows = splits_df.sort_values("Merge_Distance").reset_index(drop=True)
    for link_i, (_, r_info) in zip(order_by_height, split_rows.iterrows()):
        if True:
            ax.text(
                split_x_positions[link_i] + 0.01,
                split_y_positions[link_i],
                wrap(f"d={r_info['Merge_Distance']:.2f}: {r_info['Top_Driving_Functions']}", 55),
                va="center",
                ha="left",
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.9),
                )

    ax.set_xlim(0, max(1.05, float(np.max(split_x_positions)) * 1.9) if len(split_x_positions) else 1.05)
    ax.set_xlabel("Adaptation divergence distance (1 - cosine similarity)")
    ax.set_title("Species adaptation tree with split-driving metabolic functions", pad=12)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=11)
    save_fig(fig, os.path.join(out_dir, "divergent_adaptation_tree.png"))

    return dist_df, newick_str, splits_df


# ==============================================================================
# Single-Mode Runner (Filtered vs. Unfiltered)
# ==============================================================================
def run_pipeline_for_mode(filter_reactions_and_currency, mode_out_dir):
    os.makedirs(mode_out_dir, exist_ok=True)
    mode_name = "filtered" if filter_reactions_and_currency else "unfiltered"
    t0 = time.perf_counter()
    log_print(f"=== Running Consensus NMF Pipeline [{mode_name.upper()}] -> {mode_out_dir} ===")

    # 1. Build reaction graphs & PPR matrices in parallel
    organisms = Parallel(n_jobs=min(len(SPECIES_META), N_JOBS), backend="loky")(
        delayed(build_organism_from_bigg)(
            sp,
            SBML_DIR,
            CURRENCY_PERCENTILE,
            filter_reactions_and_currency=filter_reactions_and_currency,
            out_dir=mode_out_dir,
        )
        for sp in SPECIES_META
    )

    # 2. Select best K per organism using Consensus NMF stability
    best_k_map, cnmf_k_df = select_best_k_per_organism(
        organisms, k_grid=K_GRID, n_runs=N_CNMF_RUNS, default_k=DEFAULT_K
    )
    cnmf_k_df.to_csv(os.path.join(mode_out_dir, "cnmf_k_selection.csv"), index=False)

    # 3. Fit consensus NMF basis matrices at each organism's optimal K
    loadings_map = {}
    for idx, org in enumerate(organisms):
        sp_key = org["key"]
        k_opt = best_k_map[sp_key]
        df_w = fit_consensus_nmf_loadings(
            org["nodes"], org["X"], k_opt, n_runs=N_CNMF_RUNS, seed=42 + idx * 100
        )
        loadings_map[sp_key] = df_w
        df_w.to_csv(os.path.join(mode_out_dir, f"{sp_key}_cnmf_loadings_k{k_opt}.csv"))

    # 4. Within-organism and cross-organism module correlations
    compute_module_correlation_matrices(organisms, loadings_map, mode_out_dir)

    # 5. Consensus subsystem profiles + percentage barplots per module per organism
    profile_df = compute_clr_module_profiles(organisms, loadings_map, pseudocount=CLR_PSEUDOCOUNT)
    plot_reaction_category_barplots_per_module(organisms, profile_df, mode_out_dir)

    # 6. Cross-species conservation & divergent module identification
    cons_rows = []
    for idx, org in enumerate(organisms):
        sp_key = org["key"]
        df_w = loadings_map[sp_key]
        rxns = df_w.index.to_numpy()
        other_data = []
        for o_org in organisms:
            if o_org["key"] == sp_key:
                continue
            o_df = loadings_map[o_org["key"]]
            other_data.append((
                o_org["key"],
                o_df.index.to_numpy(),
                list(o_df.columns),
                o_df.to_numpy(dtype=np.float64),
            ))
        for c_idx, col in enumerate(df_w.columns):
            vals = df_w[col].to_numpy(dtype=np.float64)
            res = evaluate_component_conservation(
                org,
                col,
                rxns,
                vals,
                other_data,
                n_perms=N_PERM_CONSERVATION,
                seed=500 + idx * 50 + c_idx,
            )
            cons_rows.append(res)

    conservation_df = pd.DataFrame(cons_rows)
    if len(conservation_df) > 0:
        conservation_df["FDR"] = false_discovery_control(
            conservation_df["Perm_PValue"].to_numpy(), method="bh"
        )
        conservation_df["Is_Conserved"] = (
                (conservation_df["Max_CrossSpecies_Cosine"] >= CONSERVATION_COSINE_THRESHOLD)
                & (conservation_df["FDR"] < FDR_ALPHA)
        )
        conservation_df["Is_Divergent"] = ~conservation_df["Is_Conserved"]
    conservation_df.to_csv(os.path.join(mode_out_dir, "module_cross_species_conservation.csv"), index=False)
    plot_cross_species_module_similarity(organisms, conservation_df, mode_out_dir)

    # 7. Optional targeted FBA on top reactions of divergent modules
    if RUN_TARGETED_FBA:
        for org in organisms:
            sp_key = org["key"]
            df_w = loadings_map[sp_key]
            div_cols = [
                r.Component
                for r in conservation_df.itertuples(index=False)
                if r.Species_Key == sp_key and r.Is_Divergent
            ]
            target_rxns = set()
            for col in div_cols:
                top_r = df_w[col].abs().sort_values(ascending=False).head(TOP_N_RXNS).index
                target_rxns.update(top_r)
            if target_rxns:
                org["ess_map"] = run_targeted_fba_for_organism(
                    org, SBML_DIR, sorted(target_rxns), mode_out_dir
                )

    # 8. Divergent module reaction attribution
    attr_frames = []
    for idx, org in enumerate(organisms):
        sp_key = org["key"]
        df_w = loadings_map[sp_key]
        rxns = df_w.index.to_numpy()
        other_data = []
        for o_org in organisms:
            if o_org["key"] == sp_key:
                continue
            o_df = loadings_map[o_org["key"]]
            other_data.append((
                o_org["key"],
                o_df.index.to_numpy(),
                list(o_df.columns),
                o_df.to_numpy(dtype=np.float64),
            ))
        div_cols = [
            r.Component
            for r in conservation_df.itertuples(index=False)
            if r.Species_Key == sp_key and r.Is_Divergent
        ]
        for c_idx, col in enumerate(div_cols):
            vals = df_w[col].to_numpy(dtype=np.float64)
            df_attr = attribute_single_divergent_component(
                sp_key,
                col,
                rxns,
                vals,
                other_data,
                org.get("ess_map", {}),
                org.get("subsys_map", {}),
                org.get("rxn_name_map", {}),
                n_boots=N_ATTR_BOOTS,
                seed=900 + idx * 50 + c_idx,
            )
            attr_frames.append(df_attr)

    attr_df = pd.concat(attr_frames, ignore_index=True) if attr_frames else pd.DataFrame()
    attr_df.to_csv(os.path.join(mode_out_dir, "divergent_module_reaction_attribution.csv"), index=False)

    # 9. Consensus metabolic categories driving divergent fits (all species included)
    diff_df, enrich_df = analyze_divergent_metabolic_processes(
        organisms, conservation_df, attr_df, profile_df, mode_out_dir
    )

    # 10. Species adaptation tree with split-driving metabolic functions
    dist_df, newick_str, splits_df = build_adaptation_tree_from_divergent_modules(
        organisms, loadings_map, conservation_df, profile_df, mode_out_dir
    )

    summary_row = {
        "Mode": mode_name,
        "Output_Dir": mode_out_dir,
        "N_Species": len(organisms),
        "Total_Modules": int(sum(len(loadings_map[o["key"]].columns) for o in organisms)),
        "Divergent_Modules": int(conservation_df["Is_Divergent"].sum()) if len(conservation_df) else 0,
        "Conserved_Modules": int(conservation_df["Is_Conserved"].sum()) if len(conservation_df) else 0,
        "Tree_Newick": newick_str,
        "Elapsed_Sec": round(time.perf_counter() - t0, 1),
    }
    return summary_row, cnmf_k_df, conservation_df, diff_df, enrich_df, splits_df


def plot_cross_species_module_similarity(organisms, conservation_df, out_dir):
    """Heatmap: every module (rows) x every other species (cols) = best-match cosine, divergent ones flagged."""
    if conservation_df is None or len(conservation_df) == 0:
        return
    keys = [o["key"] for o in organisms]
    labels = {o["key"]: o["label"] for o in organisms}
    cos_cols = [f"BestCos__{k}" for k in keys if f"BestCos__{k}" in conservation_df.columns]
    df = conservation_df.copy()
    df["Row"] = df["Species"] + " :: " + df["Component"] + np.where(df["Is_Divergent"], "  [div]", "")
    mat = df.set_index("Row")[cos_cols]
    mat.columns = [labels[c.split("__", 1)[1]] for c in cos_cols]
    if mat.notna().sum().sum() == 0 or np.nanmax(mat.to_numpy()) == 0:
        LOGGER.warning(
            "Cross-species cosines are all 0: reaction IDs probably do not overlap between models "
            "(need >=5 shared IDs). Check normalize_id() output across species."
        )
    fig, ax = plt.subplots(figsize=(1.5 * len(mat.columns) + 5, max(6, 0.22 * len(mat) + 2)))
    ax.set_facecolor("#e6e6e6")
    sns.heatmap(
        mat, cmap="viridis", vmin=0, vmax=1, linewidths=0.3, linecolor="white",
        cbar_kws={"label": "Best-match cosine similarity", "shrink": 0.5}, ax=ax,
    )
    for tick in ax.get_yticklabels():
        if tick.get_text().endswith("[div]"):
            tick.set_color("#b2182b")
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("Compared against species")
    ax.set_ylabel("")
    ax.set_title(
        f"Cross-species similarity of each module\n(red labels = divergent; grey = same species; "
        f"conservation threshold {CONSERVATION_COSINE_THRESHOLD})", pad=12,
    )
    save_fig(fig, os.path.join(out_dir, "cross_species_module_similarity.png"))


def write_filtered_vs_unfiltered_comparison(summaries, k_dfs, cons_dfs, diff_dfs, out_dir):
    """Writes side-by-side comparison tables between filtered and unfiltered runs."""
    os.makedirs(out_dir, exist_ok=True)
    comp_dir = os.path.join(out_dir, "filtered_vs_unfiltered_comparison")
    os.makedirs(comp_dir, exist_ok=True)

    sum_df = pd.DataFrame(summaries)
    sum_df.to_csv(os.path.join(comp_dir, "mode_summary.csv"), index=False)

    # Compare selected K per species across modes
    k_comp_rows = []
    for mode_name, df_k in k_dfs.items():
        if len(df_k) == 0:
            continue
        best_per_sp = (
            df_k.dropna(subset=["Stability_Score"])
            .sort_values(["Species_Key", "Stability_Score", "Cophenetic_Corr", "K"], ascending=[True, False, False, True])
            .groupby("Species_Key", as_index=False)
            .first()
        )
        for r in best_per_sp.itertuples(index=False):
            k_comp_rows.append({
                "Species_Key": r.Species_Key,
                "Mode": mode_name,
                "Selected_K": int(r.K),
                "Stability_Score": round(float(r.Stability_Score), 4),
                "Cophenetic_Corr": round(float(r.Cophenetic_Corr), 4),
            })
    if k_comp_rows:
        k_comp_df = pd.DataFrame(k_comp_rows).pivot(index="Species_Key", columns="Mode", values="Selected_K")
        k_comp_df.to_csv(os.path.join(comp_dir, "selected_k_comparison.csv"))

    # Compare divergent module counts per species across modes
    div_comp_rows = []
    for mode_name, df_c in cons_dfs.items():
        if len(df_c) == 0:
            continue
        grp = df_c.groupby("Species")["Is_Divergent"].agg(["count", "sum"]).reset_index()
        for r in grp.itertuples(index=False):
            div_comp_rows.append({
                "Species": r.Species,
                "Mode": mode_name,
                "Total_Modules": int(r.count),
                "Divergent_Modules": int(r.sum),
            })
    if div_comp_rows:
        pd.DataFrame(div_comp_rows).to_csv(os.path.join(comp_dir, "divergent_modules_comparison.csv"), index=False)

    # Compare CLR shifts side-by-side if both modes ran
    if "filtered" in diff_dfs and "unfiltered" in diff_dfs:
        m = pd.merge(
            diff_dfs["filtered"][["Species", "Subsystem", "Delta_CLR_Divergent_Minus_Conserved"]],
            diff_dfs["unfiltered"][["Species", "Subsystem", "Delta_CLR_Divergent_Minus_Conserved"]],
            on=["Species", "Subsystem"],
            suffixes=("_Filtered", "_Unfiltered"),
        )
        m["Abs_Diff_Between_Modes"] = (
                m["Delta_CLR_Divergent_Minus_Conserved_Filtered"] - m["Delta_CLR_Divergent_Minus_Conserved_Unfiltered"]
        ).abs()
        m = m.sort_values("Abs_Diff_Between_Modes", ascending=False)
        m.to_csv(os.path.join(comp_dir, "clr_shift_filtered_vs_unfiltered.csv"), index=False)


# ==============================================================================
# Main Pipeline
# ==============================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    configure_logging(os.path.join(OUT_DIR, "pipeline.log"))
    t0 = time.perf_counter()
    log_print("Starting BiGG Consensus NMF Pipeline (Filtered vs. Unfiltered)")

    modes = [
        (True, os.path.join(OUT_DIR, "filtered")),
        (False, os.path.join(OUT_DIR, "unfiltered")),
    ]

    summaries = []
    k_dfs = {}
    cons_dfs = {}
    diff_dfs = {}

    for is_filt, mode_dir in modes:
        mode_name = "filtered" if is_filt else "unfiltered"
        configure_logging(os.path.join(mode_dir, "pipeline.log"))
        s_row, df_k, df_c, df_d, _, _ = run_pipeline_for_mode(is_filt, mode_dir)
        summaries.append(s_row)
        k_dfs[mode_name] = df_k
        cons_dfs[mode_name] = df_c
        diff_dfs[mode_name] = df_d

    configure_logging(LOG_FILE)
    write_filtered_vs_unfiltered_comparison(summaries, k_dfs, cons_dfs, diff_dfs, OUT_DIR)
    log_print(f"All modes and comparisons finished in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()