import os, re, time, zipfile, requests, logging
import torch
import numpy as np
import pandas as pd
import faiss
import nltk
from tqdm.auto import tqdm
from typing import List, Dict, Tuple, Optional

from sentence_transformers import SentenceTransformer
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval

# ── Config ────────────────────────────────────────────────────────────────────
DATASETS = ["trec-covid"]
MODEL_NAME = "BAAI/bge-base-en-v1.5"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "/kaggle/working/phase5_laplacian"
OUTPUT_CSV = f"{OUTPUT_DIR}/phase5_results.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

K_LIST        = [2.5]
MIN_SENTENCES = 5   # structural constraint — not a tuning parameter

# Reference results for comparison
BASELINES = {
    "scifact":  {"primitive": 0.7044, "guards": 0.7507},
    "nfcorpus": {"primitive": 0.3675, "guards": 0.3656},
    "fiqa":     {"primitive": 0.2929, "guards": 0.3746},
    "arguana":  {"primitive": 0.4927, "guards": 0.5708},
    "trec-covid": {"primitive": 0.0000, "guards": 0.0000},
}
# Phase 3 k=2.0 (for delta tracking)
PHASE3_K2 = {
    "scifact":  0.7395,
    "nfcorpus": 0.3667,
    "fiqa":     0.3903,
    "arguana":  0.6331,
    "trec-covid": 0.0000,
}
# Phase 4 best universal (k=2.5, epsilon=0.04) — the bar to beat
PHASE4_BEST = {
    "scifact":  0.7387,
    "nfcorpus": 0.3686,
    "fiqa":     0.3923,
    "arguana":  0.6353,
    "trec-covid": 0.0000,
}

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(f"{OUTPUT_DIR}/phase5.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ── NLTK ──────────────────────────────────────────────────────────────────────
nltk_dir = "/kaggle/working/nltk_data"
os.makedirs(nltk_dir, exist_ok=True)
if nltk_dir not in nltk.data.path:
    nltk.data.path.append(nltk_dir)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', download_dir=nltk_dir, quiet=True)

# ── Dataset ───────────────────────────────────────────────────────────────────
def download_dataset(name: str) -> str:
    url      = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    save_dir = "/kaggle/working/datasets"
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, name)
    if not os.path.exists(out_path):
        zip_path = os.path.join(save_dir, f"{name}.zip")
        logger.info(f"Downloading {name}...")
        r = requests.get(url, stream=True, timeout=300)
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(save_dir)
        os.remove(zip_path)
    return out_path

# ── Helpers ───────────────────────────────────────────────────────────────────
RE_NAN = re.compile(r'\b(nan|NaN|NAN)\b')
RE_WS  = re.compile(r'\s+')

def clean(text: str) -> str:
    return RE_WS.sub(' ', RE_NAN.sub('', str(text))).strip()

def gpu_mem_str() -> str:
    if not torch.cuda.is_available():
        return "CPU"
    alloc = torch.cuda.memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return f"GPU {alloc:.1f}/{total:.1f}GB"

def already_done(df: pd.DataFrame, dataset: str, k: float) -> bool:
    if df.empty:
        return False
    return len(df[(df['dataset'] == dataset) & (df['k'] == k)]) > 0

# ── Signal extraction ─────────────────────────────────────────────────────────
def get_signal(text: str,
               model: SentenceTransformer) -> Tuple[List[str], Optional[np.ndarray]]:
    text      = clean(text)
    sentences = nltk.tokenize.sent_tokenize(text)
    if len(sentences) < 2:
        return sentences, None
    embs = model.encode(
        sentences, convert_to_tensor=True,
        show_progress_bar=False, device=DEVICE, normalize_embeddings=True
    )
    X = torch.nn.functional.cosine_similarity(
        embs[:-1], embs[1:], dim=1
    ).cpu().numpy()
    return sentences, X

# ── Core: discrete Laplacian chunker ─────────────────────────────────────────
def chunk_laplacian(sentences: List[str],
                    X: np.ndarray,
                    k: float) -> List[str]:
    """
    Discrete Laplacian (second difference) segmentation.

    Structural constraint — not a tuning parameter:
        n_sentences < MIN_SENTENCES → return whole document.
        With fewer than 3 interior positions, std(D) is unreliable.

    Second difference at each interior position i=1..n-2:
        D[i] = X[i+1] - 2*X[i] + X[i-1]

    D[i] < 0 at valleys (X[i] below both neighbors).
    Magnitude proportional to valley depth.

    Self-normalizing test statistic:
        t[i] = -D[i] / std(D)

    std(D) estimated from the document's own D sequence.
    Absorbs AR(1) autocorrelation correction automatically.
    On flat documents std(D)~0, ratio stays bounded → self-gating.

    Split at i if t[i] > k.
    """
    # Structural constraint
    if len(sentences) < MIN_SENTENCES:
        return [" ".join(sentences)]

    n = len(X)  # number of similarity pairs = n_sentences - 1

    # Second difference at each interior position
    # X has indices 0..n-1, interior positions are 1..n-2
    D = np.array([
        X[i + 1] - 2.0 * X[i] + X[i - 1]
        for i in range(1, n - 1)
    ])

    # Self-normalizing: std(D) absorbs ACF correction
    std_D = float(D.std())
    if std_D == 0.0:
        return [" ".join(sentences)]

    # Split where curvature is significantly negative
    # Interior positions in X correspond to sentence boundaries:
    # X[i] is the similarity between sentences[i] and sentences[i+1]
    # A split at X-position i means: cut between sentences[i] and sentences[i+1]
    split_at = set()
    for idx, i in enumerate(range(1, n - 1)):
        t = -D[idx] / std_D
        if t > k:
            split_at.add(i)

    # Build chunks from split positions
    # sentences has n+1 elements (one more than X)
    chunks, curr = [], [sentences[0]]
    for i in range(n):
        next_sent = sentences[i + 1]
        if i in split_at:
            chunks.append(" ".join(curr))
            curr = [next_sent]
        else:
            curr.append(next_sent)
    if curr:
        chunks.append(" ".join(curr))

    return chunks

# ── Diagnostics: record D-statistics per run ──────────────────────────────────
def compute_laplacian_diagnostics(corpus: dict,
                                   model: SentenceTransformer) -> dict:
    """
    Compute D-signal statistics across the corpus.
    Runs once per dataset (not per k — D is independent of k).
    Provides empirical validation of the ACF correction factor.
    """
    all_std_D   = []
    all_std_X   = []
    all_n_inner = []
    n_gated     = 0

    for doc in tqdm(corpus.values(), desc="  diag", leave=False, ncols=80):
        text = f"{doc.get('title','')} {doc.get('text','')}"
        sentences, X = get_signal(text, model)
        if X is None or len(sentences) < MIN_SENTENCES:
            n_gated += 1
            continue
        n      = len(X)
        D      = np.array([X[i+1] - 2*X[i] + X[i-1] for i in range(1, n-1)])
        all_std_D.append(float(D.std()))
        all_std_X.append(float(X.std()))
        all_n_inner.append(len(D))

    ratio = np.array(all_std_D) / (np.array(all_std_X) + 1e-9)
    return {
        "mean_std_D":      float(np.mean(all_std_D)),
        "mean_std_X":      float(np.mean(all_std_X)),
        "mean_ratio":      float(np.mean(ratio)),      # empirical ACF factor
        "theoretical_factor_rho035": float(np.sqrt(6 - 8*0.35 + 2*0.35**2)),
        "pct_gated":       100 * n_gated / len(corpus),
        "mean_n_inner":    float(np.mean(all_n_inner)) if all_n_inner else 0,
    }

# ── Eval harness ──────────────────────────────────────────────────────────────
def run(corpus, queries, qrels, model,
        dataset: str, k: float,
        run_idx: int, run_total: int) -> dict:

    print(f"\n  [{run_idx}/{run_total}] {dataset} | k={k:.2f}")
    print(f"  {'─'*60}")
    t0 = time.time()

    all_chunks, chunk_to_doc = [], []
    doc_stds_X  = []
    doc_stds_D  = []
    n_gated     = 0
    n_split     = 0   # docs that got at least one split

    for doc_id, doc in tqdm(corpus.items(), desc="  chunking",
                            leave=False, unit="doc", ncols=80):
        text = f"{doc.get('title', '')} {doc.get('text', '')}"
        sentences, X = get_signal(text, model)

        if X is None:
            all_chunks.append(clean(text))
            chunk_to_doc.append(doc_id)
            n_gated += 1
            continue

        # Track D statistics for diagnostics
        if len(sentences) >= MIN_SENTENCES:
            n_inner = len(X) - 2
            if n_inner > 0:
                D = np.array([X[i+1] - 2*X[i] + X[i-1]
                              for i in range(1, len(X)-1)])
                doc_stds_X.append(float(X.std()))
                doc_stds_D.append(float(D.std()))
        else:
            n_gated += 1

        chunks = chunk_laplacian(sentences, X, k)
        if len(chunks) > 1:
            n_split += 1
        for c in chunks:
            all_chunks.append(c)
            chunk_to_doc.append(doc_id)

    t_chunk = time.time() - t0
    lengths = [len(c) for c in all_chunks]

    # Empirical ACF factor: std(D) / std(X)
    ratio_arr    = np.array(doc_stds_D) / (np.array(doc_stds_X) + 1e-9)
    mean_ratio   = float(ratio_arr.mean()) if len(ratio_arr) > 0 else 0.0

    stats = {
        "n_chunks":        len(all_chunks),
        "chunks_per_doc":  len(all_chunks) / len(corpus),
        "avg_len":         float(np.mean(lengths)),
        "median_len":      float(np.median(lengths)),
        "p10_len":         float(np.percentile(lengths, 10)),
        "p90_len":         float(np.percentile(lengths, 90)),
        "pct_under_100":   100 * sum(l < 100 for l in lengths) / len(lengths),
        "pct_over_2000":   100 * sum(l > 2000 for l in lengths) / len(lengths),
        "pct_gated":       100 * n_gated / len(corpus),
        "pct_split":       100 * n_split / len(corpus),
        "mean_std_X":      float(np.mean(doc_stds_X)) if doc_stds_X else 0.0,
        "mean_std_D":      float(np.mean(doc_stds_D)) if doc_stds_D else 0.0,
        "mean_acf_factor": mean_ratio,   # empirical std(D)/std(X)
    }

    print(f"  chunked {len(all_chunks):,} chunks "
          f"({stats['chunks_per_doc']:.2f}/doc  "
          f"p10={stats['p10_len']:.0f}  p90={stats['p90_len']:.0f}  "
          f"gated={stats['pct_gated']:.1f}%  split={stats['pct_split']:.1f}%)  "
          f"ACF_factor={mean_ratio:.3f}  [{t_chunk:.1f}s]  {gpu_mem_str()}")

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Embed chunks
    t1   = time.time()
    embs = model.encode(all_chunks, batch_size=64, show_progress_bar=True,
                        normalize_embeddings=True, convert_to_numpy=True)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs.astype("float32"))
    print(f"  embedded [{time.time()-t1:.1f}s]  {gpu_mem_str()}")

    # Query
    t2     = time.time()
    q_ids  = list(queries.keys())
    q_embs = model.encode([queries[q] for q in q_ids], batch_size=64,
                          show_progress_bar=True, normalize_embeddings=True,
                          convert_to_numpy=True)
    D_mat, I = index.search(q_embs.astype("float32"), 1000)
    print(f"  searched [{time.time()-t2:.1f}s]")

    # Dedup to doc level
    results: Dict[str, Dict[str, float]] = {}
    for qi, q_id in enumerate(q_ids):
        doc_scores: Dict[str, float] = {}
        for idx, score in zip(I[qi], D_mat[qi]):
            if idx < 0:
                continue
            did = chunk_to_doc[idx]
            if did not in doc_scores or score > doc_scores[did]:
                doc_scores[did] = float(score)
        results[q_id] = doc_scores

    # Evaluate
    evaluator = EvaluateRetrieval()
    ndcg, _map, recall, _ = evaluator.evaluate(
        qrels, results, k_values=[1, 5, 10, 100])
    mrr = evaluator.evaluate_custom(
        qrels, results, k_values=[10], metric="mrr")

    total_time = time.time() - t0
    ndcg10 = ndcg.get("NDCG@10", 0.0)
    mrr10  = mrr.get("MRR@10", mrr.get("mrr_cut_10", 0.0))
    rec10  = recall.get("Recall@10", 0.0)

    prim  = BASELINES[dataset]["primitive"]
    grd   = BASELINES[dataset]["guards"]
    p3k2  = PHASE3_K2[dataset]
    p4b   = PHASE4_BEST[dataset]

    mk_p  = "✓" if ndcg10 > prim else "✗"
    mk_g  = "✓" if ndcg10 > grd  else "✗"
    mk_p4 = "✓" if ndcg10 > p4b  else "✗"
    marker = "★" if ndcg10 > grd else "▲" if ndcg10 > prim else "·"

    print(f"  NDCG@10={ndcg10:.4f}{marker}  "
          f">prim={mk_p}  >guards={mk_g}  >phase4={mk_p4}  "
          f"Δp4={ndcg10-p4b:+.4f}  [{total_time:.1f}s]")

    return {
        "dataset":          dataset,
        "k":                k,
        "NDCG@10":          ndcg10,
        "MRR@10":           mrr10,
        "Recall@10":        rec10,
        "NDCG@1":           ndcg.get("NDCG@1", 0.0),
        "NDCG@5":           ndcg.get("NDCG@5", 0.0),
        "NDCG@100":         ndcg.get("NDCG@100", 0.0),
        "Recall@100":       recall.get("Recall@100", 0.0),
        "MAP@100":          _map.get("MAP@100", 0.0),
        "beats_primitive":  ndcg10 > prim,
        "beats_guards":     ndcg10 > grd,
        "beats_phase4":     ndcg10 > p4b,
        "delta_vs_p3k2":    ndcg10 - p3k2,
        "delta_vs_p4best":  ndcg10 - p4b,
        "time_sec":         total_time,
        **stats,
    }

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*70)
    print("  XSlice Phase 5 — Discrete Laplacian Chunker")
    print("  t[i] = -D[i] / std(D)  >  k")
    print("  D[i] = X[i+1] - 2*X[i] + X[i-1]  (second difference)")
    print(f"  gate: n_sentences < {MIN_SENTENCES} → whole document (structural)")
    print(f"  k in {K_LIST}")
    print(f"  datasets: {DATASETS}")
    print(f"  total runs: {len(K_LIST) * len(DATASETS)}")
    print()
    print("  Baselines:")
    print(f"  {'dataset':<12} {'primitive':>10} {'guards':>9} {'p3_k2':>8} {'p4_best':>9}")
    print("  " + "─"*52)
    for d in DATASETS:
        print(f"  {d:<12} {BASELINES[d]['primitive']:>10.4f} "
              f"{BASELINES[d]['guards']:>9.4f} "
              f"{PHASE3_K2[d]:>8.4f} "
              f"{PHASE4_BEST[d]:>9.4f}")
    print()
    print("  Theoretical predictions:")
    print("  Peak k ~ 2.5-3.0 (rescaled from Phase 3/4 k=2.5)")
    print("  ACF factor std(D)/std(X) ~ 1.9 (at rho=0.35)")
    print("  Improvements expected on fiqa/arguana (asymmetric valleys)")
    print("="*70 + "\n")

    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    if DEVICE == "cuda":
        model = model.half()
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}  "
                    f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB")

    # Resume support
    existing = pd.read_csv(OUTPUT_CSV) if os.path.exists(OUTPUT_CSV) else pd.DataFrame()
    rows     = existing.to_dict('records') if not existing.empty else []
    if rows:
        logger.info(f"Resuming — {len(rows)} runs already complete")

    t_start   = time.time()
    run_total = len(DATASETS) * len(K_LIST)

    for dataset in DATASETS:
        print(f"\n{'='*70}")
        print(f"  DATASET: {dataset.upper()}")
        print(f"{'='*70}")

        data_path = download_dataset(dataset)
        corpus, queries, qrels = GenericDataLoader(data_path).load(split="test")
        logger.info(f"{dataset}: {len(corpus):,} docs  {len(queries):,} queries")

        for k in K_LIST:
            if already_done(pd.DataFrame(rows) if rows else pd.DataFrame(),
                            dataset, k):
                print(f"  [skip] {dataset} k={k:.2f} already done")
                continue

            run_idx = len(rows) + 1
            row = run(corpus, queries, qrels, model,
                      dataset, k, run_idx, run_total)
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)

        # per-dataset summary
        ds_rows = [r for r in rows if r['dataset'] == dataset]
        if ds_rows:
            best = max(ds_rows, key=lambda r: r['NDCG@10'])
            p4b  = PHASE4_BEST[dataset]
            print(f"\n  {dataset} done")
            print(f"  Best: k={best['k']:.2f}  "
                  f"NDCG@10={best['NDCG@10']:.4f}  "
                  f"vs_phase4={best['NDCG@10']-p4b:+.4f}  "
                  f"c/doc={best['chunks_per_doc']:.2f}  "
                  f"ACF_factor={best['mean_acf_factor']:.3f}")
        pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    # ── NDCG@10 pivot ────────────────────────────────────────────────────────
    print("\n\n" + "="*75)
    print("  NDCG@10 PIVOT  (dataset × k)")
    print("="*75)
    pivot = df.pivot_table(index="dataset", columns="k", values="NDCG@10")
    pivot = pivot.reindex(DATASETS)
    print(pivot.round(4).to_string())

    # ── ACF factor pivot (empirical validation) ───────────────────────────────
    print(f"\n  EMPIRICAL ACF FACTOR  std(D)/std(X)  (theory predicts ~1.9 at rho=0.35)")
    pivot_acf = df.pivot_table(index="dataset", columns="k", values="mean_acf_factor")
    pivot_acf = pivot_acf.reindex(DATASETS)
    print(pivot_acf.round(3).to_string())

    # ── chunks/doc pivot ─────────────────────────────────────────────────────
    print(f"\n  CHUNKS/DOC PIVOT")
    pivot_cpd = df.pivot_table(index="dataset", columns="k", values="chunks_per_doc")
    pivot_cpd = pivot_cpd.reindex(DATASETS)
    print(pivot_cpd.round(2).to_string())

    # ── pct_gated pivot ──────────────────────────────────────────────────────
    print(f"\n  PCT GATED (n_sentences < {MIN_SENTENCES})")
    pivot_g = df.pivot_table(index="dataset", columns="k", values="pct_gated")
    pivot_g = pivot_g.reindex(DATASETS)
    print(pivot_g.round(1).to_string())

    # ── Best k per dataset ────────────────────────────────────────────────────
    print(f"\n  BEST k PER DATASET")
    print(f"  {'dataset':<12} {'k':>5} {'NDCG@10':>8} {'MRR@10':>8} "
          f"{'Recall@10':>10} {'c/doc':>6} {'ACF':>6} "
          f"{'vs_prim':>8} {'vs_guards':>10} {'vs_p4best':>10}")
    print("  " + "─"*96)
    for dataset in DATASETS:
        sub  = df[df["dataset"] == dataset]
        best = sub.loc[sub["NDCG@10"].idxmax()]
        dp   = best["NDCG@10"] - BASELINES[dataset]["primitive"]
        dg   = best["NDCG@10"] - BASELINES[dataset]["guards"]
        d4   = best["NDCG@10"] - PHASE4_BEST[dataset]
        print(f"  {dataset:<12} {best['k']:>5.2f} "
              f"{best['NDCG@10']:>8.4f} {best['MRR@10']:>8.4f} "
              f"{best['Recall@10']:>10.4f} {best['chunks_per_doc']:>6.2f} "
              f"{best['mean_acf_factor']:>6.3f} "
              f"{dp:>+8.4f} {dg:>+10.4f} {d4:>+10.4f}")

    # ── Universal k analysis ──────────────────────────────────────────────────
    print(f"\n  UNIVERSAL k — does one k beat primitive on ALL 4 datasets?")
    print(f"  {'k':>5}  " +
          "  ".join(f"{d:>12}" for d in DATASETS) +
          f"  {'all 4?':>7}  {'beats_guards':>13}")
    print("  " + "─"*90)
    for k in K_LIST:
        sub  = df[df["k"] == k]
        vals = {r["dataset"]: r["NDCG@10"] for _, r in sub.iterrows()}
        all_prim = all(vals.get(d, 0) > BASELINES[d]["primitive"] for d in DATASETS)
        n_guards = sum(vals.get(d, 0) > BASELINES[d]["guards"]    for d in DATASETS)
        row = f"  {k:>5.2f}  "
        for d in DATASETS:
            v  = vals.get(d, 0)
            p  = BASELINES[d]["primitive"]
            g  = BASELINES[d]["guards"]
            mk = "★" if v > g else ("✓" if v > p else "✗")
            row += f"  {v:.4f}{mk} "
        row += f"  {'YES' if all_prim else 'NO':>7}  {n_guards}/4 beat guards"
        print(row)

    # ── Full comparison table ─────────────────────────────────────────────────
    print(f"\n\n{'='*82}")
    print("  FULL COMPARISON: all phases")
    print(f"{'='*82}")
    print(f"  {'system':<42} " +
          "  ".join(f"{d:>10}" for d in DATASETS))
    print("  " + "─"*82)

    for sys_name, key in [("primitive", "primitive"), ("guards (min=400)", "guards")]:
        row = f"  {sys_name:<42} "
        row += "  ".join(f"{BASELINES[d][key]:>10.4f}" for d in DATASETS)
        print(row)

    print("  " + "·"*82)
    row = f"  {'phase3 z-score k=2.0 ε=0.04':<42} "
    row += "  ".join(f"{PHASE3_K2[d]:>10.4f}" for d in DATASETS)
    print(row)

    row = f"  {'phase4 z-score k=2.5 ε=0.04 (best univ)':<42} "
    row += "  ".join(f"{PHASE4_BEST[d]:>10.4f}" for d in DATASETS)
    print(row)

    print("  " + "·"*82)
    for k in K_LIST:
        sub  = df[df["k"] == k]
        name = f"phase5 laplacian k={k:.2f}"
        row  = f"  {name:<42} "
        for d in DATASETS:
            r = sub[sub["dataset"] == d]
            if r.empty:
                row += f"  {'—':>10}"
                continue
            v  = r.iloc[0]["NDCG@10"]
            g  = BASELINES[d]["guards"]
            p  = BASELINES[d]["primitive"]
            p4 = PHASE4_BEST[d]
            mk = "★" if v > g else ("▲" if v > p else "·")
            row += f"  {v:.4f}{mk}"
        print(row)

    print(f"\n  ★ beats guards  ▲ beats primitive  · below primitive")

    # ── Verdict ───────────────────────────────────────────────────────────────
    print(f"\n  PHASE 5 VERDICT vs PHASE 4")
    print("  " + "─"*65)
    for k in K_LIST:
        sub    = df[df["k"] == k]
        n_p    = sum(sub[sub["dataset"]==d].iloc[0]["NDCG@10"] >
                     BASELINES[d]["primitive"]
                     for d in DATASETS if not sub[sub["dataset"]==d].empty)
        n_g    = sum(sub[sub["dataset"]==d].iloc[0]["NDCG@10"] >
                     BASELINES[d]["guards"]
                     for d in DATASETS if not sub[sub["dataset"]==d].empty)
        n_p4   = sum(sub[sub["dataset"]==d].iloc[0]["NDCG@10"] >
                     PHASE4_BEST[d]
                     for d in DATASETS if not sub[sub["dataset"]==d].empty)
        print(f"  k={k:.2f}: beats_primitive={n_p}/4  "
              f"beats_guards={n_g}/4  "
              f"beats_phase4={n_p4}/4")

    total_mins = (time.time() - t_start) / 60
    print(f"\n  Total runtime: {total_mins:.1f} min")
    print(f"  Results: {OUTPUT_CSV}")
    print(f"  Log:     {OUTPUT_DIR}/phase5.log\n")