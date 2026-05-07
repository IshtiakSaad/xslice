import os, re, time, zipfile, requests, logging
import torch
import numpy as np
import pandas as pd
import faiss
import nltk
from tqdm.auto import tqdm
from typing import List, Dict, Tuple

from sentence_transformers import SentenceTransformer
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval

# ── Config ────────────────────────────────────────────────────────────────────
DATASETS   = ["trec-covid"]
MODEL_NAME = "BAAI/bge-base-en-v1.5"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "/kaggle/working/zscore_prominence"
os.makedirs(OUTPUT_DIR, exist_ok=True)

K_LIST  = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
EPSILON = 0.04   # stability gate — below this doc_std → return whole doc

# Reference results for comparison
PHASE1 = {
    "scifact":  {"primitive": 0.7044, "guards": 0.7507},
    "nfcorpus": {"primitive": 0.3675, "guards": 0.3656},
    "fiqa":     {"primitive": 0.2929, "guards": 0.3746},
    "arguana":  {"primitive": 0.4927, "guards": 0.5708},
}
PHASE2_BEST = {  # alpha=0.05 universal result
    "scifact":  0.7320,
    "nfcorpus": 0.3680,
    "fiqa":     0.3587,
    "arguana":  0.5761,
}

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(f"{OUTPUT_DIR}/zscore_prominence.log"),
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

# ── Signal extraction ─────────────────────────────────────────────────────────
def get_signal(text: str,
               model: SentenceTransformer) -> Tuple[List[str], np.ndarray]:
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

# ── Core: z-score normalized bilateral prominence ─────────────────────────────
def chunk_zscore_prominence(sentences: List[str],
                             X: np.ndarray,
                             k: float,
                             epsilon: float = EPSILON) -> List[str]:
    """
    Z-score normalized bilateral prominence segmentation.

    Step 1 — Stability gate:
        doc_std = std(X)
        if doc_std < epsilon: return [whole_document]
        These are Type A docs — flat signal, no structure to extract.
        Z-scoring would amplify noise on these docs.

    Step 2 — Z-score slopes:
        left_z[i]  = (X[i-1] - X[i]) / doc_std
        right_z[i] = (X[i+1] - X[i]) / doc_std

    Step 3 — Split condition:
        split at i if left_z[i] > k AND right_z[i] > k

    k is now in standard deviation units — comparable across all
    datasets regardless of baseline similarity or volatility.
    """
    doc_std = float(X.std())

    # stability gate — Type A detection
    if doc_std < epsilon:
        return [" ".join(sentences)]

    n = len(X)
    split_at = set()

    for i in range(1, n - 1):
        left_z  = (X[i - 1] - X[i]) / doc_std
        right_z = (X[i + 1] - X[i]) / doc_std
        if left_z > k and right_z > k:
            split_at.add(i)

    # build chunks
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

# ── Eval harness ──────────────────────────────────────────────────────────────
def run(corpus, queries, qrels, model,
        dataset: str, k: float,
        run_idx: int, run_total: int) -> dict:

    print(f"\n  [{run_idx}/{run_total}] {dataset} | k={k:.2f}")
    print(f"  {'─'*60}")
    t0 = time.time()

    all_chunks, chunk_to_doc = [], []
    doc_stds    = []
    n_gated     = 0   # docs returned whole due to stability gate

    for doc_id, doc in tqdm(corpus.items(), desc="  chunking",
                            leave=False, unit="doc", ncols=80):
        text = f"{doc.get('title', '')} {doc.get('text', '')}"
        sentences, X = get_signal(text, model)

        if X is None:
            all_chunks.append(clean(text))
            chunk_to_doc.append(doc_id)
            doc_stds.append(0.0)
            n_gated += 1
            continue

        doc_std = float(X.std())
        doc_stds.append(doc_std)

        if doc_std < EPSILON:
            n_gated += 1

        chunks = chunk_zscore_prominence(sentences, X, k)
        for c in chunks:
            all_chunks.append(c)
            chunk_to_doc.append(doc_id)

    t_chunk = time.time() - t0
    lengths = [len(c) for c in all_chunks]
    stats   = {
        "n_chunks":        len(all_chunks),
        "chunks_per_doc":  len(all_chunks) / len(corpus),
        "avg_len":         float(np.mean(lengths)),
        "median_len":      float(np.median(lengths)),
        "p10_len":         float(np.percentile(lengths, 10)),
        "p90_len":         float(np.percentile(lengths, 90)),
        "spread":          float(np.percentile(lengths, 90) -
                                 np.percentile(lengths, 10)),
        "pct_under_100":   100 * sum(l < 100 for l in lengths) / len(lengths),
        "pct_over_2000":   100 * sum(l > 2000 for l in lengths) / len(lengths),
        "avg_doc_std":     float(np.mean(doc_stds)),
        "pct_gated":       100 * n_gated / len(corpus),
        "n_gated":         n_gated,
    }
    print(f"  ✓ chunked  {len(all_chunks):,} chunks  "
          f"({stats['chunks_per_doc']:.2f}/doc, "
          f"avg {stats['avg_len']:.0f} chars, "
          f"p10={stats['p10_len']:.0f} p90={stats['p90_len']:.0f}, "
          f"gated={stats['pct_gated']:.1f}%)  "
          f"[{t_chunk:.1f}s]  {gpu_mem_str()}")

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Embed chunks
    t1   = time.time()
    embs = model.encode(all_chunks, batch_size=64, show_progress_bar=True,
                        normalize_embeddings=True, convert_to_numpy=True)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs.astype("float32"))
    t_embed = time.time() - t1
    print(f"  ✓ embedded {len(all_chunks):,} chunks  "
          f"[{t_embed:.1f}s]  {gpu_mem_str()}")

    # Embed queries + search
    t2     = time.time()
    q_ids  = list(queries.keys())
    q_embs = model.encode([queries[q] for q in q_ids], batch_size=64,
                          show_progress_bar=True, normalize_embeddings=True,
                          convert_to_numpy=True)
    D, I   = index.search(q_embs.astype("float32"), 1000)
    t_search = time.time() - t2
    print(f"  ✓ searched {len(q_ids):,} queries  "
          f"[{t_search:.1f}s]  {gpu_mem_str()}")

    # Dedup → doc level
    results: Dict[str, Dict[str, float]] = {}
    for qi, q_id in enumerate(q_ids):
        doc_scores: Dict[str, float] = {}
        for rank, idx in enumerate(I[qi]):
            if idx < 0:
                continue
            did   = chunk_to_doc[idx]
            score = float(D[qi][rank])
            if did not in doc_scores or score > doc_scores[did]:
                doc_scores[did] = score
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

    # comparison markers
    p1_prim   = PHASE1[dataset]["primitive"]
    p1_guards = PHASE1[dataset]["guards"]
    p2_best   = PHASE2_BEST[dataset]
    bp = "✓" if ndcg10 > p1_prim   else "✗"
    bg = "✓" if ndcg10 > p1_guards else "✗"
    b2 = "✓" if ndcg10 > p2_best   else "✗"

    print(f"  ✓ NDCG@10={ndcg10:.4f}  MRR@10={mrr10:.4f}  "
          f"Recall@10={rec10:.4f}  "
          f"[>prim={bp} >guards={bg} >phase2={b2}]  "
          f"[{total_time:.1f}s]")

    return {
        "dataset":         dataset,
        "k":               k,
        "NDCG@10":         ndcg10,
        "MRR@10":          mrr10,
        "Recall@10":       rec10,
        "NDCG@1":          ndcg.get("NDCG@1", 0.0),
        "NDCG@5":          ndcg.get("NDCG@5", 0.0),
        "NDCG@100":        ndcg.get("NDCG@100", 0.0),
        "Recall@100":      recall.get("Recall@100", 0.0),
        "MAP@100":         _map.get("MAP@100", 0.0),
        "beats_primitive": ndcg10 > p1_prim,
        "beats_guards":    ndcg10 > p1_guards,
        "beats_phase2":    ndcg10 > p2_best,
        "time_sec":        total_time,
        **stats,
    }

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*70)
    print("  XSlice PHASE 3 — Z-SCORE NORMALIZED BILATERAL PROMINENCE")
    print(f"  split if left_z > k AND right_z > k")
    print(f"  where z = slope / doc_std")
    print(f"  stability gate: doc_std < {EPSILON} → whole document")
    print(f"  k in {K_LIST}")
    print(f"  datasets: {DATASETS}")
    print(f"  total runs: {len(K_LIST) * len(DATASETS)}")
    print()
    print("  Phase 1 baselines:")
    print(f"  {'dataset':<12} {'primitive':>10} {'guards':>9}")
    print("  " + "-"*35)
    for d, b in PHASE1.items():
        print(f"  {d:<12} {b['primitive']:>10.4f} {b['guards']:>9.4f}")
    print()
    print("  Phase 2 best (alpha=0.05, universal):")
    for d, v in PHASE2_BEST.items():
        print(f"  {d:<12} {v:.4f}")
    print("="*70 + "\n")

    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    if DEVICE == "cuda":
        model = model.half()
        logger.info(f"GPU: {torch.cuda.get_device_name(0)} | "
                    f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB")

    rows      = []
    run_idx   = 0
    run_total = len(DATASETS) * len(K_LIST)
    t_start   = time.time()

    for dataset in DATASETS:
        print(f"\n{'='*70}")
        print(f"  DATASET: {dataset.upper()}")
        print(f"{'='*70}")

        data_path = download_dataset(dataset)
        corpus, queries, qrels = GenericDataLoader(data_path).load(split="test")
        logger.info(f"{dataset}: {len(corpus):,} docs | "
                    f"{len(queries):,} queries")

        for k in K_LIST:
            run_idx += 1
            row = run(corpus, queries, qrels, model,
                      dataset, k, run_idx, run_total)
            rows.append(row)

        # flush after each dataset
        pd.DataFrame(rows).to_csv(
            f"{OUTPUT_DIR}/zscore_prominence_results.csv", index=False)
        print(f"\n  {dataset} done — flushed to CSV")

        # per-dataset mini-summary
        ds_rows = [r for r in rows if r["dataset"] == dataset]
        best    = max(ds_rows, key=lambda r: r["NDCG@10"])
        print(f"  Best: k={best['k']:.2f}  "
              f"NDCG@10={best['NDCG@10']:.4f}  "
              f"c/doc={best['chunks_per_doc']:.2f}  "
              f"beats_guards={best['beats_guards']}  "
              f"beats_phase2={best['beats_phase2']}")

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTPUT_DIR}/zscore_prominence_results.csv", index=False)

    # ── NDCG@10 pivot ─────────────────────────────────────────────────────────
    print("\n\n" + "="*75)
    print("  NDCG@10 PIVOT  (dataset x k)")
    print("="*75)
    pivot = df.pivot_table(index="dataset", columns="k", values="NDCG@10")
    pivot = pivot.reindex(DATASETS)
    print(pivot.round(4).to_string())

    # ── c/doc pivot ───────────────────────────────────────────────────────────
    print(f"\n  CHUNKS/DOC PIVOT  (dataset x k)")
    pivot_cpd = df.pivot_table(index="dataset", columns="k",
                               values="chunks_per_doc")
    pivot_cpd = pivot_cpd.reindex(DATASETS)
    print(pivot_cpd.round(2).to_string())

    # ── p10 pivot ─────────────────────────────────────────────────────────────
    print(f"\n  P10 CHUNK LENGTH PIVOT  (noise elimination)")
    pivot_p10 = df.pivot_table(index="dataset", columns="k", values="p10_len")
    pivot_p10 = pivot_p10.reindex(DATASETS)
    print(pivot_p10.round(0).to_string())
    print(f"  (primitive p10: scifact=86  nfcorpus=71  fiqa=36  arguana=45)")

    # ── gated pct pivot ───────────────────────────────────────────────────────
    print(f"\n  PCT DOCS GATED (doc_std < {EPSILON} → whole doc)")
    pivot_gate = df.pivot_table(index="dataset", columns="k",
                                values="pct_gated")
    pivot_gate = pivot_gate.reindex(DATASETS)
    print(pivot_gate.round(1).to_string())

    # ── Best k per dataset ────────────────────────────────────────────────────
    print(f"\n  BEST k PER DATASET")
    print(f"  {'dataset':<12} {'k':>5} {'NDCG@10':>8} {'MRR@10':>8} "
          f"{'Recall@10':>10} {'c/doc':>6} {'p10':>5} "
          f"{'vs prim':>8} {'vs guards':>10} {'vs phase2':>10}")
    print("  " + "-"*92)
    for dataset in DATASETS:
        sub  = df[df["dataset"] == dataset]
        best = sub.loc[sub["NDCG@10"].idxmax()]
        dp   = best["NDCG@10"] - PHASE1[dataset]["primitive"]
        dg   = best["NDCG@10"] - PHASE1[dataset]["guards"]
        d2   = best["NDCG@10"] - PHASE2_BEST[dataset]
        print(f"  {dataset:<12} {best['k']:>5.2f} "
              f"{best['NDCG@10']:>8.4f} {best['MRR@10']:>8.4f} "
              f"{best['Recall@10']:>10.4f} {best['chunks_per_doc']:>6.2f} "
              f"{best['p10_len']:>5.0f} "
              f"{dp:>+8.4f} {dg:>+10.4f} {d2:>+10.4f}")

    # ── Universal k analysis ──────────────────────────────────────────────────
    print(f"\n  UNIVERSAL k — beats primitive on ALL 4 datasets?")
    print(f"  {'k':>5}  " +
          "  ".join(f"{d:>12}" for d in DATASETS) +
          f"  {'all 4?':>7}  {'beats guards':>13}")
    print("  " + "-"*88)
    for k in K_LIST:
        sub  = df[df["k"] == k]
        vals = {r["dataset"]: r["NDCG@10"] for _, r in sub.iterrows()}
        all_prim   = all(vals.get(d, 0) > PHASE1[d]["primitive"]
                         for d in DATASETS)
        n_guards   = sum(vals.get(d, 0) > PHASE1[d]["guards"]
                         for d in DATASETS)
        row = f"  {k:>5.2f}  "
        for d in DATASETS:
            v  = vals.get(d, 0)
            p  = PHASE1[d]["primitive"]
            g  = PHASE1[d]["guards"]
            mk = "★" if v > g else ("✓" if v > p else "✗")
            row += f"  {v:.4f}{mk} "
        row += f"  {'YES' if all_prim else 'NO':>7}  {n_guards}/4 beat guards"
        print(row)

    # ── Three-phase comparison ─────────────────────────────────────────────────
    print(f"\n\n{'='*82}")
    print("  THREE-PHASE COMPARISON")
    print(f"{'='*82}")
    print(f"  {'system':<42} " +
          "  ".join(f"{d:>10}" for d in DATASETS))
    print("  " + "-"*82)

    # baselines
    for sys_name, key in [("primitive only", "primitive"),
                           ("primitive+guards (min=400)", "guards")]:
        row = f"  {sys_name:<42} "
        row += "  ".join(f"{PHASE1[d][key]:>10.4f}" for d in DATASETS)
        print(row)

    print("  " + "·"*82)

    # phase 2 best
    row = f"  {'phase2: adapt.prominence alpha=0.05':<42} "
    row += "  ".join(f"{PHASE2_BEST[d]:>10.4f}" for d in DATASETS)
    print(row)

    print("  " + "·"*82)

    # phase 3 rows
    for k in K_LIST:
        sub  = df[df["k"] == k]
        name = f"phase3: z-score prominence k={k:.2f}"
        row  = f"  {name:<42} "
        for d in DATASETS:
            r = sub[sub["dataset"] == d]
            if r.empty:
                row += f"  {'—':>10}"
                continue
            v  = r.iloc[0]["NDCG@10"]
            p  = PHASE1[d]["primitive"]
            g  = PHASE1[d]["guards"]
            p2 = PHASE2_BEST[d]
            mk = "★" if v > g else ("▲" if v > p else "·")
            row += f"  {v:.4f}{mk}"
        print(row)

    print(f"\n  ★ beats guards  ▲ beats primitive  · below primitive")

    # ── Framing 1 verdict ─────────────────────────────────────────────────────
    print(f"\n  FRAMING 1 VERDICT — Z-SCORE vs PHASE 2")
    print("  " + "-"*65)
    for k in K_LIST:
        sub   = df[df["k"] == k]
        n_p   = sum(
            sub[sub["dataset"]==d].iloc[0]["NDCG@10"] >
            PHASE1[d]["primitive"]
            for d in DATASETS
            if not sub[sub["dataset"]==d].empty
        )
        n_g   = sum(
            sub[sub["dataset"]==d].iloc[0]["NDCG@10"] >
            PHASE1[d]["guards"]
            for d in DATASETS
            if not sub[sub["dataset"]==d].empty
        )
        n_p2  = sum(
            sub[sub["dataset"]==d].iloc[0]["NDCG@10"] >
            PHASE2_BEST[d]
            for d in DATASETS
            if not sub[sub["dataset"]==d].empty
        )
        print(f"  k={k:.2f}: beats primitive {n_p}/4  "
              f"beats guards {n_g}/4  "
              f"beats phase2 {n_p2}/4")

    total_mins = (time.time() - t_start) / 60
    print(f"\n  Total runtime: {total_mins:.1f} min")
    print(f"  Results: {OUTPUT_DIR}/zscore_prominence_results.csv")
    print(f"  Log:     {OUTPUT_DIR}/zscore_prominence.log\n")