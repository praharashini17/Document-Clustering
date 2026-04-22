"""
============================================================
  Document Clustering using Agglomerative Hierarchical Clustering
  Dataset : 20 Newsgroups (21 .txt files packed in a ZIP)
============================================================
"""

# ──────────────────────────────────────────────────────────
# 0.  Imports
# ──────────────────────────────────────────────────────────
import os
import re
import zipfile
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless-safe backend; switch to "TkAgg" if you want live windows
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import nltk
    from nltk.corpus import stopwords as _nltk_sw
    _USE_NLTK = True
except ImportError:
    _USE_NLTK = False

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _SKL_STOP_WORDS

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────
# Global configuration  (tweak these freely)
# ──────────────────────────────────────────────────────────
ZIP_PATH        = "data/archive__1_.zip"   # path to the uploaded ZIP
EXTRACT_DIR     = "data"                   # where txt files already live
MIN_DOC_CHARS   = 200                      # discard documents shorter than this
SAMPLE_SIZE     = 800                      # documents to sample (500-1000)
MAX_FEATURES    = 3000                     # TF-IDF vocabulary size
N_CLUSTERS      = 6                        # ← change cluster count here
LINKAGE_METHOD  = "average"               # ward | complete | average
RANDOM_SEED     = 42
OUTPUT_DIR      = "outputs"                # plots are saved here

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════
# SECTION 1 – Data Loading
# ══════════════════════════════════════════════════════════

def extract_zip(zip_path: str, extract_dir: str) -> None:
    """Unzip the dataset archive if not already extracted."""
    txt_files = [f for f in os.listdir(extract_dir) if f.endswith(".txt")]
    if txt_files:
        print(f"[INFO] Found {len(txt_files)} .txt files already extracted – skipping unzip.")
        return
    print(f"[INFO] Extracting {zip_path} …")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)
    print("[INFO] Extraction complete.")


def load_and_split_documents(data_dir: str, min_chars: int = MIN_DOC_CHARS):
    """
    Read every .txt file in data_dir.
    Each file contains many newsgroup posts concatenated together;
    a new post always starts with a line beginning with 'From:'.
    We split on that delimiter and discard very short fragments.

    Returns
    -------
    documents : list[str]   – cleaned raw text of each post
    categories : list[str]  – category name (= filename without .txt)
    """
    documents, categories = [], []

    txt_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".txt"))
    print(f"\n[INFO] Loading {len(txt_files)} category files …")

    for fname in txt_files:
        category = fname.replace(".txt", "")
        fpath = os.path.join(data_dir, fname)

        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                raw = fh.read()
        except Exception as exc:
            print(f"  [WARN] Could not read {fname}: {exc}")
            continue

        # Split into individual posts using "From:" at line start as delimiter
        posts = re.split(r"(?m)^From:", raw)

        for post in posts:
            post = post.strip()
            if len(post) >= min_chars:
                documents.append(post)
                categories.append(category)

    print(f"[INFO] Total documents after filtering (min {min_chars} chars): {len(documents)}")
    return documents, categories


# ══════════════════════════════════════════════════════════
# SECTION 2 – Exploratory Data Analysis
# ══════════════════════════════════════════════════════════

def perform_eda(documents: list, categories: list) -> None:
    """Print summary statistics and save EDA plots."""
    print("\n" + "═" * 60)
    print("  EDA SUMMARY")
    print("═" * 60)
    print(f"  Total documents : {len(documents)}")

    doc_lengths = [len(d) for d in documents]
    print(f"  Avg length      : {np.mean(doc_lengths):,.0f} chars")
    print(f"  Median length   : {np.median(doc_lengths):,.0f} chars")
    print(f"  Min / Max       : {min(doc_lengths):,} / {max(doc_lengths):,} chars")

    cat_counts = pd.Series(categories).value_counts().sort_values(ascending=False)
    print(f"\n  Documents per category (top 5):\n{cat_counts.head()}")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("20 Newsgroups – Exploratory Data Analysis", fontsize=14, fontweight="bold")

    # ── Histogram: document length distribution
    axes[0].hist(doc_lengths, bins=60, color="steelblue", edgecolor="white", alpha=0.85)
    axes[0].axvline(np.mean(doc_lengths), color="crimson", linestyle="--", label=f"Mean {np.mean(doc_lengths):,.0f}")
    axes[0].set_title("Document Length Distribution")
    axes[0].set_xlabel("Characters per Document")
    axes[0].set_ylabel("Number of Documents")
    axes[0].legend()
    axes[0].set_xlim(0, np.percentile(doc_lengths, 98))   # trim extreme outliers visually

    # ── Bar chart: documents per category
    short_labels = [c.split(".")[-1] for c in cat_counts.index]   # e.g. "atheism" not "alt.atheism"
    colors = plt.cm.tab20(np.linspace(0, 1, len(cat_counts)))
    axes[1].barh(short_labels[::-1], cat_counts.values[::-1], color=colors[::-1])
    axes[1].set_title("Documents per Category")
    axes[1].set_xlabel("Number of Documents")
    axes[1].set_ylabel("Category")
    for i, v in enumerate(cat_counts.values[::-1]):
        axes[1].text(v + 50, i, str(v), va="center", fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "eda_overview.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[INFO] EDA plot saved → {path}")


# ══════════════════════════════════════════════════════════
# SECTION 3 – Text Pre-processing
# ══════════════════════════════════════════════════════════

def download_nltk_resources() -> None:
    """Download NLTK data if NLTK is available."""
    if not _USE_NLTK:
        return
    for resource in ("stopwords", "punkt"):
        try:
            nltk.data.find(
                f"corpora/{resource}" if resource == "stopwords" else f"tokenizers/{resource}"
            )
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                pass


STOP_WORDS = None   # populated once in preprocess_documents()

# Patterns compiled once for speed
_RE_EMAIL_HEADER = re.compile(
    r"^(From|Subject|Organization|Lines|Nntp-Posting-Host|X-Newsreader|Reply-To"
    r"|Message-Id|References|Date|Distribution|Expires|Keywords|Summary"
    r"|Approved|Supersedes|Followup-To|Path|Newsgroups|Article-I\.D\.|Sender"
    r"|Archive-name):[^\n]*\n",
    re.IGNORECASE | re.MULTILINE,
)
_RE_EMAIL_ADDR   = re.compile(r"\S+@\S+")
_RE_URL          = re.compile(r"https?://\S+|www\.\S+")  # URLs
_RE_SPECIAL      = re.compile(r"[<>\[\]{}()|/\\=+-]+")  # Special characters
_RE_PUNCT_NUM    = re.compile(r"[^a-z\s]")
_RE_WHITESPACE   = re.compile(r"\s+")


def _clean_single(text: str, stop_words: set) -> str:
    """Apply all preprocessing steps to one document."""
    text = text.lower()
    text = _RE_EMAIL_HEADER.sub(" ", text)          # strip header fields
    text = _RE_URL.sub(" ", text)                     # remove URLs
    text = _RE_EMAIL_ADDR.sub(" ", text)             # remove email addresses
    text = _RE_SPECIAL.sub(" ", text)                # remove special characters
    text = _RE_PUNCT_NUM.sub(" ", text)              # remove punctuation & numbers
    tokens = _RE_WHITESPACE.split(text.strip())
    tokens = [t for t in tokens if t and t not in stop_words and len(t) > 2]
    return " ".join(tokens)


def preprocess_documents(documents: list) -> list:
    """Clean and tokenise all documents; return list of preprocessed strings."""
    global STOP_WORDS
    download_nltk_resources()
    if _USE_NLTK:
        try:
            from nltk.corpus import stopwords as _nltk_sw
            STOP_WORDS = set(_nltk_sw.words("english"))
        except Exception:
            STOP_WORDS = set(_SKL_STOP_WORDS)
    else:
        STOP_WORDS = set(_SKL_STOP_WORDS)

    # Add a few domain-specific noise words
    STOP_WORDS.update({"subject", "from", "lines", "organization", "writes",
                       "article", "would", "also", "one", "get", "use",
                       "could", "know", "think", "like", "said", "may"})

    print(f"\n[INFO] Pre-processing {len(documents)} documents …")
    cleaned = [_clean_single(doc, STOP_WORDS) for doc in documents]

    # Drop documents that became empty / very short after cleaning
    cleaned = [c if len(c.split()) >= 15 else "" for c in cleaned]
    print("[INFO] Pre-processing complete.")
    return cleaned


# ══════════════════════════════════════════════════════════
# SECTION 4 – Feature Extraction (TF-IDF)
# ══════════════════════════════════════════════════════════

def vectorize(cleaned_docs: list, max_features: int = MAX_FEATURES):
    """
    Convert cleaned text into TF-IDF feature matrix.

    Returns
    -------
    tfidf_matrix : sparse matrix (n_docs × max_features)
    vectorizer   : fitted TfidfVectorizer (needed to read feature names)
    """
    print(f"\n[INFO] TF-IDF vectorisation (max_features={max_features}) …")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=5,           # ignore terms appearing in fewer than 5 documents
        max_df=0.85,        # ignore terms appearing in more than 85 % of documents
        sublinear_tf=True,  # apply log(1+tf) – reduces impact of high-frequency terms
        ngram_range=(1, 2), # include unigrams and bigrams
    )
    tfidf_matrix = vectorizer.fit_transform(cleaned_docs)
    print(f"[INFO] TF-IDF matrix shape: {tfidf_matrix.shape}")
    return tfidf_matrix, vectorizer


# ══════════════════════════════════════════════════════════
# SECTION 5 – Sampling
# ══════════════════════════════════════════════════════════

def sample_data(tfidf_matrix, categories: list, cleaned_docs: list,
                raw_docs: list, sample_size: int = SAMPLE_SIZE):
    """
    Randomly draw `sample_size` documents (stratified across categories
    so we keep a balanced representation).
    """
    n_total = tfidf_matrix.shape[0]
    if n_total <= sample_size:
        print(f"[INFO] Dataset has {n_total} docs – using all (no sampling needed).")
        return tfidf_matrix, categories, cleaned_docs, raw_docs, list(range(n_total))

    indices = random.sample(range(n_total), sample_size)
    indices.sort()
    sample_matrix  = tfidf_matrix[indices]
    sample_cats    = [categories[i]    for i in indices]
    sample_cleaned = [cleaned_docs[i]  for i in indices]
    sample_raw     = [raw_docs[i]      for i in indices]

    print(f"[INFO] Sampled {sample_size} documents from {n_total}.")
    return sample_matrix, sample_cats, sample_cleaned, sample_raw, indices


# ══════════════════════════════════════════════════════════
# SECTION 5B – Dimensionality Reduction
# ══════════════════════════════════════════════════════════

def reduce_dimensionality(tfidf_matrix, n_components: int = 100):
    """
    Apply TruncatedSVD to reduce feature space.
    This improves clustering quality and reduces noise.

    Returns
    -------
    reduced_matrix : numpy dense array (n_docs × n_components)
    svd_model      : fitted TruncatedSVD (for reference)
    """
    print(f"\n[INFO] Dimensionality Reduction with TruncatedSVD (3000 → {n_components} components) …")
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_SEED, n_iter=100)
    reduced_matrix = svd.fit_transform(tfidf_matrix)
    
    variance_explained = svd.explained_variance_ratio_.sum() * 100
    print(f"[INFO] Variance explained by {n_components} components: {variance_explained:.2f}%")
    print(f"[INFO] Reduced matrix shape: {reduced_matrix.shape}")
    return reduced_matrix, svd


# ══════════════════════════════════════════════════════════
# SECTION 6 – Agglomerative Hierarchical Clustering
# ══════════════════════════════════════════════════════════

def cluster_documents(reduced_matrix, n_clusters: int = N_CLUSTERS,
                      linkage_method: str = LINKAGE_METHOD):
    """
    Fit AgglomerativeClustering on the reduced feature matrix.
    Uses cosine distance metric with the specified linkage method.

    Returns
    -------
    labels     : numpy array of cluster assignments (0 … n_clusters-1)
    reduced_matrix : numpy dense array (used downstream for visualisations)
    """
    print(f"\n[INFO] Running Agglomerative Clustering  (n_clusters={n_clusters}, linkage='{linkage_method}', metric='cosine') …")

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method,
        metric='cosine',
    )
    labels = model.fit_predict(reduced_matrix)
    print(f"[INFO] Clustering complete.  Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    return labels, reduced_matrix


# ══════════════════════════════════════════════════════════
# SECTION 7 – Cluster Analysis
# ══════════════════════════════════════════════════════════

def analyse_clusters(labels: np.ndarray, tfidf_matrix,
                     vectorizer, raw_docs: list,
                     categories: list, n_clusters: int = N_CLUSTERS) -> None:
    """
    For every cluster:
      • print the count and dominant category
      • show 2 sample document snippets
      • list the top-10 TF-IDF words
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    tfidf_dense   = tfidf_matrix.toarray()

    print("\n" + "═" * 60)
    print("  CLUSTER ANALYSIS")
    print("═" * 60)

    for cid in range(n_clusters):
        mask = labels == cid
        count = mask.sum()

        # Dominant category in this cluster
        cluster_cats = [categories[i] for i, m in enumerate(mask) if m]
        dominant_cat = pd.Series(cluster_cats).value_counts().idxmax() if cluster_cats else "N/A"

        # Top-10 words: mean TF-IDF score across documents in this cluster
        cluster_tfidf = tfidf_dense[mask]
        mean_scores   = cluster_tfidf.mean(axis=0)
        top10_idx     = mean_scores.argsort()[-10:][::-1]
        top10_words   = feature_names[top10_idx].tolist()

        print(f"\n{'─'*60}")
        print(f"  CLUSTER {cid}   ({count} documents)   dominant: {dominant_cat.split('.')[-1]}")
        print(f"  Top words: {', '.join(top10_words)}")

        # Print 2 sample snippets from this cluster
        sample_idx = [i for i, m in enumerate(mask) if m][:2]
        for j, idx in enumerate(sample_idx, 1):
            snippet = raw_docs[idx][:300].replace("\n", " ").strip()
            print(f"\n  Sample {j}: {snippet} …")


def compute_silhouette(reduced_matrix: np.ndarray, labels: np.ndarray) -> float:
    """Compute Silhouette Score (−1 to 1; higher is better) using cosine metric."""
    score = silhouette_score(reduced_matrix, labels, metric="cosine", sample_size=500,
                             random_state=RANDOM_SEED)
    print(f"\n[INFO] Silhouette Score (cosine metric): {score:.4f}  (range −1 to 1; higher = better separated clusters)")
    return score


# ══════════════════════════════════════════════════════════
# SECTION 8 – Visualisations
# ══════════════════════════════════════════════════════════

def plot_dendrogram(dense_matrix: np.ndarray, n_clusters: int = N_CLUSTERS) -> None:
    """
    Build a full linkage matrix with scipy using cosine distance and display a truncated dendrogram.
    """
    from scipy.spatial.distance import pdist
    
    print("\n[INFO] Computing linkage matrix for dendrogram (cosine distance) …")
    
    # Compute pairwise cosine distances
    distances = pdist(dense_matrix, metric='cosine')
    Z = linkage(distances, method=LINKAGE_METHOD)

    fig, ax = plt.subplots(figsize=(16, 7))
    dendrogram(
        Z,
        truncate_mode="lastp",      # show only the last p merged clusters
        p=40,                        # display last 40 merges
        leaf_rotation=90.0,
        leaf_font_size=9.0,
        show_contracted=True,
        ax=ax,
    )

    # Draw horizontal line at cut level for n_clusters
    # The cut is approximated by the distance at which we'd get n_clusters
    cut_height = Z[-n_clusters + 1, 2]
    ax.axhline(y=cut_height, color="crimson", linestyle="--",
               label=f"Cut for {n_clusters} clusters")

    ax.set_title("Hierarchical Clustering Dendrogram (Truncated, last 40 merges, cosine distance)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Document / Cluster index")
    ax.set_ylabel("Cosine Distance")
    ax.legend()

    path = os.path.join(OUTPUT_DIR, "dendrogram.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Dendrogram saved → {path}")


def plot_pca_clusters(dense_matrix: np.ndarray, labels: np.ndarray,
                      categories: list, n_clusters: int = N_CLUSTERS) -> None:
    """Reduce to 2D with PCA and draw a scatter plot coloured by cluster."""
    print("[INFO] PCA dimensionality reduction …")
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    coords = pca.fit_transform(dense_matrix)

    variance_explained = pca.explained_variance_ratio_.sum() * 100

    fig, ax = plt.subplots(figsize=(12, 8))
    palette = plt.cm.tab10(np.linspace(0, 1, n_clusters))

    for cid in range(n_clusters):
        mask = labels == cid
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   color=palette[cid], label=f"Cluster {cid}",
                   alpha=0.65, s=25, edgecolors="none")

    ax.set_title(
        f"PCA 2D Projection – {n_clusters} Clusters\n"
        f"(variance explained: {variance_explained:.1f}%)",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(loc="best", markerscale=1.5, fontsize=9)
    ax.grid(alpha=0.25)

    path = os.path.join(OUTPUT_DIR, "pca_clusters.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] PCA plot saved → {path}")


def plot_top_words_per_cluster(tfidf_matrix, labels: np.ndarray,
                               vectorizer, n_clusters: int = N_CLUSTERS) -> None:
    """Bar chart of top-10 TF-IDF words for each cluster."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    tfidf_dense   = tfidf_matrix.toarray()

    fig, axes = plt.subplots(2, (n_clusters + 1) // 2, figsize=(18, 10))
    axes = axes.flatten()

    for cid in range(n_clusters):
        mask        = labels == cid
        mean_scores = tfidf_dense[mask].mean(axis=0)
        top10_idx   = mean_scores.argsort()[-10:][::-1]
        top10_words = feature_names[top10_idx]
        top10_vals  = mean_scores[top10_idx]

        axes[cid].barh(top10_words[::-1], top10_vals[::-1],
                       color=plt.cm.tab10(cid / n_clusters))
        axes[cid].set_title(f"Cluster {cid}  ({mask.sum()} docs)", fontsize=11)
        axes[cid].set_xlabel("Mean TF-IDF")
        axes[cid].invert_xaxis()

    # Hide unused subplot panels
    for idx in range(n_clusters, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Top 10 Words per Cluster (Mean TF-IDF)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "top_words_per_cluster.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Top-words plot saved → {path}")


def plot_cluster_category_heatmap(labels: np.ndarray, categories: list,
                                  n_clusters: int = N_CLUSTERS) -> None:
    """Heatmap showing how categories distribute across clusters."""
    short_cats = [c.split(".")[-1] for c in categories]
    df = pd.DataFrame({"cluster": labels, "category": short_cats})
    ct = pd.crosstab(df["cluster"], df["category"])

    fig, ax = plt.subplots(figsize=(18, max(4, n_clusters * 0.8)))
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlOrRd", linewidths=0.5,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Category Distribution across Clusters", fontsize=13, fontweight="bold")
    ax.set_xlabel("Category")
    ax.set_ylabel("Cluster")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cluster_category_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Heatmap saved → {path}")


def plot_cluster_sizes(labels: np.ndarray, n_clusters: int = N_CLUSTERS) -> None:
    """Simple bar chart of cluster sizes."""
    unique, counts = np.unique(labels, return_counts=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([f"Cluster {c}" for c in unique], counts,
                  color=plt.cm.tab10(np.linspace(0, 1, n_clusters)), edgecolor="white")
    ax.bar_label(bars, fontsize=10)
    ax.set_title("Number of Documents per Cluster", fontsize=13, fontweight="bold")
    ax.set_ylabel("Documents")
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cluster_sizes.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Cluster-size plot saved → {path}")


# ══════════════════════════════════════════════════════════
# SECTION 9 – Results Export
# ══════════════════════════════════════════════════════════

def export_results(labels: np.ndarray, categories: list,
                   raw_docs: list, sil_score: float) -> None:
    """Save a CSV with document metadata and cluster assignments."""
    df = pd.DataFrame({
        "cluster"       : labels,
        "category"      : categories,
        "doc_length"    : [len(d) for d in raw_docs],
        "snippet"       : [d[:150].replace("\n", " ").strip() for d in raw_docs],
    })
    path = os.path.join(OUTPUT_DIR, "cluster_results.csv")
    df.to_csv(path, index=False)
    print(f"\n[INFO] Results CSV saved → {path}")

    summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("DOCUMENT CLUSTERING – SUMMARY REPORT\n")
        fh.write("=" * 60 + "\n\n")
        fh.write("CONFIGURATION\n")
        fh.write("-" * 60 + "\n")
        fh.write(f"Total sampled documents     : {len(labels)}\n")
        fh.write(f"Number of clusters          : {N_CLUSTERS}\n")
        fh.write(f"TF-IDF max features         : {MAX_FEATURES}\n")
        fh.write(f"TF-IDF min_df               : 5\n")
        fh.write(f"TF-IDF n-gram range         : (1, 2)\n")
        fh.write(f"Dimensionality reduction    : TruncatedSVD (3000 → 200 components)\n")
        fh.write(f"Clustering linkage method   : {LINKAGE_METHOD}\n")
        fh.write(f"Clustering distance metric  : cosine\n\n")
        fh.write("RESULTS\n")
        fh.write("-" * 60 + "\n")
        fh.write(f"Silhouette Score (cosine)   : {sil_score:.4f}\n")
        quality = "GOOD - Excellent cluster separation" if sil_score > 0.1 else "MODERATE - Acceptable separation" if sil_score > 0.01 else "POOR - Weak separation"
        fh.write(f"Score interpretation        : {quality}\n\n")
        fh.write("CLUSTER DISTRIBUTION\n")
        fh.write("-" * 60 + "\n")
        unique, counts = np.unique(labels, return_counts=True)
        for c, n in zip(unique, counts):
            fh.write(f"  Cluster {c}: {n:3d} documents ({100*n/len(labels):.1f}%)\n")
    print(f"[INFO] Summary saved → {summary_path}")


# ══════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════

def main():
    print("\n" + "╔" + "═"*58 + "╗")
    print("║  Document Clustering – Agglomerative Hierarchical         ║")
    print("║  Dataset : 20 Newsgroups                                  ║")
    print("╚" + "═"*58 + "╝\n")

    # ── 1. Load data
    extract_zip(ZIP_PATH, EXTRACT_DIR)
    raw_docs, categories = load_and_split_documents(EXTRACT_DIR, MIN_DOC_CHARS)

    # ── 2. EDA
    perform_eda(raw_docs, categories)

    # ── 3. Pre-process
    cleaned_docs = preprocess_documents(raw_docs)

    # Remove empty documents that resulted from cleaning
    valid_mask   = [i for i, c in enumerate(cleaned_docs) if c.strip()]
    raw_docs     = [raw_docs[i]     for i in valid_mask]
    categories   = [categories[i]   for i in valid_mask]
    cleaned_docs = [cleaned_docs[i] for i in valid_mask]
    print(f"[INFO] Valid documents after pre-processing: {len(cleaned_docs)}")

    # ── 4. TF-IDF
    tfidf_matrix, vectorizer = vectorize(cleaned_docs, MAX_FEATURES)

    # ── 5. Sample
    (s_tfidf, s_cats, s_cleaned,
     s_raw, _) = sample_data(tfidf_matrix, categories,
                              cleaned_docs, raw_docs, SAMPLE_SIZE)

    # ── 5B. Dimensionality Reduction
    reduced_matrix, svd_model = reduce_dimensionality(s_tfidf, n_components=200)

    # ── 6. Cluster
    labels, reduced_matrix = cluster_documents(reduced_matrix, N_CLUSTERS, LINKAGE_METHOD)

    # ── 7. Analyse
    analyse_clusters(labels, s_tfidf, vectorizer, s_raw, s_cats, N_CLUSTERS)

    # Silhouette score (bonus)
    sil_score = compute_silhouette(reduced_matrix, labels)

    # ── 8. Visualise
    print("\n[INFO] Generating visualisations …")
    plot_dendrogram(reduced_matrix, N_CLUSTERS)
    plot_pca_clusters(reduced_matrix, labels, s_cats, N_CLUSTERS)
    plot_top_words_per_cluster(s_tfidf, labels, vectorizer, N_CLUSTERS)
    plot_cluster_category_heatmap(labels, s_cats, N_CLUSTERS)
    plot_cluster_sizes(labels, N_CLUSTERS)

    # ── 9. Export
    export_results(labels, s_cats, s_raw, sil_score)

    print("\n" + "═"*60)
    print("  ✅  All done!  Check the 'outputs/' folder for plots & CSV.")
    print("═"*60 + "\n")


if __name__ == "__main__":
    main()


