import os
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

# ── Path setup ──────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data")
OUTPUT_PATH = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HAC Document Clustering",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal custom CSS (mirrors the HTML palette) ────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #f8f7f4;
    color: #1a1a18;
  }

  /* metric cards */
  div[data-testid="metric-container"] {
    background: #eeecea;
    border-radius: 10px;
    padding: 14px 18px;
    border: 0.5px solid rgba(0,0,0,0.08);
  }
  div[data-testid="metric-container"] label {
    font-size: 10px !important;
    text-transform: uppercase;
    letter-spacing: .06em;
    color: #73726c !important;
  }
  div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 26px !important;
    font-weight: 500 !important;
    color: #1a1a18 !important;
  }

  /* sidebar */
  section[data-testid="stSidebar"] {
    background: #f0efec !important;
    border-right: 0.5px solid rgba(0,0,0,0.1);
  }
  section[data-testid="stSidebar"] .stSelectbox label,
  section[data-testid="stSidebar"] .stSlider label {
    font-size: 12px;
    color: #73726c;
  }

  /* panel wrappers */
  .panel {
    background: #fff;
    border: 0.5px solid rgba(0,0,0,0.1);
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 10px;
  }
  .ptitle {
    font-size: 10px;
    font-weight: 500;
    color: #73726c;
    text-transform: uppercase;
    letter-spacing: .06em;
    margin-bottom: 10px;
  }

  /* tag pills */
  .pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 500;
    margin: 3px 3px 3px 0;
  }

  /* hide Streamlit branding */
  #MainMenu, footer { visibility: hidden; }
  .block-container { padding-top: 1.2rem; padding-bottom: 1rem; }
  h1 { font-size: 20px !important; font-weight: 500 !important; }
</style>
""", unsafe_allow_html=True)

# ── Category colour map (same as HTML) ───────────────────────────────────────
CAT_COLORS = {
    0: {"fill": "#EEEDFE", "stroke": "#7F77DD", "text": "#3C3489"},
    1: {"fill": "#E1F5EE", "stroke": "#1D9E75", "text": "#085041"},
    2: {"fill": "#FAECE7", "stroke": "#D85A30", "text": "#712B13"},
    3: {"fill": "#E6F1FB", "stroke": "#378ADD", "text": "#0C447C"},
    4: {"fill": "#FBEAF0", "stroke": "#D4537E", "text": "#72243E"},
    5: {"fill": "#F1EFE8", "stroke": "#888780", "text": "#444441"},
    6: {"fill": "#FEF3EE", "stroke": "#E8894A", "text": "#7B3F12"},
    7: {"fill": "#EEF6FF", "stroke": "#5BA3F5", "text": "#1A4D8F"},
}

def get_color(cluster_id):
    return CAT_COLORS[cluster_id % len(CAT_COLORS)]

# ── Data loading ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_documents(data_path: str) -> tuple[list[str], list[str]]:
    texts, names = [], []
    if not os.path.isdir(data_path):
        return texts, names
    for fname in sorted(os.listdir(data_path)):
        if fname.lower().endswith(".txt"):
            fpath = os.path.join(data_path, fname)
            try:
                with open(fpath, encoding="utf-8", errors="ignore") as f:
                    content = f.read().strip()
                if content:
                    texts.append(content)
                    names.append(os.path.splitext(fname)[0])
            except Exception:
                pass
    return texts, names

# ── TF-IDF vectorisation ──────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def vectorize_texts(texts: tuple) -> np.ndarray:
    vec = TfidfVectorizer(
        max_features=500,
        stop_words="english",
        sublinear_tf=True,
        min_df=1,
    )
    return vec.fit_transform(texts).toarray(), vec

# ── Try importing from clustering.py, fall back to local implementations ──────
try:
    from clustering import preprocess, vectorize, cluster_docs  # type: ignore
    _ext = True
except ImportError:
    _ext = False

def safe_preprocess(texts):
    if _ext:
        try:
            return preprocess(texts)
        except Exception:
            pass
    return list(texts)

# ── HAC helpers ───────────────────────────────────────────────────────────────
LINKAGE_MAP = {"Ward": "ward", "Complete": "complete", "Average": "average", "Single": "single"}

def run_hac(X: np.ndarray, n_clusters: int, method: str):
    method_key = LINKAGE_MAP.get(method, "ward")
    if method_key == "ward":
        Z = linkage(X, method="ward")
    else:
        from sklearn.metrics.pairwise import cosine_distances
        dist_matrix = cosine_distances(X)
        condensed = squareform(dist_matrix, checks=False)
        Z = linkage(condensed, method=method_key)
    labels = fcluster(Z, t=n_clusters, criterion="maxclust") - 1
    return Z, labels

# ── Plotly dendrogram ──────────────────────────────────────────────────────────
def plot_dendrogram(Z, doc_names, labels):
    n = len(doc_names)
    label_colors = [get_color(labels[i])["stroke"] for i in range(n)]

    fig = go.Figure()

    # build dendrogram data via scipy
    from scipy.cluster.hierarchy import dendrogram as spd
    ddata = spd(Z, labels=doc_names, no_plot=True)

    # draw lines
    for xs, ys in zip(ddata["icoord"], ddata["dcoord"]):
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="lines",
            line=dict(color="#888780", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        ))

    # leaf dots
    leaf_order = ddata["leaves"]
    tick_vals  = ddata["ivl"]
    spacing    = 10
    for rank, orig_idx in enumerate(leaf_order):
        c = get_color(labels[orig_idx])
        x_pos = (rank + 1) * spacing - 5
        fig.add_trace(go.Scatter(
            x=[x_pos], y=[0],
            mode="markers+text",
            marker=dict(color=c["stroke"], size=8),
            text=[doc_names[orig_idx]],
            textposition="bottom center",
            textfont=dict(size=9, color="#73726c"),
            hovertemplate=f"<b>{doc_names[orig_idx]}</b><extra></extra>",
            showlegend=False,
        ))

    fig.update_layout(
        height=310,
        margin=dict(l=42, r=12, t=12, b=36),
        plot_bgcolor="#fff",
        paper_bgcolor="#fff",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(
            title="Linkage distance",
            titlefont=dict(size=10, color="#73726c"),
            gridcolor="rgba(0,0,0,0.06)",
            tickfont=dict(size=9, family="DM Mono"),
        ),
        hovermode="closest",
    )
    return fig

# ── PCA scatter ───────────────────────────────────────────────────────────────
def plot_pca(X, labels, doc_names):
    pca  = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(X)
    df   = pd.DataFrame({
        "PC1": proj[:, 0], "PC2": proj[:, 1],
        "Cluster": [f"Cluster {l+1}" for l in labels],
        "Doc": doc_names,
    })
    color_seq = [get_color(i)["stroke"] for i in range(max(labels) + 1)]
    fig = px.scatter(
        df, x="PC1", y="PC2",
        color="Cluster",
        text="Doc",
        color_discrete_sequence=color_seq,
        hover_data={"PC1": ":.3f", "PC2": ":.3f"},
    )
    fig.update_traces(marker=dict(size=10), textposition="top center", textfont_size=9)
    fig.update_layout(
        height=300,
        margin=dict(l=8, r=8, t=8, b=8),
        plot_bgcolor="#fff",
        paper_bgcolor="#fff",
        legend=dict(font=dict(size=10)),
        xaxis=dict(gridcolor="rgba(0,0,0,0.06)", zeroline=False),
        yaxis=dict(gridcolor="rgba(0,0,0,0.06)", zeroline=False),
    )
    return fig

# ── Cluster distribution bar ──────────────────────────────────────────────────
def plot_distribution(labels):
    unique, counts = np.unique(labels, return_counts=True)
    colors = [get_color(int(u))["stroke"] for u in unique]
    fig = go.Figure(go.Bar(
        x=[f"Cluster {u+1}" for u in unique],
        y=counts,
        marker_color=colors,
        text=counts,
        textposition="outside",
        textfont=dict(size=11),
    ))
    fig.update_layout(
        height=240,
        margin=dict(l=8, r=8, t=8, b=8),
        plot_bgcolor="#fff",
        paper_bgcolor="#fff",
        xaxis=dict(gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0.06)", tickformat="d"),
        showlegend=False,
    )
    return fig

# ── Top keywords per cluster ──────────────────────────────────────────────────
def top_keywords(texts, labels, vectorizer, n=8):
    result = {}
    for cl in np.unique(labels):
        idxs = [i for i, l in enumerate(labels) if l == cl]
        cluster_texts = [texts[i] for i in idxs]
        sub = TfidfVectorizer(
            vocabulary=vectorizer.vocabulary_,
            sublinear_tf=True,
        )
        try:
            mat = sub.fit_transform(cluster_texts).toarray()
            mean_tfidf = mat.mean(axis=0)
            top_idx    = mean_tfidf.argsort()[-n:][::-1]
            words = list(vectorizer.vocabulary_.keys())
            top_words = [words[i] for i in top_idx if mean_tfidf[i] > 0]
        except Exception:
            top_words = []
        result[int(cl)] = top_words
    return result

# ── CSV builder ───────────────────────────────────────────────────────────────
def build_csv(doc_names, labels):
    df = pd.DataFrame({
        "document": doc_names,
        "cluster":  [int(l) + 1 for l in labels],
    })
    return df

# ════════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ════════════════════════════════════════════════════════════════════════════════

st.markdown("## HAC Document Clustering")
st.markdown(
    '<p style="font-size:12px;color:#73726c;margin-top:-10px;margin-bottom:16px">'
    'Agglomerative Hierarchical Clustering · TF-IDF features · Interactive dashboard</p>',
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    linkage_method = st.selectbox("Linkage method", ["Ward", "Complete", "Average", "Single"])
    n_clusters     = st.slider("Number of clusters", min_value=2, max_value=12, value=4)
    sample_size    = st.slider("Sample size (docs)", min_value=5, max_value=200, value=12,
                               help="Uses first N documents from /data")
    st.markdown("---")
    run_btn = st.button("▶  Run Clustering", use_container_width=True, type="primary")
    st.markdown("---")
    st.markdown(
        '<p style="font-size:10px;color:#73726c">Place .txt files in the <code>data/</code> '
        'folder, then click Run Clustering.</p>',
        unsafe_allow_html=True,
    )

# ── Load data ─────────────────────────────────────────────────────────────────
all_texts, all_names = load_documents(DATA_PATH)

if not all_texts:
    st.error("⚠️  No .txt documents found in the `data/` folder. "
             "Please add text files and refresh.")
    st.stop()

texts = all_texts[:sample_size]
names = all_names[:sample_size]
texts = safe_preprocess(texts)

# ── Metrics row (pre-clustering) ──────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Documents",   len(texts))
m2.metric("Clusters",    n_clusters)
m3.metric("Linkage",     linkage_method)
m4.metric("Silhouette",  "—")

# ── Run clustering ────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("Vectorising and clustering …"):
        X, vectorizer = vectorize_texts(tuple(texts))
        Z, labels     = run_hac(X, n_clusters, linkage_method)

        sil = "N/A"
        if len(set(labels)) > 1:
            try:
                sil = f"{silhouette_score(X, labels):.3f}"
            except Exception:
                pass

        # update silhouette metric
        m4.metric("Silhouette", sil)

        # Save results
        df_results = build_csv(names, labels)
        csv_path   = os.path.join(OUTPUT_PATH, "cluster_results.csv")
        df_results.to_csv(csv_path, index=False)

    st.success("✅  Clustering complete! Results saved to `outputs/cluster_results.csv`")

    # ── Download button ──────────────────────────────────────────────────────
    csv_bytes = df_results.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇  Download cluster_results.csv",
        data=csv_bytes,
        file_name="cluster_results.csv",
        mime="text/csv",
    )

    st.markdown("---")

    # ── Dendrogram + Cluster assignments ────────────────────────────────────
    col_dend, col_right = st.columns([1.4, 0.6])

    with col_dend:
        st.markdown('<div class="panel"><div class="ptitle">Dendrogram — live agglomerative merge tree</div>',
                    unsafe_allow_html=True)
        fig_dend = plot_dendrogram(Z, names, labels)
        st.plotly_chart(fig_dend, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            '<p style="font-size:10px;color:#73726c">Each branch join = one merge step | '
            'Height = linkage distance</p></div>',
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown('<div class="panel"><div class="ptitle">Cluster assignments</div>',
                    unsafe_allow_html=True)
        for cl in sorted(np.unique(labels)):
            c    = get_color(int(cl))
            docs = [names[i] for i, l in enumerate(labels) if l == cl]
            pills = "".join(
                f'<span class="pill" style="background:{c["fill"]};color:{c["text"]};'
                f'border:0.5px solid {c["stroke"]}">{d}</span>'
                for d in docs
            )
            st.markdown(
                f'<div style="margin-bottom:8px">'
                f'<span style="font-size:11px;font-weight:500;color:{c["text"]}">Cluster {cl+1}</span><br>'
                f'{pills}</div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── PCA scatter + Distribution ────────────────────────────────────────────
    col_pca, col_bar = st.columns([1.2, 0.8])

    with col_pca:
        st.markdown('<div class="panel"><div class="ptitle">PCA cluster visualisation</div>',
                    unsafe_allow_html=True)
        fig_pca = plot_pca(X, labels, names)
        st.plotly_chart(fig_pca, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    with col_bar:
        st.markdown('<div class="panel"><div class="ptitle">Cluster distribution</div>',
                    unsafe_allow_html=True)
        fig_bar = plot_distribution(labels)
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Top keywords ──────────────────────────────────────────────────────────
    st.markdown('<div class="panel"><div class="ptitle">Top keywords per cluster</div>',
                unsafe_allow_html=True)
    kw = top_keywords(texts, labels, vectorizer, n=10)
    kw_cols = st.columns(min(n_clusters, 4))
    for idx, cl in enumerate(sorted(kw.keys())):
        c = get_color(int(cl))
        col = kw_cols[idx % len(kw_cols)]
        with col:
            words = kw[cl]
            pills = "".join(
                f'<span class="pill" style="background:{c["fill"]};color:{c["text"]};'
                f'border:0.5px solid {c["stroke"]}">{w}</span>'
                for w in words
            )
            st.markdown(
                f'<b style="font-size:12px;color:{c["text"]}">Cluster {cl+1}</b><br>{pills}',
                unsafe_allow_html=True,
            )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Raw results table ─────────────────────────────────────────────────────
    with st.expander("📋 View full results table"):
        st.dataframe(df_results, use_container_width=True)

else:
    # ── Idle state: show data preview ─────────────────────────────────────────
    st.info(f"📂  {len(texts)} document(s) loaded from `data/`. "
            "Adjust settings in the sidebar and click **Run Clustering**.")
    with st.expander("Preview loaded documents"):
        for name, text in zip(names, texts):
            st.markdown(f"**{name}**")
            st.caption(text[:300] + ("…" if len(text) > 300 else ""))