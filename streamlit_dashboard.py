"""
================================================================================
  Document Clustering Dashboard - Streamlit UI
  Modern, Interactive ML Dashboard with Dark/Light Mode
  
  Features:
  - Real-time clustering with parameter controls
  - Interactive visualizations (Plotly + Matplotlib)
  - Dark/Light mode toggle
  - Professional card-based layout
  - Download functionality
  - Cluster summary panels
================================================================================
"""

import os
import re
import random
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO

# Clustering imports
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist

try:
    import nltk
    from nltk.corpus import stopwords as _nltk_sw
    _USE_NLTK = True
except ImportError:
    _USE_NLTK = False

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION & CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

EXTRACT_DIR = "data"
MIN_DOC_CHARS = 200
MAX_FEATURES = 3000
RANDOM_SEED = 42
OUTPUT_DIR = "outputs"

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════════════════
# STREAMLIT PAGE CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Document Clustering Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ════════════════════════════════════════════════════════════════════════════
# THEME & STYLING (Dark/Light Mode)
# ════════════════════════════════════════════════════════════════════════════

def init_theme():
    """Initialize and store theme preference in session state."""
    if "theme" not in st.session_state:
        st.session_state.theme = "light"

def get_theme_colors():
    """Return color palette based on current theme."""
    if st.session_state.theme == "dark":
        return {
            "bg_primary": "#0E1117",
            "bg_secondary": "#1A1F2E",
            "bg_card": "#262D3D",
            "text_primary": "#FFFFFF",
            "text_secondary": "#B0B9C1",
            "border": "#3A3F47",
            "accent": "#00D9FF",
            "success": "#00C853",
            "warning": "#FF6B6B",
        }
    else:
        return {
            "bg_primary": "#FFFFFF",
            "bg_secondary": "#F8F9FA",
            "bg_card": "#FFFFFF",
            "text_primary": "#1F2937",
            "text_secondary": "#6B7280",
            "border": "#E5E7EB",
            "accent": "#0066CC",
            "success": "#10B981",
            "warning": "#F59E0B",
        }

def apply_custom_css():
    """Apply custom CSS for modern dashboard styling."""
    colors = get_theme_colors()
    theme_name = st.session_state.theme
    
    css = f"""
    <style>
    /* Base styling */
    [data-testid="stAppViewContainer"] {{
        background-color: {colors['bg_primary']};
    }}
    
    [data-testid="stSidebar"] {{
        background-color: {colors['bg_secondary']};
        border-right: 1px solid {colors['border']};
    }}
    
    /* Text colors */
    html, body, [class*="css"], [class*="st-"] {{
        color: {colors['text_primary']};
    }}
    
    /* Card styling */
    [data-testid="stMetricValue"] {{
        color: {colors['accent']};
        font-size: 2.5rem;
        font-weight: 700;
    }}
    
    [data-testid="stMetricLabel"] {{
        color: {colors['text_secondary']};
        font-size: 0.95rem;
    }}
    
    /* Button styling */
    .stButton > button {{
        background: linear-gradient(135deg, {colors['accent']} 0%, #0099FF 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(0, 102, 204, 0.3);
    }}
    
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 102, 204, 0.4);
    }}
    
    /* Select box styling */
    .stSelectbox, .stSlider {{
        color: {colors['text_primary']};
    }}
    
    /* Expander styling */
    .streamlit-expanderHeader {{
        background-color: {colors['bg_secondary']};
        border-radius: 8px;
        padding: 12px;
    }}
    
    /* Dataframe styling */
    [data-testid="stDataFrame"] {{
        border-radius: 8px;
        overflow: hidden;
    }}
    
    /* Container styling */
    [data-testid="stVerticalBlock"] > [style*="flex-direction"] > [data-testid="stVerticalBlock"] {{
        background-color: {colors['bg_card']};
        border-radius: 12px;
        padding: 20px;
        border: 1px solid {colors['border']};
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        margin: 8px 0;
    }}
    
    /* Sidebar section labels */
    .css-1aumxhk {{
        color: {colors['accent']};
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# DATA LOADING & PREPROCESSING FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_data():
    """Load and preprocess documents from data folder."""
    documents, categories = [], []
    
    txt_files = sorted(f for f in os.listdir(EXTRACT_DIR) if f.endswith(".txt"))
    
    for fname in txt_files:
        category = fname.replace(".txt", "")
        fpath = os.path.join(EXTRACT_DIR, fname)
        
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                raw = fh.read()
        except Exception:
            continue
        
        posts = re.split(r"(?m)^From:", raw)
        for post in posts:
            post = post.strip()
            if len(post) >= MIN_DOC_CHARS:
                documents.append(post)
                categories.append(category)
    
    return documents, categories

def get_stop_words():
    """Get comprehensive stopwords set."""
    if _USE_NLTK:
        try:
            return set(_nltk_sw.words("english"))
        except:
            pass
    
    stop_words = set(ENGLISH_STOP_WORDS)
    stop_words.update({"subject", "from", "lines", "organization", "writes",
                       "article", "would", "also", "one", "get", "use",
                       "could", "know", "think", "like", "said", "may"})
    return stop_words

def clean_documents(documents):
    """Clean and preprocess documents."""
    stop_words = get_stop_words()
    
    _RE_EMAIL_HEADER = re.compile(
        r"^(From|Subject|Organization|Lines|Nntp-Posting-Host|X-Newsreader|Reply-To"
        r"|Message-Id|References|Date|Distribution|Expires|Keywords|Summary"
        r"|Approved|Supersedes|Followup-To|Path|Newsgroups|Article-I\.D\.|Sender"
        r"|Archive-name):[^\n]*\n",
        re.IGNORECASE | re.MULTILINE,
    )
    _RE_EMAIL_ADDR = re.compile(r"\S+@\S+")
    _RE_URL = re.compile(r"https?://\S+|www\.\S+")
    _RE_SPECIAL = re.compile(r"[<>\[\]{}()|/\\=+-]+")
    _RE_PUNCT_NUM = re.compile(r"[^a-z\s]")
    _RE_WHITESPACE = re.compile(r"\s+")
    
    cleaned = []
    for doc in documents:
        text = doc.lower()
        text = _RE_EMAIL_HEADER.sub(" ", text)
        text = _RE_URL.sub(" ", text)
        text = _RE_EMAIL_ADDR.sub(" ", text)
        text = _RE_SPECIAL.sub(" ", text)
        text = _RE_PUNCT_NUM.sub(" ", text)
        tokens = _RE_WHITESPACE.split(text.strip())
        tokens = [t for t in tokens if t and t not in stop_words and len(t) > 2]
        cleaned.append(" ".join(tokens) if tokens else "")
    
    return cleaned

# ════════════════════════════════════════════════════════════════════════════
# CLUSTERING FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════

def run_clustering(documents, categories, n_clusters, linkage_method, sample_size):
    """Execute full clustering pipeline."""
    
    # Clean documents
    cleaned_docs = clean_documents(documents)
    valid_mask = [i for i, c in enumerate(cleaned_docs) if c.strip()]
    raw_docs = [documents[i] for i in valid_mask]
    categories = [categories[i] for i in valid_mask]
    cleaned_docs = [cleaned_docs[i] for i in valid_mask]
    
    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        min_df=5,
        max_df=0.85,
        sublinear_tf=True,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(cleaned_docs)
    
    # Sampling
    n_total = tfidf_matrix.shape[0]
    if n_total > sample_size:
        indices = random.sample(range(n_total), sample_size)
        indices.sort()
        tfidf_matrix = tfidf_matrix[indices]
        categories = [categories[i] for i in indices]
        cleaned_docs = [cleaned_docs[i] for i in indices]
        raw_docs = [raw_docs[i] for i in indices]
    
    # Dimensionality reduction
    svd = TruncatedSVD(n_components=100, random_state=RANDOM_SEED, n_iter=100)
    reduced_matrix = svd.fit_transform(tfidf_matrix)
    
    # Clustering
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method,
        metric='cosine',
    )
    labels = model.fit_predict(reduced_matrix)
    
    # Silhouette score
    sil_score = silhouette_score(reduced_matrix, labels, metric="cosine", 
                                 sample_size=min(500, len(labels)),
                                 random_state=RANDOM_SEED)
    
    return {
        "labels": labels,
        "reduced_matrix": reduced_matrix,
        "tfidf_matrix": tfidf_matrix,
        "vectorizer": vectorizer,
        "categories": categories,
        "raw_docs": raw_docs,
        "cleaned_docs": cleaned_docs,
        "sil_score": sil_score,
        "n_clusters": n_clusters,
    }

# ════════════════════════════════════════════════════════════════════════════
# VISUALIZATION FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════

def plot_dendrogram_plotly(matrix, n_clusters, linkage_method="average"):
    """Create interactive dendrogram using Plotly."""
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import pdist
    
    # Compute linkage
    distances = pdist(matrix, metric='cosine')
    Z = linkage(distances, method=linkage_method)
    
    # Create dendrogram dict
    dendro = dendrogram(Z, no_plot=True, truncate_mode='lastp', p=30)
    
    # Extract data
    leaves = dendro['leaves']
    
    # Create figure
    fig = go.Figure()
    
    # Add dendrogram traces
    icoord = np.array(dendro['icoord'])
    dcoord = np.array(dendro['dcoord'])
    
    for i in range(len(icoord)):
        fig.add_trace(go.Scatter(
            x=icoord[i],
            y=dcoord[i],
            mode='lines',
            line=dict(color='#0066CC', width=2),
            hoverinfo='none',
            showlegend=False,
        ))
    
    # Add cut line
    cut_height = Z[-(n_clusters - 1), 2] if n_clusters > 1 else 0
    fig.add_hline(y=cut_height, line_dash="dash", line_color="red",
                  annotation_text=f"Cut for {n_clusters} clusters")
    
    fig.update_layout(
        title="Hierarchical Clustering Dendrogram (Interactive)",
        xaxis_title="Document / Cluster Index",
        yaxis_title="Cosine Distance",
        hovermode='closest',
        height=500,
        template='plotly_white',
        margin=dict(l=50, r=50, t=50, b=50),
    )
    
    return fig

def plot_pca_scatter_plotly(matrix, labels, categories, n_clusters):
    """Create interactive PCA scatter plot using Plotly."""
    # PCA reduction
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    coords = pca.fit_transform(matrix)
    variance = pca.explained_variance_ratio_.sum() * 100
    
    # Create dataframe
    df = pd.DataFrame({
        'PC1': coords[:, 0],
        'PC2': coords[:, 1],
        'Cluster': [f'Cluster {c}' for c in labels],
        'Category': categories,
    })
    
    # Color palette
    colors = px.colors.qualitative.Plotly
    
    fig = px.scatter(
        df,
        x='PC1',
        y='PC2',
        color='Cluster',
        hover_data={'Category': True, 'PC1': ':.3f', 'PC2': ':.3f'},
        title=f"PCA 2D Projection ({variance:.1f}% variance explained)",
        color_discrete_sequence=colors,
    )
    
    fig.update_traces(marker=dict(size=8, opacity=0.7))
    fig.update_layout(
        height=500,
        hovermode='closest',
        template='plotly_white',
        margin=dict(l=50, r=50, t=50, b=50),
    )
    
    return fig

def plot_cluster_distribution(labels, n_clusters):
    """Create interactive cluster size bar chart."""
    unique, counts = np.unique(labels, return_counts=True)
    df = pd.DataFrame({
        'Cluster': [f'C{i}' for i in unique],
        'Documents': counts,
        'Percentage': (counts / len(labels) * 100).round(1),
    })
    
    fig = px.bar(
        df,
        x='Cluster',
        y='Documents',
        hover_data={'Percentage': True},
        title="Documents per Cluster",
        color='Documents',
        color_continuous_scale='Blues',
    )
    
    fig.update_layout(
        height=400,
        hovermode='x unified',
        template='plotly_white',
        showlegend=False,
    )
    
    return fig

def plot_top_words_matplotlib(tfidf_matrix, labels, vectorizer, n_clusters):
    """Plot top words per cluster using matplotlib."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    tfidf_dense = tfidf_matrix.toarray()
    
    n_cols = min(3, n_clusters)
    n_rows = (n_clusters + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    if n_clusters == 1:
        axes = np.array([axes])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    colors_palette = plt.cm.tab10(np.linspace(0, 1, n_clusters))
    
    for cid in range(n_clusters):
        mask = labels == cid
        mean_scores = tfidf_dense[mask].mean(axis=0)
        top10_idx = mean_scores.argsort()[-10:][::-1]
        top10_words = feature_names[top10_idx]
        top10_vals = mean_scores[top10_idx]
        
        axes[cid].barh(top10_words[::-1], top10_vals[::-1],
                       color=colors_palette[cid], alpha=0.8)
        axes[cid].set_title(f"Cluster {cid} ({mask.sum()} docs)", 
                           fontsize=12, fontweight='bold')
        axes[cid].set_xlabel("Mean TF-IDF", fontsize=10)
        axes[cid].invert_xaxis()
        axes[cid].grid(axis='x', alpha=0.3)
    
    for idx in range(n_clusters, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle("Top 10 Words per Cluster", fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    return fig

def plot_cluster_category_heatmap(labels, categories, n_clusters):
    """Plot heatmap of categories vs clusters."""
    short_cats = [c.split(".")[-1] for c in categories]
    df = pd.DataFrame({"cluster": labels, "category": short_cats})
    ct = pd.crosstab(df["cluster"], df["category"])
    
    fig, ax = plt.subplots(figsize=(14, max(4, n_clusters * 0.6)))
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlOrRd", 
                linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Category Distribution across Clusters", fontsize=13, fontweight='bold')
    ax.set_xlabel("Category", fontsize=11)
    ax.set_ylabel("Cluster", fontsize=11)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.tight_layout()
    return fig

# ════════════════════════════════════════════════════════════════════════════
# UI COMPONENTS
# ════════════════════════════════════════════════════════════════════════════

def render_header():
    """Render dashboard header with theme toggle."""
    col1, col2 = st.columns([0.9, 0.1])
    
    with col1:
        st.markdown(
            "<h1 style='color: #0066CC; font-size: 2.5rem; margin: 0; padding: 20px 0;'>"
            "📊 Document Clustering Dashboard</h1>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<p style='color: #6B7280; font-size: 1.1rem; margin: -10px 0 0 0;'>"
            "Agglomerative Hierarchical Clustering | TF-IDF + SVD | 20 Newsgroups</p>",
            unsafe_allow_html=True
        )
    
    with col2:
        theme_icon = "🌙" if st.session_state.theme == "light" else "☀️"
        if st.button(theme_icon, key="theme_toggle", help="Toggle Dark/Light Mode"):
            st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"
            st.rerun()

def render_metrics(clustering_result):
    """Render top metrics row."""
    col1, col2, col3, col4 = st.columns(4)
    
    n_docs = len(clustering_result['labels'])
    n_clusters = clustering_result['n_clusters']
    sil_score = clustering_result['sil_score']
    
    with col1:
        st.metric("📄 Documents", f"{n_docs:,}")
    
    with col2:
        st.metric("🎯 Clusters", f"{n_clusters}")
    
    with col3:
        score_color = "green" if sil_score > 0.1 else "orange"
        st.metric("⭐ Silhouette Score", f"{sil_score:.4f}", 
                 delta="Good" if sil_score > 0.1 else "Moderate")
    
    with col4:
        st.metric("🔗 Linkage Method", "Average")

def render_sidebar_controls():
    """Render sidebar controls for parameters."""
    with st.sidebar:
        st.markdown("### ⚙️ Clustering Parameters")
        
        with st.container():
            linkage_method = st.selectbox(
                "Linkage Method",
                options=["average", "complete", "ward"],
                help="Method to use for hierarchical clustering"
            )
            
            n_clusters = st.slider(
                "Number of Clusters",
                min_value=2,
                max_value=10,
                value=6,
                step=1,
                help="Target number of clusters"
            )
            
            sample_size = st.slider(
                "Sample Size",
                min_value=100,
                max_value=1000,
                value=500,
                step=50,
                help="Number of documents to sample"
            )
        
        st.markdown("---")
        
        run_button = st.button(
            "🚀 Run Clustering",
            use_container_width=True,
            type="primary"
        )
        
        st.markdown("---")
        st.markdown(
            "**💡 Tips:**\n"
            "- Use 'average' for balanced clusters\n"
            "- Use 'ward' for compact clusters\n"
            "- Increase sample size for robustness"
        )
        
        return run_button, linkage_method, n_clusters, sample_size

def render_cluster_summary(clustering_result):
    """Render cluster summary panel."""
    labels = clustering_result['labels']
    tfidf_matrix = clustering_result['tfidf_matrix']
    vectorizer = clustering_result['vectorizer']
    n_clusters = clustering_result['n_clusters']
    
    feature_names = np.array(vectorizer.get_feature_names_out())
    tfidf_dense = tfidf_matrix.toarray()
    
    for cid in range(n_clusters):
        mask = labels == cid
        count = mask.sum()
        
        with st.expander(f"📌 Cluster {cid} ({count} documents)", expanded=cid == 0):
            # Top words
            mean_scores = tfidf_dense[mask].mean(axis=0)
            top5_idx = mean_scores.argsort()[-5:][::-1]
            top5_words = feature_names[top5_idx]
            
            st.markdown("**Top Keywords:**")
            keyword_str = " • ".join(top5_words)
            st.markdown(f"`{keyword_str}`")
            
            # Stats
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Documents", count)
            with col2:
                pct = (count / len(labels) * 100)
                st.metric("Percentage", f"{pct:.1f}%")

def render_results_table(clustering_result):
    """Render detailed results table."""
    labels = clustering_result['labels']
    categories = clustering_result['categories']
    raw_docs = clustering_result['raw_docs']
    
    df = pd.DataFrame({
        "Cluster": labels,
        "Category": [c.split(".")[-1] for c in categories],
        "Doc Length": [len(d) for d in raw_docs],
        "Snippet": [d[:100].replace("\n", " ").strip() + "..." for d in raw_docs],
    })
    
    st.dataframe(df, use_container_width=True, height=400)
    
    # Download button
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results (CSV)",
        data=csv,
        file_name="cluster_results.csv",
        mime="text/csv",
        use_container_width=True
    )

# ════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ════════════════════════════════════════════════════════════════════════════

def main():
    # Initialize
    init_theme()
    apply_custom_css()
    
    # Load data
    if "documents" not in st.session_state:
        with st.spinner("📂 Loading documents..."):
            documents, categories = load_data()
            st.session_state.documents = documents
            st.session_state.categories = categories
    
    documents = st.session_state.documents
    categories = st.session_state.categories
    
    # Sidebar
    run_button, linkage_method, n_clusters, sample_size = render_sidebar_controls()
    
    # Header
    render_header()
    
    st.markdown("---")
    
    # Run clustering if button clicked
    if run_button or "clustering_result" not in st.session_state:
        with st.spinner("🔄 Running clustering analysis..."):
            clustering_result = run_clustering(
                documents, categories, n_clusters, linkage_method, sample_size
            )
            st.session_state.clustering_result = clustering_result
    else:
        clustering_result = st.session_state.clustering_result
    
    # Metrics
    render_metrics(clustering_result)
    
    st.markdown("---")
    
    # Main content layout
    st.markdown("### 📈 Visualizations")
    
    # Left and right columns
    col_left, col_right = st.columns([0.65, 0.35])
    
    with col_left:
        # Dendrogram
        st.markdown("#### Dendrogram")
        fig_dendro = plot_dendrogram_plotly(
            clustering_result['reduced_matrix'],
            n_clusters,
            linkage_method
        )
        st.plotly_chart(fig_dendro, use_container_width=True)
        
        # PCA Scatter
        st.markdown("#### PCA 2D Projection")
        fig_pca = plot_pca_scatter_plotly(
            clustering_result['reduced_matrix'],
            clustering_result['labels'],
            clustering_result['categories'],
            n_clusters
        )
        st.plotly_chart(fig_pca, use_container_width=True)
        
        # Cluster distribution
        st.markdown("#### Cluster Distribution")
        fig_dist = plot_cluster_distribution(clustering_result['labels'], n_clusters)
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with col_right:
        st.markdown("#### 📊 Cluster Summary")
        render_cluster_summary(clustering_result)
    
    st.markdown("---")
    
    # Top words per cluster
    st.markdown("### 🔤 Top Keywords per Cluster")
    fig_words = plot_top_words_matplotlib(
        clustering_result['tfidf_matrix'],
        clustering_result['labels'],
        clustering_result['vectorizer'],
        n_clusters
    )
    st.pyplot(fig_words, use_container_width=True)
    
    st.markdown("---")
    
    # Category heatmap
    st.markdown("### 🗺️ Category Distribution Heatmap")
    fig_heatmap = plot_cluster_category_heatmap(
        clustering_result['labels'],
        clustering_result['categories'],
        n_clusters
    )
    st.pyplot(fig_heatmap, use_container_width=True)
    
    st.markdown("---")
    
    # Results table
    st.markdown("### 📋 Detailed Results")
    render_results_table(clustering_result)
    
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #6B7280; padding: 20px;'>"
        "<p>✨ Built with Streamlit • Document Clustering Dashboard</p>"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
