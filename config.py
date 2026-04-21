"""
================================================================================
  Advanced Configuration for Document Clustering Dashboard
  
  Customize colors, behavior, and parameters without editing main code
  Edit this file to customize the dashboard appearance and behavior
================================================================================
"""

# ════════════════════════════════════════════════════════════════════════════
# DATA CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

# Path to data directory containing .txt files
DATA_DIRECTORY = "data"

# Minimum document length in characters
MIN_DOCUMENT_LENGTH = 200

# Maximum number of documents to load (set to None for all)
MAX_DOCUMENTS_TO_LOAD = None

# Random seed for reproducibility
RANDOM_SEED = 42

# ════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION (TF-IDF)
# ════════════════════════════════════════════════════════════════════════════

# Maximum vocabulary size
TFIDF_MAX_FEATURES = 3000

# Minimum document frequency (ignore words in fewer documents)
TFIDF_MIN_DF = 5

# Maximum document frequency (ignore words in more documents)
TFIDF_MAX_DF = 0.85

# Enable sublinear TF scaling (reduces impact of high-frequency terms)
TFIDF_SUBLINEAR = True

# NGram range (1,1) = unigrams only, (1,2) = unigrams + bigrams
TFIDF_NGRAM_RANGE = (1, 2)

# ════════════════════════════════════════════════════════════════════════════
# DIMENSIONALITY REDUCTION (SVD)
# ════════════════════════════════════════════════════════════════════════════

# Number of components for TruncatedSVD
SVD_N_COMPONENTS = 100

# Number of iterations for SVD
SVD_N_ITER = 100

# ════════════════════════════════════════════════════════════════════════════
# CLUSTERING PARAMETERS
# ════════════════════════════════════════════════════════════════════════════

# Default number of clusters
DEFAULT_N_CLUSTERS = 6

# Default linkage method (average, complete, ward)
DEFAULT_LINKAGE_METHOD = "average"

# Default sample size
DEFAULT_SAMPLE_SIZE = 500

# Minimum clusters for slider
MIN_CLUSTERS = 2

# Maximum clusters for slider
MAX_CLUSTERS = 10

# Minimum sample size
MIN_SAMPLE_SIZE = 100

# Maximum sample size
MAX_SAMPLE_SIZE = 1000

# Sample size slider step
SAMPLE_SIZE_STEP = 50

# ════════════════════════════════════════════════════════════════════════════
# VISUALIZATION CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

# Dendrogram truncation parameter (last p merges)
DENDROGRAM_TRUNCATE_P = 30

# Top words to display per cluster
TOP_WORDS_COUNT = 10

# Top words to display in summary panel
SUMMARY_TOP_WORDS = 5

# PCA scatter point size
PCA_POINT_SIZE = 8

# PCA scatter point opacity (0-1)
PCA_POINT_OPACITY = 0.7

# Dendrogram figure height
DENDROGRAM_HEIGHT = 500

# PCA figure height
PCA_HEIGHT = 500

# Top words figure height
TOP_WORDS_HEIGHT = 600

# Heatmap width ratio
HEATMAP_WIDTH_RATIO = 14

# Results table height
RESULTS_TABLE_HEIGHT = 400

# ════════════════════════════════════════════════════════════════════════════
# COLOR THEMES
# ════════════════════════════════════════════════════════════════════════════

LIGHT_THEME = {
    "bg_primary": "#FFFFFF",
    "bg_secondary": "#F8F9FA",
    "bg_card": "#FFFFFF",
    "text_primary": "#1F2937",
    "text_secondary": "#6B7280",
    "border": "#E5E7EB",
    "accent": "#0066CC",
    "accent_light": "#E8F1FF",
    "success": "#10B981",
    "warning": "#F59E0B",
    "error": "#EF4444",
}

DARK_THEME = {
    "bg_primary": "#0E1117",
    "bg_secondary": "#1A1F2E",
    "bg_card": "#262D3D",
    "text_primary": "#FFFFFF",
    "text_secondary": "#B0B9C1",
    "border": "#3A3F47",
    "accent": "#00D9FF",
    "accent_light": "#1A5F7A",
    "success": "#00C853",
    "warning": "#FF6B6B",
    "error": "#FF4444",
}

# ════════════════════════════════════════════════════════════════════════════
# PLOTLY TEMPLATES
# ════════════════════════════════════════════════════════════════════════════

# Plotly template for light mode
PLOTLY_LIGHT_TEMPLATE = "plotly_white"

# Plotly template for dark mode
PLOTLY_DARK_TEMPLATE = "plotly_dark"

# ════════════════════════════════════════════════════════════════════════════
# TEXT & MESSAGING
# ════════════════════════════════════════════════════════════════════════════

# Dashboard title
DASHBOARD_TITLE = "Document Clustering Dashboard"

# Dashboard icon
DASHBOARD_ICON = "📊"

# Dashboard subtitle
DASHBOARD_SUBTITLE = "Agglomerative Hierarchical Clustering | TF-IDF + SVD | 20 Newsgroups"

# Page title (browser tab)
PAGE_TITLE = "Document Clustering Dashboard"

# Sidebar title
SIDEBAR_TITLE = "⚙️ Clustering Parameters"

# Visualization section title
VIZ_SECTION_TITLE = "📈 Visualizations"

# Cluster summary section title
CLUSTER_SUMMARY_TITLE = "📊 Cluster Summary"

# Top words section title
TOP_WORDS_TITLE = "🔤 Top Keywords per Cluster"

# Heatmap section title
HEATMAP_TITLE = "🗺️ Category Distribution Heatmap"

# Results section title
RESULTS_TITLE = "📋 Detailed Results"

# Sidebar tips
SIDEBAR_TIPS = """
**💡 Tips:**
- Use 'average' for balanced clusters
- Use 'complete' for tight clusters
- Use 'ward' for compact clusters
- Increase sample size for robustness
"""

# Footer text
FOOTER_TEXT = "✨ Built with Streamlit • Document Clustering Dashboard"

# ════════════════════════════════════════════════════════════════════════════
# METRICS CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

# Silhouette score threshold for "good" separation
SILHOUETTE_GOOD_THRESHOLD = 0.1

# Silhouette score threshold for "moderate" separation
SILHOUETTE_MODERATE_THRESHOLD = 0.01

# Quality interpretation messages
SILHOUETTE_INTERPRETATIONS = {
    "good": "✅ Excellent cluster separation",
    "moderate": "⚠️ Acceptable separation",
    "poor": "❌ Weak separation",
}

# ════════════════════════════════════════════════════════════════════════════
# UI LAYOUT
# ════════════════════════════════════════════════════════════════════════════

# Page layout (wide or centered)
PAGE_LAYOUT = "wide"

# Sidebar initial state (expanded or collapsed)
SIDEBAR_STATE = "expanded"

# Left column ratio (0-1, for visualization split)
LEFT_COLUMN_RATIO = 0.65

# Right column ratio (0-1, for cluster summary split)
RIGHT_COLUMN_RATIO = 0.35

# Number of columns for top words display
TOP_WORDS_COLUMNS = 3

# ════════════════════════════════════════════════════════════════════════════
# SILHOUETTE SCORE
# ════════════════════════════════════════════════════════════════════════════

# Sample size for silhouette calculation (max 500)
SILHOUETTE_SAMPLE_SIZE = 500

# Distance metric for silhouette (cosine, euclidean, etc.)
SILHOUETTE_METRIC = "cosine"

# ════════════════════════════════════════════════════════════════════════════
# OUTPUT CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

# Output directory for results
OUTPUT_DIRECTORY = "outputs"

# CSV filename for cluster results
RESULTS_CSV_FILENAME = "cluster_results.csv"

# Summary text filename
SUMMARY_TXT_FILENAME = "summary.txt"

# ════════════════════════════════════════════════════════════════════════════
# ADVANCED OPTIONS
# ════════════════════════════════════════════════════════════════════════════

# Enable caching (speeds up subsequent runs)
ENABLE_CACHING = True

# Cache expiration time in hours
CACHE_EXPIRATION_HOURS = 24

# Enable memory optimization
OPTIMIZE_MEMORY = True

# Show debug information in sidebar
SHOW_DEBUG_INFO = False

# Show processing time
SHOW_PROCESSING_TIME = True

# ════════════════════════════════════════════════════════════════════════════
# CUSTOM STYLING (CSS)
# ════════════════════════════════════════════════════════════════════════════

# Custom CSS for enhanced styling
CUSTOM_CSS = """
/* Add custom CSS rules here */
"""

# Button styling
BUTTON_STYLE = {
    "border_radius": "8px",
    "padding": "0.6rem 1.5rem",
    "font_weight": 600,
    "box_shadow": "0 4px 12px rgba(0, 102, 204, 0.3)",
}

# Card styling
CARD_STYLE = {
    "border_radius": "12px",
    "padding": "20px",
    "box_shadow": "0 4px 12px rgba(0, 0, 0, 0.1)",
    "border": "1px solid",
}

# ════════════════════════════════════════════════════════════════════════════
# KEYBOARD SHORTCUTS (for reference)
# ════════════════════════════════════════════════════════════════════════════

KEYBOARD_SHORTCUTS = {
    "rerun": "R or Ctrl+R",
    "clear_cache": "C (in Streamlit menu)",
    "stop": "Ctrl+C (in terminal)",
}

# ════════════════════════════════════════════════════════════════════════════
# END OF CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════
