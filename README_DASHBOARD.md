# 📊 Document Clustering Dashboard

A modern, professional Streamlit dashboard for interactive document clustering using **Agglomerative Hierarchical Clustering** on the 20 Newsgroups dataset.

## ✨ Features

### 🎨 Modern UI/UX
- **Professional Design**: Clean, minimal interface inspired by modern dashboards (Notion, Stripe)
- **Dark/Light Mode**: Toggle between themes with one click
- **Responsive Layout**: Wide layout optimized for large screens
- **Card-based Components**: Organized with rounded corners, shadows, and proper spacing

### 📊 Interactive Visualizations
- **Dendrogram**: Hierarchical clustering tree visualization (Plotly)
- **PCA Scatter Plot**: 2D projection with interactive hover details
- **Cluster Distribution**: Bar chart showing documents per cluster
- **Top Keywords**: Top 10 TF-IDF words per cluster
- **Category Heatmap**: How newsgroup categories distribute across clusters

### ⚙️ Dynamic Controls
- **Linkage Method**: Choose between Average, Complete, or Ward linkage
- **Cluster Count**: Slider to adjust number of clusters (2-10)
- **Sample Size**: Control dataset size for faster analysis (100-1000 docs)
- **Real-time Updates**: All visualizations update dynamically

### 📥 Data Management
- **Cluster Summary Panels**: Expandable cards showing top keywords per cluster
- **Detailed Results Table**: View all documents with cluster assignments
- **CSV Export**: Download results for further analysis
- **Silhouette Score**: Quality metric for cluster separation

## 📋 Project Structure

```
Final_ML_Proj2/
├── Doc_Clustering.py                # Original clustering script
├── streamlit_dashboard.py            # Streamlit dashboard app
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
├── data/                             # Dataset folder
│   ├── alt.atheism.txt
│   ├── comp.graphics.txt
│   ├── ... (20 .txt files total)
│   └── list.csv
├── outputs/                          # Results folder
│   ├── cluster_results.csv
│   └── summary.txt
└── archive (1)/                      # Backup dataset
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Installation

1. **Navigate to project directory:**
```bash
cd "Final_ML_Proj2"
```

2. **Create a virtual environment (recommended):**
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

### Running the Dashboard

```bash
streamlit run streamlit_dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 🎯 How to Use

### 1. **Adjust Parameters in Sidebar**
   - Select **Linkage Method**:
     - `average`: Balanced clusters
     - `complete`: Tight clusters
     - `ward`: Compact, spherical clusters
   - Adjust **Number of Clusters** (2-10)
   - Adjust **Sample Size** (100-1000 documents)

### 2. **Run Clustering**
   - Click **🚀 Run Clustering** button
   - Wait for analysis to complete

### 3. **Explore Visualizations**
   - **Dendrogram**: Shows hierarchical structure
   - **PCA Scatter**: 2D view of clusters
   - **Top Keywords**: Main topics per cluster
   - **Heatmap**: Category distribution

### 4. **Review Results**
   - Expand **Cluster Summary** panels for keywords
   - Scroll through **Detailed Results** table
   - Download CSV for offline analysis

### 5. **Toggle Theme**
   - Click **☀️/🌙** button in header to switch Dark/Light mode

## 🛠️ Customization

### Color Scheme
Edit `get_theme_colors()` in `streamlit_dashboard.py`:

```python
def get_theme_colors():
    if st.session_state.theme == "dark":
        return {
            "accent": "#00D9FF",  # Change accent color
            # ... other colors
        }
```

### Layout Width
In `st.set_page_config()`:
```python
layout="wide"  # Change to "centered" if needed
```

### Maximum Features
In clustering functions, adjust `MAX_FEATURES`:
```python
MAX_FEATURES = 3000  # Increase for more vocabulary
```

### SVD Components
Modify dimensionality reduction:
```python
svd = TruncatedSVD(n_components=100, ...)  # Adjust components
```

## 📊 Output Files

After running clustering, check the `outputs/` folder:

- **cluster_results.csv**: Document assignments with metadata
- **summary.txt**: Detailed configuration and metrics report

## 🔍 Understanding the Results

### Silhouette Score
- **Range**: -1 to 1
- **> 0.1**: Good cluster separation
- **0.01 to 0.1**: Moderate separation
- **< 0.01**: Weak separation

### Top Keywords
- Extracted using TF-IDF scores
- Represents main topics of each cluster
- Higher scores = more distinctive words

### Category Heatmap
- Shows how newsgroup categories map to clusters
- Bright colors = more documents in that category
- Helps validate cluster quality

## 🎨 Design Principles

This dashboard follows modern UI/UX best practices:

1. **Minimalism**: Clean interfaces without clutter
2. **Hierarchy**: Important info prominent, details in expanders
3. **Consistency**: Uniform spacing, colors, fonts
4. **Accessibility**: Good contrast, readable text sizes
5. **Responsiveness**: Adapts to different screen sizes
6. **Interactivity**: Dynamic updates, no page reloads
7. **Feedback**: Loading spinners, clear status messages

## 🐛 Troubleshooting

### "No data found" error
- Ensure `data/` folder contains `.txt` files
- Check that files are readable (UTF-8 encoding)

### Dashboard runs slowly
- Reduce `sample_size` parameter
- Decrease `MAX_FEATURES` in code
- Use fewer components in SVD

### Dark mode not working
- Clear Streamlit cache: `streamlit cache clear`
- Refresh browser page

### Memory issues with large samples
- Reduce `sample_size` to 500 or less
- Use `ward` linkage method (more efficient)

## 📚 Algorithm Details

### Data Pipeline
1. **Load Documents**: Read 20 Newsgroups dataset
2. **Clean Text**: Remove headers, URLs, stop words
3. **Vectorize**: TF-IDF with ngrams (1-2)
4. **Reduce**: TruncatedSVD (3000 → 100 components)
5. **Cluster**: Agglomerative Hierarchical with cosine distance
6. **Evaluate**: Silhouette score for quality

### Distance Metrics
- **TF-IDF Vectorization**: Term frequency-inverse document frequency
- **Cosine Distance**: Measures angle between vectors
- **SVD**: Latent semantic indexing

## 🎓 Educational Value

Perfect for:
- Machine Learning projects & demonstrations
- Data Science presentations
- Clustering algorithm visualization
- NLP text analysis
- Final year project presentations

## 📝 License

This project uses the 20 Newsgroups dataset.

## ✉️ Support

For issues or questions:
1. Check the Troubleshooting section
2. Review Streamlit documentation
3. Check scikit-learn clustering docs

---

**Built with ❤️ using Streamlit, Scikit-learn, and Plotly**

Last Updated: April 2026
