# 🚀 Quick Start Guide

## 5-Minute Setup

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Dashboard
```bash
streamlit run streamlit_dashboard.py
```

### Step 3: Access Dashboard
Open your browser → `http://localhost:8501`

## Dashboard Overview

### 📍 Header Section
- **Title**: "Document Clustering Dashboard"
- **Theme Toggle**: Click ☀️/🌙 to switch themes
- **Subtitle**: Shows methodology (TF-IDF + SVD)

### 📊 Top Metrics
- 📄 **Documents**: Total documents loaded
- 🎯 **Clusters**: Number of clusters created
- ⭐ **Silhouette Score**: Quality metric (higher is better)
- 🔗 **Linkage Method**: Currently selected method

### ⚙️ Sidebar Controls
1. Select **Linkage Method**
2. Choose **Number of Clusters** (2-10)
3. Set **Sample Size** (100-1000)
4. Click **🚀 Run Clustering**

### 📈 Main Visualizations

**LEFT SIDE (70% width):**
- Dendrogram: Hierarchical tree structure
- PCA Scatter: 2D cluster visualization
- Cluster Distribution: Documents per cluster

**RIGHT SIDE (30% width):**
- Cluster Summary: Expandable panels with keywords
- Top 5 words per cluster
- Document count and percentage

### 📋 Bottom Sections
- **Top Keywords**: Bar charts of top 10 words per cluster
- **Category Heatmap**: Distribution across newsgroups
- **Results Table**: All documents with assignments
- **Download**: CSV export button

## Common Tasks

### Change Clustering Parameters
```
Sidebar → Adjust sliders → Click "Run Clustering"
```

### Switch Theme
```
Header (top-right) → Click ☀️ or 🌙
```

### Download Results
```
Scroll to bottom → Click "📥 Download Results (CSV)"
```

### View Cluster Details
```
Scroll to "Cluster Summary" → Click to expand cluster
```

## Tips & Tricks

### 🎯 Best Practices
- Start with default settings (6 clusters, average linkage)
- Increase sample size for stable results
- Use "ward" linkage for compact clusters
- Dark mode is easier on the eyes!

### ⚡ Performance
- Smaller sample size = faster results
- 500 documents = good balance
- Start with 6 clusters, adjust as needed

### 🔍 Interpretation
- **Silhouette > 0.1**: Good separation
- **Tight dendrogram**: Similar documents
- **Scattered PCA**: Well-separated clusters
- **Bold keywords**: Distinguishing features

## Keyboard Shortcuts

| Action | Shortcut |
|--------|----------|
| Rerun app | `R` or `Ctrl+R` |
| Clear cache | Use settings menu |
| Stop app | `Ctrl+C` in terminal |

## Next Steps

1. **Explore Different Parameters**
   - Try different linkage methods
   - Experiment with cluster counts

2. **Analyze Results**
   - Identify main topics per cluster
   - Check category distributions

3. **Export Data**
   - Download CSV for external analysis
   - Share results with team

4. **Fine-tune**
   - Adjust parameters based on results
   - Run multiple times to compare

## Troubleshooting

### Issue: App won't start
**Solution**: 
```bash
pip install -r requirements.txt --upgrade
streamlit run streamlit_dashboard.py
```

### Issue: Slow performance
**Solution**: 
- Reduce sample size to 300-400
- Close other apps
- Reduce number of clusters

### Issue: No data loaded
**Solution**:
- Ensure `data/` folder exists
- Check `.txt` files are present
- Verify file permissions

## System Requirements

- **Python**: 3.8 or higher
- **RAM**: 2GB minimum, 4GB recommended
- **Storage**: 500MB for dependencies
- **Browser**: Modern browser (Chrome, Firefox, Safari)

## Support Resources

- Streamlit Docs: https://docs.streamlit.io
- Scikit-learn: https://scikit-learn.org
- Plotly: https://plotly.com/python

---

**Happy Clustering! 🎉**
