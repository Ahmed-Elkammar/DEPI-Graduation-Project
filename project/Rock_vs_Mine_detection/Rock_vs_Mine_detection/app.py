import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
from sklearn.decomposition import PCA

import plotly.graph_objects as go
import plotly.express as px
import io

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sonar Rock vs Mine Classifier",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0d1525 50%, #0a0e1a 100%); color: #e2e8f0; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2);
}

.metric-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.1), rgba(168,85,247,0.1));
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover { transform: translateY(-3px); box-shadow: 0 8px 30px rgba(99,102,241,0.25); }
.metric-card h2 { font-size: 2.2rem; font-weight: 800; margin: 0; background: linear-gradient(135deg, #818cf8, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.metric-card p  { color: #94a3b8; font-size: 0.8rem; margin: 4px 0 0 0; text-transform: uppercase; letter-spacing: 1px; }

.hero-banner {
    background: linear-gradient(135deg, rgba(99,102,241,0.15) 0%, rgba(168,85,247,0.15) 100%);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 20px;
    padding: 32px 40px;
    margin-bottom: 28px;
    text-align: center;
}
.hero-banner h1 { font-size: 2.5rem; font-weight: 800; background: linear-gradient(135deg, #818cf8, #a78bfa, #38bdf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0 0 8px 0; }
.hero-banner p  { color: #94a3b8; font-size: 1rem; margin: 0; }

.predict-box {
    background: linear-gradient(135deg, rgba(16,185,129,0.08), rgba(6,182,212,0.08));
    border: 2px solid rgba(16,185,129,0.3);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}
.predict-rock  { border-color: rgba(245,158,11,0.5); background: linear-gradient(135deg, rgba(245,158,11,0.08), rgba(234,88,12,0.08)); }
.predict-mine  { border-color: rgba(239,68,68,0.5);  background: linear-gradient(135deg, rgba(239,68,68,0.08),  rgba(220,38,38,0.08)); }
.predict-label { font-size: 3rem; font-weight: 900; margin: 0; }
.predict-sub   { color: #94a3b8; font-size: 0.9rem; margin-top: 8px; }

.stButton>button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    transition: all 0.2s !important;
}
.stButton>button:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(99,102,241,0.4) !important; }

div[data-testid="stTabs"] button { color: #94a3b8 !important; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #818cf8 !important; border-bottom-color: #818cf8 !important; }

h2, h3 { color: #e2e8f0 !important; }
label { color: #cbd5e1 !important; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ──────────────────────────────────────────────────────────────────
FEATURE_COLS = [str(i) for i in range(60)]
LABEL_COL    = 60

@st.cache_data
def load_default_data():
    """Embedded sonar dataset (208 rows × 61 cols, R/M label)."""
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv"
    try:
        df = pd.read_csv(url, header=None)
        return df
    except Exception:
        return None

class KMeansImplementation:
    def __init__(self, n_clusters=2, max_iter=300, tol=1e-4, random_state=None, n_init=10):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.n_init = n_init
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None

    def _init_centroids(self, X):
        if self.random_state is not None:
            np.random.seed(self.random_state)
            
        n_samples, n_features = X.shape
        centroids = np.empty((self.n_clusters, n_features))
        
        # KMeans++ initialization
        centroids[0] = X[np.random.randint(n_samples)]
        for k in range(1, self.n_clusters):
            # Distances to the nearest centroid already picked
            dist_sq = np.min([np.sum((X - c)**2, axis=1) for c in centroids[:k]], axis=0)
            if dist_sq.sum() == 0:
                # Fallback to random if all points are at centroids
                centroids[k:] = X[np.random.choice(n_samples, self.n_clusters - k, replace=False)]
                break
            probs = dist_sq / dist_sq.sum()
            centroids[k] = X[np.random.choice(n_samples, p=probs)]
        return centroids

    def fit(self, X):
        best_inertia = float('inf')
        best_centroids = None
        best_labels = None
        
        for _ in range(self.n_init):
            centroids = self._init_centroids(X)
            labels = None
            
            for i in range(self.max_iter):
                # Assign clusters
                distances = self._compute_distances(X, centroids)
                labels = np.argmin(distances, axis=1)

                # Update centroids
                new_centroids = []
                for k in range(self.n_clusters):
                    points_in_cluster = X[labels == k]
                    if len(points_in_cluster) > 0:
                        new_centroids.append(points_in_cluster.mean(axis=0))
                    else:
                        # If a cluster is empty, re-initialize its centroid to a random point
                        new_centroids.append(X[np.random.randint(X.shape[0])])
                new_centroids = np.array(new_centroids)

                # Check for convergence
                if np.all(np.abs(new_centroids - centroids) < self.tol):
                    break
                centroids = new_centroids

            # Compute inertia (sum of squared distances)
            final_distances = self._compute_distances(X, centroids)
            inertia = np.sum(np.min(final_distances, axis=1)**2)
            
            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
        
        self.centroids = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        return self

    def predict(self, X):
        distances = self._compute_distances(X, self.centroids)
        return np.argmin(distances, axis=1)

    def _compute_distances(self, X, centroids):
        distances = np.sqrt(((X[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2).sum(axis=2))
        return distances

@st.cache_resource
def train_models(X_train, X_test, y_train, y_test, use_scaler: bool):
    scaler = StandardScaler()
    if use_scaler:
        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)
    else:
        X_tr, X_te = X_train.copy(), X_test.copy()
        scaler = None

    models = {
        "Logistic Regression":  LogisticRegression(max_iter=1000),
        "SVM (Linear)":         SVC(kernel="linear",  probability=True),
        "SVM (RBF)":            SVC(kernel="rbf",     probability=True),
        "KNN":                  KNeighborsClassifier(n_neighbors=5),
        "Decision Tree":        DecisionTreeClassifier(random_state=42),
    }

    results = {}
    trained  = {}
    for name, mdl in models.items():
        mdl.fit(X_tr, y_train)
        preds = mdl.predict(X_te)
        proba = mdl.predict_proba(X_te)[:, 1] if hasattr(mdl, "predict_proba") else None
        results[name] = {
            "train_acc": accuracy_score(y_train, mdl.predict(X_tr)),
            "test_acc":  accuracy_score(y_test,  preds),
            "cm":        confusion_matrix(y_test, preds),
            "report":    classification_report(y_test, preds, output_dict=True),
            "roc_auc":   roc_auc_score(y_test, proba) if proba is not None else None,
        }
        trained[name] = mdl

    # Custom KMeans Implementation - Enhanced
    # 1. Use PCA for KMeans to reduce noise and dimensionality
    pca_km = PCA(n_components=min(20, X_tr.shape[1]))
    X_tr_km = pca_km.fit_transform(X_tr)
    X_te_km = pca_km.transform(X_te)
    
    # 2. Use more clusters for better class boundary approximation
    n_clusters = 20
    kmeans = KMeansImplementation(n_clusters=n_clusters, random_state=42, n_init=5)
    kmeans.fit(X_tr_km)
    
    # Map clusters to labels (0 or 1) based on majority class in each cluster
    cluster_labels = kmeans.labels_
    mapping = {}
    for k in range(n_clusters):
        mask = (cluster_labels == k)
        if np.sum(mask) > 0:
            majority_label = int(np.bincount(y_train[mask]).argmax())
            mapping[k] = majority_label
        else:
            mapping[k] = 0 # Fallback
            
    # Wrapper for KMeans to act like a classifier
    class KMeansClassifier:
        def __init__(self, kmeans, mapping, pca=None):
            self.kmeans = kmeans
            self.mapping = mapping
            self.pca = pca
        def predict(self, X):
            X_proc = self.pca.transform(X) if self.pca else X
            clusters = self.kmeans.predict(X_proc)
            return np.array([self.mapping[c] for c in clusters])
        
        def predict_proba(self, X):
            X_proc = self.pca.transform(X) if self.pca else X
            # Get distances to all centroids
            distances = self.kmeans._compute_distances(X_proc, self.kmeans.centroids)
            
            # Map each cluster to its class
            probs = []
            for d_vec in distances:
                # Find min distance to centroids of class 0 and class 1
                d0_min = min([d_vec[k] for k in range(len(d_vec)) if self.mapping.get(k) == 0], default=float('inf'))
                d1_min = min([d_vec[k] for k in range(len(d_vec)) if self.mapping.get(k) == 1], default=float('inf'))
                
                # Avoid division by zero and handle inf
                inv_d0 = 1.0 / (d0_min + 1e-9)
                inv_d1 = 1.0 / (d1_min + 1e-9)
                total = inv_d0 + inv_d1
                probs.append([inv_d0/total, inv_d1/total])
            return np.array(probs)

    km_mdl = KMeansClassifier(kmeans, mapping, pca_km)
    km_train_preds = km_mdl.predict(X_tr)
    km_test_preds = km_mdl.predict(X_te)
    km_test_proba = km_mdl.predict_proba(X_te)[:, 1]
    
    results["KMeans"] = {
        "train_acc": accuracy_score(y_train, km_train_preds),
        "test_acc":  accuracy_score(y_test,  km_test_preds),
        "cm":        confusion_matrix(y_test, km_test_preds),
        "report":    classification_report(y_test, km_test_preds, output_dict=True),
        "roc_auc":   roc_auc_score(y_test, km_test_proba),
    }
    trained["KMeans"] = km_mdl

    return results, trained, scaler

def make_plotly_dark():
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        font=dict(color="#94a3b8", family="Inter"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)"),
    )

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔊 Sonar Classifier")
    st.markdown("---")

    st.markdown("**📂 Dataset**")
    data_source = st.radio("Source", ["Use built-in sonar data", "Upload CSV"], label_visibility="collapsed")

    df = None
    if data_source == "Upload CSV":
        f = st.file_uploader("Upload sonar CSV (no header, 61 cols)", type=["csv"])
        if f:
            df = pd.read_csv(f, header=None)
            st.success(f"✅ Loaded {len(df)} rows")
    else:
        with st.spinner("Loading dataset…"):
            df = load_default_data()
        if df is not None:
            st.success(f"✅ Dataset ready ({len(df)} rows)")
        else:
            st.error("❌ Could not fetch dataset. Please upload a CSV.")

    st.markdown("---")
    st.markdown("**⚙️ Training Options**")
    test_size   = st.slider("Test split", 0.10, 0.40, 0.20, 0.05)
    use_scaler  = st.checkbox("StandardScaler", value=True)
    random_seed = st.number_input("Random seed", 0, 999, 42, 1)

    train_btn = st.button("🚀 Train All Models", use_container_width=True)

# ── Main ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <h1>🔊 Sonar Rock vs Mine Classifier</h1>
  <p>Train & compare 6 ML models on 60-feature sonar frequency data • Make real-time predictions</p>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.info("👈 Load or upload your dataset from the sidebar to get started.")
    st.stop()

# Prepare data
X = df.iloc[:, :60].values.astype(float)
y = (df.iloc[:, 60] == "M").astype(int).values   # M=1, R=0
label_map = {1: "⚠️ MINE", 0: "🪨 ROCK"}

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_seed, stratify=y
)

# Session state for trained results
if "results" not in st.session_state:
    st.session_state.results = None

if train_btn:
    with st.spinner("Training all models…"):
        results, trained, scaler = train_models(X_train, X_test, y_train, y_test, use_scaler)
    st.session_state.results  = results
    st.session_state.trained  = trained
    st.session_state.scaler   = scaler
    st.success("✅ All models trained!")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Model Comparison", "🔬 Detailed Analysis", "🎯 Live Prediction"])

# ══════════════════════════════════════════════════
# TAB 1 – OVERVIEW
# ══════════════════════════════════════════════════
with tab1:
    r_count = int((y == 0).sum())
    m_count = int((y == 1).sum())

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [
        (c1, len(df),   "Total Samples"),
        (c2, 60,        "Features"),
        (c3, r_count,   "🪨 Rock Samples"),
        (c4, m_count,   "⚠️ Mine Samples"),
    ]:
        col.markdown(f'<div class="metric-card"><h2>{val}</h2><p>{lbl}</p></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("### Class Distribution")
        fig = go.Figure(go.Pie(
            labels=["Rock (R)", "Mine (M)"],
            values=[r_count, m_count],
            marker_colors=["#f59e0b", "#ef4444"],
            hole=0.5,
            textfont_size=14,
        ))
        fig.update_layout(make_plotly_dark(), height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown("### Feature Value Distribution (first 10)")
        df_num = df.iloc[:, :10].copy()
        df_num.columns = [f"F{i}" for i in range(10)]
        df_num["label"] = df.iloc[:, 60].values
        fig2 = px.box(
            df_num.melt(id_vars="label", var_name="Feature", value_name="Value"),
            x="Feature", y="Value", color="label",
            color_discrete_map={"R": "#f59e0b", "M": "#ef4444"},
        )
        fig2.update_layout(make_plotly_dark(), height=300, margin=dict(t=20, b=20),
                           legend_title_text="Class")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### 📋 Dataset Preview")
    preview = df.copy()
    preview.columns = [f"F{i}" for i in range(60)] + ["Label"]
    st.dataframe(preview.head(10), use_container_width=True)

# ══════════════════════════════════════════════════
# TAB 2 – MODEL COMPARISON
# ══════════════════════════════════════════════════
with tab2:
    if st.session_state.results is None:
        st.info("👈 Click **Train All Models** in the sidebar first.")
    else:
        results = st.session_state.results
        names   = list(results.keys())
        train_accs = [results[n]["train_acc"] * 100 for n in names]
        test_accs  = [results[n]["test_acc"]  * 100 for n in names]
        roc_aucs   = [results[n]["roc_auc"]   for n in names]

        best_name = names[int(np.argmax(test_accs))]
        best_acc  = max(test_accs)

        st.markdown(f"### 🏆 Best Model: **{best_name}** — `{best_acc:.1f}%` test accuracy")

        # Accuracy bar chart
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Train Acc", x=names, y=train_accs,
                             marker_color="#6366f1", opacity=0.7, text=[f"{v:.1f}%" for v in train_accs], textposition="outside"))
        fig.add_trace(go.Bar(name="Test Acc",  x=names, y=test_accs,
                             marker_color="#a78bfa", text=[f"{v:.1f}%" for v in test_accs], textposition="outside"))
        fig.update_layout(make_plotly_dark(), barmode="group", height=380,
                          yaxis_range=[50, 105], title="Train vs Test Accuracy (%)",
                          margin=dict(t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

        # ROC-AUC chart
        valid_roc = [(n, r) for n, r in zip(names, roc_aucs) if r is not None]
        if valid_roc:
            n_roc, r_roc = zip(*valid_roc)
            fig2 = go.Figure(go.Bar(
                x=list(n_roc), y=[v * 100 for v in r_roc],
                marker_color="#38bdf8", text=[f"{v*100:.1f}%" for v in r_roc],
                textposition="outside",
            ))
            fig2.update_layout(make_plotly_dark(), height=320, title="ROC-AUC Score (%)",
                               yaxis_range=[50, 105], margin=dict(t=50, b=20))
            st.plotly_chart(fig2, use_container_width=True)

        # Summary table
        summary = pd.DataFrame({
            "Model":       names,
            "Train Acc %": [f"{v:.2f}" for v in train_accs],
            "Test Acc %":  [f"{v:.2f}" for v in test_accs],
            "ROC-AUC":     [f"{r:.4f}" if r else "—" for r in roc_aucs],
            "Overfit Gap": [f"{tr-te:.2f}%" for tr, te in zip(train_accs, test_accs)],
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════
# TAB 3 – DETAILED ANALYSIS
# ══════════════════════════════════════════════════
with tab3:
    if st.session_state.results is None:
        st.info("👈 Train the models first.")
    else:
        results  = st.session_state.results
        sel_model = st.selectbox("Select model", list(results.keys()))
        res = results[sel_model]

        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="metric-card"><h2>{res["train_acc"]*100:.1f}%</h2><p>Train Accuracy</p></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><h2>{res["test_acc"]*100:.1f}%</h2><p>Test Accuracy</p></div>',  unsafe_allow_html=True)
        auc_str = f'{res["roc_auc"]:.4f}' if res["roc_auc"] else "—"
        c3.markdown(f'<div class="metric-card"><h2>{auc_str}</h2><p>ROC-AUC</p></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("### Confusion Matrix")
            cm = res["cm"]
            fig = px.imshow(
                cm,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=["Rock (R)", "Mine (M)"],
                y=["Rock (R)", "Mine (M)"],
                color_continuous_scale=[[0,"#0f172a"],[1,"#818cf8"]],
                text_auto=True,
            )
            fig.update_layout(make_plotly_dark(), height=320, margin=dict(t=30,b=20))
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.markdown("### Classification Report")
            rpt = res["report"]
            rows = []
            for cls_key, cls_lbl in [("0","Rock (R)"),("1","Mine (M)"),("macro avg","Macro Avg")]:
                if cls_key in rpt:
                    r = rpt[cls_key]
                    rows.append({
                        "Class":     cls_lbl,
                        "Precision": f'{r["precision"]:.3f}',
                        "Recall":    f'{r["recall"]:.3f}',
                        "F1-Score":  f'{r["f1-score"]:.3f}',
                        "Support":   int(r.get("support", 0)),
                    })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Feature importance (Decision Tree only)
        if sel_model == "Decision Tree":
            st.markdown("### Feature Importances (Top 20)")
            mdl = st.session_state.trained[sel_model]
            importances = mdl.feature_importances_
            top_idx = np.argsort(importances)[::-1][:20]
            fig = go.Figure(go.Bar(
                x=[f"F{i}" for i in top_idx],
                y=importances[top_idx],
                marker_color="#a78bfa",
            ))
            fig.update_layout(make_plotly_dark(), height=320, title="Top 20 Feature Importances",
                              margin=dict(t=50,b=20))
            st.plotly_chart(fig, use_container_width=True)

        # 2D Classification Visualization (PCA)
        st.markdown("### 2D Classification Boundary Visualization (PCA)")
        with st.spinner(f"Generating PCA plot for {sel_model}..."):
            # Use testing data for visualization to see generalization
            X_vis = X_test
            y_vis = y_test
            if st.session_state.scaler is not None:
                X_vis = st.session_state.scaler.transform(X_vis)
            
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_vis)
            
            # Get predictions from the selected model
            mdl_to_vis = st.session_state.trained[sel_model]
            preds = mdl_to_vis.predict(X_vis)
            
            df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
            df_pca["Prediction"] = ["Mine (M)" if p == 1 else "Rock (R)" for p in preds]
            df_pca["Actual"] = ["Mine (M)" if l == 1 else "Rock (R)" for l in y_vis]
            df_pca["Correct"] = df_pca["Prediction"] == df_pca["Actual"]
            
            fig_pca = px.scatter(
                df_pca, x="PC1", y="PC2", color="Prediction", symbol="Actual",
                color_discrete_map={"Mine (M)": "#ef4444", "Rock (R)": "#f59e0b"},
                title=f"{sel_model} Decision Space in 2D PCA",
                hover_data=["Correct"]
            )
            fig_pca.update_layout(make_plotly_dark(), height=500)
            st.plotly_chart(fig_pca, use_container_width=True)
            st.info("💡 Symbols represent the **Ground Truth** (actual labels), while colors represent the **Model Prediction**.")

# ══════════════════════════════════════════════════
# TAB 4 – LIVE PREDICTION
# ══════════════════════════════════════════════════
with tab4:
    if st.session_state.results is None:
        st.info("👈 Train the models first.")
    else:
        results = st.session_state.results
        trained = st.session_state.trained
        scaler  = st.session_state.scaler

        sel_pred_model = st.selectbox("Model to use for prediction", list(trained.keys()), key="pred_model")

        st.markdown("---")
        input_method = st.radio("Input method", ["Manual sliders", "Paste comma-separated values", "Pick a random sample from dataset"])

        feature_vals = None

        if input_method == "Manual sliders":
            st.markdown("**Adjust the 60 sonar frequency features:**")
            cols = st.columns(6)
            vals = []
            for i in range(60):
                with cols[i % 6]:
                    v = st.slider(f"F{i}", 0.0, 1.0, 0.05, 0.001, key=f"sl_{i}", label_visibility="collapsed")
                    vals.append(v)
            feature_vals = np.array(vals)
            st.caption("F0 – F59 sliders (left→right, top→bottom)")

        elif input_method == "Paste comma-separated values":
            pasted = st.text_area("Paste 60 comma-separated floats:", height=120,
                                  placeholder="0.02, 0.037, 0.043, … (60 values)")
            if pasted.strip():
                try:
                    vals = [float(x.strip()) for x in pasted.split(",")]
                    if len(vals) != 60:
                        st.error(f"Expected 60 values, got {len(vals)}.")
                    else:
                        feature_vals = np.array(vals)
                except ValueError:
                    st.error("Could not parse values — make sure they are numbers separated by commas.")

        else:
            idx = st.number_input("Sample index (0 – 207)", 0, len(df)-1, 0, 1)
            feature_vals = df.iloc[idx, :60].values.astype(float)
            true_label   = "Mine (M)" if df.iloc[idx, 60] == "M" else "Rock (R)"
            st.info(f"True label of sample {idx}: **{true_label}**")

        if feature_vals is not None and st.button("🔍 Predict", use_container_width=False):
            mdl = trained[sel_pred_model]
            x_in = feature_vals.reshape(1, -1)
            if scaler is not None:
                x_in = scaler.transform(x_in)
            pred  = mdl.predict(x_in)[0]
            proba = mdl.predict_proba(x_in)[0] if hasattr(mdl, "predict_proba") else None

            is_mine = pred == 1
            cls_name = "MINE ⚠️" if is_mine else "ROCK 🪨"
            box_cls  = "predict-mine" if is_mine else "predict-rock"
            color    = "#ef4444" if is_mine else "#f59e0b"

            st.markdown(f"""
            <div class="predict-box {box_cls}">
              <div class="predict-label" style="color:{color}">{cls_name}</div>
              <div class="predict-sub">Predicted by <strong>{sel_pred_model}</strong></div>
            </div>
            """, unsafe_allow_html=True)

            if proba is not None:
                st.markdown("<br>", unsafe_allow_html=True)
                fig = go.Figure(go.Bar(
                    x=["Rock (R)", "Mine (M)"],
                    y=[proba[0]*100, proba[1]*100],
                    marker_color=["#f59e0b","#ef4444"],
                    text=[f"{v*100:.1f}%" for v in proba],
                    textposition="outside",
                ))
                fig.update_layout(make_plotly_dark(), height=300, yaxis_range=[0,115],
                                  title="Prediction Probability (%)", margin=dict(t=50,b=20))
                st.plotly_chart(fig, use_container_width=True)

            # Sonar signal chart
            st.markdown("### 📡 Sonar Signal Profile")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=list(range(60)), y=feature_vals,
                mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=4),
                fill="tozeroy", fillcolor=f"rgba({239 if is_mine else 245},{68 if is_mine else 158},{68 if is_mine else 11},0.08)",
            ))
            fig2.update_layout(make_plotly_dark(), height=300,
                               xaxis_title="Frequency Band", yaxis_title="Energy",
                               margin=dict(t=20,b=20))
            st.plotly_chart(fig2, use_container_width=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#475569;font-size:0.8rem;'>"
    "🔊 Sonar Rock vs Mine Classifier · Built with Streamlit · "
    "Dataset: UCI Sonar (208 samples, 60 features)"
    "</p>",
    unsafe_allow_html=True,
)
