"""Sonar Rock vs Mine Classifier - Streamlit app.

Trains the six models of the project (Logistic Regression, linear SVM, RBF SVM, KNN, Decision Tree, ANN)
and lets the user compare them and classify new sonar signals.

Run from the project folder:  streamlit run app/app.py
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, RESULTS_DIR = ROOT / "data", ROOT / "results"

st.set_page_config(page_title="Sonar Rock vs Mine Classifier", page_icon="🔊", layout="wide", initial_sidebar_state="expanded")

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0d1525 50%, #0a0e1a 100%); color: #e2e8f0; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important; border-right: 1px solid rgba(99,102,241,0.2); }
.metric-card { background: linear-gradient(135deg, rgba(99,102,241,0.1), rgba(168,85,247,0.1)); border: 1px solid rgba(99,102,241,0.3); border-radius: 16px; padding: 20px; text-align: center; }
.metric-card h2 { font-size: 2.2rem; font-weight: 800; margin: 0; background: linear-gradient(135deg, #818cf8, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.metric-card p  { color: #94a3b8; font-size: 0.8rem; margin: 4px 0 0 0; text-transform: uppercase; letter-spacing: 1px; }
.hero-banner { background: linear-gradient(135deg, rgba(99,102,241,0.15) 0%, rgba(168,85,247,0.15) 100%); border: 1px solid rgba(99,102,241,0.3); border-radius: 20px; padding: 32px 40px; margin-bottom: 28px; text-align: center; }
.hero-banner h1 { font-size: 2.5rem; font-weight: 800; background: linear-gradient(135deg, #818cf8, #a78bfa, #38bdf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0 0 8px 0; }
.hero-banner p  { color: #94a3b8; font-size: 1rem; margin: 0; }
.predict-box { border: 2px solid rgba(16,185,129,0.3); border-radius: 20px; padding: 30px; text-align: center; margin-top: 20px; }
.predict-rock { border-color: rgba(245,158,11,0.5); background: linear-gradient(135deg, rgba(245,158,11,0.08), rgba(234,88,12,0.08)); }
.predict-mine { border-color: rgba(239,68,68,0.5);  background: linear-gradient(135deg, rgba(239,68,68,0.08),  rgba(220,38,38,0.08)); }
.predict-label { font-size: 3rem; font-weight: 900; margin: 0; }
.predict-sub { color: #94a3b8; font-size: 0.9rem; margin-top: 8px; }
.stButton>button { background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; color: white !important; border: none !important; border-radius: 10px !important; font-weight: 600 !important; }
div[data-testid="stTabs"] button { color: #94a3b8 !important; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #818cf8 !important; border-bottom-color: #818cf8 !important; }
h2, h3 { color: #e2e8f0 !important; }
label { color: #cbd5e1 !important; }
</style>
""", unsafe_allow_html=True)

MODEL_NAMES = ["Logistic Regression", "SVM (Linear)", "SVM (RBF)", "KNN", "Decision Tree", "ANN"]
NOTEBOOK_KEYS = {"Logistic Regression": "logistic_regression", "SVM (Linear)": "svm_linear", "SVM (RBF)": "svm_rbf",
                 "KNN": "knn", "Decision Tree": "decision_tree", "ANN": "ann"}
USES_SCALER = {"Logistic Regression": False, "SVM (Linear)": True, "SVM (RBF)": True, "KNN": True, "Decision Tree": False, "ANN": True}


# ── Data ─────────────────────────────────────────────────────────────────────
def to_wide(raw_bytes: bytes) -> pd.DataFrame:
    """Return a 208 x 61 table (columns 0-59 = energy, column 60 = 'M'/'R') from either supported file format."""
    probe = pd.read_csv(io.BytesIO(raw_bytes))
    if {"ping_id", "sequence_index", "energy", "label"} <= set(probe.columns):          # long (timestamp) format
        wide = probe.pivot(index="ping_id", columns="sequence_index", values="energy")
        wide.columns = range(wide.shape[1])
        wide[wide.shape[1]] = probe.groupby("ping_id")["label"].first()
        df = wide.reset_index(drop=True)
    else:                                                                              # original wide format, no header
        df = pd.read_csv(io.BytesIO(raw_bytes), header=None)
    if df.shape[1] != 61:
        raise ValueError(f"Expected 60 feature columns + 1 label column, found {df.shape[1]} columns.")
    df.columns = range(61)
    if not set(df[60].unique()) <= {"M", "R"}:
        raise ValueError("The last column must contain only the labels M (Mine) and R (Rock).")
    return df.astype({c: float for c in range(60)})


@st.cache_data
def load_default_data():
    for name in ("sonar.csv", "sonar_signal_flow_timeseries.csv"):
        path = DATA_DIR / name
        if path.exists():
            return to_wide(path.read_bytes())
    return None


@st.cache_data
def load_notebook_results():
    out = {}
    for model, key in NOTEBOOK_KEYS.items():
        path = RESULTS_DIR / f"{key}.json"
        if path.exists():
            out[model] = json.loads(path.read_text())
    return out


# ── Models ───────────────────────────────────────────────────────────────────
class ANNWrapper:
    """Makes the Keras model behave like a scikit-learn classifier."""
    def __init__(self, model):
        self.model = model

    def predict(self, X):
        return (self.model.predict(X, verbose=0).ravel() > 0.5).astype(int)

    def predict_proba(self, X):
        p = self.model.predict(X, verbose=0).ravel()
        return np.column_stack([1.0 - p, p])


class ModelPipeline:
    """A model together with its own preprocessing (scaler, if the notebook used one)."""
    def __init__(self, model, scaler=None):
        self.model, self.scaler = model, scaler

    def _prep(self, X):
        return self.scaler.transform(X) if self.scaler is not None else X

    def predict(self, X):
        return self.model.predict(self._prep(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self._prep(X))


def build_classical(name):
    return {
        "Logistic Regression": LogisticRegression(),
        "SVM (Linear)": SVC(kernel="linear", C=1, probability=True, random_state=1),
        "SVM (RBF)": SVC(kernel="rbf", C=1, gamma="scale", probability=True, random_state=1),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, min_samples_split=2, random_state=1),
    }[name]


def evaluate(name, fitted, scaler, Xtr, Xte, ytr, yte, extra):
    """Score a fitted model (already wrapped with the right preprocessing) on train and test data."""
    pipe = ModelPipeline(fitted, scaler)
    preds = pipe.predict(Xte)
    proba = pipe.predict_proba(Xte)[:, 1]
    res = {
        "train_acc": accuracy_score(ytr, pipe.predict(Xtr)), "test_acc": accuracy_score(yte, preds),
        "cm": confusion_matrix(yte, preds, labels=[0, 1]), "report": classification_report(yte, preds, output_dict=True, zero_division=0),
        "roc_auc": roc_auc_score(yte, proba), "X_test": Xte, "y_test": yte, "n_train": len(ytr), "n_test": len(yte), **extra,
    }
    return res, pipe


@st.cache_resource(show_spinner=False)
def train_models(X, y, labels, protocol, test_size, seed):
    """Train all six models. Protocol 'notebook' reproduces the notebooks (90/10 split for the classical models, 80/20 for the ANN)."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    results, trained = {}, {}
    if protocol == "notebook":
        split_classic, split_ann = (0.1, 1), (0.2, 42)
    else:
        split_classic = split_ann = (test_size, seed)

    def split(cfg, strat):
        idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=cfg[0], random_state=cfg[1], stratify=strat)
        return X[idx_train], X[idx_test], y[idx_train], y[idx_test]

    # The classical notebooks stratify on the letters M/R, the ANN notebook on the 0/1 codes; the split depends on the
    # class order, so both are reproduced here to obtain exactly the notebook splits.
    Xtr, Xte, ytr, yte = split(split_classic, labels)
    scaler = StandardScaler().fit(Xtr)
    for name in MODEL_NAMES[:-1]:
        sc = scaler if USES_SCALER[name] else None
        model = build_classical(name)
        model.fit(sc.transform(Xtr) if sc else Xtr, ytr)
        results[name], trained[name] = evaluate(name, model, sc, Xtr, Xte, ytr, yte, {"split": f"{int((1 - split_classic[0]) * 100)}/{int(split_classic[0] * 100)}, seed {split_classic[1]}"})

    # ANN: same architecture and seed as notebook 06 (seed 3 -> reproducible results)
    Xtr, Xte, ytr, yte = split(split_ann, y if protocol == "notebook" else labels)
    scaler_ann = StandardScaler().fit(Xtr)
    keras.utils.set_random_seed(3)
    ann = keras.Sequential([layers.Input(shape=(60,)), layers.Dense(25, activation="relu"), layers.Dense(1, activation="sigmoid")])
    ann.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    ann.fit(scaler_ann.transform(Xtr), ytr, epochs=100, verbose=0)
    results["ANN"], trained["ANN"] = evaluate("ANN", ANNWrapper(ann), scaler_ann, Xtr, Xte, ytr, yte, {"split": f"{int((1 - split_ann[0]) * 100)}/{int(split_ann[0] * 100)}, seed {split_ann[1]}"})
    return results, trained


def plotly_dark():
    return dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)", font=dict(color="#94a3b8", family="Inter"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)"))


def metric_card(col, value, label):
    col.markdown(f'<div class="metric-card"><h2>{value}</h2><p>{label}</p></div>', unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔊 Sonar Classifier")
    st.markdown("---")
    st.markdown("**📂 Dataset**")
    source = st.radio("Source", ["Use bundled sonar data", "Upload CSV"], label_visibility="collapsed")
    df = None
    if source == "Upload CSV":
        up = st.file_uploader("Upload a sonar CSV", type=["csv"], help="Either the original file (no header, 61 columns: 60 energies + M/R) or the long timestamp format (ping_id, sequence_index, energy, label).")
        if up is not None:
            try:
                df = to_wide(up.getvalue())
                st.success(f"✅ Loaded {len(df)} rows")
            except Exception as exc:
                st.error(f"❌ {exc}")
    else:
        df = load_default_data()
        if df is not None:
            st.success(f"✅ Bundled dataset ready ({len(df)} rows)")
        else:
            st.error("❌ Bundled data not found in the data/ folder. Please upload a CSV.")

    st.markdown("---")
    st.markdown("**⚙️ Evaluation protocol**")
    protocol_label = st.radio("Protocol", ["Notebook protocol", "Custom shared split"], label_visibility="collapsed",
                              help="Notebook protocol reproduces the project results: classical models use a 90/10 split (seed 1) and the ANN an 80/20 split (seed 42). "
                                   "Custom shared split trains every model on the split chosen below.")
    protocol = "notebook" if protocol_label == "Notebook protocol" else "custom"
    test_size, random_seed = 0.2, 42
    if protocol == "custom":
        test_size = st.slider("Test split", 0.05, 0.5, 0.2, 0.05)
        random_seed = int(st.number_input("Random seed", value=42, step=1))
    train_btn = st.button("🚀 Train All Models", width="stretch")

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""<div class="hero-banner"><h1>🔊 Sonar Rock vs Mine Classifier</h1>
<p>Train and compare 6 models on 60-band sonar energy data • Classify new signals</p></div>""", unsafe_allow_html=True)

if df is None:
    st.info("👈 Load or upload a dataset from the sidebar to get started.")
    st.stop()

X = df.iloc[:, :60].values.astype(float)
y = (df[60] == "M").astype(int).values   # Mine = 1, Rock = 0
config = (len(df), protocol, test_size, random_seed, float(X.sum()))

if "results" not in st.session_state:
    st.session_state.results = None
if train_btn:
    with st.spinner("Training all models (the ANN takes about 15 seconds)…"):
        results, trained = train_models(X, y, np.array(df[60].tolist()), protocol, test_size, random_seed)
    st.session_state.update(results=results, trained=trained, trained_config=config)
    st.success("✅ All models trained.")
if st.session_state.results is not None and st.session_state.get("trained_config") != config:
    st.warning("Dataset or evaluation settings changed since training. Press **Train All Models** to refresh the results.")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Model Comparison", "🔬 Detailed Analysis", "🎯 Live Prediction"])

# ── Tab 1: Overview ──────────────────────────────────────────────────────────
with tab1:
    r_count, m_count = int((y == 0).sum()), int((y == 1).sum())
    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [(c1, len(df), "Total Samples"), (c2, 60, "Features"), (c3, r_count, "🪨 Rock Samples"), (c4, m_count, "⚠️ Mine Samples")]:
        metric_card(col, val, lbl)
    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown("### Class Distribution")
        fig = go.Figure(go.Pie(labels=["Rock (R)", "Mine (M)"], values=[r_count, m_count], marker_colors=["#f59e0b", "#ef4444"], hole=0.5, textfont_size=14))
        fig.update_layout(**plotly_dark(), height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("### Mean Energy Profile by Class")
        fig2 = go.Figure()
        for lab, colour, nm in [("R", "#f59e0b", "Rock (R)"), ("M", "#ef4444", "Mine (M)")]:
            fig2.add_trace(go.Scatter(x=list(range(60)), y=df[df[60] == lab].iloc[:, :60].mean().values, mode="lines", name=nm, line=dict(color=colour, width=2.5)))
        fig2.update_layout(**plotly_dark(), height=300, margin=dict(t=20, b=20), xaxis_title="Frequency band index", yaxis_title="Mean energy")
        st.plotly_chart(fig2, width="stretch")
    st.markdown("### 📋 Dataset Preview")
    preview = df.copy()
    preview.columns = [f"F{i}" for i in range(60)] + ["Label"]
    st.dataframe(preview.head(10), width="stretch")
    st.markdown("### 🧬 Statistical Measures by Class")
    st.dataframe(df.groupby(60).mean().rename(columns=lambda c: f"F{c}"), width="stretch")
    st.caption("Note: the bundled file is sorted by class (Rocks first, then Mines). Splits are therefore always shuffled and stratified.")

# ── Tab 2: Comparison ────────────────────────────────────────────────────────
with tab2:
    if st.session_state.results is None:
        st.info("👈 Click **Train All Models** in the sidebar first.")
    else:
        results = st.session_state.results
        names = list(results)
        train_accs = [results[n]["train_acc"] * 100 for n in names]
        test_accs = [results[n]["test_acc"] * 100 for n in names]
        aucs = [results[n]["roc_auc"] for n in names]
        best = max(range(len(names)), key=lambda i: (test_accs[i], aucs[i]))     # highest test accuracy, ROC-AUC breaks ties
        st.markdown(f"### 🏆 Highest test accuracy: **{names[best]}**, {test_accs[best]:.1f}%")
        st.caption("Test sets are small (21 to 42 samples; one sample is worth 2.4 to 4.8 points), so differences of a few points between the best models are not statistically significant.")

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Train", x=names, y=train_accs, marker_color="#6366f1", opacity=0.7, text=[f"{v:.1f}%" for v in train_accs], textposition="outside"))
        fig.add_trace(go.Bar(name="Test", x=names, y=test_accs, marker_color="#a78bfa", text=[f"{v:.1f}%" for v in test_accs], textposition="outside"))
        fig.update_layout(**plotly_dark(), barmode="group", height=380, yaxis_range=[0, 115], title="Train vs Test Accuracy (%)", margin=dict(t=50, b=20))
        st.plotly_chart(fig, width="stretch")

        fig2 = go.Figure(go.Bar(x=names, y=[a * 100 for a in aucs], marker_color="#38bdf8", text=[f"{a * 100:.1f}%" for a in aucs], textposition="outside"))
        fig2.update_layout(**plotly_dark(), height=320, title="ROC-AUC (%)", yaxis_range=[0, 115], margin=dict(t=50, b=20))
        st.plotly_chart(fig2, width="stretch")

        summary = pd.DataFrame({
            "Model": names, "Split (train/test %)": [results[n]["split"] for n in names], "Test samples": [results[n]["n_test"] for n in names],
            "Train Acc %": [f"{v:.2f}" for v in train_accs], "Test Acc %": [f"{v:.2f}" for v in test_accs], "ROC-AUC": [f"{a:.4f}" for a in aucs],
            "Overfit gap (pts)": [f"{a - b:.2f}" for a, b in zip(train_accs, test_accs)],
            "Mines missed": [int(results[n]["cm"][1, 0]) for n in names], "Rocks flagged": [int(results[n]["cm"][0, 1]) for n in names],
        })
        st.dataframe(summary, width="stretch", hide_index=True)

        nb = load_notebook_results()
        if nb:
            st.markdown("---")
            st.markdown("### 📓 Results stored by the executed notebooks")
            st.caption("Read from the results/ folder. The table above should match it when the Notebook protocol is selected.")
            st.dataframe(pd.DataFrame({
                "Model": list(nb), "Train Acc %": [f"{nb[m]['train_acc'] * 100:.2f}" for m in nb], "Test Acc %": [f"{nb[m]['test_acc'] * 100:.2f}" for m in nb],
                "Test samples": [nb[m]["n_test"] for m in nb], "Mines missed": [nb[m]["mines_missed"] for m in nb]}), width="stretch", hide_index=True)

# ── Tab 3: Detailed analysis ─────────────────────────────────────────────────
with tab3:
    if st.session_state.results is None:
        st.info("👈 Train the models first.")
    else:
        results, trained = st.session_state.results, st.session_state.trained
        sel = st.selectbox("Select model", list(results))
        res = results[sel]
        c1, c2, c3 = st.columns(3)
        metric_card(c1, f'{res["train_acc"] * 100:.1f}%', "Train Accuracy")
        metric_card(c2, f'{res["test_acc"] * 100:.1f}%', "Test Accuracy")
        metric_card(c3, f'{res["roc_auc"]:.4f}', "ROC-AUC")
        st.markdown("<br>", unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.markdown("### Confusion Matrix")
            fig = px.imshow(res["cm"], labels=dict(x="Predicted", y="Actual", color="Count"), x=["Rock (R)", "Mine (M)"], y=["Rock (R)", "Mine (M)"],
                            color_continuous_scale=[[0, "#0f172a"], [1, "#818cf8"]], text_auto=True)
            fig.update_layout(**plotly_dark(), height=320, margin=dict(t=30, b=20))
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Test set: {res['n_test']} samples ({res['split']}).")
        with right:
            st.markdown("### Classification Report")
            rpt = res["report"]
            rows = [{"Class": lbl, "Precision": f'{rpt[k]["precision"]:.3f}', "Recall": f'{rpt[k]["recall"]:.3f}', "F1-Score": f'{rpt[k]["f1-score"]:.3f}', "Support": int(rpt[k]["support"])}
                    for k, lbl in [("0", "Rock (R)"), ("1", "Mine (M)"), ("macro avg", "Macro Avg")]]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        if sel == "Decision Tree":
            st.markdown("### Feature Importances (Top 20)")
            importances = trained[sel].model.feature_importances_            # the wrapper holds the tree in .model
            top = np.argsort(importances)[::-1][:20]
            fig = go.Figure(go.Bar(x=[f"F{i}" for i in top], y=importances[top], marker_color="#a78bfa"))
            fig.update_layout(**plotly_dark(), height=320, title="Top 20 feature importances", margin=dict(t=50, b=20))
            st.plotly_chart(fig, width="stretch")

        st.markdown("### 2D Projection of the Test Samples (PCA)")
        Xv, yv = res["X_test"], res["y_test"]
        Z = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(Xv))
        preds = trained[sel].predict(Xv)
        dfp = pd.DataFrame(Z, columns=["PC1", "PC2"])
        dfp["Prediction"] = np.where(preds == 1, "Mine (M)", "Rock (R)")
        dfp["Actual"] = np.where(yv == 1, "Mine (M)", "Rock (R)")
        dfp["Correct"] = dfp["Prediction"] == dfp["Actual"]
        fig = px.scatter(dfp, x="PC1", y="PC2", color="Prediction", symbol="Actual", color_discrete_map={"Mine (M)": "#ef4444", "Rock (R)": "#f59e0b"},
                         title=f"{sel}: test samples projected to 2 principal components", hover_data=["Correct"])
        fig.update_layout(**plotly_dark(), height=480)
        st.plotly_chart(fig, width="stretch")
        st.info("💡 Symbols show the **actual** class and colours the **prediction**. The PCA is only a visual aid; the models use all 60 features.")

# ── Tab 4: Live prediction ───────────────────────────────────────────────────
with tab4:
    if st.session_state.results is None:
        st.info("👈 Train the models first.")
    else:
        trained = st.session_state.trained
        sel_model = st.selectbox("Model to use for prediction", list(trained), key="pred_model")
        st.markdown("---")
        method = st.radio("Input method", ["Pick a sample from the dataset", "Paste comma-separated values", "Manual sliders"])
        feature_vals, true_label = None, None
        if method == "Manual sliders":
            st.markdown("**Adjust the 60 sonar energy values:**")
            cols = st.columns(6)
            feature_vals = np.array([cols[i % 6].slider(f"F{i}", 0.0, 1.0, 0.05, 0.001, key=f"sl_{i}", label_visibility="collapsed") for i in range(60)])
            st.caption("F0 to F59, left to right, top to bottom")
        elif method == "Paste comma-separated values":
            pasted = st.text_area("Paste 60 comma-separated numbers:", height=120, placeholder="0.02, 0.037, 0.043, … (60 values)")
            if pasted.strip():
                try:
                    vals = [float(v) for v in pasted.replace("\n", " ").replace(";", ",").split(",") if v.strip()]
                    if len(vals) != 60:
                        st.error(f"Expected 60 values, got {len(vals)}.")
                    else:
                        feature_vals = np.array(vals)
                except ValueError:
                    st.error("Could not parse the values: use numbers separated by commas.")
        else:
            idx = int(st.number_input(f"Sample index (0 to {len(df) - 1})", 0, len(df) - 1, 0, 1))
            feature_vals = df.iloc[idx, :60].values.astype(float)
            true_label = "Mine (M)" if df.iloc[idx, 60] == "M" else "Rock (R)"
            st.info(f"True label of sample {idx}: **{true_label}**")

        if feature_vals is not None and st.button("🔍 Predict"):
            pipe = trained[sel_model]
            x_in = feature_vals.reshape(1, -1)
            pred = int(pipe.predict(x_in)[0])
            proba = pipe.predict_proba(x_in)[0]
            is_mine = pred == 1
            colour = "#ef4444" if is_mine else "#f59e0b"
            st.markdown(f'<div class="predict-box {"predict-mine" if is_mine else "predict-rock"}"><div class="predict-label" style="color:{colour}">'
                        f'{"MINE ⚠️" if is_mine else "ROCK 🪨"}</div><div class="predict-sub">Predicted by <strong>{sel_model}</strong></div></div>', unsafe_allow_html=True)
            if true_label:
                st.caption("✔ Matches the true label." if (true_label.startswith("Mine")) == is_mine else "✖ Differs from the true label.")
            if (proba[1] > 0.5) != is_mine:
                st.caption("Note: this model's probability estimate and its class decision differ slightly for this input; the class decision is shown.")
            fig = go.Figure(go.Bar(x=["Rock (R)", "Mine (M)"], y=[proba[0] * 100, proba[1] * 100], marker_color=["#f59e0b", "#ef4444"], text=[f"{v * 100:.1f}%" for v in proba], textposition="outside"))
            fig.update_layout(**plotly_dark(), height=300, yaxis_range=[0, 115], title="Estimated class probability (%)", margin=dict(t=50, b=20))
            st.plotly_chart(fig, width="stretch")
            st.markdown("### 📡 Sonar Signal Profile")
            fig2 = go.Figure(go.Scatter(x=list(range(60)), y=feature_vals, mode="lines+markers", line=dict(color=colour, width=2), marker=dict(size=4)))
            fig2.update_layout(**plotly_dark(), height=300, xaxis_title="Frequency band index", yaxis_title="Energy", margin=dict(t=20, b=20))
            st.plotly_chart(fig2, width="stretch")

st.markdown("---")
st.markdown("<p style='text-align:center;color:#64748b;font-size:0.8rem;'>🔊 Sonar Rock vs Mine Classifier · Built with Streamlit · Dataset: UCI Sonar (208 samples, 60 features)</p>", unsafe_allow_html=True)
