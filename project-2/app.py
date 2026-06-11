import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Project 2 – Data Classification | DecodeLabs",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS  (DecodeLabs blueprint palette)
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
#  CUSTOM CSS  (DecodeLabs blueprint palette)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&family=Roboto+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Cards & Metric Boxes */
.card {
    background: rgba(17, 34, 64, 0.6);
    border: 1px solid rgba(30, 90, 160, 0.3);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
}

.card-orange {
    background: rgba(255, 107, 0, 0.05);
    border: 1px solid rgba(255, 107, 0, 0.3);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
}

.metric-box {
    background: #112240;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    transition: transform 0.2s;
}
.metric-box:hover {
    transform: translateY(-2px);
    border-color: #ff6b00;
}
.metric-value {
    font-size: 2.2rem;
    font-weight: 900;
    color: #ff6b00;
    font-family: 'Roboto Mono', monospace;
}
.metric-label {
    font-size: 0.8rem;
    color: #8ab4d4;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 8px;
}

/* Pipeline Banner Elements */
.pipeline-step {
    background: #112240;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 15px;
    text-align: center;
    box-shadow: 0 2px 10px rgba(0,0,0,0.2);
}
.pipeline-arrow {
    font-size: 2rem;
    color: #4a6fa5;
    text-align: center;
    line-height: 80px;
}

/* Prediction Output */
.pred-result {
    background: linear-gradient(135deg, rgba(255,107,0,0.1), rgba(30,90,160,0.1));
    border: 1px solid #ff6b00;
    border-radius: 12px;
    padding: 25px;
    text-align: center;
}
.pred-species {
    font-size: 2.2rem;
    font-weight: 900;
    color: #ff6b00;
    margin-top: 10px;
}

/* Section Titles */
.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #ffffff;
    border-left: 4px solid #ff6b00;
    padding-left: 12px;
    margin-top: 20px;
    margin-bottom: 20px;
    font-family: 'Roboto Mono', monospace;
}

/* Fix Streamlit Tabs specific visibility */
.stTabs [data-baseweb="tab-list"] button {
    font-size: 1rem;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD & PREPARE DATA  (cached)
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    df["target"]  = iris.target
    return df, iris

@st.cache_data
def train_model(test_size, k_value, random_state=42):
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )

    scaler  = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=k_value)
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="weighted")
    cm   = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=iris.target_names,
        output_dict=True
    )
    return model, scaler, X_train_sc, X_test_sc, y_train, y_test, y_pred, acc, f1, cm, report

df, iris = load_data()
CLASS_NAMES  = list(iris.target_names)
FEATURE_NAMES = list(iris.feature_names)
COLORS = ["#1e90ff", "#ff6b00", "#00c896"]


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px 0;'>
        <div style='font-size:2.5rem;'>🤖</div>
        <div style='font-size:1.1rem; font-weight:700; color:#e8f1ff;'>DecodeLabs</div>
        <div style='font-size:0.75rem; color:#8ab4d4; font-family:Roboto Mono;'>Project 2 · Batch 2026</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='color:#8ab4d4; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>⚙ Model Parameters</div>", unsafe_allow_html=True)

    k_value   = st.slider("K Neighbors", 1, 20, 5, 1)
    test_size = st.slider("Test Size", 10, 40, 20, 5,
                          format="%d%%",
                          help="Fraction of data held out for testing")
    
    # قسمة الرقم على 100 لكي يصبح (0.20) وتستقبله الخوارزمية بشكل صحيح
    test_size_float = test_size / 100.0

    st.markdown("---")
    st.markdown("<div style='color:#8ab4d4; font-size:0.8rem; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;'>📊 Visualization</div>", unsafe_allow_html=True)
    x_feature = st.selectbox("X Axis Feature", FEATURE_NAMES, index=0)
    y_feature = st.selectbox("Y Axis Feature", FEATURE_NAMES, index=2)

    st.markdown("---")
    st.markdown("""
    <div style='color:#4a6fa5; font-size:0.75rem; text-align:center;'>
        Iris Dataset · 150 samples · 3 classes · 4 features
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  TRAIN MODEL
# ─────────────────────────────────────────────
(model, scaler,
 X_train_sc, X_test_sc,
 y_train, y_test, y_pred,
 acc, f1, cm, report) = train_model(test_size_float, k_value)


# ═══════════════════════════════════════════════════════════
#  MAIN LAYOUT
# ═══════════════════════════════════════════════════════════

# ── HEADER ──────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 30px 0 10px 0;'>
    <div style='font-size:0.85rem; color:#ff6b00; font-family:Roboto Mono; letter-spacing:2px; text-transform:uppercase; margin-bottom:8px;'>
        DecodeLabs · Industrial Training Kit · Batch 2026
    </div>
    <div style='font-size:2.8rem; font-weight:900; color:#e8f1ff; line-height:1.2;'>
        Data Classification Using AI
    </div>
    <div style='font-size:1rem; color:#8ab4d4; margin-top:8px;'>
        Project 2 — K-Nearest Neighbors on the Iris Benchmark
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── PIPELINE BANNER ─────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns([2, 0.5, 2, 0.5, 2])
with col1:
    st.markdown("""<div class='pipeline-step'>
        <div style='font-size:1.5rem;'>📥</div>
        <div style='font-weight:700; color:#e8f1ff; margin:4px 0;'>INPUT</div>
        <div style='font-size:0.8rem; color:#8ab4d4;'>Iris Dataset<br>Feature Scaling</div>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown("<div class='pipeline-arrow'>→</div>", unsafe_allow_html=True)
with col3:
    st.markdown("""<div class='pipeline-step' style='border-color:#ff6b00;'>
        <div style='font-size:1.5rem;'>⚙️</div>
        <div style='font-weight:700; color:#ff6b00; margin:4px 0;'>PROCESS</div>
        <div style='font-size:0.8rem; color:#8ab4d4;'>Train-Test Split<br>KNN Algorithm</div>
    </div>""", unsafe_allow_html=True)
with col4:
    st.markdown("<div class='pipeline-arrow'>→</div>", unsafe_allow_html=True)
with col5:
    st.markdown("""<div class='pipeline-step'>
        <div style='font-size:1.5rem;'>📋</div>
        <div style='font-weight:700; color:#e8f1ff; margin:4px 0;'>OUTPUT</div>
        <div style='font-size:0.8rem; color:#8ab4d4;'>Confusion Matrix<br>F1 Score</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── METRICS ROW ─────────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.markdown(f"""<div class='metric-box'>
        <div class='metric-value'>{acc*100:.1f}%</div>
        <div class='metric-label'>Accuracy</div>
    </div>""", unsafe_allow_html=True)
with m2:
    st.markdown(f"""<div class='metric-box'>
        <div class='metric-value'>{f1*100:.1f}%</div>
        <div class='metric-label'>F1 Score</div>
    </div>""", unsafe_allow_html=True)
with m3:
    st.markdown(f"""<div class='metric-box'>
        <div class='metric-value'>K={k_value}</div>
        <div class='metric-label'>Neighbors</div>
    </div>""", unsafe_allow_html=True)
with m4:
    n_train = len(y_train)
    st.markdown(f"""<div class='metric-box'>
        <div class='metric-value'>{n_train}</div>
        <div class='metric-label'>Training Samples</div>
    </div>""", unsafe_allow_html=True)
with m5:
    n_test = len(y_test)
    st.markdown(f"""<div class='metric-box'>
        <div class='metric-value'>{n_test}</div>
        <div class='metric-label'>Test Samples</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset Explorer",
    "🧠 Model Results",
    "📈 Visualizations",
    "🔍 K Tuning",
    "🌸 Predict Species",
])


# ════════════════════════════════════════════
#  TAB 1 — DATASET EXPLORER
# ════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-title'>RAW MATERIAL: THE IRIS BENCHMARK</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class='card'>
            <div style='color:#8ab4d4; font-size:0.8rem; text-transform:uppercase;'>Samples</div>
            <div style='font-size:2rem; font-weight:900; color:#ff6b00; font-family:Roboto Mono;'>150</div>
            <div style='color:#c8dff0; font-size:0.85rem;'>Balanced (50 per class)</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class='card'>
            <div style='color:#8ab4d4; font-size:0.8rem; text-transform:uppercase;'>Classes</div>
            <div style='font-size:2rem; font-weight:900; color:#ff6b00; font-family:Roboto Mono;'>3</div>
            <div style='color:#c8dff0; font-size:0.85rem;'>Setosa · Versicolor · Virginica</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class='card'>
            <div style='color:#8ab4d4; font-size:0.8rem; text-transform:uppercase;'>Dimensions</div>
            <div style='font-size:2rem; font-weight:900; color:#ff6b00; font-family:Roboto Mono;'>4</div>
            <div style='color:#c8dff0; font-size:0.85rem;'>Sepal & Petal (Length · Width)</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("#### Sample Data (first 10 rows)")
    display_df = df.drop(columns=["target"]).head(10)
    st.dataframe(
        display_df,
        width='stretch'
    )

    st.markdown("#### Statistical Summary")
    st.dataframe(df[FEATURE_NAMES].describe().round(3), use_container_width=True)

    st.markdown("#### Class Distribution")
    fig, ax = plt.subplots(figsize=(6, 3), facecolor="none")
    counts = df["species"].value_counts()
    bars = ax.bar(counts.index, counts.values, color=COLORS, edgecolor="#1e3a5f", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", color="white", fontweight="bold")
    ax.set_facecolor("none")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e3a5f")
    ax.set_ylabel("Count", color="white")
    ax.set_title("Samples per Class", color="white", fontweight="bold")
    st.pyplot(fig, use_container_width=True)
    plt.close()


# ════════════════════════════════════════════
#  TAB 2 — MODEL RESULTS
# ════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-title'>OUTPUT VALIDATION</div>", unsafe_allow_html=True)

    col_cm, col_rep = st.columns([1, 1])

    # ── Confusion Matrix ──
    with col_cm:
        st.markdown("##### Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4), facecolor="none")
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
            linewidths=0.5,
            linecolor="#1e3a5f",
            annot_kws={"size": 16, "weight": "bold", "color": "white"},
        )
        ax.set_xlabel("Predicted Label", color="white", fontsize=11)
        ax.set_ylabel("True Label", color="white", fontsize=11)
        ax.set_title("Confusion Matrix", color="white", fontweight="bold")
        ax.tick_params(colors="white")
        ax.set_facecolor("none")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ── Classification Report ──
    with col_rep:
        st.markdown("##### Per-Class Metrics")
        rows = []
        for cls in CLASS_NAMES:
            r = report[cls]
            rows.append({
                "Class":     cls.capitalize(),
                "Precision": f"{r['precision']:.3f}",
                "Recall":    f"{r['recall']:.3f}",
                "F1-Score":  f"{r['f1-score']:.3f}",
                "Support":   int(r["support"]),
            })
        rep_df = pd.DataFrame(rows)
        st.dataframe(rep_df, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""<div class='card-orange'>
            <div style='color:#ff6b00; font-size:0.8rem; text-transform:uppercase; font-family:Roboto Mono;'>Overall Performance</div>
            <br>
            <div style='display:flex; justify-content:space-around;'>
                <div style='text-align:center;'>
                    <div style='font-size:1.8rem; font-weight:900; color:#e8f1ff; font-family:Roboto Mono;'>{acc*100:.1f}%</div>
                    <div style='color:#8ab4d4; font-size:0.8rem;'>Accuracy</div>
                </div>
                <div style='text-align:center;'>
                    <div style='font-size:1.8rem; font-weight:900; color:#ff6b00; font-family:Roboto Mono;'>{f1*100:.1f}%</div>
                    <div style='color:#8ab4d4; font-size:0.8rem;'>Weighted F1</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

    # ── Correct vs Wrong ──
    n_correct = int(np.sum(y_test == y_pred))
    n_wrong   = int(np.sum(y_test != y_pred))
    st.markdown("##### Prediction Breakdown")
    fig, ax = plt.subplots(figsize=(6, 2.5), facecolor="none")
    ax.barh(["Correct", "Wrong"], [n_correct, n_wrong],
            color=["#00c896", "#ff4444"], edgecolor="#1e3a5f")
    for i, v in enumerate([n_correct, n_wrong]):
        ax.text(v + 0.1, i, str(v), va="center", color="white", fontweight="bold")
    ax.set_facecolor("none")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e3a5f")
    ax.set_xlim(0, n_test + 2)
    ax.set_title("Test Set Predictions", color="white", fontweight="bold")
    st.pyplot(fig, use_container_width=True)
    plt.close()


# ════════════════════════════════════════════
#  TAB 3 — VISUALIZATIONS
# ════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-title'>DATA VISUALIZATIONS</div>", unsafe_allow_html=True)

    v1, v2 = st.columns(2)

    # ── Scatter Plot ──
    with v1:
        st.markdown(f"##### {x_feature} vs {y_feature}")
        fig, ax = plt.subplots(figsize=(5, 4), facecolor="none")
        xi = FEATURE_NAMES.index(x_feature)
        yi = FEATURE_NAMES.index(y_feature)
        for i, (cls, col) in enumerate(zip(CLASS_NAMES, COLORS)):
            mask = iris.target == i
            ax.scatter(
                iris.data[mask, xi],
                iris.data[mask, yi],
                c=col, label=cls.capitalize(),
                s=70, alpha=0.85, edgecolors="#1e3a5f", linewidth=0.5
            )
        ax.set_xlabel(x_feature, color="white")
        ax.set_ylabel(y_feature, color="white")
        ax.set_title("Feature Space", color="white", fontweight="bold")
        ax.legend(facecolor="#112240", edgecolor="#1e3a5f", labelcolor="white", fontsize=9)
        ax.set_facecolor("#0d1b2a")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e3a5f")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ── Pairplot heatmap (correlation) ──
    with v2:
        st.markdown("##### Feature Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(5, 4), facecolor="none")
        corr = df[FEATURE_NAMES].corr()
        sns.heatmap(
            corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax, linewidths=0.5, linecolor="#1e3a5f",
            annot_kws={"size": 10, "color": "white"},
            vmin=-1, vmax=1
        )
        ax.set_title("Pearson Correlation", color="white", fontweight="bold")
        ax.tick_params(colors="white", labelsize=8)
        ax.set_facecolor("none")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ── Box plots ──
    st.markdown("##### Feature Distribution by Class")
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), facecolor="none")
    for i, (feat, ax) in enumerate(zip(FEATURE_NAMES, axes)):
        data_by_class = [df[df["target"] == j][feat].values for j in range(3)]
        bp = ax.boxplot(
            data_by_class,
            patch_artist=True,
            medianprops=dict(color="#ff6b00", linewidth=2),
            whiskerprops=dict(color="white"),
            capprops=dict(color="white"),
            flierprops=dict(markerfacecolor="#ff6b00", marker="o", markersize=4),
        )
        for patch, col in zip(bp["boxes"], COLORS):
            patch.set_facecolor(col)
            patch.set_alpha(0.7)
        ax.set_title(feat.replace(" (cm)", ""), color="white", fontsize=9, fontweight="bold")
        ax.set_xticklabels(["Setosa", "Versic.", "Virgin."], color="white", fontsize=7)
        ax.tick_params(colors="white")
        ax.set_facecolor("#0d1b2a")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e3a5f")
    fig.patch.set_facecolor("none")
    st.pyplot(fig, use_container_width=True)
    plt.close()


# ════════════════════════════════════════════
#  TAB 4 — K TUNING  (Elbow Curve)
# ════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-title'>TUNING THE ENGINE: CHOOSING K</div>", unsafe_allow_html=True)

    @st.cache_data
    def compute_k_curve(test_size, max_k=20):
        iris_ = load_iris()
        X_, y_ = iris_.data, iris_.target
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_, y_, test_size=test_size, random_state=42, shuffle=True
        )
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)
        k_vals, acc_vals, err_vals = [], [], []
        for k in range(1, max_k + 1):
            m = KNeighborsClassifier(n_neighbors=k)
            m.fit(X_tr, y_tr)
            a = accuracy_score(y_te, m.predict(X_te))
            k_vals.append(k)
            acc_vals.append(a)
            err_vals.append(1 - a)
        return k_vals, acc_vals, err_vals

    k_vals, acc_vals, err_vals = compute_k_curve(test_size_float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor="none")

    # Accuracy curve
    ax = axes[0]
    ax.plot(k_vals, [v*100 for v in acc_vals],
            color="#1e90ff", linewidth=2.5, marker="o",
            markerfacecolor="#ff6b00", markersize=7)
    ax.axvline(k_value, color="#ff6b00", linestyle="--", linewidth=1.5,
               label=f"Current K={k_value}")
    ax.set_xlabel("K Value", color="white")
    ax.set_ylabel("Accuracy (%)", color="white")
    ax.set_title("Accuracy vs K", color="white", fontweight="bold")
    ax.set_facecolor("#0d1b2a")
    ax.tick_params(colors="white")
    for spine in ax.spines.values(): spine.set_edgecolor("#1e3a5f")
    ax.legend(facecolor="#112240", edgecolor="#1e3a5f", labelcolor="white")
    ax.set_xticks(k_vals)

    # Error curve (Elbow)
    ax = axes[1]
    ax.plot(k_vals, [v*100 for v in err_vals],
            color="#ff4444", linewidth=2.5, marker="o",
            markerfacecolor="#ff6b00", markersize=7)
    best_k = k_vals[err_vals.index(min(err_vals))]
    ax.axvline(best_k, color="#00c896", linestyle="--", linewidth=1.5,
               label=f"Best K={best_k}")
    ax.axvline(k_value, color="#ff6b00", linestyle="--", linewidth=1.5, alpha=0.7,
               label=f"Current K={k_value}")
    ax.set_xlabel("K Value", color="white")
    ax.set_ylabel("Error Rate (%)", color="white")
    ax.set_title("Error Rate vs K  (The Elbow)", color="white", fontweight="bold")
    ax.set_facecolor("#0d1b2a")
    ax.tick_params(colors="white")
    for spine in ax.spines.values(): spine.set_edgecolor("#1e3a5f")
    ax.legend(facecolor="#112240", edgecolor="#1e3a5f", labelcolor="white")
    ax.set_xticks(k_vals)

    fig.patch.set_facecolor("none")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown(f"""<div class='card'>
        <span class='badge'>Analysis</span><br><br>
        <div style='color:#c8dff0;'>
            • Best K found: <span style='color:#00c896; font-weight:700;'>K = {best_k}</span> 
            with error rate <span style='color:#ff6b00;'>{min(err_vals)*100:.1f}%</span><br>
            • Current K: <span style='color:#ff6b00; font-weight:700;'>K = {k_value}</span> 
            → Accuracy: <span style='color:#1e90ff;'>{acc_vals[k_value-1]*100:.1f}%</span><br>
            • K=1 risks <span style='color:#ff4444;'>overfitting</span> (noise-sensitive) · 
            High K risks <span style='color:#ff4444;'>underfitting</span> (too generic)
        </div>
    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════
#  TAB 5 — LIVE PREDICTOR
# ════════════════════════════════════════════
with tab5:
    st.markdown("<div class='section-title'>🌸 PREDICT A NEW IRIS SAMPLE</div>", unsafe_allow_html=True)

    st.markdown("""<div class='card' style='margin-bottom:20px;'>
        <div style='color:#8ab4d4; font-size:0.9rem;'>
            Enter the four measurements below and the trained KNN model will predict the Iris species in real time.
        </div>
    </div>""", unsafe_allow_html=True)

    p1, p2 = st.columns(2)
    with p1:
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.4, 0.1)
        sepal_width  = st.slider("Sepal Width (cm)",  2.0, 4.5, 3.4, 0.1)
    with p2:
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.7, 0.1)
        petal_width  = st.slider("Petal Width (cm)",  0.1, 2.5, 1.5, 0.1)

    sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    sample_sc = scaler.transform(sample)
    pred_idx  = model.predict(sample_sc)[0]
    pred_name = CLASS_NAMES[pred_idx].capitalize()
    pred_proba = model.predict_proba(sample_sc)[0]

    EMOJIS = ["🌸", "🌼", "🌺"]
    emoji  = EMOJIS[pred_idx]

    st.markdown(f"""
    <div class='pred-result'>
        <div style='color:#8ab4d4; font-size:0.85rem; font-family:Roboto Mono; letter-spacing:1px;'>PREDICTED SPECIES</div>
        <div class='pred-species'>{emoji} Iris {pred_name}</div>
        <div style='color:#c8dff0; margin-top:8px; font-size:0.9rem;'>
            Using KNN (K={k_value}) with StandardScaler preprocessing
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("##### Confidence per Class")
    fig, ax = plt.subplots(figsize=(7, 2.5), facecolor="none")
    bars = ax.barh(
        [f"Iris {n.capitalize()}" for n in CLASS_NAMES],
        pred_proba * 100,
        color=COLORS, edgecolor="#1e3a5f"
    )
    for bar, val in zip(bars, pred_proba):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val*100:.1f}%", va="center", color="white", fontweight="bold")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Confidence (%)", color="white")
    ax.set_facecolor("none")
    ax.tick_params(colors="white")
    for spine in ax.spines.values(): spine.set_edgecolor("#1e3a5f")
    fig.patch.set_facecolor("none")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Quick-fill buttons
    st.markdown("#### Quick Test Samples")
    qc1, qc2, qc3 = st.columns(3)
    with qc1:
        st.markdown("""<div class='card'>
            <div style='color:#1e90ff; font-weight:700;'>🌸 Setosa Example</div>
            <div style='color:#8ab4d4; font-size:0.8rem; font-family:Roboto Mono;'>
                SL=5.1 · SW=3.5 · PL=1.4 · PW=0.2
            </div>
        </div>""", unsafe_allow_html=True)
    with qc2:
        st.markdown("""<div class='card'>
            <div style='color:#ff6b00; font-weight:700;'>🌼 Versicolor Example</div>
            <div style='color:#8ab4d4; font-size:0.8rem; font-family:Roboto Mono;'>
                SL=7.0 · SW=3.2 · PL=4.7 · PW=1.4
            </div>
        </div>""", unsafe_allow_html=True)
    with qc3:
        st.markdown("""<div class='card'>
            <div style='color:#00c896; font-weight:700;'>🌺 Virginica Example</div>
            <div style='color:#8ab4d4; font-size:0.8rem; font-family:Roboto Mono;'>
                SL=6.3 · SW=3.3 · PL=6.0 · PW=2.5
            </div>
        </div>""", unsafe_allow_html=True)


# ── FOOTER ──────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center; color:#2a4a7a; font-size:0.8rem; border-top:1px solid #1e3a5f; padding-top:16px;'>
    DecodeLabs · Industrial Training Kit · Batch 2026 · Project 2: Data Classification Using AI
</div>
""", unsafe_allow_html=True)