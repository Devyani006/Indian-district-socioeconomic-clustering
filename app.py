"""Streamlit dashboard: Indian District Socioeconomic Clustering (NFHS-5, K-Means + PCA).

The dashboard reuses the precomputed outputs of the notebook
(`Indian_Districts_KMeans_PCA.ipynb`) stored in the `Outputs/` folder.
No new clustering model is trained here.
"""
from pathlib import Path

import inspect

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "Outputs"
ASSIGN_FILE = OUT_DIR / "district_cluster_assignments.csv"
PCA_FILE = OUT_DIR / "district_pca_coordinates.csv"
PROFILE_FILE = OUT_DIR / "cluster_profiles.csv"

DISTRICT, STATE, CLUSTER = "District Names", "State/UT", "Cluster"
INDICATORS = [
    "Women literacy (15-49, %)",
    "Improved sanitation (%)",
    "Electricity access (%)",
    "Clean cooking fuel (%)",
    "Health insurance coverage (%)",
    "Institutional births (%)",
]

NAVY, NAVY_2, TEAL, TEXT, MUTED = "#0B1B33", "#12294A", "#14B8A6", "#E6EEF7", "#8FA3BF"
CLUSTER_COLORS = ["#14B8A6", "#F59E0B", "#6366F1", "#F43F5E", "#38BDF8", "#A3E635"]

# Streamlit >= 1.50 uses width='stretch'; older versions use use_container_width.
PLOT_W = ({'width': 'stretch'} if 'width' in inspect.signature(st.plotly_chart).parameters
          else {'use_container_width': True})
DF_W = ({'width': 'stretch'} if 'width' in inspect.signature(st.dataframe).parameters
        else {'use_container_width': True})

st.set_page_config(page_title="Indian District Clustering", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown(
    f"""
<style>
.stApp {{ background: {NAVY}; color: {TEXT}; }}
[data-testid="stSidebar"] {{ background: #081426; border-right: 1px solid #1E3A5F; }}
[data-testid="stHeader"] {{ background: transparent; }}
h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.01em; }}
h1 {{ font-weight: 700; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1300px; }}
.kpi {{ background: {NAVY_2}; border: 1px solid #1E3A5F; border-left: 4px solid {TEAL};
        border-radius: 8px; padding: 14px 16px; height: 100%; }}
.kpi .label {{ color: {MUTED}; font-size: 0.78rem; text-transform: uppercase; letter-spacing: .05em; }}
.kpi .value {{ color: {TEXT}; font-size: 1.7rem; font-weight: 700; margin-top: 4px; }}
.subtle {{ color: {MUTED}; font-size: 0.92rem; }}
.card {{ background: {NAVY_2}; border: 1px solid #1E3A5F; border-radius: 8px; padding: 16px 18px; }}
div[data-testid="stDataFrame"] {{ border: 1px solid #1E3A5F; border-radius: 8px; }}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_data():
    """Load precomputed notebook outputs. Raises FileNotFoundError / ValueError."""
    missing = [p.relative_to(BASE_DIR).as_posix() for p in (ASSIGN_FILE, PCA_FILE, PROFILE_FILE)
               if not p.exists()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    df = pd.read_csv(ASSIGN_FILE)
    pca = pd.read_csv(PCA_FILE)
    prof = pd.read_csv(PROFILE_FILE)
    need = [DISTRICT, STATE, CLUSTER, *INDICATORS]
    absent = [c for c in need if c not in df.columns]
    if absent:
        raise ValueError(f"Missing columns in {ASSIGN_FILE.name}: {absent}")
    if not {DISTRICT, "PC1", "PC2"}.issubset(pca.columns):
        raise ValueError(f"{PCA_FILE.name} must contain {DISTRICT}, PC1, PC2")
    df[CLUSTER] = df[CLUSTER].astype(int)
    pca[CLUSTER] = pca[CLUSTER].astype(int)
    # Some district names repeat across states, so merge on both keys.
    pca = pca.drop_duplicates([DISTRICT, STATE])
    df = df.merge(pca[[DISTRICT, STATE, "PC1", "PC2"]], on=[DISTRICT, STATE], how="left")
    df["Cluster label"] = "Cluster " + df[CLUSTER].astype(str)
    return df, prof


@st.cache_data(show_spinner=False)
def pca_variance(values: np.ndarray):
    """Explained variance of the 2 PCs (descriptive; same PCA as the notebook)."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    p = PCA(n_components=2).fit(StandardScaler().fit_transform(values))
    return p.explained_variance_ratio_


try:
    DF, PROF = load_data()
except (FileNotFoundError, ValueError) as e:
    st.error("The dashboard could not load its data.")
    st.markdown(
        f"Problem: `{e}`\n\nThe app needs these files committed in the repository: "
        "`Outputs/district_cluster_assignments.csv`, `Outputs/district_pca_coordinates.csv`, "
        "`Outputs/cluster_profiles.csv`. Re-run `Indian_Districts_KMeans_PCA.ipynb` to regenerate them."
    )
    st.stop()

CLUSTERS = sorted(DF[CLUSTER].unique())
CMAP = {f"Cluster {c}": CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i, c in enumerate(CLUSTERS)}
CORDER = {"Cluster label": [f"Cluster {c}" for c in CLUSTERS]}


def style(fig, height=420):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=NAVY_2,
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif"), height=height,
        margin=dict(l=10, r=10, t=50, b=10), legend_title_text="",
        title_font=dict(size=16),
    )
    fig.update_xaxes(gridcolor="#1E3A5F", zeroline=False)
    fig.update_yaxes(gridcolor="#1E3A5F", zeroline=False)
    return fig


def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div></div>', unsafe_allow_html=True)


def short(name):
    return name.split(" (")[0]


def csv_bytes(d):
    return d.to_csv(index=False).encode("utf-8")


# ----------------------------------------------------------------- sidebar
st.sidebar.markdown("### District Clustering")
st.sidebar.markdown('<span class="subtle">NFHS-5 · K-Means · PCA</span>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", ["Overview", "District Explorer", "Cluster Analysis",
                                       "Socioeconomic Analysis", "District Comparison"],
                        label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown(
    f'<span class="subtle">{len(DF)} districts · {DF[STATE].nunique()} States/UTs · '
    f'{len(CLUSTERS)} clusters</span>', unsafe_allow_html=True)


# ----------------------------------------------------------------- pages
def page_overview():
    st.title("Indian District Socioeconomic Clustering")
    st.markdown(
        '<p class="subtle">Districts of India grouped by six socioeconomic and health indicators from the '
        "National Family Health Survey-5 (2019-21, provisional district factsheets) using K-Means "
        "clustering, with PCA used to project the six-dimensional space into two dimensions.</p>",
        unsafe_allow_html=True)

    c = st.columns(4)
    kpi(c[0], "Total districts", f"{len(DF):,}")
    kpi(c[1], "Clusters (K-Means)", len(CLUSTERS))
    kpi(c[2], "States / UTs", DF[STATE].nunique())
    var = pca_variance(DF[INDICATORS].to_numpy())
    kpi(c[3], "Variance explained (PC1+PC2)", f"{var.sum()*100:.2f}%")

    st.markdown("#### Average indicator values across all districts")
    means = DF[INDICATORS].mean()
    rows = [st.columns(3), st.columns(3)]
    for i, ind in enumerate(INDICATORS):
        kpi(rows[i // 3][i % 3], short(ind) + " (mean %)", f"{means[ind]:.1f}")
        if i % 3 == 2:
            st.write("")

    left, right = st.columns([1, 1])
    with left:
        counts = DF["Cluster label"].value_counts().reindex(CORDER["Cluster label"]).reset_index()
        counts.columns = ["Cluster", "Districts"]
        fig = px.bar(counts, x="Cluster", y="Districts", color="Cluster", text="Districts",
                     color_discrete_map=CMAP, title="Districts per cluster")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig, 380), **PLOT_W)
    with right:
        fig = px.scatter(DF, x="PC1", y="PC2", color="Cluster label", hover_name=DISTRICT,
                         hover_data={STATE: True, "Cluster label": False},
                         color_discrete_map=CMAP, category_orders=CORDER,
                         title="PCA projection of districts")
        st.plotly_chart(style(fig, 380), **PLOT_W)

    st.markdown("#### Methodology")
    st.markdown(
        "- Features: six NFHS-5 indicators (below), missing values median-imputed and standardised "
        "(`StandardScaler`) in the notebook.\n"
        "- K-Means with K=4 (chosen with the elbow method in the notebook).\n"
        "- PCA to two components for visualisation.\n"
        "- Limitation: literacy refers to women aged 15-49; data are provisional.")
    st.dataframe(pd.DataFrame({"Indicator": INDICATORS}), hide_index=True, **DF_W)


def page_explorer():
    st.title("District Explorer")
    c1, c2, c3 = st.columns([1, 1, 1])
    states = c1.multiselect("State / UT", sorted(DF[STATE].unique()))
    cl = c2.multiselect("Cluster", CLUSTERS, format_func=lambda x: f"Cluster {x}")
    q = c3.text_input("Search district", placeholder="e.g. Pune")
    d = DF
    if states:
        d = d[d[STATE].isin(states)]
    if cl:
        d = d[d[CLUSTER].isin(cl)]
    if q.strip():
        d = d[d[DISTRICT].str.contains(q.strip(), case=False, regex=False)]
    st.markdown(f'<span class="subtle">{len(d)} districts match</span>', unsafe_allow_html=True)
    if d.empty:
        st.warning("No districts match the current filters.")
        return
    cols = [DISTRICT, STATE, CLUSTER, *INDICATORS]
    st.dataframe(d[cols], hide_index=True, **DF_W, height=330)
    st.download_button("Download results (CSV)", csv_bytes(d[cols]), "district_explorer.csv", "text/csv")

    st.markdown("#### District detail")
    d = d.assign(_k=d[DISTRICT] + " — " + d[STATE])
    pick = st.selectbox("Select a district", d["_k"].tolist())
    r = d[d["_k"] == pick].iloc[0]
    st.markdown(f"**{r[DISTRICT]}**, {r[STATE]} — assigned to **Cluster {r[CLUSTER]}**")
    k = st.columns(3)
    for i, ind in enumerate(INDICATORS):
        kpi(k[i % 3], short(ind), f"{r[ind]:.1f}%")
        if i % 3 == 2:
            st.write("")
    mean_c = DF[DF[CLUSTER] == r[CLUSTER]][INDICATORS].mean()
    fig = go.Figure()
    fig.add_bar(x=[short(i) for i in INDICATORS], y=r[INDICATORS].astype(float), name="District",
                marker_color=TEAL)
    fig.add_bar(x=[short(i) for i in INDICATORS], y=mean_c.values, name=f"Cluster {r[CLUSTER]} mean",
                marker_color="#64748B")
    fig.update_layout(barmode="group", title="District vs. its cluster average (%)")
    st.plotly_chart(style(fig, 380), **PLOT_W)


def page_cluster():
    st.title("Cluster Analysis")
    t1, t2, t3 = st.tabs(["Distribution and PCA", "Indicator comparison", "Cluster profiles"])
    with t1:
        l, r = st.columns([2, 3])
        with l:
            counts = DF["Cluster label"].value_counts().reindex(CORDER["Cluster label"]).reset_index()
            counts.columns = ["Cluster", "Districts"]
            fig = px.pie(counts, names="Cluster", values="Districts", hole=0.55, color="Cluster",
                         color_discrete_map=CMAP, title="K-Means cluster distribution")
            st.plotly_chart(style(fig, 460), **PLOT_W)
        with r:
            fig = px.scatter(DF, x="PC1", y="PC2", color="Cluster label", hover_name=DISTRICT,
                             hover_data={STATE: True, "Cluster label": False},
                             color_discrete_map=CMAP, category_orders=CORDER,
                             title="PCA scatter plot (PC1 vs PC2)")
            fig.update_traces(marker=dict(size=7, opacity=0.8))
            st.plotly_chart(style(fig, 460), **PLOT_W)
        v = pca_variance(DF[INDICATORS].to_numpy())
        st.caption(f"PC1 explains {v[0]*100:.2f}% and PC2 {v[1]*100:.2f}% of the variance "
                   f"({v.sum()*100:.2f}% together).")
    with t2:
        mean = DF.groupby("Cluster label")[INDICATORS].mean().reindex(CORDER["Cluster label"])
        long = mean.reset_index().melt("Cluster label", var_name="Indicator", value_name="Mean (%)")
        long["Indicator"] = long["Indicator"].map(short)
        fig = px.bar(long, x="Indicator", y="Mean (%)", color="Cluster label", barmode="group",
                     color_discrete_map=CMAP, category_orders=CORDER,
                     title="Mean indicator value by cluster")
        st.plotly_chart(style(fig, 460), **PLOT_W)
        ind = st.selectbox("Distribution of an indicator by cluster", INDICATORS)
        fig = px.box(DF, x="Cluster label", y=ind, color="Cluster label", points="outliers",
                     color_discrete_map=CMAP, category_orders=CORDER, hover_name=DISTRICT)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig, 420), **PLOT_W)
    with t3:
        mean = DF.groupby(CLUSTER)[INDICATORS].mean()
        sel = st.multiselect("Clusters to show", CLUSTERS, default=CLUSTERS,
                             format_func=lambda x: f"Cluster {x}")
        fig = go.Figure()
        cats = [short(i) for i in INDICATORS]
        for c in sel:
            vals = mean.loc[c].tolist()
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], name=f"Cluster {c}",
                                          line=dict(color=CMAP[f"Cluster {c}"]), fill="toself",
                                          opacity=0.45))
        fig.update_layout(title="Cluster profile radar (mean %)",
                          polar=dict(bgcolor=NAVY_2, radialaxis=dict(range=[0, 100], gridcolor="#1E3A5F"),
                                     angularaxis=dict(gridcolor="#1E3A5F")))
        st.plotly_chart(style(fig, 500), **PLOT_W)

        z = (mean - DF[INDICATORS].mean()) / DF[INDICATORS].std()
        fig = px.imshow(z.rename(columns=short).rename(index=lambda x: f"Cluster {x}"),
                        color_continuous_scale="Tealrose", zmin=-2, zmax=2, aspect="auto",
                        text_auto=".2f", title="Cluster mean relative to national mean (z-score)")
        st.plotly_chart(style(fig, 360), **PLOT_W)

        st.markdown("##### Cluster summary")
        rows = []
        for c in CLUSTERS:
            top = z.loc[c].sort_values(ascending=False)
            rows.append({"Cluster": f"Cluster {c}", "Districts": int((DF[CLUSTER] == c).sum()),
                         "Relatively strongest": short(top.index[0]),
                         "Relatively weakest": short(top.index[-1])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, **DF_W)
        st.markdown("##### Notebook cluster profiles (`Outputs/cluster_profiles.csv`)")
        st.dataframe(PROF, hide_index=True, **DF_W)


def page_socio():
    st.title("Socioeconomic Analysis")
    states = st.multiselect("Restrict to State / UT (optional)", sorted(DF[STATE].unique()))
    d = DF[DF[STATE].isin(states)] if states else DF
    if d.empty:
        st.warning("No data for this selection.")
        return
    tabs = st.tabs([short(i) for i in INDICATORS] + ["Correlation"])
    for tab, ind in zip(tabs[:-1], INDICATORS):
        with tab:
            l, r = st.columns(2)
            fig = px.histogram(d, x=ind, color="Cluster label", nbins=30, barmode="overlay",
                               opacity=0.7, color_discrete_map=CMAP, category_orders=CORDER,
                               title=f"{short(ind)}: distribution")
            l.plotly_chart(style(fig, 400), **PLOT_W)
            sm = d.groupby(STATE)[ind].mean().sort_values()
            n = min(10, len(sm))
            sel = pd.concat([sm.head(n), sm.tail(n)]).drop_duplicates().reset_index()
            fig = px.bar(sel, x=ind, y=STATE, orientation="h", title=f"State/UT mean: lowest and highest",
                         color_discrete_sequence=[TEAL])
            fig.update_yaxes(categoryorder="total ascending")
            r.plotly_chart(style(fig, 400), **PLOT_W)
            a, b = st.columns(2)
            top = d.nlargest(5, ind)[[DISTRICT, STATE, ind]]
            low = d.nsmallest(5, ind)[[DISTRICT, STATE, ind]]
            a.markdown("**Top 5 districts**")
            a.dataframe(top, hide_index=True, **DF_W)
            b.markdown("**Bottom 5 districts**")
            b.dataframe(low, hide_index=True, **DF_W)
    with tabs[-1]:
        corr = d[INDICATORS].corr().rename(columns=short).rename(index=short)
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="Tealrose",
                        title="Pearson correlation between indicators", aspect="auto")
        st.plotly_chart(style(fig, 560), **PLOT_W)
        x = st.selectbox("X axis", INDICATORS, index=0)
        y = st.selectbox("Y axis", INDICATORS, index=1)
        fig = px.scatter(d, x=x, y=y, color="Cluster label", hover_name=DISTRICT,
                         color_discrete_map=CMAP, category_orders=CORDER)
        st.plotly_chart(style(fig, 440), **PLOT_W)


def page_compare():
    st.title("District Comparison")
    f1, f2 = st.columns(2)
    states = f1.multiselect("Filter by State / UT", sorted(DF[STATE].unique()))
    cl = f2.multiselect("Filter by cluster", CLUSTERS, format_func=lambda x: f"Cluster {x}")
    pool = DF
    if states:
        pool = pool[pool[STATE].isin(states)]
    if cl:
        pool = pool[pool[CLUSTER].isin(cl)]
    pool = pool.assign(_k=pool[DISTRICT] + " — " + pool[STATE])
    default = pool["_k"].tolist()[:3]
    picks = st.multiselect("Select districts to compare", pool["_k"].tolist(), default=default)
    if not picks:
        st.info("Select at least one district.")
        return
    sel = pool[pool["_k"].isin(picks)]
    cols = [DISTRICT, STATE, CLUSTER, *INDICATORS]
    st.dataframe(sel[cols], hide_index=True, **DF_W)

    long = sel.melt(id_vars=["_k"], value_vars=INDICATORS, var_name="Indicator", value_name="Value (%)")
    long["Indicator"] = long["Indicator"].map(short)
    fig = px.bar(long, x="Indicator", y="Value (%)", color="_k", barmode="group",
                 title="Indicator comparison", color_discrete_sequence=CLUSTER_COLORS)
    st.plotly_chart(style(fig, 440), **PLOT_W)

    cats = [short(i) for i in INDICATORS]
    fig = go.Figure()
    for i, (_, r) in enumerate(sel.iterrows()):
        v = r[INDICATORS].astype(float).tolist()
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=cats + cats[:1], name=r["_k"], fill="toself",
                                      opacity=0.4, line=dict(color=CLUSTER_COLORS[i % 6])))
    fig.update_layout(title="Radar comparison",
                      polar=dict(bgcolor=NAVY_2, radialaxis=dict(range=[0, 100], gridcolor="#1E3A5F"),
                                 angularaxis=dict(gridcolor="#1E3A5F")))
    st.plotly_chart(style(fig, 480), **PLOT_W)

    fig = px.scatter(DF, x="PC1", y="PC2", opacity=0.25, color_discrete_sequence=["#64748B"],
                     title="Selected districts in PCA space", hover_name=DISTRICT)
    fig.add_trace(go.Scatter(x=sel["PC1"], y=sel["PC2"], mode="markers+text", text=sel[DISTRICT],
                             textposition="top center", marker=dict(size=12, color=TEAL),
                             name="Selected"))
    st.plotly_chart(style(fig, 440), **PLOT_W)

    st.download_button("Download filtered dataset (CSV)", csv_bytes(pool[cols]),
                       "filtered_districts.csv", "text/csv")
    st.download_button("Download selected districts (CSV)", csv_bytes(sel[cols]),
                       "selected_districts.csv", "text/csv")


PAGES = {"Overview": page_overview, "District Explorer": page_explorer,
         "Cluster Analysis": page_cluster, "Socioeconomic Analysis": page_socio,
         "District Comparison": page_compare}
PAGES[page]()
