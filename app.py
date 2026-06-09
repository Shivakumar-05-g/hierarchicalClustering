import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

import plotly.graph_objects as go
import plotly.express as px
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# PAGE
# =====================================
st.set_page_config(
    page_title="Bank Customer Clustering",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================
# CSS
# =====================================
st.markdown(
    """
    <style>
    .main{
    background:linear-gradient(
    135deg,
    #667eea 0%,
    #764ba2 100%
    );
    }

    .stMetric{
    background:orange;
    padding:20px;
    border-radius:10px;
    }

    .prediction-box{
    background:linear-gradient(
    135deg,
    #667eea 0%,
    #764ba2 100%
    );
    padding:30px;
    border-radius:20px;
    color:#f0f0f0;
    text-align:center;
    }

    .cluster-box{
    background:orange;
    padding:20px;
    border-radius:15px;
    color:black;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================
# LOAD
# =====================================
@st.cache_resource
def load_scaler():
    return joblib.load("hierarchical_scaler.pkl")

@st.cache_resource
def load_clustered():
    return joblib.load("clustered_bank_data.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("data/BankChurners.csv")
    return df

# =====================================
# CLUSTER INFO
# =====================================
CLUSTERS = {
    0: {"name": "Premium Customers", "desc": "High transaction and credit usage"},
    1: {"name": "Loyal Customers", "desc": "Stable customers with balanced usage"},
    2: {"name": "Growth Customers", "desc": "Moderate activity with growth potential"},
    3: {"name": "Inactive Customers", "desc": "Low engagement customers"},
    4: {"name": "High Risk Customers", "desc": "Require retention strategy"},
}

# =====================================
# LOAD DATA
# =====================================
scaler = load_scaler()
clustered = load_clustered()
df = load_data()

# =====================================
# TITLE
# =====================================
st.markdown(
    """
    <h1 style='text-align:center;color:white;'>
    🏦 Bank Customer Hierarchical Clustering
    </h1>
    <p style='text-align:center;color:white;'>
    Customer Segmentation Dashboard
    </p>
    """,
    unsafe_allow_html=True,
)

# =====================================
# TOP METRICS
# =====================================
c1, c2, c3, c4 = st.columns(4)

c1.metric("Customers", len(df))

c2.metric("Avg Age", round(df["Customer_Age"].mean(), 1))

c3.metric("Avg Credit", round(df["Credit_Limit"].mean()))

c4.metric("Avg Transactions", round(df["Total_Trans_Amt"].mean()))

# =====================================
# INPUT
# =====================================
left, right = st.columns(2)

with left:
    age = st.slider(
        "Customer Age",
        int(df.Customer_Age.min()),
        int(df.Customer_Age.max()),
        40,
    )

    credit = st.slider(
        "Credit Limit",
        int(df.Credit_Limit.min()),
        int(df.Credit_Limit.max()),
        10000,
    )

    trans = st.slider(
        "Transaction Amount",
        int(df.Total_Trans_Amt.min()),
        int(df.Total_Trans_Amt.max()),
        5000,
    )

with right:
    contacts = st.slider(
        "Contacts Count",
        int(df.Contacts_Count_12_mon.min()),
        int(df.Contacts_Count_12_mon.max()),
        2,
    )

    inactive = st.slider(
        "Inactive Months",
        int(df.Months_Inactive_12_mon.min()),
        int(df.Months_Inactive_12_mon.max()),
        2,
    )

    util = st.slider(
        "Utilization",
        0.0,
        1.0,
        0.3,
        step=0.01,
    )

# =====================================
# PREDICT
# =====================================
if st.button("Predict Cluster", use_container_width=True):
    sample = clustered.copy()

    if "Cluster" in sample.columns:
        sample = sample.drop("Cluster", axis=1)

    row = sample.mean()

    row["Customer_Age"] = age
    row["Credit_Limit"] = credit
    row["Total_Trans_Amt"] = trans
    row["Contacts_Count_12_mon"] = contacts
    row["Months_Inactive_12_mon"] = inactive
    row["Avg_Utilization_Ratio"] = util

    input_df = pd.DataFrame([row])

    scaled = scaler.transform(input_df)

    data = np.vstack([sample.values, scaled])

    temp = AgglomerativeClustering(n_clusters=5)
    labels = temp.fit_predict(data)
    cluster = int(labels[-1])
    info = CLUSTERS.get(cluster, {"name": "Unknown", "desc": ""})

    st.markdown(
        f"""
    <div class='prediction-box'>
    <h2>Cluster {cluster}</h2>
    <h1>{info['name']}</h1>
    <p>{info['desc']}</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

# Insights removed
st.markdown("## Visualizations")

col1, col2 = st.columns(2)

with col1:
    # merge raw dataframe with cluster labels so plots use unscaled values
    df_with_clusters = df.copy()
    if "Cluster" in clustered.columns:
        df_with_clusters["Cluster"] = clustered["Cluster"].values

    fig = px.scatter_3d(
        df_with_clusters,
        x="Customer_Age",
        y="Credit_Limit",
        z="Total_Trans_Amt",
        color=df_with_clusters["Cluster"].astype(str),
        labels={"color": "Cluster"},
    )

    try:
        fig.add_scatter3d(
            x=[age], y=[credit], z=[trans], mode="markers",
            marker=dict(size=8, color="red"),
        )
    except NameError:
        pass

    st.plotly_chart(fig, use_container_width=True)

with col2:
    counts = df_with_clusters["Cluster"].value_counts().sort_index()
    fig2 = go.Figure(data=[go.Pie(labels=counts.index.astype(str), values=counts.values)])
    st.plotly_chart(fig2, use_container_width=True)

# -------------------------------------
# Additional Visualizations
# -------------------------------------
st.markdown("## Additional Visualizations")

# Dendrogram (use a sample for performance)
features = clustered.drop(columns=["Cluster"], errors="ignore")
sample_size = 300
X_for_dendro = features.values
if X_for_dendro.shape[0] > sample_size:
    idx = np.random.choice(X_for_dendro.shape[0], sample_size, replace=False)
    X_sample = X_for_dendro[idx]
else:
    X_sample = X_for_dendro

if X_sample.shape[0] >= 2:
    Z = linkage(X_sample, method="ward")
    fig_d, ax = plt.subplots(figsize=(10, 4))
    dendrogram(Z, no_labels=True, color_threshold=None, ax=ax)
    ax.set_title("Hierarchical Clustering Dendrogram (sample)")
    st.pyplot(fig_d)
else:
    st.info("Not enough samples for dendrogram")

# Class distribution (bar)
counts = df_with_clusters["Cluster"].value_counts().sort_index()
fig3 = px.bar(x=counts.index.astype(str), y=counts.values, labels={"x": "Cluster", "y": "Count"}, title="Cluster Distribution")
st.plotly_chart(fig3, use_container_width=True)


# Seaborn heatmap of scaled features (uses clustered which appears scaled)
scaled_df = clustered.drop(columns=["Cluster"], errors="ignore").copy()
# drop Naive Bayes cols if present
nb_cols = [c for c in scaled_df.columns if "naive_bayes" in c.lower() or "naive_bayes" in c.lower()]
if nb_cols:
    scaled_df = scaled_df.drop(columns=nb_cols, errors="ignore")

if scaled_df.shape[1] >= 2:
    corr_scaled = scaled_df.corr()
    fig_s, ax_s = plt.subplots(figsize=(15, 10))
    sns.heatmap(corr_scaled, cmap="coolwarm", center=0, ax=ax_s)
    ax_s.set_title("Scaled Features Correlation (seaborn)")
    st.pyplot(fig_s)
else:
    st.info("Not enough scaled numeric features for seaborn heatmap")

# =====================================
st.markdown("---")

st.markdown(
    """

    <div style='text-align:center;color:white;'>

    Hierarchical Clustering Dashboard

    </div>

    """,
    unsafe_allow_html=True,
)
