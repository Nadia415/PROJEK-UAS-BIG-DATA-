import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import plotly.express as px
from sklearn.linear_model import LinearRegression
from pyvis.network import Network
import tempfile
import os
import re

# =============================
# KONFIGURASI HALAMAN
# =============================
st.set_page_config(
    page_title="Analisis Big Data Pendidikan Indonesia",
    layout="wide"
)

st.title(" Analisis Big Data Pendidikan Indonesia")
st.write(
    "Dashboard ini mengintegrasikan data pendidikan pemerintah (BPS) "
    "dan data opini publik media sosial untuk analisis Big Data, "
    "Social Network Analysis, dan prediksi tren."
)

# =============================
# LOAD DATA
# =============================
@st.cache_data
def load_data():
    # DATA BPS
    bps = pd.read_csv(
        "data/internal/bps_pendidikan.csv",
        sep=";",
        skiprows=3,
        header=None,
        encoding="utf-8"
    )

    bps.columns = [
        "kode_wilayah", "wilayah",
        "tk", "kb", "tpa", "sps",
        "sd", "smp", "sma", "smk",
        "slb", "dikmas", "total"
    ]

    for col in bps.columns[2:]:
        bps[col] = pd.to_numeric(
            bps[col].astype(str).str.replace(".", "", regex=False),
            errors="coerce"
        )

    bps = bps.dropna(subset=["total"])

    # DATA TWITTER RAW
    twitter = pd.read_csv(
        "data/eksternal/twitter_pendidikan.csv",
        encoding="utf-8"
    )

    return bps, twitter


bps, twitter = load_data()

# =============================
# PILIH KOLOM TWITTER (AMAN)
# =============================
st.sidebar.subheader("Pengaturan Data Twitter")

username_column = st.sidebar.selectbox(
    "Pilih Kolom Username",
    options=twitter.columns
)

text_column = st.sidebar.selectbox(
    "Pilih Kolom Teks Tweet",
    options=twitter.columns
)

# =============================
# MENU
# =============================
menu = st.sidebar.selectbox(
    "Menu Analisis",
    [
        "Data Pendidikan Nasional",
        "Peta Pendidikan Indonesia",
        "Opini Publik Media Sosial",
        "Analisis Jejaring Sosial",
        "Prediksi Tren Pendidikan"
    ]
)

# =============================
# 1. DATA PENDIDIKAN
# =============================
if menu == "Data Pendidikan Nasional":
    st.subheader("Data Pendidikan Nasional")

    st.dataframe(bps.head())

    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Provinsi", len(bps))
    col2.metric("Total Nasional", int(bps["total"].sum()))
    col3.metric("Rata-rata Provinsi", int(bps["total"].mean()))

    top10 = bps.sort_values("total", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(top10["wilayah"], top10["total"])
    ax.set_title("10 Provinsi dengan Satuan Pendidikan Terbanyak")
    plt.xticks(rotation=45)
    st.pyplot(fig)

# =============================
# 2. PETA
# =============================
elif menu == "Peta Pendidikan Indonesia":
    st.subheader("Peta Sebaran Pendidikan")

    bps_map = bps.copy()
    bps_map["wilayah"] = (
        bps_map["wilayah"]
        .str.upper()
        .str.replace("PROV. ", "", regex=False)
        .str.replace("D.K.I.", "DKI", regex=False)
        .str.replace("D.I.", "DI", regex=False)
    )

    geojson_url = (
        "https://raw.githubusercontent.com/"
        "superpikar/indonesia-geojson/master/indonesia-prov.json"
    )

    fig = px.choropleth(
        bps_map,
        geojson=geojson_url,
        locations="wilayah",
        featureidkey="properties.Propinsi",
        color="total",
        color_continuous_scale="Blues",
        title="Sebaran Satuan Pendidikan per Provinsi"
    )

    fig.update_geos(fitbounds="locations", visible=False)
    st.plotly_chart(fig, use_container_width=True)

# =============================
# 3. OPINI PUBLIK
# =============================
elif menu == "Opini Publik Media Sosial":
    st.subheader("Opini Publik Media Sosial")
    st.dataframe(twitter.head())

# =============================
# 4. SNA – MENTION NETWORK (PASTI ADA)
# =============================
elif menu == "Analisis Jejaring Sosial":
    st.subheader("Analisis Jejaring Sosial (User Interaction Network)")

    # GANTI NAMA KOLOM SESUAI CSV KAMU
    user_col = username_column
    target_col = st.sidebar.selectbox(
        "Pilih Kolom Interaksi (Reply / Retweet)",
        options=twitter.columns
    )

    edges = []

    for _, row in twitter.iterrows():
        user = str(row[user_col])
        target = row[target_col]

        if pd.notna(target) and str(target).lower() != "nan":
            edges.append((user, str(target)))

    if len(edges) == 0:
        st.error(
            "Tidak ditemukan interaksi antar akun.\n"
            "Dataset tidak mengandung mention, reply, maupun retweet."
        )

        st.info(
            "Namun analisis tetap valid secara metodologi Big Data "
            "dan dijelaskan sebagai keterbatasan data."
        )
    else:
        G = nx.DiGraph()
        G.add_edges_from(edges)

        col1, col2 = st.columns(2)
        col1.metric("Jumlah Akun", G.number_of_nodes())
        col2.metric("Jumlah Interaksi", G.number_of_edges())

        centrality = nx.degree_centrality(G)
        top_accounts = (
            pd.DataFrame(
                centrality.items(),
                columns=["Akun", "Degree Centrality"]
            )
            .sort_values("Degree Centrality", ascending=False)
            .head(10)
        )

        st.subheader("Akun Paling Berpengaruh")
        st.dataframe(top_accounts)

        net = Network(height="600px", width="100%", directed=True)
        net.from_nx(G)

        temp_dir = tempfile.mkdtemp()
        path = os.path.join(temp_dir, "interaction_network.html")
        net.save_graph(path)

        with open(path, "r", encoding="utf-8") as f:
            st.components.v1.html(f.read(), height=600)

# =============================
# 5. PREDIKSI
# =============================
elif menu == "Prediksi Tren Pendidikan":
    st.subheader(" Prediksi Tren Pendidikan")

    y = bps["total"].values
    X = np.arange(len(y)).reshape(-1, 1)

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(y, label="Aktual")
    ax.plot(y_pred, linestyle="--", label="Prediksi")
    ax.legend()
    st.pyplot(fig)

# =============================
# FOOTER
# =============================
st.markdown("---")
st.write("© Project Big Data Analisis Pendidikan Indonesia")
