import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import skfuzzy as fuzz
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# =====================================================
# PALET WARNA BPS
# =====================================================
BPS_BLUE = "#004A99"
BPS_ORANGE = "#F7941E"
BPS_LIGHT_BLUE = "#00A9CE"
BPS_GREEN = "#009B4D"
BPS_RED = "#E31E24"
BPS_PURPLE = "#8E44AD"

BPS_COLORS = [
    BPS_BLUE,
    BPS_ORANGE,
    BPS_GREEN,
    BPS_RED,
    BPS_PURPLE,
    BPS_LIGHT_BLUE,
]

BPS_TEMPLATE = "plotly_white"

def style_fig(fig, title=""):
    """Biar semua grafik di dashboard gayanya sama kayak BPS."""
    fig.update_layout(
        template=BPS_TEMPLATE,
        title=dict(text=title, font=dict(size=16, color="#222222", family="Arial")),
        font=dict(family="Arial", size=12, color="#333333"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(gridcolor="#E5E5E5", linecolor="#CCCCCC"),
        yaxis=dict(gridcolor="#E5E5E5", linecolor="#CCCCCC"),
        legend=dict(bgcolor="white", bordercolor="#E5E5E5", borderwidth=1),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig

# =====================================================
# 1. KONFIGURASI DASHBOARD
# =====================================================

st.set_page_config(
    page_title="Profil Sosial Kabupaten Lumajang",
    page_icon="📊",
    layout="wide"
)

# Biar header tabel juga biru BPS
st.markdown("""
<style>
    [data-testid="stDataFrame"] thead th {
        background-color: #004A99 !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

FILE_EXCEL = "data_indikator_penduduk.xlsx"
KOLOM_KECAMATAN = "Kecamatan"


# =====================================================
# 2. FUNGSI MEMBACA DATA
# =====================================================

@st.cache_data
def muat_excel(path):
    """Membaca seluruh sheet dalam file Excel."""
    return pd.read_excel(path, sheet_name=None)


@st.cache_data
def gabung_sheet(data_sheet):
    """
    Menggabungkan data dari seluruh sheet berdasarkan
    kolom Kecamatan.
    """
    hasil = None

    for nama_sheet, df in data_sheet.items():

        if KOLOM_KECAMATAN not in df.columns:
            continue

        df = df.copy()

        # Menghapus spasi pada nama kecamatan
        df[KOLOM_KECAMATAN] = (
            df[KOLOM_KECAMATAN]
            .astype(str)
            .str.strip()
        )

        # Menghapus baris kecamatan kosong
        df = df[df[KOLOM_KECAMATAN] != ""]

        # Menghapus duplikasi kecamatan
        df = df.drop_duplicates(
            subset=[KOLOM_KECAMATAN]
        )

        # Mengubah kolom indikator menjadi numerik
        kolom_numerik = df.select_dtypes(
            include="number"
        ).columns.tolist()

        # Memberi nama indikator sesuai sheet
        df = df[
            [KOLOM_KECAMATAN] + kolom_numerik
        ]

        df = df.rename(
            columns={
                kolom: f"{nama_sheet} - {kolom}"
                for kolom in kolom_numerik
            }
        )

        if hasil is None:
            hasil = df
        else:
            hasil = pd.merge(
                hasil,
                df,
                on=KOLOM_KECAMATAN,
                how="outer"
            )

    if hasil is None:
        return pd.DataFrame()

    hasil = hasil.sort_values(
        KOLOM_KECAMATAN
    ).reset_index(drop=True)

    return hasil

# =====================================================
# 3. FUNGSI BANTUAN
# =====================================================

def format_angka(nilai):
    """Format angka untuk tampilan KPI."""
    if pd.isna(nilai):
        return "-"

    return f"{nilai:,.2f}".replace(",", ".")


def tampilkan_download(df, nama_file):
    """Menyediakan unduhan data CSV."""
    csv = df.to_csv(
        index=False,
        encoding="utf-8-sig"
    )

    st.download_button(
        label="📥 Download Data CSV",
        data=csv,
        file_name=nama_file,
        mime="text/csv"
    )


def tampilkan_kpi(df, kolom):
    """Menampilkan indikator statistik sederhana."""

    rata_rata = df[kolom].mean()
    nilai_max = df[kolom].max()
    nilai_min = df[kolom].min()

    kec_max = df.loc[
        df[kolom].idxmax(),
        KOLOM_KECAMATAN
    ]

    kec_min = df.loc[
        df[kolom].idxmin(),
        KOLOM_KECAMATAN
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rata-rata",
        format_angka(rata_rata)
    )

    col2.metric(
        "Nilai Tertinggi",
        format_angka(nilai_max)
    )

    col3.metric(
        "Nilai Terendah",
        format_angka(nilai_min)
    )

    st.caption(
        f"Nilai tertinggi terdapat di {kec_max}, "
        f"sedangkan nilai terendah terdapat di {kec_min}."
    )

def proses_fuzzy_cmeans(df, indikator, kolom_kecamatan="Kecamatan"):
    # Mengambil data indikator yang dipilih
    data = df[[kolom_kecamatan] + indikator].copy()

    # Mengubah indikator menjadi numerik
    for kolom in indikator:
        data[kolom] = pd.to_numeric(data[kolom], errors="coerce")

    # Menghapus baris yang memiliki data kosong
    data = data.dropna(subset=indikator).reset_index(drop=True)

    if len(data) < 3:
        st.warning("Data tidak cukup untuk proses clustering.")
        return

    # Standardisasi data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[indikator])

    hasil_evaluasi = []
    hasil_cluster = {}

    # Menguji jumlah cluster K=2 sampai K=6
    for k in range(2, 7):
        if k >= len(data):
            continue

        centers, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
            X_scaled.T,
            c=k,
            m=2,
            error=0.005,
            maxiter=1000,
            init=None,
            seed=42
        )

        # Menentukan cluster berdasarkan keanggotaan terbesar
        label = np.argmax(u, axis=0)

        # Menghitung Silhouette
        silhouette = silhouette_score(X_scaled, label)

        hasil_evaluasi.append({
            "Jumlah Cluster": k,
            "Silhouette": silhouette,
            "Partition Coefficient (FPC)": fpc
        })

        hasil_cluster[k] = {
            "label": label,
            "membership": u,
            "centers": centers
        }

    evaluasi = pd.DataFrame(hasil_evaluasi)

    # Memilih K berdasarkan nilai Silhouette tertinggi
    k_terbaik = int(
        evaluasi.loc[evaluasi["Silhouette"].idxmax(), "Jumlah Cluster"]
    )

    label_terbaik = hasil_cluster[k_terbaik]["label"]
    membership = hasil_cluster[k_terbaik]["membership"]

    # Tabel hasil cluster
    data["Cluster FCM"] = label_terbaik + 1

    # Menampilkan nilai keanggotaan setiap kecamatan
    for i in range(k_terbaik):
        data[f"Keanggotaan Cluster {i+1}"] = membership[i]

    return evaluasi, data, k_terbaik

# =====================================================
# 4. MEMUAT DATA
# =====================================================

st.title("📊 Dashboard Profil Sosial Kecamatan")
st.caption(
    "Kabupaten Lumajang | Visualisasi Data Statistik"
)

if not Path(FILE_EXCEL).exists():

    st.error(
        f"File {FILE_EXCEL} tidak ditemukan. "
        "Pastikan file Excel berada di folder yang sama dengan app.py."
    )

    st.stop()


try:
    data_sheet = muat_excel(FILE_EXCEL)
    df_gabungan = gabung_sheet(data_sheet)

except Exception as error:

    st.error(
        f"Terjadi kesalahan saat membaca data: {error}"
    )

    st.stop()


if df_gabungan.empty:

    st.error(
        "Data tidak dapat digabungkan. "
        "Pastikan setiap sheet memiliki kolom Kecamatan "
        "dan indikator numerik."
    )

    st.stop()


kolom_indikator = df_gabungan.select_dtypes(
    include="number"
).columns.tolist()


if len(kolom_indikator) == 0:

    st.error(
        "Tidak ditemukan kolom indikator numerik "
        "dalam data."
    )

    st.stop()


df_gabungan = df_gabungan.sort_values(
    KOLOM_KECAMATAN
).reset_index(drop=True)



# =====================================================
# 5. SIDEBAR DAN NAVIGASI
# =====================================================

st.sidebar.title("Navigasi Dashboard")

menu = st.sidebar.radio(
    "Pilih halaman:",
    [
        "Beranda",
        "Peringkat",
        "Profil Kecamatan",
        "Bandingkan",
        "Cluster Kecamatan",
        "Data per Sheet"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Dashboard Profil Sosial Kecamatan "
    "Kabupaten Lumajang"
)


# =====================================================
# 6. HALAMAN BERANDA
# =====================================================

if menu == "Beranda":

    st.header("Beranda")

    st.markdown(
        """
        Dashboard ini menyajikan informasi indikator
        sosial kecamatan di Kabupaten Lumajang melalui
        tabel, grafik, dan visualisasi data interaktif.
        """
    )

    st.subheader("Ringkasan Data")

    col1, col2 = st.columns(2)

    col1.metric(
        "Jumlah Kecamatan",
        df_gabungan[KOLOM_KECAMATAN].nunique()
    )

    col2.metric(
        "Jumlah Indikator",
        len(kolom_indikator)
    )

    st.divider()

    indikator = st.selectbox(
        "Pilih indikator:",
        kolom_indikator,
        key="indikator_beranda"
    )

    df_plot = df_gabungan[
        [KOLOM_KECAMATAN, indikator]
    ].dropna()

    st.subheader("Statistik Indikator")

    tampilkan_kpi(
        df_plot,
        indikator
    )

    st.subheader("Grafik Indikator per Kecamatan")

    fig = px.bar(
        df_plot,
        x=KOLOM_KECAMATAN,
        y=indikator,
        title=f"{indikator} per Kecamatan",
        labels={
            KOLOM_KECAMATAN: "Kecamatan",
            indikator: indikator
        },
        color_discrete_sequence=[BPS_BLUE]
    )
    fig = style_fig(fig, title=f"{indikator} per Kecamatan")
    fig.update_layout(xaxis_tickangle=-45)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Data Indikator")

    st.dataframe(
        df_plot,
        use_container_width=True,
        hide_index=True
    )

    tampilkan_download(
        df_plot,
        "data_beranda.csv"
    )


# =====================================================
# 7. HALAMAN PERINGKAT
# =====================================================

elif menu == "Peringkat":

    st.header("Peringkat Kecamatan")

    indikator = st.selectbox(
        "Pilih indikator:",
        kolom_indikator,
        key="indikator_peringkat"
    )

    arah = st.radio(
        "Urutan peringkat:",
        ["Tertinggi", "Terendah"],
        horizontal=True
    )

    df_rank = df_gabungan[
        [KOLOM_KECAMATAN, indikator]
    ].dropna()

    df_rank = df_rank.sort_values(
        indikator,
        ascending=(arah == "Terendah")
    )

    st.subheader(
        f"Peringkat {indikator}"
    )

    st.dataframe(
        df_rank.reset_index(drop=True),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        df_rank,
        x=indikator,
        y=KOLOM_KECAMATAN,
        orientation="h",
        title=f"Peringkat {indikator}",
        labels={
            indikator: indikator,
            KOLOM_KECAMATAN: "Kecamatan"
        },
        color_discrete_sequence=[BPS_BLUE]
    )
    fig = style_fig(fig, title=f"Peringkat {indikator}")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    tampilkan_download(
        df_rank,
        "peringkat_kecamatan.csv"
    )


# =====================================================
# 8. HALAMAN PROFIL KECAMATAN
# =====================================================

elif menu == "Profil Kecamatan":

    st.header("Profil Kecamatan")

    kecamatan = st.selectbox(
        "Pilih kecamatan:",
        df_gabungan[KOLOM_KECAMATAN].tolist()
    )

    df_profil = df_gabungan[
        df_gabungan[KOLOM_KECAMATAN] == kecamatan
    ]

    st.subheader(
        f"Profil {kecamatan}"
    )

    df_profil_tampil = df_profil[
        kolom_indikator
    ].T.reset_index()

    df_profil_tampil.columns = [
        "Indikator",
        "Nilai"
    ]

    st.dataframe(
        df_profil_tampil,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader(
        "Perbandingan dengan Rata-rata Antar Kecamatan"
    )

    df_rata = pd.DataFrame({
        "Indikator": kolom_indikator,
        "Nilai Kecamatan": [
            df_profil[k].iloc[0]
            for k in kolom_indikator
        ],
        "Rata-rata Antar Kecamatan": [
            df_gabungan[k].mean()
            for k in kolom_indikator
        ]
    })

    st.dataframe(
        df_rata,
        use_container_width=True,
        hide_index=True
    )

    indikator_profil = st.selectbox(
        "Pilih indikator untuk dibandingkan:",
        kolom_indikator,
        key="indikator_profil"
    )

    nilai_kecamatan = df_profil[
        indikator_profil
    ].iloc[0]

    rata_indikator = df_gabungan[
        indikator_profil
    ].mean()

    df_perbandingan = pd.DataFrame({
        "Kategori": [
            kecamatan,
            "Rata-rata Antar Kecamatan"
        ],
        "Nilai": [
            nilai_kecamatan,
            rata_indikator
        ]
    })

    fig = px.bar(
        df_perbandingan,
        x="Kategori",
        y="Nilai",
        title=f"Perbandingan {indikator_profil}",
        labels={
            "Kategori": "Kategori",
            "Nilai": indikator_profil
        },
        color="Kategori",
        color_discrete_sequence=[BPS_BLUE, BPS_ORANGE]
    )
    fig = style_fig(fig, title=f"Perbandingan {indikator_profil}")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    tampilkan_download(
        df_profil_tampil,
        "profil_kecamatan.csv"
    )


# =====================================================
# 9. HALAMAN BANDINGKAN KECAMATAN
# =====================================================

elif menu == "Bandingkan":

    st.header("Perbandingan Kecamatan")

    st.markdown(
        "Bandingkan beberapa indikator dari dua kecamatan."
    )

    kecamatan_1 = st.selectbox(
        "Kecamatan pertama:",
        df_gabungan[KOLOM_KECAMATAN].tolist(),
        key="kecamatan_1"
    )

    kecamatan_2 = st.selectbox(
        "Kecamatan kedua:",
        [
            k for k in df_gabungan[
                KOLOM_KECAMATAN
            ].tolist()
            if k != kecamatan_1
        ],
        key="kecamatan_2"
    )

    indikator_pilih = st.multiselect(
        "Pilih indikator yang dibandingkan:",
        kolom_indikator,
        default=kolom_indikator[:min(3, len(kolom_indikator))]
    )

    if len(indikator_pilih) < 3:

        st.warning(
            "Pilih minimal 3 indikator "
            "agar grafik radar dapat ditampilkan."
        )

    else:

        data_banding = df_gabungan[
            df_gabungan[
                KOLOM_KECAMATAN
            ].isin([
                kecamatan_1,
                kecamatan_2
            ])
        ][
            [KOLOM_KECAMATAN] + indikator_pilih
        ]

        st.subheader("Data Perbandingan")

        st.dataframe(
            data_banding,
            use_container_width=True,
            hide_index=True
        )

        # Normalisasi min-max untuk radar
        df_norm = df_gabungan[
            [KOLOM_KECAMATAN] + indikator_pilih
        ].copy()

        for kolom in indikator_pilih:

            nilai_min = df_norm[kolom].min()
            nilai_max = df_norm[kolom].max()

            if nilai_max == nilai_min:

                df_norm[kolom] = 0

            else:

                df_norm[kolom] = (
                    (df_norm[kolom] - nilai_min)
                    / (nilai_max - nilai_min)
                ) * 100

        data_norm = df_norm[
            df_norm[
                KOLOM_KECAMATAN
            ].isin([
                kecamatan_1,
                kecamatan_2
            ])
        ]

        fig = go.Figure()
        warna_radar = [BPS_BLUE, BPS_ORANGE]

        for i, kec in enumerate([kecamatan_1, kecamatan_2]):
            nilai = data_norm[
                data_norm[KOLOM_KECAMATAN] == kec
            ][indikator_pilih].iloc[0].tolist()

            fig.add_trace(
                go.Scatterpolar(
                    r=nilai,
                    theta=indikator_pilih,
                    fill="toself",
                    name=kec,
                    line=dict(color=warna_radar[i], width=2),
                    fillcolor=warna_radar[i],
                    opacity=0.35
                )
            )

        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100]),
                bgcolor="white"
            ),
            title="Radar Perbandingan Indikator",
            template="plotly_white"
        )
        fig = style_fig(fig, title="Radar Perbandingan Indikator")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Grafik radar menggunakan normalisasi Min-Max "
            "dengan skala 0–100 untuk memudahkan "
            "perbandingan antarindikator. Nilai ini "
            "bukan indeks kesejahteraan."
        )

        tampilkan_download(
            data_banding,
            "perbandingan_kecamatan.csv"
        )

# =====================================================
# HALAMAN CLUSTER KECAMATAN (K-MEANS)
# =====================================================

elif menu == "Cluster Kecamatan":

    st.header("Pengelompokan Kecamatan (K-Means)")

    st.markdown(
        "Kecamatan dikelompokkan berdasarkan kemiripan nilai "
        "indikator yang dipilih. Hasil pengelompokan bukan "
        "penilaian baik atau buruk suatu kecamatan."
    )

    indikator_cluster = st.multiselect(
        "Pilih indikator (minimal 2):",
        kolom_indikator,
        default=kolom_indikator[:min(4, len(kolom_indikator))]
    )

    if len(indikator_cluster) < 2:
        st.warning("Pilih minimal 2 indikator.")
        st.stop()

    # K-Means tidak dapat memproses data kosong
    data_k = (
        df_gabungan[[KOLOM_KECAMATAN] + indikator_cluster]
        .dropna()
        .reset_index(drop=True).copy()
    )

    dibuang = len(df_gabungan) - len(data_k)
    if dibuang > 0:
        st.caption(
            f"{dibuang} kecamatan tidak diikutkan karena "
            "ada nilai indikator yang kosong."
        )

    if len(data_k) < 5:
        st.warning("Data terlalu sedikit untuk dikelompokkan.")
        st.stop()

    # 1) Standardisasi (z-score) agar skala indikator seimbang
    X = StandardScaler().fit_transform(data_k[indikator_cluster])

    # 2) Evaluasi jumlah cluster: WSS (elbow) dan Silhouette
    k_maks = min(6, len(data_k) - 1)
    baris = []
    for k in range(2, k_maks + 1):
        m = KMeans(n_clusters=k, n_init=25, random_state=42).fit(X)
        baris.append({
            "K": k,
            "WSS": round(m.inertia_, 3),
            "Silhouette": round(silhouette_score(X, m.labels_), 3)
        })
    df_eval = pd.DataFrame(baris)
    k_saran = int(df_eval.loc[df_eval["Silhouette"].idxmax(), "K"])

    st.subheader("Evaluasi Jumlah Cluster")
    st.dataframe(df_eval, hide_index=True, use_container_width=True)
    st.caption(
        f"Nilai Silhouette tertinggi terdapat pada K = {k_saran}."
    )

    k_pilih = st.slider("Jumlah cluster (K)", 2, k_maks, k_saran)

    # 3) K-Means final
    model = KMeans(n_clusters=k_pilih, n_init=25, random_state=42)
    data_k["Cluster"] = (model.fit_predict(X) + 1).astype(str)

    st.metric(
        "Rata-rata Silhouette",
        f"{silhouette_score(X, model.labels_):.3f}"
    )

    # 4) Visualisasi sebaran (PCA hanya untuk menggambar 2D)
    komponen = PCA(n_components=2).fit_transform(X)
    data_k["Dim1"] = komponen[:, 0]
    data_k["Dim2"] = komponen[:, 1]

    fig = px.scatter(
        data_k, x="Dim1", y="Dim2",
        color="Cluster", text=KOLOM_KECAMATAN,
        title="Sebaran Kecamatan Berdasarkan Cluster",
        color_discrete_sequence=BPS_COLORS,
        template="plotly_white"
    )
    fig.update_traces(
        textposition="top center",
        marker=dict(size=11, line=dict(width=1, color="white"))
    )
    fig = style_fig(fig, title="Sebaran Kecamatan Berdasarkan Cluster")
    st.plotly_chart(fig, use_container_width=True)

    # 5) Anggota dan profil tiap cluster
    st.subheader("Anggota Cluster")
    st.dataframe(
        data_k[[KOLOM_KECAMATAN, "Cluster"]].sort_values(
            ["Cluster", KOLOM_KECAMATAN]
        ),
        hide_index=True, use_container_width=True
    )

    st.subheader("Profil Klaster (rata-rata indikator)")
    profil_k = (
        data_k.groupby("Cluster")[indikator_cluster]
        .mean().round(2).reset_index()
    )
    profil_k.insert(
        1, "Jumlah Kecamatan",
        data_k.groupby("Cluster").size().values
    )
    st.dataframe(profil_k, hide_index=True, use_container_width=True)

    tampilkan_download(
        data_k[[KOLOM_KECAMATAN, "Cluster"]],
        "hasil_cluster_kecamatan.csv"
    )

st.subheader("Pengelompokan Menggunakan Fuzzy C-Means")

if st.button("Jalankan Fuzzy C-Means"):
    hasil = proses_fuzzy_cmeans(
        df_gabungan,
        indikator_cluster,
        kolom_kecamatan="Kecamatan"
    )

    if hasil is not None:
        evaluasi_fcm, hasil_fcm, k_terbaik_fcm = hasil

        st.write("### Evaluasi Fuzzy C-Means")
        st.dataframe(
            evaluasi_fcm.style.format({
                "Silhouette": "{:.3f}",
                "Partition Coefficient (FPC)": "{:.3f}"
            }),
            use_container_width=True
        )

        st.success(
            f"Jumlah cluster terbaik berdasarkan Silhouette: {k_terbaik_fcm}"
        )

        st.write("### Hasil Pengelompokan Kecamatan")
        st.dataframe(hasil_fcm, use_container_width=True)

        st.write("### Jumlah Kecamatan Setiap Cluster")
        jumlah_cluster = (
            hasil_fcm["Cluster FCM"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        jumlah_cluster.columns = ["Cluster", "Jumlah Kecamatan"]

        st.dataframe(jumlah_cluster, use_container_width=True)

        st.write("### Grafik Hasil Pengelompokan")
        fig_bar = px.bar(
                jumlah_cluster,
                x="Cluster", y="Jumlah Kecamatan",
                color="Cluster", text="Jumlah Kecamatan",
                title="Jumlah Kecamatan pada Setiap Cluster FCM",
                color_discrete_sequence=BPS_COLORS,
                template="plotly_white"
            )
        fig_bar = style_fig(fig_bar, title="Jumlah Kecamatan pada Setiap Cluster FCM")
        fig_bar.update_layout(showlegend=False)
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)

# =====================================================
# 11. HALAMAN DATA PER SHEET
# =====================================================

elif menu == "Data per Sheet":

    st.header("Data per Sheet")

    daftar_sheet = list(data_sheet.keys())

    pilihan_sheet = st.selectbox(
        "Pilih sheet:",
        ["Semua Sheet"] + daftar_sheet
    )

    if pilihan_sheet == "Semua Sheet":

        st.subheader("Data Gabungan")

        st.dataframe(
            df_gabungan,
            use_container_width=True,
            hide_index=True
        )

        tampilkan_download(
            df_gabungan,
            "data_gabungan.csv"
        )

    else:

        df_sheet = data_sheet[
            pilihan_sheet
        ].copy()

        st.subheader(
            f"Data {pilihan_sheet}"
        )

        st.dataframe(
            df_sheet,
            use_container_width=True,
            hide_index=True
        )

        tampilkan_download(
            df_sheet,
            f"data_{pilihan_sheet}.csv"
        )


# =====================================================
# 12. INFORMASI SUMBER DATA
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "Sumber data: Badan Pusat Statistik "
    "Kabupaten Lumajang."
)

st.sidebar.caption(
    "Pengembangan dashboard dilakukan "
    "sebagai mini proyek kegiatan magang."
)
