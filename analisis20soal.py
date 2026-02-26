import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Hasil Tes", layout="wide")
st.title("📊 Dashboard Analisis Hasil Tes Siswa")
st.markdown("Analisis data 50 siswa dan 20 soal")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("data_simulasi_50_siswa_20_soal (1).xlsx")

# Ambil hanya kolom numerik (skor soal)
data = df.select_dtypes(include=np.number)

jumlah_siswa = len(df)
jumlah_soal = data.shape[1]

# ==========================================================
# KPI UTAMA
# ==========================================================
rata_kelas = data.mean().mean() * 100

col1, col2, col3 = st.columns(3)
col1.metric("👥 Jumlah Siswa", jumlah_siswa)
col2.metric("📝 Jumlah Soal", jumlah_soal)
col3.metric("📈 Rata-rata Kelas", f"{rata_kelas:.2f}")

st.divider()

# ==========================================================
# DISTRIBUSI NILAI SISWA
# ==========================================================
st.header("📊 Distribusi Nilai Siswa")

total_skor = data.sum(axis=1)

fig1, ax1 = plt.subplots()
ax1.hist(total_skor, bins=10)
ax1.set_xlabel("Total Skor")
ax1.set_ylabel("Jumlah Siswa")

st.pyplot(fig1)

st.divider()

# ==========================================================
# ANALISIS PER SOAL
# ==========================================================
st.header("📝 Analisis Butir Soal")

mean_per_soal = data.mean()

fig2, ax2 = plt.subplots(figsize=(10,4))
ax2.bar(mean_per_soal.index, mean_per_soal.values)
ax2.set_xticklabels(mean_per_soal.index, rotation=90)
ax2.set_ylabel("Rata-rata Skor")

st.pyplot(fig2)

# Tingkat kesukaran
st.subheader("📌 Tingkat Kesukaran Soal")

def kategori_kesukaran(x):
    if x >= 0.7:
        return "Mudah"
    elif x >= 0.3:
        return "Sedang"
    else:
        return "Sulit"

kesukaran = mean_per_soal.apply(kategori_kesukaran)
st.dataframe(pd.DataFrame({
    "Rata-rata": mean_per_soal,
    "Kategori": kesukaran
}))

st.divider()

# ==========================================================
# SEGMENTASI SISWA (CLUSTER)
# ==========================================================
st.header("🎯 Segmentasi Kemampuan Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(X_scaled)

df_cluster = df.copy()
df_cluster["Cluster"] = cluster

rata_cluster = df_cluster.groupby("Cluster")[data.columns].mean()

fig3, ax3 = plt.subplots()
rata_cluster.mean(axis=1).plot(kind="bar", ax=ax3)
ax3.set_ylabel("Rata-rata Skor")

st.pyplot(fig3)

st.success("✅ Dashboard Analisis Tes Siap Digunakan")