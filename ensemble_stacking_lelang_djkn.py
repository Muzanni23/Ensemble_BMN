"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        PREDIKSI HARGA LAKU LELANG KENDARAAN DINAS — DJKN                   ║
║        Ensemble Stacking: Random Forest + XGBoost + LightGBM +             ║
║                            CatBoost + SVR                                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Cara menjalankan:                                                           ║
║    python ensemble_stacking_lelang_djkn.py                                  ║
║                                                                              ║
║  Pastikan file Excel ada di folder yang sama, atau ubah FILE_PATH di bawah. ║
║                                                                              ║
║  Instalasi library (sekali):                                                 ║
║    pip install pandas numpy scikit-learn xgboost lightgbm catboost          ║
║               shap matplotlib seaborn openpyxl joblib                       ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════════════════════
# KONFIGURASI — ubah di sini sesuai kebutuhan Anda
# ═══════════════════════════════════════════════════════════════════════════════
FILE_PATH  = "Data_Lelang_Kendaraan_DJKN.xlsx"   # Path file Excel Anda
SHEET_NAME = "Data Lelang Kendaraan"              # Nama sheet
OUTPUT_DIR = "output_hasil"                       # Folder untuk menyimpan semua output
RANDOM_STATE = 42                                 # Seed reproduktibilitas
TEST_SIZE    = 0.20                               # 20% untuk data testing
N_CV_FOLDS   = 5                                  # Jumlah fold untuk Cross Validation

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 1 — IMPORT LIBRARY
# ═══════════════════════════════════════════════════════════════════════════════
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("  ENSEMBLE STACKING — PREDIKSI HARGA LELANG KENDARAAN DINAS DJKN")
print("=" * 70)
print("\n[1/10] Import library...")

import pandas as pd          # Manipulasi tabel / DataFrame
import numpy as np           # Komputasi numerik dan array
import matplotlib
matplotlib.use('Agg')        # Mode non-interactive (agar bisa jalan tanpa display)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 130
plt.rcParams['font.family'] = 'DejaVu Sans'

# Preprocessing & Pipeline
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.pipeline        import Pipeline

# Model Machine Learning
from sklearn.ensemble   import RandomForestRegressor, StackingRegressor
from sklearn.svm        import SVR
from sklearn.linear_model import Ridge
from xgboost            import XGBRegressor
from lightgbm           import LGBMRegressor
from catboost           import CatBoostRegressor

# Evaluasi & Metrik
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Interpretasi & Serialisasi
import shap
import joblib

# Buat folder output
os.makedirs(OUTPUT_DIR, exist_ok=True)

import sklearn, xgboost, lightgbm, catboost
print(f"     pandas       {pd.__version__}")
print(f"     numpy        {np.__version__}")
print(f"     scikit-learn {sklearn.__version__}")
print(f"     xgboost      {xgboost.__version__}")
print(f"     lightgbm     {lightgbm.__version__}")
print(f"     catboost     {catboost.__version__}")
print("     ✓ Semua library berhasil diimport")

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 2 — LOAD & EKSPLORASI DATA (EDA)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[2/10] Load & Eksplorasi Data (EDA)")
print("=" * 70)

# ── 2.1 Load Dataset ─────────────────────────────────────────────────────────
print(f"\n  Membaca file: {FILE_PATH}")
print(f"  Sheet       : {SHEET_NAME}")

if not os.path.exists(FILE_PATH):
    print(f"\n  ERROR: File '{FILE_PATH}' tidak ditemukan!")
    print("  Pastikan file Excel ada di folder yang sama dengan script ini.")
    print("  Atau ubah FILE_PATH di bagian KONFIGURASI atas.")
    sys.exit(1)

df_raw = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
print(f"  ✓ Dataset berhasil dimuat: {df_raw.shape[0]:,} baris × {df_raw.shape[1]} kolom")

# ── 2.2 Statistik Ringkas ─────────────────────────────────────────────────────
print("\n  Kolom dan tipe data:")
for col in df_raw.columns:
    print(f"    {col:<45} {str(df_raw[col].dtype):<12} nunique={df_raw[col].nunique():,}")

print("\n  Missing value per kolom:")
mv = df_raw.isnull().sum()
mv_pct = (mv / len(df_raw) * 100).round(2)
for col in df_raw.columns:
    if mv[col] > 0:
        print(f"    {col:<45} {mv[col]:>5} baris ({mv_pct[col]:.2f}%)")
if mv.sum() == 0:
    print("    (tidak ada missing value)")

# Parse harga untuk statistik
harga_num = pd.to_numeric(
    df_raw['Harga Laku'].astype(str)
    .str.replace('Rp','',regex=False).str.replace(',','',regex=False)
    .str.replace('.00','',regex=False).str.strip(),
    errors='coerce'
)

print("\n  Statistik Harga Laku:")
stats = harga_num.describe()
label_map = {'count':'Jumlah','mean':'Rata-rata','std':'Std Deviasi',
             'min':'Minimum','25%':'Q1','50%':'Median','75%':'Q3','max':'Maksimum'}
for k, lbl in label_map.items():
    print(f"    {lbl:<15}: Rp {stats[k]:>18,.0f}")
print(f"    {'Skewness':<15}: {harga_num.skew():.2f}  (distribusi miring kanan = butuh log-transform)")

print("\n  Distribusi Objek Kendaraan:")
for obj, cnt in df_raw['Objek'].value_counts().items():
    pct = cnt/len(df_raw)*100
    print(f"    {obj:<10}: {cnt:>7,} unit ({pct:.1f}%)")

print("\n  Top 10 Merek:")
for merek, cnt in df_raw['Merek'].value_counts().head(10).items():
    print(f"    {merek:<20}: {cnt:>6,} unit")

print("\n  Distribusi Tahun Lelang:")
for yr, cnt in df_raw['Tahun Lelang'].value_counts().sort_index().items():
    print(f"    {yr}: {cnt:>6,} transaksi")

# ── 2.3 Visualisasi EDA ───────────────────────────────────────────────────────
print("\n  Membuat grafik EDA...")

df_plot = df_raw.copy()
df_plot['Harga_Num'] = harga_num

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Exploratory Data Analysis — Lelang Kendaraan Dinas DJKN',
             fontsize=14, fontweight='bold', y=1.01)

# Plot 1: Distribusi Harga Laku (asli)
axes[0,0].hist(df_plot['Harga_Num'].dropna()/1e6, bins=60,
               color='#2196F3', edgecolor='white', alpha=0.85)
axes[0,0].set_title('Distribusi Harga Laku (Asli)', fontweight='bold')
axes[0,0].set_xlabel('Harga (Juta Rp)')
axes[0,0].set_ylabel('Frekuensi')
med = df_plot['Harga_Num'].median()/1e6
axes[0,0].axvline(med, color='red', linestyle='--', label=f'Median: Rp{med:.1f}Jt')
axes[0,0].legend(fontsize=9)

# Plot 2: Distribusi setelah Log-Transform
axes[0,1].hist(np.log1p(df_plot['Harga_Num'].dropna()), bins=50,
               color='#4CAF50', edgecolor='white', alpha=0.85)
axes[0,1].set_title('Harga Laku Setelah Log-Transform\n(distribusi lebih normal)', fontweight='bold')
axes[0,1].set_xlabel('log(1 + Harga)')
axes[0,1].set_ylabel('Frekuensi')

# Plot 3: Top 10 Merek
top_merek = df_raw['Merek'].value_counts().head(10)
axes[0,2].barh(top_merek.index[::-1], top_merek.values[::-1], color='#9C27B0', alpha=0.85)
axes[0,2].set_title('Top 10 Merek Kendaraan', fontweight='bold')
axes[0,2].set_xlabel('Jumlah Unit')

# Plot 4: Median Harga per Tahun Lelang
h_thn = df_plot.groupby('Tahun Lelang')['Harga_Num'].median() / 1e6
axes[1,0].bar(h_thn.index.astype(str), h_thn.values, color='#FF5722', alpha=0.85, edgecolor='white')
axes[1,0].set_title('Median Harga per Tahun Lelang', fontweight='bold')
axes[1,0].set_xlabel('Tahun Lelang')
axes[1,0].set_ylabel('Median Harga (Juta Rp)')
for i,(yr,v) in enumerate(h_thn.items()):
    axes[1,0].text(i, v+0.1, f'Rp{v:.1f}Jt', ha='center', fontsize=9)

# Plot 5: Boxplot Motor vs Mobil
motor_h = df_plot[df_plot['Objek']=='Motor']['Harga_Num'].dropna()/1e6
mobil_h = df_plot[df_plot['Objek']=='Mobil']['Harga_Num'].dropna()/1e6
axes[1,1].boxplot([motor_h.clip(upper=50), mobil_h.clip(upper=300)],
                  labels=['Motor','Mobil'], patch_artist=True,
                  boxprops=dict(facecolor='#E3F2FD'),
                  medianprops=dict(color='red', linewidth=2))
axes[1,1].set_title('Distribusi Harga: Motor vs Mobil', fontweight='bold')
axes[1,1].set_ylabel('Harga (Juta Rp)')

# Plot 6: Harga per Kategori Lokasi
kat_h = df_plot.groupby('Kat. Lokasi (Semester II 2025)')['Harga_Num'].median()/1e6
axes[1,2].bar(['Kat.1\n(Tertinggi)','Kat.2','Kat.3','Kat.4\n(Terendah)'],
              kat_h.values,
              color=['#1565C0','#1976D2','#42A5F5','#90CAF9'], edgecolor='white')
axes[1,2].set_title('Median Harga per Kategori Lokasi KPKNL', fontweight='bold')
axes[1,2].set_ylabel('Median Harga (Juta Rp)')
for i,v in enumerate(kat_h.values):
    axes[1,2].text(i, v+0.2, f'Rp{v:.1f}Jt', ha='center', fontsize=9)

plt.tight_layout()
path_eda = os.path.join(OUTPUT_DIR, '01_eda.png')
plt.savefig(path_eda, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Grafik EDA disimpan → {path_eda}")

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 3 — PREPROCESSING & FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[3/10] Preprocessing & Feature Engineering")
print("=" * 70)

df = df_raw.copy()

# ── 3.1 Bersihkan Harga Laku ─────────────────────────────────────────────────
# Format asli: "Rp4,568,000.00"  →  angka 4568000
print("\n  [3.1] Membersihkan kolom Harga Laku...")
df['Harga_Laku'] = pd.to_numeric(
    df['Harga Laku'].astype(str)
    .str.replace('Rp','',regex=False).str.replace(',','',regex=False)
    .str.replace('.00','',regex=False).str.strip(),
    errors='coerce'
)
df = df[df['Harga_Laku'] > 0].reset_index(drop=True)
print(f"       Baris valid: {len(df):,}")

# ── 3.2 Tangani Missing Value ─────────────────────────────────────────────────
# Kolom Warna: 71 baris kosong → isi dengan nilai terbanyak (modus)
print("  [3.2] Menangani missing value...")
modus_warna = df['Warna'].mode()[0]
df['Warna']  = df['Warna'].fillna(modus_warna)
print(f"       Warna: diisi modus = '{modus_warna}'")
print(f"       Missing tersisa : {df.isnull().sum().sum()}")

# ── 3.3 Feature Engineering ───────────────────────────────────────────────────
# Tiga fitur baru yang lebih informatif dibanding fitur mentah:
#
#   Umur_Kendaraan : selisih tahun lelang dan tahun buat
#                    → kendaraan lebih tua biasanya harga lebih rendah
#
#   Kendaraan_Baru : 1 jika umur ≤ 5 tahun, 0 jika tidak
#                    → kendaraan baru cenderung harga premium
#
#   Log_Umur       : log(1 + umur), mengurangi pengaruh ekstrem
#                    kendaraan sangat tua (antik / outlier)
print("  [3.3] Feature Engineering...")
df['Umur_Kendaraan'] = (df['Tahun Lelang'] - df['Tahun Pembuatan']).clip(0, 60)
df['Kendaraan_Baru'] = (df['Umur_Kendaraan'] <= 5).astype(int)
df['Log_Umur']       = np.log1p(df['Umur_Kendaraan'])
print(f"       Umur_Kendaraan : {df['Umur_Kendaraan'].min():.0f}–{df['Umur_Kendaraan'].max():.0f} tahun")
print(f"       Kendaraan_Baru : {df['Kendaraan_Baru'].sum():,} unit (umur ≤ 5 tahun)")

# ── 3.4 Label Encoding ────────────────────────────────────────────────────────
# Model tidak bisa memproses teks secara langsung.
# LabelEncoder mengubah: 'Honda'→0, 'Isuzu'→1, 'Toyota'→2, ... (alfabet)
# Encoder disimpan ke le_dict agar bisa dipakai saat prediksi data baru.
print("  [3.4] Label Encoding fitur kategorikal...")
KOLOM_KATEGORIK = ['Objek', 'Merek', 'Tipe', 'KPKNL', 'Warna']
le_dict = {}
for col in KOLOM_KATEGORIK:
    le = LabelEncoder()
    df[col + '_Enc'] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le
    print(f"       {col:<8}: {df[col].nunique():>5} kategori unik → 0..{df[col].nunique()-1}")

# ── 3.5 Log-Transform Target ─────────────────────────────────────────────────
# Harga Laku distribusinya sangat right-skewed (skewness > 5):
#   ada kendaraan seharga Rp100rb dan Rp2,5 Miliar sekaligus.
# Log-transform: log(1 + harga) → distribusi lebih simetris/normal
#   → Ridge Regression (meta-learner) bekerja jauh lebih baik
#   → Saat evaluasi, gunakan np.expm1() untuk kembali ke skala Rupiah
print("  [3.5] Log-transform variabel target...")
df['Target_Log'] = np.log1p(df['Harga_Laku'])
print(f"       Skewness sebelum : {df['Harga_Laku'].skew():.2f}  (sangat miring)")
print(f"       Skewness sesudah : {df['Target_Log'].skew():.2f}  (mendekati normal)")

# ── 3.6 Definisi Fitur & Train-Test Split ────────────────────────────────────
FITUR = [
    # Fitur asli (sudah di-encode)
    'Objek_Enc',                         # Motor=0 / Mobil=1 (dst.)
    'Merek_Enc',                         # Honda, Toyota, Suzuki, ...
    'Tipe_Enc',                          # Model spesifik kendaraan
    'KPKNL_Enc',                         # 72 kantor KPKNL
    'Warna_Enc',                         # Warna eksterior
    'Tahun Pembuatan',                   # Tahun produksi
    'Tahun Lelang',                      # Tahun lelang berlangsung
    'Kat. Lokasi (Semester II 2025)',    # Kategori 1-4 (indeks biaya hidup)
    'Kat. Lokasi (Semester I 2026)',     # Kategori 1-4 (versi terbaru)
    # Fitur hasil engineering
    'Umur_Kendaraan',                    # Tahun Lelang - Tahun Pembuatan
    'Kendaraan_Baru',                    # 1 jika umur ≤ 5 tahun
    'Log_Umur',                          # log(1 + Umur_Kendaraan)
]
TARGET = 'Target_Log'

X = df[FITUR].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print(f"\n  [3.6] Train-Test Split:")
print(f"       Total fitur    : {len(FITUR)}")
print(f"       Data Training  : {len(X_train):,} baris ({(1-TEST_SIZE)*100:.0f}%)")
print(f"       Data Testing   : {len(X_test):,}  baris  ({TEST_SIZE*100:.0f}%)")
print("  ✓ Preprocessing selesai")

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 4 — FUNGSI EVALUASI
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[4/10] Menyiapkan fungsi evaluasi model")
print("=" * 70)

def evaluasi_model(nama, model, X_tr, y_tr, X_te, y_te, verbose=True):
    """
    Latih model dan hitung 4 metrik evaluasi dalam skala Rupiah asli.

    Alur:
      1. model.fit(X_tr, y_tr)         → latih model pada data training
      2. model.predict(X_te)            → prediksi dalam skala log
      3. np.expm1(pred_log)             → inverse transform ke Rupiah
      4. Hitung RMSE, MAE, MAPE, R²

    Parameter
    ---------
    nama    : str   — nama model untuk tampilan output
    model   : obj   — objek sklearn estimator
    X_tr    : df    — fitur training
    y_tr    : series — target training (log-transformed)
    X_te    : df    — fitur testing
    y_te    : series — target testing (log-transformed)
    verbose : bool  — tampilkan output atau tidak

    Return
    ------
    dict dengan kunci: Model, RMSE, MAE, MAPE(%), R2,
                       RMSE_Juta, MAE_Juta, pred_rp, aktual_rp
    """
    model.fit(X_tr, y_tr)

    pred_log  = model.predict(X_te)
    pred_rp   = np.expm1(pred_log)    # Kembalikan ke Rupiah
    aktual_rp = np.expm1(y_te)

    # RMSE: akar rata-rata kuadrat error
    #   → sensitif terhadap outlier karena error dikuadratkan
    rmse = np.sqrt(mean_squared_error(aktual_rp, pred_rp))

    # MAE: rata-rata nilai absolut error
    #   → lebih robust dari RMSE, tidak terlalu terpengaruh outlier
    mae  = mean_absolute_error(aktual_rp, pred_rp)

    # MAPE: rata-rata persentase error
    #   → paling mudah diinterpretasi ("model salah rata-rata X%")
    #   +1e-10 untuk hindari pembagian dengan nol
    mape = np.mean(np.abs((aktual_rp - pred_rp) / (aktual_rp + 1e-10))) * 100

    # R²: seberapa baik model menjelaskan variansi data
    #   → 1.0 = sempurna, 0.0 = model sama dengan rata-rata, <0 = buruk
    r2   = r2_score(aktual_rp, pred_rp)

    if verbose:
        print(f"\n  {'─'*55}")
        print(f"  Model         : {nama}")
        print(f"  RMSE          : Rp {rmse:>18,.0f}   ({rmse/1e6:.2f} Juta)")
        print(f"  MAE           : Rp {mae:>18,.0f}   ({mae/1e6:.2f} Juta)")
        print(f"  MAPE          : {mape:.2f}%")
        print(f"  R² Score      : {r2:.4f}")

    return {
        'Model'     : nama,
        'RMSE'      : rmse,
        'MAE'       : mae,
        'MAPE (%)'  : round(mape, 3),
        'R2'        : round(r2, 4),
        'RMSE_Juta' : round(rmse/1e6, 2),
        'MAE_Juta'  : round(mae/1e6, 2),
        'pred_rp'   : pred_rp,
        'aktual_rp' : aktual_rp,
    }

print("  ✓ Fungsi evaluasi_model() siap — metrik: RMSE, MAE, MAPE, R²")

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 5 — DEFINISI 5 BASE LEARNER
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[5/10] Mendefinisikan 5 Base Learner")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# BASE LEARNER 1: RANDOM FOREST
# ─────────────────────────────────────────────────────────────────────────────
# Cara kerja:
#   1. Buat N pohon keputusan independen (N = n_estimators)
#   2. Setiap pohon dilatih pada SUBSET DATA berbeda (bootstrap sampling = bagging)
#   3. Setiap split mempertimbangkan sqrt(12)≈3 fitur acak (diversitas antar pohon)
#   4. Prediksi = RATA-RATA dari semua N pohon
#
# Kenapa dipilih:
#   → Sangat robust terhadap outlier harga (distribusi right-skewed besar)
#   → Memberikan feature_importances_ langsung tanpa library tambahan
#   → Tidak membutuhkan scaling (berbeda dari SVR)
# ─────────────────────────────────────────────────────────────────────────────
rf_model = RandomForestRegressor(
    n_estimators=300,      # 300 pohon → stabil, tidak terlalu lambat
    max_depth=12,          # Pohon max 12 level → cegah overfitting
    min_samples_split=4,   # Min 4 sampel untuk split node
    min_samples_leaf=2,    # Min 2 sampel per daun/leaf
    max_features='sqrt',   # sqrt(12)≈3-4 fitur per split → diversitas pohon
    n_jobs=-1,             # Gunakan semua CPU
    random_state=RANDOM_STATE
)

# ─────────────────────────────────────────────────────────────────────────────
# BASE LEARNER 2: XGBOOST (Extreme Gradient Boosting)
# ─────────────────────────────────────────────────────────────────────────────
# Cara kerja:
#   1. Bangun pohon pertama → prediksi awal (kasar)
#   2. Hitung RESIDUAL (selisih prediksi - aktual)
#   3. Bangun pohon kedua khusus untuk memprediksi residual tersebut
#   4. Update: pred_baru = pred_lama + learning_rate × pred_pohon_baru
#   5. Ulangi 500 kali → setiap iterasi fokus perbaiki kesalahan sebelumnya
#
# Regularisasi L1 (reg_alpha) + L2 (reg_lambda) mencegah overfitting secara
# matematis — jauh lebih efektif dari sekadar membatasi depth pohon.
#
# Kenapa dipilih:
#   → Terbukti terbaik untuk prediksi harga di Kaggle competitions
#   → Regularisasi mencegah overfitting pada dataset berukuran sedang
# ─────────────────────────────────────────────────────────────────────────────
xgb_model = XGBRegressor(
    n_estimators=500,       # 500 iterasi boosting
    learning_rate=0.05,     # Step size 5% per iterasi
                            #   kecil = lebih hati-hati, perlu lebih banyak iterasi
    max_depth=6,            # Kedalaman pohon = kompleksitas interaksi antar fitur
    subsample=0.85,         # 85% data disampling tiap iterasi → mencegah overfitting
    colsample_bytree=0.85,  # 85% fitur disampling tiap pohon
    reg_alpha=0.1,          # L1 Regularization: mendorong bobot kecil → nol
    reg_lambda=1.0,         # L2 Regularization: mengecilkan bobot besar
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbosity=0
)

# ─────────────────────────────────────────────────────────────────────────────
# BASE LEARNER 3: LIGHTGBM (Light Gradient Boosting Machine)
# ─────────────────────────────────────────────────────────────────────────────
# Cara kerja:
#   Sama seperti XGBoost (gradient boosting), tapi BERBEDA dalam strategi tumbuh:
#   → XGBoost : Level-wise — tumbuh semua node di level yang sama dulu
#   → LightGBM: Leaf-wise — langsung tumbuh ke daun dengan penurunan loss TERBESAR
#   Hasilnya: pohon lebih asimetris tapi akurasi lebih tinggi & lebih cepat
#
# Kenapa dipilih:
#   → 72 KPKNL + ribuan Merek-Tipe = data high-cardinality → LightGBM paling efisien
#   → Histogram-based binning → lebih cepat 3-5x dari XGBoost pada dataset besar
# ─────────────────────────────────────────────────────────────────────────────
lgbm_model = LGBMRegressor(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,         # Jumlah daun per pohon (leaf-wise)
                           #   63 = 2^6-1 (ekuivalen depth=6 untuk level-wise)
    max_depth=8,           # Batas atas kedalaman (safety net overfitting)
    subsample=0.85,
    colsample_bytree=0.85,
    min_child_samples=20,  # Min 20 sampel per daun → tidak overfit ke sampel kecil
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbose=-1
)

# ─────────────────────────────────────────────────────────────────────────────
# BASE LEARNER 4: CATBOOST (Categorical Boosting)
# ─────────────────────────────────────────────────────────────────────────────
# Cara kerja:
#   Sama seperti gradient boosting lainnya, tapi keunggulan utamanya pada
#   ORDERED TARGET ENCODING untuk fitur kategorikal:
#
#   Masalah encoding biasa (Label/OHE): jika kita encode 'KPKNL Jakarta III'
#   menggunakan rata-rata harga dari SEMUA data, kita "bocorkan" informasi
#   target ke dalam fitur → TARGET LEAKAGE → overfitting
#
#   Solusi CatBoost: saat mengkode observasi ke-i, hanya gunakan rata-rata
#   dari observasi ke-1 hingga ke-(i-1) → tidak ada leakage
#
# Kenapa dipilih:
#   → Dataset DJKN: Objek, Merek, KPKNL, Warna, Tipe = 5 fitur kategorikal
#   → CatBoost native untuk kategorikal → tidak perlu Label Encoding manual
# ─────────────────────────────────────────────────────────────────────────────
cat_model = CatBoostRegressor(
    iterations=500,        # Sama dengan n_estimators
    learning_rate=0.05,
    depth=7,               # Kedalaman symmetric tree
    l2_leaf_reg=3.0,       # Regularisasi L2 pada level daun
    random_seed=RANDOM_STATE,
    verbose=0
)

# ─────────────────────────────────────────────────────────────────────────────
# BASE LEARNER 5: SVR (Support Vector Regression)
# ─────────────────────────────────────────────────────────────────────────────
# Cara kerja:
#   SVR mencari fungsi f(x) yang memuat sebanyak mungkin titik data dalam
#   "tabung toleransi" selebar epsilon (ε-insensitive tube):
#   → Data DALAM tabung (|error| ≤ ε): tidak dihitung sebagai error
#   → Data DI LUAR tabung: dihitung sebagai error (= support vectors)
#   → Kernel RBF: K(xi,xj) = exp(-γ||xi-xj||²)
#     → memetakan data ke ruang berdimensi sangat tinggi
#     → hubungan non-linear di ruang asli menjadi linear di ruang baru
#
# Kenapa dipilih:
#   → SATU-SATUNYA base learner yang BUKAN berbasis pohon
#   → Diversitas paradigma ini kunci agar stacking memberikan gain signifikan
#     (jika semua base learner berbasis pohon, mereka cenderung buat error yang sama)
#
# WAJIB: SVR sangat sensitif terhadap skala fitur!
#   → Pipeline memastikan StandardScaler selalu jalan sebelum SVR
#   → Tanpa scaling: Tahun Pembuatan (~2015) mendominasi Kendaraan_Baru (0/1)
# ─────────────────────────────────────────────────────────────────────────────
svr_model = Pipeline([
    # Step 1: Normalisasi fitur → mean=0, std=1
    ('scaler', StandardScaler()),
    # Step 2: SVR dengan kernel RBF
    ('svr', SVR(
        kernel='rbf',   # Radial Basis Function kernel
        C=10,           # Regularisasi: C besar = fit data lebih ketat
        gamma='scale',  # γ = 1/(n_features × var(X)) — otomatis
        epsilon=0.05    # Lebar tabung toleransi
    ))
])

print("  1. Random Forest  — Bagging, 300 pohon, max_depth=12")
print("  2. XGBoost        — Gradient Boosting, 500 iter, L1+L2 reg")
print("  3. LightGBM       — Leaf-wise Boosting, 500 iter, 63 leaves")
print("  4. CatBoost       — Categorical Boosting, 500 iter, depth=7")
print("  5. SVR            — RBF Kernel + StandardScaler Pipeline")
print("  ✓ Semua base learner siap")

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 6 — TRAINING & EVALUASI BASE LEARNER INDIVIDUAL
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[6/10] Training & Evaluasi 5 Base Learner Individual")
print("=" * 70)
print("  (Setiap model dilatih secara terpisah untuk mengetahui performa dasar)")

daftar_model = [
    ('Random Forest', rf_model),
    ('XGBoost',       xgb_model),
    ('LightGBM',      lgbm_model),
    ('CatBoost',      cat_model),
    ('SVR',           svr_model),
]

hasil_semua    = []
model_terlatih = {}

for nama, model in daftar_model:
    print(f"\n  Melatih {nama}...")
    t0 = time.time()
    hasil = evaluasi_model(nama, model, X_train, y_train, X_test, y_test, verbose=True)
    elapsed = time.time() - t0
    print(f"  Waktu training : {elapsed:.1f} detik")
    hasil_semua.append(hasil)
    model_terlatih[nama] = model

# Ringkasan tabel perbandingan base learner
hasil_tabel = pd.DataFrame([
    {k: v for k, v in h.items() if k not in ['pred_rp','aktual_rp']}
    for h in hasil_semua
]).rename(columns={'R2':'R²','RMSE_Juta':'RMSE(Juta)','MAE_Juta':'MAE(Juta)'})
hasil_tabel = hasil_tabel.sort_values('R²', ascending=False).reset_index(drop=True)

print("\n" + "  " + "─" * 60)
print("  RINGKASAN BASE LEARNER (diurutkan berdasarkan R²)")
print("  " + "─" * 60)
print(f"  {'Model':<22} {'RMSE(Juta)':>10} {'MAE(Juta)':>10} {'MAPE(%)':>8} {'R²':>7}")
print("  " + "─" * 60)
for _, row in hasil_tabel.iterrows():
    print(f"  {row['Model']:<22} {row['RMSE(Juta)']:>10.2f} {row['MAE(Juta)']:>10.2f} "
          f"{row['MAPE (%)']:>8.2f} {row['R²']:>7.4f}")

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 7 — MEMBANGUN STACKING ENSEMBLE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[7/10] Membangun & Melatih Stacking Ensemble")
print("=" * 70)
print("""
  Arsitektur Stacking (5-Fold Cross Validation):
  ┌────────────────────────────────────────────────────────────────┐
  │  DATA TRAINING (80%)                                           │
  │                                                                │
  │  ┌── 5-Fold CV ──────────────────────────────────────────────┐│
  │  │                                                            ││
  │  │  Fold 1-4 → Latih   │   Fold 5 → Prediksi OOF            ││
  │  │                                                            ││
  │  │   RF  → pred_rf_oof     (Out-of-Fold predictions)         ││
  │  │   XGB → pred_xgb_oof    ← tidak melihat data training     ││
  │  │   LGB → pred_lgb_oof      base learner-nya sendiri        ││
  │  │   Cat → pred_cat_oof    ← mencegah data leakage           ││
  │  │   SVR → pred_svr_oof                                      ││
  │  └────────────────────────────────────────────────────────────┘│
  │                                                                │
  │  Meta-Features = [RF|XGB|LGB|Cat|SVR]  (N×5 matrix)          │
  │                          ↓                                     │
  │            Ridge Regression (Meta-Learner)                    │
  │            Belajar bobot optimal tiap base learner             │
  └────────────────────────────────────────────────────────────────┘
""")

# Definisi ulang estimators yang FRESH (belum difit)
# StackingRegressor butuh objek model baru (yang belum dilatih)
estimators_stack = [
    ('rf', RandomForestRegressor(
        n_estimators=300, max_depth=12, min_samples_split=4,
        min_samples_leaf=2, max_features='sqrt',
        n_jobs=-1, random_state=RANDOM_STATE)),

    ('xgb', XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.1, reg_lambda=1.0,
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=0)),

    ('lgbm', LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=63,
        max_depth=8, subsample=0.85, colsample_bytree=0.85,
        min_child_samples=20, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)),

    ('cat', CatBoostRegressor(
        iterations=500, learning_rate=0.05, depth=7,
        l2_leaf_reg=3.0, random_seed=RANDOM_STATE, verbose=0)),

    ('svr', Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.05))
    ])),
]

stacking = StackingRegressor(
    estimators=estimators_stack,
    final_estimator=Ridge(alpha=1.0),
    # Ridge Regression sebagai meta-learner:
    #   → alpha=1.0: regularisasi L2 sedang
    #   → mencegah meta-learner bergantung terlalu besar pada satu base learner
    #   → lebih stabil dari OLS biasa untuk meta-features yang berkorelasi tinggi
    cv=N_CV_FOLDS,
    # 5-Fold CV untuk generate meta-features (OOF predictions):
    #   → Setiap baris training mendapat prediksi dari base learner
    #     yang BELUM MELIHAT baris tersebut saat training
    #   → Ini mencegah overfitting di level meta-learning
    passthrough=False,
    # False: meta-learner hanya terima 5 prediksi base learner
    # True : meta-learner juga terima 12 fitur asli
    # → False dipilih: lebih sederhana & interpretasi lebih jelas
    n_jobs=-1
)

print("  Memulai training Stacking Ensemble...")
print(f"  (5 base learner × 5-Fold CV = 25 fitting + 1 meta-learner fitting)")
t0 = time.time()
stacking.fit(X_train, y_train)
elapsed = time.time() - t0
print(f"  ✓ Selesai dalam {elapsed:.1f} detik ({elapsed/60:.1f} menit)")

# Evaluasi stacking
pred_stack_log = stacking.predict(X_test)
pred_stack_rp  = np.expm1(pred_stack_log)
aktual_rp      = np.expm1(y_test)

rmse_s = np.sqrt(mean_squared_error(aktual_rp, pred_stack_rp))
mae_s  = mean_absolute_error(aktual_rp, pred_stack_rp)
mape_s = np.mean(np.abs((aktual_rp - pred_stack_rp) / (aktual_rp + 1e-10))) * 100
r2_s   = r2_score(aktual_rp, pred_stack_rp)

print(f"\n  HASIL EVALUASI STACKING ENSEMBLE:")
print(f"  {'─'*50}")
print(f"  RMSE   : Rp {rmse_s:>18,.0f}  ({rmse_s/1e6:.2f} Juta)")
print(f"  MAE    : Rp {mae_s:>18,.0f}  ({mae_s/1e6:.2f} Juta)")
print(f"  MAPE   : {mape_s:.2f}%")
print(f"  R²     : {r2_s:.4f}")

hasil_stack = {
    'Model': '★ STACKING ENSEMBLE', 'RMSE': rmse_s, 'MAE': mae_s,
    'MAPE (%)': round(mape_s, 3), 'R2': round(r2_s, 4),
    'RMSE_Juta': round(rmse_s/1e6, 2), 'MAE_Juta': round(mae_s/1e6, 2)
}

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 8 — PERBANDINGAN LENGKAP & VISUALISASI
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[8/10] Perbandingan Lengkap & Visualisasi Hasil")
print("=" * 70)

# Gabungkan hasil base learner + stacking
semua_clean = [{k:v for k,v in h.items() if k not in ['pred_rp','aktual_rp']}
               for h in hasil_semua]
semua_clean.append(hasil_stack)
df_hasil = pd.DataFrame(semua_clean).rename(
    columns={'R2':'R²','RMSE_Juta':'RMSE(Juta)','MAE_Juta':'MAE(Juta)'}
).sort_values('R²', ascending=False).reset_index(drop=True)

print("\n  TABEL PERBANDINGAN LENGKAP (diurutkan berdasarkan R²)")
print("  " + "─" * 65)
print(f"  {'Model':<25} {'RMSE(Juta)':>10} {'MAE(Juta)':>10} {'MAPE(%)':>8} {'R²':>7}")
print("  " + "─" * 65)
for _, row in df_hasil.iterrows():
    mark = "  ◄ TERBAIK" if row['Model'] == df_hasil.iloc[0]['Model'] else ""
    print(f"  {row['Model']:<25} {row['RMSE(Juta)']:>10.2f} {row['MAE(Juta)']:>10.2f} "
          f"{row['MAPE (%)']:>8.2f} {row['R²']:>7.4f}{mark}")

# Gain stacking vs best base learner
r2_base_best = df_hasil[~df_hasil['Model'].str.contains('★')]['R²'].max()
gain_r2 = r2_s - r2_base_best
print(f"\n  Gain R² Stacking vs Base Learner terbaik: +{gain_r2:.4f} ({gain_r2*100:.2f}%)")

# ── Visualisasi 4-panel ───────────────────────────────────────────────────────
print("\n  Membuat grafik perbandingan...")
model_labels = [m.replace('★ ','') for m in df_hasil['Model']]
bar_colors   = ['#FFD700' if '★' in m else '#2196F3' for m in df_hasil['Model']]

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Perbandingan Performa: Base Learner vs Stacking Ensemble\n(Lelang Kendaraan Dinas DJKN)',
             fontsize=13, fontweight='bold', y=1.01)

# Panel 1: R²
bars = axes[0,0].bar(range(len(model_labels)), df_hasil['R²'],
                     color=bar_colors, edgecolor='white', width=0.6)
axes[0,0].set_title('R² Score ↑ (lebih besar = lebih baik)', fontweight='bold')
axes[0,0].set_xticks(range(len(model_labels)))
axes[0,0].set_xticklabels(model_labels, rotation=30, ha='right', fontsize=9)
axes[0,0].set_ylim(df_hasil['R²'].min()*0.98, 1.0)
for bar, val in zip(bars, df_hasil['R²']):
    axes[0,0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0003,
                   f'{val:.4f}', ha='center', fontsize=8, fontweight='bold')
axes[0,0].axhline(0.9, color='red', linestyle='--', alpha=0.5, label='R²=0.90')
axes[0,0].legend(fontsize=9)

# Panel 2: MAPE
bars = axes[0,1].bar(range(len(model_labels)), df_hasil['MAPE (%)'],
                     color=bar_colors, edgecolor='white', width=0.6)
axes[0,1].set_title('MAPE % ↓ (lebih kecil = lebih baik)', fontweight='bold')
axes[0,1].set_xticks(range(len(model_labels)))
axes[0,1].set_xticklabels(model_labels, rotation=30, ha='right', fontsize=9)
for bar, val in zip(bars, df_hasil['MAPE (%)']):
    axes[0,1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                   f'{val:.2f}%', ha='center', fontsize=8)

# Panel 3: RMSE
bars = axes[1,0].bar(range(len(model_labels)), df_hasil['RMSE(Juta)'],
                     color=bar_colors, edgecolor='white', width=0.6)
axes[1,0].set_title('RMSE (Juta Rp) ↓ (lebih kecil = lebih baik)', fontweight='bold')
axes[1,0].set_xticks(range(len(model_labels)))
axes[1,0].set_xticklabels(model_labels, rotation=30, ha='right', fontsize=9)
for bar, val in zip(bars, df_hasil['RMSE(Juta)']):
    axes[1,0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                   f'{val:.1f}', ha='center', fontsize=8)

# Panel 4: Actual vs Predicted scatter (Stacking)
aktual_jt    = aktual_rp / 1e6
prediksi_jt  = pred_stack_rp / 1e6
axes[1,1].scatter(aktual_jt, prediksi_jt, alpha=0.25, s=7, color='#2196F3')
mn, mx = min(aktual_jt.min(), prediksi_jt.min()), max(aktual_jt.max(), prediksi_jt.max())
axes[1,1].plot([mn, mx], [mn, mx], 'r--', lw=2, label='Prediksi Sempurna')
axes[1,1].set_title(f'Actual vs Predicted — Stacking (R²={r2_s:.4f})', fontweight='bold')
axes[1,1].set_xlabel('Harga Aktual (Juta Rp)')
axes[1,1].set_ylabel('Harga Prediksi (Juta Rp)')
axes[1,1].legend(fontsize=9)
axes[1,1].text(0.05, 0.93, 'Titik dekat garis merah = prediksi akurat',
               transform=axes[1,1].transAxes, fontsize=8, color='red', alpha=0.7)

plt.tight_layout()
path_cmp = os.path.join(OUTPUT_DIR, '02_perbandingan_model.png')
plt.savefig(path_cmp, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Grafik perbandingan disimpan → {path_cmp}")

# ── Visualisasi Error Distribution ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Distribusi Error Prediksi — Stacking Ensemble', fontsize=12, fontweight='bold')

error_jt  = (pred_stack_rp - aktual_rp) / 1e6
error_pct = (pred_stack_rp - aktual_rp) / (aktual_rp + 1e-10) * 100

axes[0].hist(error_jt.clip(-100, 100), bins=60, color='#FF5722', edgecolor='white', alpha=0.85)
axes[0].axvline(0, color='black', linewidth=1.5, linestyle='--', label='Error = 0 (sempurna)')
axes[0].axvline(error_jt.mean(), color='red', linewidth=1.5,
                label=f'Rata-rata: Rp{error_jt.mean():.1f}Jt')
axes[0].set_title('Distribusi Error (Juta Rp)', fontweight='bold')
axes[0].set_xlabel('Prediksi - Aktual (Juta Rp)')
axes[0].set_ylabel('Frekuensi')
axes[0].legend(fontsize=9)

axes[1].hist(error_pct.clip(-100, 100), bins=60, color='#9C27B0', edgecolor='white', alpha=0.85)
axes[1].axvline(0, color='black', linewidth=1.5, linestyle='--', label='Error = 0%')
axes[1].axvline(error_pct.mean(), color='red', linewidth=1.5,
                label=f'Rata-rata: {error_pct.mean():.1f}%')
axes[1].set_title('Distribusi Error (%)', fontweight='bold')
axes[1].set_xlabel('Error (%)')
axes[1].set_ylabel('Frekuensi')
axes[1].legend(fontsize=9)

plt.tight_layout()
path_err = os.path.join(OUTPUT_DIR, '03_distribusi_error.png')
plt.savefig(path_err, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Grafik distribusi error disimpan → {path_err}")

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 9 — FEATURE IMPORTANCE & SHAP
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[9/10] Feature Importance & SHAP Analysis")
print("=" * 70)

# ── 9.1 Built-in Feature Importance ─────────────────────────────────────────
# Random Forest dan XGBoost menyimpan feature importances setelah .fit()
# Nilainya mengukur seberapa besar rata-rata penurunan impurity (error)
# yang disumbangkan oleh setiap fitur di semua pohon.
print("\n  [9.1] Feature Importance dari Random Forest & XGBoost")

fi_rf  = model_terlatih['Random Forest'].feature_importances_
fi_xgb = model_terlatih['XGBoost'].feature_importances_
fi_df  = pd.DataFrame({'Fitur': FITUR, 'RF': fi_rf, 'XGBoost': fi_xgb})
fi_df  = fi_df.sort_values('RF', ascending=False).reset_index(drop=True)

print(f"\n  {'Rank':<5} {'Fitur':<38} {'RF':>8} {'XGBoost':>10}")
print("  " + "─" * 64)
for i, (_, row) in enumerate(fi_df.iterrows(), 1):
    print(f"  {i:<5} {row['Fitur']:<38} {row['RF']:>8.4f} {row['XGBoost']:>10.4f}")

# Visualisasi Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Feature Importance Comparison', fontsize=12, fontweight='bold')

for ax, col, color, title in [
    (axes[0], 'RF', '#2196F3', 'Random Forest'),
    (axes[1], 'XGBoost', '#FF5722', 'XGBoost')
]:
    sorted_df = fi_df.sort_values(col)
    ax.barh(sorted_df['Fitur'], sorted_df[col], color=color, alpha=0.85, edgecolor='white')
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Importance Score')
    mean_val = fi_df[col].mean()
    ax.axvline(mean_val, color='red', linestyle='--',
               label=f'Rata-rata: {mean_val:.4f}')
    ax.legend(fontsize=9)

plt.tight_layout()
path_fi = os.path.join(OUTPUT_DIR, '04_feature_importance.png')
plt.savefig(path_fi, dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Grafik feature importance disimpan → {path_fi}")

# ── 9.2 SHAP Values ─────────────────────────────────────────────────────────
# SHAP (SHapley Additive exPlanations) memberikan penjelasan TIAP prediksi:
#   → Nilai SHAP positif: fitur ini mendorong prediksi LEBIH TINGGI dari rata-rata
#   → Nilai SHAP negatif: fitur ini mendorong prediksi LEBIH RENDAH dari rata-rata
#   → Besarnya nilai SHAP = seberapa besar pengaruhnya
#
# Berbeda dari feature importance biasa yang hanya memberikan angka global,
# SHAP menjelaskan "kenapa model memprediksi harga ini untuk kendaraan ini"
print("\n  [9.2] Menghitung SHAP Values (XGBoost, 500 sampel)...")

np.random.seed(RANDOM_STATE)
idx_sample  = np.random.choice(len(X_test), size=min(500, len(X_test)), replace=False)
X_shap      = X_test.iloc[idx_sample]

# TreeExplainer: dioptimasi untuk model berbasis pohon (XGBoost, RF, LightGBM, CatBoost)
explainer   = shap.TreeExplainer(model_terlatih['XGBoost'])
shap_values = explainer.shap_values(X_shap)

mean_shap = np.abs(shap_values).mean(axis=0)
shap_rank = pd.DataFrame({'Fitur': FITUR, 'Mean_SHAP': mean_shap})
shap_rank = shap_rank.sort_values('Mean_SHAP', ascending=False).reset_index(drop=True)

print(f"\n  Ranking SHAP (kontribusi rata-rata ke prediksi harga):")
print(f"  {'Rank':<5} {'Fitur':<38} {'Mean |SHAP|':>12}")
print("  " + "─" * 58)
for i, (_, row) in enumerate(shap_rank.iterrows(), 1):
    bar = '█' * int(row['Mean_SHAP'] / mean_shap.max() * 20)
    print(f"  {i:<5} {row['Fitur']:<38} {row['Mean_SHAP']:>10.4f}  {bar}")

# SHAP Summary Bar Plot
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_shap, feature_names=FITUR, plot_type="bar", show=False)
plt.title('SHAP Feature Importance (XGBoost)\nBar panjang = kontribusi besar terhadap prediksi harga',
          fontsize=11, fontweight='bold')
plt.tight_layout()
path_shap1 = os.path.join(OUTPUT_DIR, '05_shap_bar.png')
plt.savefig(path_shap1, dpi=150, bbox_inches='tight')
plt.close()

# SHAP Beeswarm Plot (lebih detail)
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_shap, feature_names=FITUR, show=False)
plt.title('SHAP Beeswarm Plot\nMerah=nilai fitur tinggi  |  Biru=nilai fitur rendah\n'
          'Kanan=prediksi naik  |  Kiri=prediksi turun',
          fontsize=11, fontweight='bold')
plt.tight_layout()
path_shap2 = os.path.join(OUTPUT_DIR, '06_shap_beeswarm.png')
plt.savefig(path_shap2, dpi=150, bbox_inches='tight')
plt.close()

print(f"  ✓ Grafik SHAP bar disimpan       → {path_shap1}")
print(f"  ✓ Grafik SHAP beeswarm disimpan  → {path_shap2}")
print("\n  Cara membaca Beeswarm Plot:")
print("    → Setiap titik = 1 prediksi pada data testing")
print("    → Posisi horizontal = besar kontribusi SHAP (+/-)")
print("    → Warna merah = nilai fitur tinggi")
print("    → Warna biru  = nilai fitur rendah")
print("    → Contoh: titik merah di kanan pada 'Tipe_Enc'")
print("      = tipe kendaraan premium mendorong harga NAIK")

# ═══════════════════════════════════════════════════════════════════════════════
# BAGIAN 10 — CONTOH PREDIKSI BARU & SIMPAN MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("[10/10] Contoh Prediksi Kendaraan Baru & Simpan Model")
print("=" * 70)

def prediksi_kendaraan_baru(data_kendaraan, model, encoders, fitur_list):
    """
    Prediksi harga laku kendaraan yang belum ada di dataset training.

    Parameter
    ---------
    data_kendaraan : dict dengan kunci:
        Objek, Merek, Tipe, KPKNL, Warna,
        Tahun_Pembuatan, Tahun_Lelang,
        Kat_Lok_S2_2025, Kat_Lok_S1_2026
    model     : stacking model yang sudah dilatih
    encoders  : dict LabelEncoder per kolom kategorikal
    fitur_list: list nama fitur yang digunakan model

    Return
    ------
    float: Prediksi harga laku (Rupiah)
    """
    d = data_kendaraan.copy()

    # Hitung fitur engineering
    umur = d['Tahun_Lelang'] - d['Tahun_Pembuatan']
    umur = max(0, min(umur, 60))

    row = {
        'Tahun Pembuatan'                  : d['Tahun_Pembuatan'],
        'Tahun Lelang'                     : d['Tahun_Lelang'],
        'Kat. Lokasi (Semester II 2025)'   : d['Kat_Lok_S2_2025'],
        'Kat. Lokasi (Semester I 2026)'    : d['Kat_Lok_S1_2026'],
        'Umur_Kendaraan'                   : umur,
        'Kendaraan_Baru'                   : int(umur <= 5),
        'Log_Umur'                         : np.log1p(umur),
    }

    # Encode kolom kategorikal
    for col in ['Objek', 'Merek', 'Tipe', 'KPKNL', 'Warna']:
        enc = encoders[col]
        val = str(d[col])
        if val in enc.classes_:
            row[col + '_Enc'] = int(enc.transform([val])[0])
        else:
            print(f"    ⚠ '{val}' tidak ada di training → pakai default (0)")
            row[col + '_Enc'] = 0

    df_pred  = pd.DataFrame([row])
    pred_log = model.predict(df_pred[fitur_list])[0]
    return float(np.expm1(pred_log))


# ── Contoh 1: Mobil Toyota Kijang Innova ─────────────────────────────────────
print("\n  ─── Contoh Prediksi 1: Toyota Kijang Innova (Jakarta, 2015) ───")
k1 = {'Objek':'Mobil','Merek':'Toyota','Tipe':'Kijang Innova',
      'KPKNL':'KPKNL Jakarta III','Warna':'Hitam',
      'Tahun_Pembuatan':2015,'Tahun_Lelang':2024,
      'Kat_Lok_S2_2025':2,'Kat_Lok_S1_2026':2}
h1 = prediksi_kendaraan_baru(k1, stacking, le_dict, FITUR)
print(f"  Kendaraan   : {k1['Merek']} {k1['Tipe']}")
print(f"  Tahun Buat  : {k1['Tahun_Pembuatan']}  |  Umur: {k1['Tahun_Lelang']-k1['Tahun_Pembuatan']} tahun")
print(f"  Lokasi      : {k1['KPKNL']} (Kategori {k1['Kat_Lok_S2_2025']})")
print(f"  PREDIKSI    : Rp {h1:>15,.0f}  ({h1/1e6:.2f} Juta)")

# ── Contoh 2: Motor Honda Beat ────────────────────────────────────────────────
print("\n  ─── Contoh Prediksi 2: Honda Beat (Balikpapan, 2018) ───")
k2 = {'Objek':'Motor','Merek':'Honda','Tipe':'Beat',
      'KPKNL':'KPKNL Balikpapan','Warna':'Merah',
      'Tahun_Pembuatan':2018,'Tahun_Lelang':2024,
      'Kat_Lok_S2_2025':3,'Kat_Lok_S1_2026':3}
h2 = prediksi_kendaraan_baru(k2, stacking, le_dict, FITUR)
print(f"  Kendaraan   : {k2['Merek']} {k2['Tipe']}")
print(f"  Tahun Buat  : {k2['Tahun_Pembuatan']}  |  Umur: {k2['Tahun_Lelang']-k2['Tahun_Pembuatan']} tahun")
print(f"  Lokasi      : {k2['KPKNL']} (Kategori {k2['Kat_Lok_S2_2025']})")
print(f"  PREDIKSI    : Rp {h2:>15,.0f}  ({h2/1e6:.2f} Juta)")

# ── Contoh 3: Mitsubishi Kuda (tua) ──────────────────────────────────────────
print("\n  ─── Contoh Prediksi 3: Mitsubishi Kuda GLS (Palopo, 2004) ───")
k3 = {'Objek':'Mobil','Merek':'Mitsubishi','Tipe':'Kuda VA1W GLS',
      'KPKNL':'KPKNL Palopo','Warna':'Silver',
      'Tahun_Pembuatan':2004,'Tahun_Lelang':2023,
      'Kat_Lok_S2_2025':3,'Kat_Lok_S1_2026':3}
h3 = prediksi_kendaraan_baru(k3, stacking, le_dict, FITUR)
print(f"  Kendaraan   : {k3['Merek']} {k3['Tipe']}")
print(f"  Tahun Buat  : {k3['Tahun_Pembuatan']}  |  Umur: {k3['Tahun_Lelang']-k3['Tahun_Pembuatan']} tahun (tua)")
print(f"  Lokasi      : {k3['KPKNL']} (Kategori {k3['Kat_Lok_S2_2025']})")
print(f"  PREDIKSI    : Rp {h3:>15,.0f}  ({h3/1e6:.2f} Juta)")

# ── Simpan semua model & artifact ─────────────────────────────────────────────
print("\n  Menyimpan model & artifact...")
joblib.dump(stacking,  os.path.join(OUTPUT_DIR, 'stacking_ensemble.pkl'))
joblib.dump(le_dict,   os.path.join(OUTPUT_DIR, 'label_encoders.pkl'))
joblib.dump(FITUR,     os.path.join(OUTPUT_DIR, 'feature_list.pkl'))

for nama, model in model_terlatih.items():
    fname = nama.lower().replace(' ', '_') + '.pkl'
    joblib.dump(model, os.path.join(OUTPUT_DIR, fname))

df_hasil.to_csv(os.path.join(OUTPUT_DIR, 'hasil_evaluasi.csv'), index=False)

print(f"\n  File yang disimpan di folder '{OUTPUT_DIR}/':")
for f in sorted(os.listdir(OUTPUT_DIR)):
    fpath  = os.path.join(OUTPUT_DIR, f)
    size   = os.path.getsize(fpath) / 1024
    unit   = 'KB'
    if size > 1024:
        size /= 1024
        unit = 'MB'
    print(f"    {f:<45} {size:>6.1f} {unit}")

# ═══════════════════════════════════════════════════════════════════════════════
# RINGKASAN AKHIR
# ═══════════════════════════════════════════════════════════════════════════════
print("\n")
print("=" * 70)
print("  SELESAI — RINGKASAN HASIL PENELITIAN")
print("=" * 70)
print(f"""
  Dataset      : {len(df):,} transaksi | 72 KPKNL | 2022–2026
  Fitur Input  : {len(FITUR)} fitur (9 asli + 3 engineered)
  Base Learner : Random Forest, XGBoost, LightGBM, CatBoost, SVR
  Meta-Learner : Ridge Regression (alpha=1.0)
  CV Strategy  : {N_CV_FOLDS}-Fold Cross Validation

  ┌─────────────────────────────────────────────────────────┐
  │           HASIL STACKING ENSEMBLE (FINAL)               │
  │  R²     : {r2_s:.4f}                                       │
  │  MAPE   : {mape_s:.2f}%                                      │
  │  RMSE   : Rp {rmse_s/1e6:.2f} Juta                             │
  │  MAE    : Rp {mae_s/1e6:.2f} Juta                              │
  └─────────────────────────────────────────────────────────┘

  Gain vs Base Learner terbaik: R² +{gain_r2:.4f} ({gain_r2*100:.2f}%)
  Output tersimpan di folder  : {OUTPUT_DIR}/
  Grafik tersimpan            : 6 file PNG
  Model tersimpan             : stacking_ensemble.pkl + 5 pkl

  Cara load model di kemudian hari:
    import joblib, numpy as np
    model  = joblib.load('{OUTPUT_DIR}/stacking_ensemble.pkl')
    encoders = joblib.load('{OUTPUT_DIR}/label_encoders.pkl')
    fitur  = joblib.load('{OUTPUT_DIR}/feature_list.pkl')
    pred   = np.expm1(model.predict(X_baru[fitur]))
""")
print("=" * 70)
