# adaptive-cp-drift

**Judul kerja:** Adaptive Conformal Prediction Berbasis Pembobotan Peluruhan Waktu untuk Estimasi Ketidakpastian pada Aliran Data dengan Pergeseran Distribusi

**Hipotesis**
- **H1:** Pada abrupt/gradual drift, pembobotan peluruhan ($\lambda<1$) memulihkan rolling coverage mendekati $1-\alpha$ lebih cepat daripada Split CP ($\lambda=1$).
- **H2:** Ada trade-off terukur antara $\lambda$ kecil (adaptasi cepat) dan lebar interval / varians akibat $N_{\text{eff}}$ yang menyusut.

**Cara menjalankan tes:** `python conformal.py`

---

## Progress Tracker

| Minggu | Fokus | Status |
| :--- | :--- | :--- |
| 1 | Teori + baseline Split CP + weighted quantile | **Hampir selesai** (lihat checklist) |
| 2 | Generator drift sintetis + walk-forward + kegagalan baseline | Belum mulai |
| 3 | Exp. Weighted CP, Sliding Window, ACI + ablasi multi-seed | Belum mulai |
| 4 | Validasi dataset publik (UCI Appliances, Air Quality) + latency | Belum mulai |
| 5 | Analisis kegagalan + laporan IMRaD 5-6 halaman | Belum mulai |

### Checklist Minggu 1

- [x] `conformal.py`: `conformal_quantile`, `weighted_conformal_quantile`, `decay_weights`, `n_eff`, `lambda_min`, `SplitCP`
- [x] Validasi input (`alpha`, skor kosong/NaN, bobot nol)
- [x] Tes: bobot seragam == Split CP standar
- [x] Tes: coverage finite-sample dalam $[1-\alpha,\ 1-\alpha+\frac{1}{n+1}]$
- [x] Tes: bobot tetap + data exchangeable tetap $\ge 1-\alpha$
- [x] Tes: ambang $\lambda_{\min}$
- [ ] Baca Angelopoulos & Bates (Bagian 1-3 + bukti coverage), cocokkan dengan catatan di bawah
- [ ] Baca Barber et al. 2023, cek rumus batas coverage dan konvensi $w_{n+1}=1$
- [ ] (Opsional) Validasi `SplitCP` terhadap MAPIE
- [ ] Putuskan grid $\lambda$ final (lihat Temuan 1)

---

## Catatan Minggu 1

### 1. Bukti coverage Split CP (exchangeable)

Skor $S_i=|Y_i-\hat\mu(X_i)|$, $i=1..n$ (kalibrasi) dan $S_{n+1}$ (test), exchangeable. Misal $\hat q$ = skor terkecil ke-$k$, $k=\lceil (n+1)(1-\alpha)\rceil$.

- $S_{n+1}\le\hat q$ ekuivalen dengan rank $S_{n+1}$ di antara $n+1$ skor $\le k$.
- Exchangeability membuat rank seragam pada $\{1..n+1\}$ (tanpa ties), jadi $\mathbb{P}=\frac{k}{n+1}\ge 1-\alpha$.
- Karena $k<(n+1)(1-\alpha)+1$: $\ \mathbb{P}<1-\alpha+\frac{1}{n+1}$.

### 2. Kuantil terbobot dan titik $+\infty$

$$\hat q=\text{Quantile}_{1-\alpha}\Big(\sum_{i=1}^n p_i\,\delta_{S_i}+p_{n+1}\,\delta_{+\infty}\Big),\quad p_i=\frac{w_i}{\sum_{j\le n}w_j+w_{n+1}}$$

$S_{n+1}$ belum diketahui saat prediksi, jadi massa $p_{n+1}$ ditaruh di $+\infty$ (kasus terburuk). Jika massa finite $<1-\alpha$, maka $\hat q=+\infty$. Bobot seragam kembali ke rumus Split CP.

### 3. Temuan: ambang $\lambda_{\min}$ (terverifikasi numerik)

Dengan $w_i=\lambda^{n-1-i}$, $w_{n+1}=1$, $n\to\infty$: massa finite $=\frac{1}{2-\lambda}$. Kuantil finite jika

$$\lambda\ \ge\ 2-\frac{1}{1-\alpha}\qquad(\alpha=0.1\Rightarrow\lambda_{\min}\approx 0.8889)$$

Hasil tes ($n=500$, $\alpha=0.1$):

| $\lambda$ | massa finite | $\hat q$ | catatan |
| :--- | :--- | :--- | :--- |
| 0.85 | 0.870 | $\infty$ | interval tak terbatas |
| 0.88 | 0.893 | $\infty$ | interval tak terbatas |
| 0.89 | 0.901 | 3.90 | finite tapi hampir skor maksimum |
| 0.90 | 0.909 | 3.90 | idem |
| 0.95 | 0.952 | 1.89 | |
| 0.99 | 0.990 | 1.59 | |

**Implikasi untuk H2:** sebelum interval menjadi tak terbatas, ia sudah membengkak. Ada batas bawah $\lambda$ yang bergantung pada $\alpha$.

**Grid $\lambda$ usulan (revisi PRD):** $\{0.92,\ 0.95,\ 0.98,\ 0.99,\ 0.995\}$. Opsional: pertahankan $0.85$/$0.90$ sebagai contoh kegagalan yang sengaja dilaporkan.

### 4. $N_{\text{eff}}$

$N_{\text{eff}}\to\frac{1+\lambda}{1-\lambda}$ untuk $n$ besar: $\lambda=0.85\to12$, $0.95\to39$, $0.99\to196$ (pada $n=500$ nilainya 12.3 / 39.0 / 196.4).

### 5. Preview kegagalan baseline

Shift skala $\sigma:1\to3$: coverage Split CP jatuh ke **0.441** (target 0.90). Ini satu $q$ tetap; versi sekuensial dibuat di Minggu 2.

### 6. Hasil tes terakhir

| Tes | Hasil |
| :--- | :--- |
| Coverage finite-sample ($n=50$) | 0.9027 dalam [0.9000, 0.9196] |
| Bobot tetap $\lambda=0.97$, exchangeable | 0.9181 ($\ge 0.90$) |
| Ambang $\lambda_{\min}$ | sesuai prediksi |

---

## Keputusan Desain

- Skor nonkonformitas: $|y-\hat y|$.
- Bobot kalibrasi: sampel terbaru berbobot 1, $w_i=\lambda^{n-1-i}$.
- Bobot titik test dipatok $w_{n+1}=1$ dan tidak diperlakukan sebagai hyperparameter (teorema bobot tetap diturunkan di bawah konvensi ini).
- Toleransi floating-point `_TOL = 1e-12` pada perbandingan massa kumulatif. Efek ke coverage diabaikan.
- Bobot yang di-tune dari data (mis. $\lambda$ dipilih dari data) tidak tercakup teorema bobot tetap. Catat di laporan.

## Hal yang Masih Perlu Diverifikasi ke Sumber Asli

Beberapa butir ditulis dari ingatan, bukan dari membaca paper:

1. Rumus batas coverage Barber et al. (suku $d_{TV}$ dan definisi $Z^i$).
2. Konvensi $w_{n+1}=1$ dan syarat $w_i\in[0,1]$ di Barber et al.
3. Judul dan atribusi paper nomor 4 di daftar bacaan: EnbPI (Xu & Xie, ICML 2021) dan SPCI adalah dua paper berbeda. Cek di arXiv sebelum dikutip.
4. Nomor bagian/lampiran di Angelopoulos & Bates.
5. Batas atas coverage $1-\alpha+\frac{1}{n+1}$ bisa terlampaui pada data diskret dengan banyak ties.

## Rencana Minggu 2

- Generator sintetis di `data/synthetic/`: abrupt shift, gradual drift, variance spike.
- Loop walk-forward sekuensial (`runner.py`) yang memperbarui $q_t$ tiap langkah (menggantikan preview satu-$q$-tetap).
- `metrics.py`: rolling coverage, interval width, Winkler score, $N_{\text{eff}}$.
- Deliverable: notebook yang menunjukkan rolling coverage Split CP jatuh saat changepoint.

## Struktur Repositori

```text
adaptive-cp-drift/
├── data/{synthetic,raw_public}/
├── src/{forecasters,conformal,metrics,runner}.py
├── notebooks/01_proof_verification.ipynb
└── report/draft_paper.md
```