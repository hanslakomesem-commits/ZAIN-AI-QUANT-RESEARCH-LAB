# ZAIN AI QUANT RESEARCH LAB — QR-001 v0.1

Riset simulasi saja. Tidak ada API key, transaksi bursa, atau perubahan aplikasi lama.

## Hipotesis yang dikunci sebelum melihat hasil
- Funding crowding: short dua kontrak dengan funding kumulatif 7 hari tertinggi, long dua terendah.
- Funding continuation: arah sebaliknya, sebagai hipotesis pembanding.
- Momentum control: long dua kontrak dengan return 7 hari tertinggi, short dua terendah.
- Universe tetap: BTC, ETH, BNB, SOL, XRP, ADA, DOGE, LINK (USDT perpetual Binance). Pemilihan retrospektif berisiko survivorship bias. Tidak mewakili seluruh pasar.
- Setiap posisi target 25% NAV, gross 100%, net 0% pada saat rebalance, tidak ada penggandaan leverage. Simulasi bukan jaminan market-neutral sepanjang hari.
- Sinyal 00:00 UTC memakai observasi sebelum waktu itu; eksekusi pada open 01:00 UTC, rebalance harian. Funding dihitung per kejadian dengan harga open per jam sebagai pendekatan mark price; timestamp funding dibulatkan ke jam terdekat dengan toleransi 1 menit.
- Biaya per perubahan notional satu sisi: 7 bps (asumsi gabungan fee/slippage), stress 14 bps. Harga eksekusi open merupakan pendekatan, bukan rekonstruksi fill aktual. Penutupan akhir dikenai biaya.
- Modal simulasi 100 USDT. Minimum order, margin, liquidation, spread aktual, latensi, intraday drawdown dan funding mark price eksak belum dimodelkan. Karena itu tidak dapat digunakan untuk keputusan live.

## Pemisahan waktu (UTC)
- Development 2023; validation 2024; historical holdout 2025 (jalankan terpisah hanya setelah aturan dibekukan).
- Semua split dimulai dengan NAV 100 dan posisi nol; tidak ada optimasi otomatis. Memerlukan data warmup dan harga keluar pada awal tahun berikutnya. Arsip bulanan batas tahun dapat berisi data holdout yang tidak digunakan sebagai sinyal.
- Tahun 2025 belum tentu benar-benar unseen karena eksperimen terdahulu pernah memakai data periode tersebut; forward test baru tetap wajib.
- Setiap metode dilaporkan, termasuk kegagalan. Jangan memilih kombinasi hanya karena return tertinggi. Pengujian DSR/PBO, bootstrap, walk-forward rolling, universe point-in-time dan simulasi eksekusi intraday belum diimplementasikan.

## Menjalankan tanpa VPS
1. Buat repository private baru `ZAIN-AI-QUANT-RESEARCH-LAB`, jangan upload ke repository trading lama.
2. Ekstrak ZIP dan masukkan semua file termasuk folder tersembunyi `.github/workflows/qr001.yml`. Di Windows, aktifkan tampilan hidden items bila perlu. Commit ke default branch.
3. GitHub Actions > QR-001 Research > Run workflow. Biarkan holdout false. Perhatikan batas menit Actions pada akun.
4. Setelah selesai, unduh artifact `qr001-results`. Kirim `summary.csv`, semua file monthly/daily dan `manifest.json` untuk audit. Bila gagal, kirim log langkah Download public data and backtest.

Lokal (Python 3.11): `pip install -r requirements.txt`, `python research.py --self-test`, `python research.py`.

## Data dan pemeriksaan
Arsip publik: https://data.binance.vision/ — futures UM monthly klines 1h dan fundingRate. Tidak perlu key. File zip dicatat SHA256 lokal, bukan diverifikasi terhadap checksum resmi. Gap harga/funding, duplikasi, format atau unduhan gagal menyebabkan error, tidak diisi dengan data karangan. Perlu verifikasi schema terhadap unduhan sungguhan.

## Kriteria screening (bukan izin live)
Target return geometrik bulanan 5%, max drawdown 10% (daily hanya batas bawah intraday drawdown), Sharpe tahunan 1.5, 80% bulan positif, profit factor 1.5 (di versi ini PF berbasis P&L harian, bukan transaksi). Evaluasi di masing-masing split, biaya normal dan stress, lalu uji forward minimal 90 hari. Tidak ada klaim berhasil sebelum pengujian nyata dan evaluasi risiko selesai.

## Sumber penelitian
- https://doi.org/10.1002/fut.22425 (basis)
- https://doi.org/10.1016/j.finmar.2026.101047 (order flow)
- https://www.mdpi.com/2227-7390/14/2/346 (funding)
- https://doi.org/10.3905/jpm.2014.40.5.094 (selection bias)

## Status versi ini
Self-test sintetis lulus (bobot, arah funding, biaya, abstention, isolasi data masa depan); download data asli gagal di lingkungan penyusunan karena DNS tidak tersedia. Belum ada hasil profit riil, belum deploy, belum dibuat repository.
