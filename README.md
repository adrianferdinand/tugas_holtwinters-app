# holt+track — Dashboard Holt-Winters (Streamlit)
```
pip install -r requirements.txt
streamlit run app.py
```
Sidebar: unggah .xlsx/.csv (atau pakai data contoh), pilih kolom, jenis model (aditif/multiplikatif), L, α β γ (manual atau optimasi MSE), horizon.
Isi: ringkasan model, hasil evaluasi (MSE, RMSE, MAE, MAPE vs naif musiman), grafik aktual vs prediksi (Plotly.js), kartu KPI beranimasi (JavaScript), panel ramalan.
