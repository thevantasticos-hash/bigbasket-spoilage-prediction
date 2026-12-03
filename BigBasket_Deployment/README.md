# BigBasket Spoilage Prediction — Deployment Starter

## Isi project
- `app.py`: Streamlit application untuk prediksi `IsSpoiled`.
- `train_model.py`: training dan penyimpanan pipeline Random Forest.
- `data/enhanced_smart_waste_dataset_v4.csv`: dataset dari ZIP yang diberikan.
- `models/`: lokasi penyimpanan model `.joblib` setelah training.

## Jalankan secara lokal (Anaconda Prompt)
```bash
conda create -n bigbasket-app python=3.11 -y
conda activate bigbasket-app
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

`python train_model.py` akan melatih model dan menyimpan file ke `models/is_spoiled_random_forest.joblib`.
Jika file model belum ada saat aplikasi dijalankan, aplikasi juga akan melakukan training pertama kali.

## Catatan kesesuaian notebook
Training mengikuti bagian IsSpoiled dalam notebook:
- Target: IsSpoiled (True/False dikonversi menjadi 1/0)
- Features: StockQty, DailySaleAvg, DaysUntilExpiry, TemperatureSensitive, TemperatureSupport, OnPromotion
- Train-test split: 80% / 20%, random_state=42, stratify=y
- Preprocessing: median imputation + StandardScaler untuk numerik; most-frequent imputation + OneHotEncoder untuk kategorikal
- Random Forest: 100 estimators, gini, max_depth=None, random_state=42, class_weight=balanced

## Deployment
Upload folder project ini ke GitHub, kemudian hubungkan repository ke Streamlit Community Cloud.
Main file path: `app.py`.

## Association Rules
Association Rules tidak termasuk dalam aplikasi klasifikasi `IsSpoiled` ini. Notebook yang disertakan perlu dilengkapi/dirujuk dengan notebook atau file Association Rules terpisah jika hasil tersebut juga harus dipresentasikan.
