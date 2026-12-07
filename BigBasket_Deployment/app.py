from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from train_model import train_and_save, MODEL_PATH

st.set_page_config(
    page_title="BigBasket | Inventory Analysis",
    page_icon="📦",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
RULES_PATH = ROOT / "data" / "association_rules.csv"


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH), None
    return train_and_save()


@st.cache_data
def load_association_rules():
    if not RULES_PATH.exists():
        raise FileNotFoundError(f"Association Rules file tidak ditemukan: {RULES_PATH}")
    return pd.read_csv(RULES_PATH)


st.sidebar.title("BigBasket Analytics")
page = st.sidebar.radio(
    "Navigation",
    ["Classification — Random Forest", "Association Rules — Apriori", "Business Insights"]
)

if page == "Classification — Random Forest":
    st.title("BigBasket Inventory — Spoilage Prediction")
    st.write(
        "Aplikasi ini memperkirakan status spoilage suatu batch berdasarkan "
        "enam fitur yang digunakan dalam notebook proyek."
    )

    with st.spinner("Memuat model. Jika belum tersedia, model akan dilatih terlebih dahulu..."):
        model, metrics = load_model()

    if metrics is not None:
        st.info("Model belum ditemukan. Training dilakukan satu kali dan model disimpan untuk pemakaian berikutnya.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Test accuracy", f"{metrics['accuracy']:.2%}")
        c2.metric("Test precision", f"{metrics['precision']:.2%}")
        c3.metric("Test recall", f"{metrics['recall']:.2%}")
        st.caption(f"Jumlah data testing: {metrics['test_rows']}")

    st.subheader("Input karakteristik batch")
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            stock_qty = st.number_input("StockQty", min_value=0, value=100, step=1)
            daily_sale = st.number_input("DailySaleAvg", min_value=0.0, value=10.0, step=0.5)
            days_expiry = st.number_input("DaysUntilExpiry", min_value=0.0, value=5.0, step=0.5)
        with c2:
            temp_sensitive = st.selectbox("TemperatureSensitive", [True, False])
            temp_support = st.selectbox("TemperatureSupport", ["Yes", "No"])
            on_promotion = st.selectbox("OnPromotion", ["Yes", "No"])
        submitted = st.form_submit_button("Predict spoilage status", type="primary")

    if submitted:
        input_df = pd.DataFrame([{
            "StockQty": stock_qty,
            "DailySaleAvg": daily_sale,
            "DaysUntilExpiry": days_expiry,
            "TemperatureSensitive": temp_sensitive,
            "TemperatureSupport": temp_support,
            "OnPromotion": on_promotion,
        }])

        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        class_labels = list(model.classes_)
        spoiled_probability = float(probabilities[class_labels.index(1)]) if 1 in class_labels else 0.0

        st.subheader("Prediction result")
        if prediction == 1:
            st.error("Predicted status: SPOILED")
        else:
            st.success("Predicted status: NOT SPOILED")
        st.metric("Model probability for Spoiled", f"{spoiled_probability:.2%}")
        st.caption(
            "Hasil ini merupakan prediksi model berdasarkan pola pada dataset, "
            "bukan pemeriksaan fisik atau penilaian keamanan pangan."
        )

    with st.expander("Model information"):
        st.write("Algorithm: Random Forest Classifier")
        st.write("Target: IsSpoiled (False = 0, True = 1)")
        st.write("Features: StockQty, DailySaleAvg, DaysUntilExpiry, "
                 "TemperatureSensitive, TemperatureSupport, OnPromotion")
        st.write("Train-test split: 80:20, stratified, random_state=42")

elif page == "Association Rules — Apriori":
    st.title("Association Rules — Apriori")
    st.write(
        "Lima aturan asosiasi terpilih dari hasil analisis Apriori pada notebook proyek. "
        "Consequent yang ditampilkan adalah IsSpoiled=Yes."
    )

    rules = load_association_rules()
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected rules", len(rules))
    c2.metric("Minimum support", "5%")
    c3.metric("Minimum confidence", "60%")

    st.subheader("Rule metrics")
    display_rules = rules[[
        "antecedent", "consequent", "support", "confidence", "lift"
    ]].copy()
    display_rules.columns = [
        "Antecedent (IF)", "Consequent (THEN)", "Support", "Confidence", "Lift"
    ]
    st.dataframe(
        display_rules.style.format({
            "Support": "{:.2%}",
            "Confidence": "{:.2%}",
            "Lift": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Lift comparison")
    chart_data = rules.set_index("antecedent")[["lift"]].sort_values("lift")
    st.bar_chart(chart_data, horizontal=True)
    st.caption(
        "Lift > 1 menunjukkan asosiasi positif terhadap IsSpoiled=Yes dibandingkan "
        "tingkat dasar pada keseluruhan data."
    )

    with st.expander("How to read the metrics"):
        st.markdown(
            "- **Support**: proporsi seluruh transaksi yang memuat antecedent dan consequent bersama-sama.\n"
            "- **Confidence**: proporsi transaksi dengan antecedent yang juga memiliki consequent.\n"
            "- **Lift**: perbandingan confidence dengan tingkat dasar consequent; nilai di atas 1 menunjukkan asosiasi positif."
        )

elif page == "Business Insights":
    st.title("Business Insights")
    st.write(
        "Rekomendasi operasional yang diturunkan dari lima aturan asosiasi terpilih."
    )

    rules = load_association_rules()
    for _, rule in rules.iterrows():
        with st.container(border=True):
            st.markdown(f"**{rule['antecedent']} → {rule['consequent']}**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Support", f"{rule['support']:.2%}")
            m2.metric("Confidence", f"{rule['confidence']:.2%}")
            m3.metric("Lift", f"{rule['lift']:.4f}")
            st.write(rule["interpretation"])
            st.markdown(f"**Recommended action:** {rule['recommendation']}")

    st.warning(
        "Catatan interpretasi: Association Rules menunjukkan pola keterkaitan, "
        "bukan hubungan sebab-akibat. Confidence 100% pada aturan terpilih tidak "
        "berarti seluruh produk dengan kondisi serupa di masa depan pasti spoil."
    )
