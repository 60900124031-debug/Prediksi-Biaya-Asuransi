
import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path

# =====================================
# 1. KONFIGURASI APLIKASI
# =====================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "insurance_model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

st.set_page_config(
    page_title="Prediksi Biaya Asuransi",
    page_icon="💳",
    layout="centered"
)


# =====================================
# 2. MEMUAT MODEL DENGAN CACHING
# =====================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "File insurance_model.joblib tidak ditemukan."
        )

    return joblib.load(MODEL_PATH)


# Memuat metadata
@st.cache_data
def load_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "File metadata.json tidak ditemukan."
        )

    with open(METADATA_PATH, "r") as file:
        return json.load(file)


# =====================================
# 3. PENANGANAN ERROR
# =====================================

try:
    model = load_model()
    metadata = load_metadata()

except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


# =====================================
# 4. TAMPILAN UTAMA
# =====================================

st.title("Prediksi Biaya Asuransi Kesehatan")

st.write(
    """
    Aplikasi ini digunakan untuk memperkirakan biaya
    asuransi kesehatan berdasarkan karakteristik
    pengguna menggunakan algoritma Random Forest Regression.
    """
)

st.divider()


# =====================================
# 5. INFORMASI MODEL
# =====================================

st.subheader("Informasi Model")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Jumlah Dataset",
        metadata["total_data"]
    )

    st.metric(
        "Data Training",
        metadata["training_data"]
    )

with col2:
    st.metric(
        "Data Testing",
        metadata["testing_data"]
    )

    st.metric(
        "Nilai R²",
        f'{metadata["R2"]:.4f}'
    )

st.write("Algoritma:", metadata["algorithm"])

st.write("Dataset:", metadata["dataset"])

st.write("Target Prediksi:", metadata["target"])

st.write(
    "Atribut Input:",
    ", ".join(metadata["features"])
)

st.write(
    "MAE:",
    f'${metadata["MAE"]:,.2f}'
)

st.write(
    "RMSE:",
    f'${metadata["RMSE"]:,.2f}'
)


# =====================================
# 6. VISUALISASI FEATURE IMPORTANCE
# =====================================

st.subheader("Visualisasi Kontribusi Atribut")

try:
    regressor = model.named_steps["regressor"]

    preprocessor = model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    importance = regressor.feature_importances_

    importance_df = pd.DataFrame({
        "Atribut": feature_names,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.bar_chart(
        importance_df.set_index("Atribut")
    )

except Exception as e:
    st.warning(
        f"Visualisasi tidak dapat ditampilkan: {e}"
    )


st.divider()


# =====================================
# 7. FORM INPUT PENGGUNA
# =====================================

st.subheader("Masukkan Data Pengguna")

with st.form("form_prediksi"):

    age = st.number_input(
        "Usia (tahun)",
        min_value=1,
        max_value=100,
        value=30,
        step=1
    )

    sex = st.selectbox(
        "Jenis Kelamin",
        ["female", "male"]
    )

    bmi = st.number_input(
        "BMI",
        min_value=1.0,
        max_value=80.0,
        value=25.0,
        step=0.1
    )

    children = st.number_input(
        "Jumlah Anak",
        min_value=0,
        max_value=20,
        value=0,
        step=1
    )

    smoker = st.selectbox(
        "Status Merokok",
        ["no", "yes"]
    )

    submit = st.form_submit_button(
        "Prediksi Biaya Asuransi"
    )


# =====================================
# 8. PROSES PREDIKSI
# =====================================

if submit:

    # Validasi input
    if age <= 0:
        st.error("Usia harus lebih dari 0.")

    elif bmi <= 0:
        st.error("BMI harus lebih dari 0.")

    elif children < 0:
        st.error("Jumlah anak tidak boleh negatif.")

    else:

        try:
            # Membuat dataframe input
            input_data = pd.DataFrame([{
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "children": children,
                "smoker": smoker
            }])

            # Memeriksa rentang data training
            numeric_inputs = {
                "age": age,
                "bmi": bmi,
                "children": children
            }

            outside = []

            for col, value in numeric_inputs.items():

                batas = metadata["feature_ranges"][col]

                if value < batas["min"] or value > batas["max"]:
                    outside.append(col)

            if outside:
                st.warning(
                    "Input " + ", ".join(outside) +
                    " berada di luar rentang data training. "
                    "Hasil prediksi mungkin kurang akurat."
                )

            # Melakukan prediksi
            hasil = float(
                model.predict(input_data)[0]
            )

            # Validasi hasil prediksi
            if not pd.notna(hasil) or hasil < 0:

                st.error(
                    "Model menghasilkan prediksi yang tidak valid."
                )

            else:

                st.subheader("Hasil Prediksi")

                st.success(
                    "Prediksi berhasil dilakukan!"
                )

                st.metric(
                    "Perkiraan Biaya Asuransi",
                    f"${hasil:,.2f}"
                )

                st.info(
                    "Hasil prediksi merupakan estimasi "
                    "berdasarkan pola pada dataset."
                )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat prediksi: {e}"
            )


# =====================================
# 9. INFORMASI AKHIR
# =====================================

st.divider()

st.caption(
    "Praktikum 10.6 - Model Deployment dengan Streamlit"
)
