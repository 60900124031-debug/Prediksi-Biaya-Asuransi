
# Prediksi Biaya Asuransi Kesehatan

## Deskripsi
Aplikasi ini digunakan untuk memprediksi biaya
asuransi kesehatan menggunakan algoritma
Random Forest Regression.

## Dataset
Insurance Dataset dengan 1.338 data.

## Atribut Input
1. age
2. sex
3. bmi
4. children
5. smoker

## Target Prediksi
charges

## Algoritma
Random Forest Regressor.

## Preprocessing
Menggunakan ColumnTransformer dan OneHotEncoder.

## Serialisasi Model
Model dan preprocessing disimpan dalam satu
Pipeline menggunakan Joblib.

## Training
Proses training dan evaluasi dilakukan
menggunakan Google Colab.

## Menjalankan Aplikasi

Instal library:

pip install -r requirements.txt

Jalankan aplikasi:

streamlit run app.py
