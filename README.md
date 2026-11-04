# NLP-Review-Classroom

# Google Classroom Review Sentiment Analysis 🚀

Proyek ini merupakan sistem analisis sentimen untuk mengukur polaritas tanggapan pengguna pada aplikasi Google Classroom. Penelitian ini berfokus pada eksperimen perbandingan performa antara pendekatan *Machine Learning* konvensional dan *Deep Learning*. 

Pada tahap ekstraksi fitur, proyek ini mengimplementasikan tiga metode berbeda, yaitu **Bag of Words (BoW)**, **TF-IDF**, dan **Word2Vec** untuk melihat perbandingan hasil setelah dipadukan dengan beberapa algoritma *Machine Learning*. Selain itu, proyek ini juga menerapkan algoritma *Deep Learning* guna melatih model dalam memprediksi nilai polaritas sentimen secara akurat.

## 📊 Hasil Eksperimen & Performa Model

### 1. Pendekatan Machine Learning (Tradisional)
Berikut adalah hasil pengujian akurasi dari berbagai kombinasi model *Machine Learning* dan metode ekstraksi fitur yang telah diurutkan dari performa tertinggi hingga terendah:


| Peringkat | Model | Ekstraksi Fitur (Vectorization) | Akurasi Uji (Test Accuracy) |
| :---: | :--- | :--- | :---: |
| **1** | **Logistic Regression** | **Bag of Words (BoW)** | **96.84%** |
| 2 | Logistic Regression | TF-IDF | 96.61% |
| 3 | Random Forest | TF-IDF | 94.65% |
| 4 | Random Forest | Bag of Words (BoW) | 94.56% |
| 5 | Decision Tree | Bag of Words (BoW) | 92.80% |
| 6 | Decision Tree | TF-IDF | 92.30% |
| 7 | Naive Bayes | Bag of Words (BoW) | 79.45% |
| 8 | Naive Bayes | TF-IDF | 79.41% |
| 9 | Random Forest | Word2Vec | 77.99% |
| 10 | Decision Tree | Word2Vec | 69.38% |
| 11 | Logistic Regression | Word2Vec | 61.99% |
| 12 | Naive Bayes | Word2Vec | 54.22% |

### 2. Pendekatan Deep Learning (Sequential Model)
Eksperimen dilanjutkan menggunakan jaringan saraf tiruan mendalam (*Deep Learning*) dengan arsitektur **Sequential**. Proses pelatihan dioptimalkan menggunakan fungsi *Custom Callback* untuk menghentikan pelatihan secara otomatis (*Early Stopping*) segera setelah akurasi mencapai target guna mencegah *overfitting*.

* **Target Callback**: `accuracy > 0.93` (93%)
* **Hasil Pelatihan (Train)**: Model mencapai akurasi **97.29%** dengan nilai *loss* sebesar **0.0774** dan memicu penghentian latihan pada *Epoch 2/100*.
* **Hasil Pengujian (Test/Validation)**: Model diuji kembali menggunakan data uji dan berhasil mempertahankan performa stabil dengan akurasi **97.09%** dan *loss* sebesar **0.0818** pada *Epoch 2/100*.

### 📌 Kesimpulan Analisis
Model **Deep Learning (Sequential)** berhasil memberikan performa paling optimal dan stabil dengan akurasi pengujian mencapai **97.09%**. Angka ini bersaing ketat dengan model terbaik pada pendekatan tradisional (*Logistic Regression + BoW* yaitu 96.84%), namun menawarkan kapabilitas generalisasi representasi teks yang lebih baik untuk data ulasan baru berskala besar.

## 🛠️ Alur Proyek
1. **Scraping Data**: Mengambil data ulasan mentah secara massal dari Google Play Store (Google Classroom).
2. **Text Preprocessing**: Pembersihan teks (Case folding, filtering/stopword removal, tokenizing, stemming/lemmatizing).
3. **Feature Extraction**: Transformasi teks menjadi representasi numerik menggunakan metode BoW, TF-IDF, dan Word2Vec.
4. **Model Training & Evaluation**: Melatih dan menguji performa 12 kombinasi model *Machine Learning* serta model *Deep Learning* berbasis Keras/TensorFlow.
5. **Inference**: Menggunakan model terbaik untuk memprediksi sentimen dari input teks baru secara interaktif.

## 💻 Cara Menjalankan Project

1. Clone repositori ini:
   ```bash
   git clone https://github.com
   ```

2. Pasang semua pustaka (*dependencies*) yang diperlukan langsung dari berkas hasil ekspor replikasi lingkungan:
   ```bash
   pip install -r requirements.txt
   ```

3. Buka dan jalankan berkas notebook melalui Jupyter Notebook atau Google Colab:
   * `File Scrapping.ipynb` (Untuk pengambilan data ulasan)
   * `Pelatihan model-Copy2.ipynb` (Untuk eksperimen permodelan lengkap)

## Lexicon:
https://github.com/ririhadis/dataset-lexicon