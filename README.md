# NLP Review Classroom
---
English Version
---

Google Classroom is a web- and mobile-based online learning platform. User reviews after using this platform are very useful for observing the sentiment polarity toward the Google Classroom platform to serve as evaluation material in platform development.

This project conducts experiments on three types of feature extraction and four types of conventional machine learning models, which are combined with one another to see which combination of features and models produces the best evaluation. In addition, this project also conducts testing on a Multi-Layer Perceptron (MLP) deep learning model.

---
### Dataset & Data Preparation Stage
The **Dataset** used comes from data scraping performed directly from the Google Play Store. The scraped data is then saved into the file ![dataScrap](classrom_scrap.zip)

The dataset in this project uses 101,087 rows of comments, which will later be divided into 3 classes: `positive`, `neutral`, and `negative`.

The **Data Preparation Stage** is carried out to prepare the comment data so that it is clean and calculations can be performed according to the predetermined score thresholds, with the following rules:
| Polarity | Rule |
|-----------|-----------|
|Positive | > 0 |
|Neutral | = 0 |
|Negative | < 0 |

To determine word scores according to the table, this project is supported by a lexicon file created by the author at the following link: [LeksikonPositifNegatif](https://github.com)

The following are the data preparation steps performed:
1. Loading the previously scraped data
2. Changing incorrect data types
3. Checking and handling missing values
4. Checking and removing duplicate data

The following are the text preparation steps so that scores can be assigned according to the lexicon:
1. `cleaningText` : performed to clean mentions, hashtags, retweets, links, numbers, repeated letters, replace line breaks with spaces, remove punctuation, and remove leading and trailing whitespace characters.
2. `casefoldingText`: performed to convert all characters to lowercase.
3. `tokenisasi_kata` : performed to split sentences into word tokens.
4. `filteringText`: performed to remove common words that do not carry important meaning using the `slangwords` dictionary previously created by the author.
5. `toSentence` : performed to convert a list of words back into a sentence.
6. `fix_slangwords` : performed to translate slang words into standard words.

The following is the sequence of data preparation performed:
```bash
clean_df['teks_clean'] = clean_df['content'].apply(cleaningText)

clean_df['teks_casefolding'] = clean_df['teks_clean'].apply(casefoldingText)

clean_df['teks_slangwords'] = clean_df['teks_casefolding'].apply(fix_slangwords)

clean_df['teks_token'] = clean_df['teks_slangwords'].apply(tokenisasi_kata)

clean_df['tanpa_stopword'] = clean_df['teks_token'].apply(filteringText)

clean_df['teks_akhir'] = clean_df['tanpa_stopword'].apply(toSentence)
```

After this stage is completed, the results are saved into ![databersih](data_model_3.zip)

---
### Approach & Model Architecture
This project uses three types of feature extraction that will be combined with four different types of models. The following are the feature extraction methods used:
1. BoW *(Bag of Words)*: feature extraction that counts the number of word occurrences to see how frequently a word appears in Google Classroom reviews.
2. TF-IDF *(Term Frequency - Inverse Document Frequency)*: feature extraction that calculates how important and unique a word is within a document to see how significant a word is in providing an assessment that determines sentiment polarity.
3. Word2Vec: a **neural network**-based word embedding feature extraction that generates **dense** vectors and captures semantic relationships between words to determine which words have similar meanings to a given word.

The four **Conventional Machine Learning models** used are:
1. *Naive Bayes*: a machine learning algorithm for classification that works based on probability calculations using Bayes' Theorem, with a "naive" assumption meaning that each word stands independently and tidak saling mempengaruhi (does not affect one another).
2. *Random Forest*: a machine learning algorithm that works by combining many *Decision Trees* at once, and then taking the prediction result based on the majority vote.
3. *Logistic Regression*: a machine learning algorithm for classification that works by calculating probability values between 0 and 1 to determine whether a piece of data belongs to a certain category.
4. *Decision Tree*: a machine learning algorithm for both classification and regression that works by splitting data gradually using a series of **if-else** decision rules until it forms an inverted tree structure.

*Deep Learning Modeling* is performed to observe more complex patterns and contexts, such as intricate relationships between words, sentence order, and nuances of meaning like sarcasm or negation, as well as to handle multi-category classification more effectively. The following is the layer arrangement in the deep learning model used:
```bash
model_seq = Sequential([
    Dense(32, activation='relu', input_shape=(n_features,)),
    Dense(32, activation='relu'),
    Dropout(0.5),
    BatchNormalization(momentum=0.92),
    Dense(3, activation='softmax')])
```
This deep learning modeling uses an **Artificial Neural Network** architecture with a **Multi-Layer Perceptron (MLP)** built using the **TensorFlow (Keras)** library.

The following explains the deep learning layer arrangement:
| Order | Layer / Component Code | Layer Type | Main Parameters | Main Function |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `Sequential()` | Model Framework | - | Arranges neural network layers sequentially from top to bottom (the output of one layer becomes the input of the next layer). |
| **2** | `Dense(32, activation='relu', input_shape=(n_features,))` | *Input* & *Hidden Layer* 1 | `32` neurons, `relu`, `input_shape` | Receives input data of `n_features` columns, processes it with 32 neurons, and applies ReLU activation (converting negative values to 0) to capture non-linear patterns. |
| **3** | `Dense(32, activation='relu')` | *Hidden Layer* 2 | `32` neurons, `relu` | Extracts deeper combinations of patterns and features from the output of the first *hidden layer*. |
| **4** | `Dropout(0.5)` | Regularization | `0.5` (50%) | Randomly turns off 50% of neurons during the *training* process to prevent *overfitting* (so the model does not merely memorize the training data). |
| **5** | `BatchNormalization(momentum=0.92)` | Normalization | `momentum=0.92` | Stabilizes and speeds up the training process by normalizing the output scale of the previous layer, as well as adjusting the moving average weights during prediction. |
| **6** | `Dense(3, activation='softmax')` | *Output Layer* | `3` neurons, `softmax` | Produces the final prediction for **3 classes/categories** in the form of probability values (0 to 1) whose total sums up to 1 (100%). |

---
### Sentiment Polarity Visualization
The following is the sentiment polarity visualization formed:

![altpolaritas](./data/visualisasi_sentimen.png)

![altkata](./data/grafik_kata.png)

From the visualization, it can be concluded that Google Classroom users respond positively to this application, with the word **BAGUS** being the most frequently used word in the comments. This indicates an assessment that the application is useful.

---
### Evaluation Results

*Machine Learning Models*
The following are the accuracy results obtained for the conventional *Machine Learning* models by combining three feature extraction methods and four *Machine Learning* models:

![altakurasi](./data/Hasil_evaluasi.png)

From the accuracy results, the test scores are sorted to see the range of each combination:

![alttest](./data/tertinggi.png)

The evaluation results show that the `Logistic Regression` model with `BoW` feature extraction is a stable combination for this project and shows neither *overfitting* nor *underfitting*.

*Deep Learning Model*
The following are the evaluation results produced by the **Deep Learning** model:

![althasildl](./data/hasil_dl.png)

In the **Deep Learning** model, the model also produces good evaluation results and shows neither *overfitting* nor *underfitting*.

---

### Inference Display
The following is the Inference display on the **Machine Learning** model:

![altinference](./data/Inference.png)

The inference model uses `Logistic Regression` with `BoW` feature extraction, which demonstrates stable results.

---

### How to Run
Quick installation step:

`pip install -r requirements.txt`


---
Versi Indonesia
---

Google Classroom merupakan platform pembelajaran daring yang berbasis web dan mobile. Ulasan dari pengguna setelah menggunakan platform ini sangat berguna untuk melihat polaritas sentiment terhadap platform Google Classroom untuk menjadi bahan evaluasi dalam pengembangan platform.

Projek ini melakukan uji coba terhadap tiga jenis ektraksi fitur dan empat jenis model machine learning konvensional, yang akan digabungkan satu sama lain untuk melihat kombinasi fitur dan model yang mana menghasilkan evaluasi yang paling bagus. Selain itu projek ini juga melakukan pengujian pada model deep learning Multi Layer Percepton (MLP).

---
### Data Set & Tahap Persiapan Data
**Data Set** yang digunakan berasal dari scraping data yang dilakukan langsung dari Google Playstore. Data yang sudah di scrapping kemudian disimpan ke dalam file ![dataScrap](classrom_scrap.zip)

Dataset pada projek ini menggunakan komentar sebanyak 101087 baris yang nanti akan dibagi menjadi 3 kelas, yaitu `positif`, `netral` dan `negatif` .

**Tahap Persiapan Data** dilakukan untuk menyiapkan data komentar agar bersih dan bisa dilakukan perhitungan sesuai dengan kadar nilai yang telah ditentukan. Dengan ketentuan:
| Polaritas | Ketentuan |
|-----------|-----------|
|Positif | > 0 |
|Netral | = 0 |
|Negatif | < 0 |

Untuk menentukan nilai kata sesuai dengan tabel, projek ini didukung dengan file leksikon yang sudah dibuat oleh penulis sendiri pada link berikut [LeksikonPositifNegatif](https://github.com/ririhadis/dataset-lexicon/blob/main/lexicon%20positif.csv)

Berikut tahap persiapan data yang dilakukan:
1. Memanggil data yang sudah di scraping sebelumnya
2. Mengubah tipe data yang salah
3. Mengecek dan menangani missing value
4. Mengecek dan menghapus data duplikat

Berikut tahap persiapan pada teks agar bisa diberikan nilai sesuai leksikon:
1. `cleaningText` : dilakukan untuk membersihkan mention, hastag, retweet, link, angka, huruf berulang, mengganti baris dengan spasi, menghapus tanda baca, dan menghapus karakter spasi dari kiri dan kanan.
2. `casefoldingText`: dilakukan untuk mengubah semua karakter menjadi huruf kecil
3. `tokenisasi_kata` : dilakukan membagi kalimat menjadi tokenisasi kata
4. `filteringText`: dilakukan untuk menghapus kata umum yang tidak memiliki makna penting dengan kamus data `slangwords` yang dibuat oleh penulis sebelumnya
5. `toSentence` : dilakukan untuk mengubah list kata menjadi kalimat
6. `fix_slangwords` : dilakukan untuk mengartikan kata slang menjadi kata baku

Berikut urutan persiapan data yang dilakukan:
```bash
clean_df['teks_clean'] = clean_df['content'].apply(cleaningText)

clean_df['teks_casefolding'] = clean_df['teks_clean'].apply(casefoldingText)

clean_df['teks_slangwords'] = clean_df['teks_casefolding'].apply(fix_slangwords)

clean_df['teks_token'] = clean_df['teks_slangwords'].apply(tokenisasi_kata)

clean_df['tanpa_stopword'] = clean_df['teks_token'].apply(filteringText)

clean_df['teks_akhir'] = clean_df['tanpa_stopword'].apply(toSentence)
```

Setelah tahap ini dilakukan, hasilnya disimpan ke dalam ![databersih](data_model_3.zip)

---
### Pendekatan & Arsitektur Model
Projek ini menggunakan tiga jenis ekstraksi fitur yang akan dikombinasikan dengan empat jenis model berlainan. Berikut ekstraksi fitur yang digunakan:
1. BoW *(Bag of Words)*: ekstraksi fitur yang menghitung jumlah kemunculan kata agar dapat melihat seberapa sering sebuah kata muncul dalam penilaian Google Classroom.
2. TF-IDF *(Team Frequency - Inverse Document Frequency)*: ekstraksi fitur yang menghitung seberapa penting dan unik sebuah kata dalam satu dokumen agar dapat melihat seberapa penting sebuah kata untuk dapat memberikan penilaian yang akan menentukan polaritas sentimen.
3. Word2Vec: ekstraksi fitur penyematan kata yang berbasis **neural network** yang menhasilkan vector **dense** dan menangkap hubungan semantik antar kata agar dapat ditentukan kata mana yang semakna dengan sebuah kata.

Empat **model Machine Learning Konvensional** yang dilakukan adalah:
1. *Naive Bayes*: merupakan algoritma machine learning untuk klasifikasi yang bekerja berdasarkan perhitungan probabilitas menggunakan Teorema Bayes, dengan asumsi "naif" yang berarti setiap kata berdiri sendir dan tidak saling mempengaruhi.
2. *Random Forest*: merupakan algoritma machine learning yang bekerja dengan cara menggabungkan banyak *Decision Tree* sekaligus, kemudian mengambil hasil prediksi berdasarkan suara terbanyak.
3. *Logistic Regression*: merupakan algoritma machine learning untuk klasifikasi yang bekerja dengan cara menghitung nilai probabilitas antara 0 hingga 1 untuk menentukan apakah suatu data masuk kedalam kategori tertentu.
4. *Decision Tree*: merupakan algoritma machine learning untuk klasifikasi maupun regresi yang bekerja dengan cara memecah data secara bertahap dengan menggunakan serangkaian aturan keputusan jika-maka **(if-else)** hingga membentuk struktur pohon terbalik.

*Pemodelan Deep Learning* dilakukan untuk melihat pola dan konteks yang lebih rumit seperti hubungan antar kata yang kompleks, urutan kalimat, hingga nuansa makna seperti sarkasme ataupun negasi, selain itu agar lebih efektif dalam menangani klasifikasi banyak kategori sekaligus. Berikut susunan layer pada model deep learning yang dilakukan:
```bash
model_seq = Sequential([
    Dense(32, activation='relu', input_shape=(n_features,)),
    Dense(32, activation='relu'),
    Dropout(0.5),
    BatchNormalization(momentum=0.92),
    Dense(3, activation='softmax')])
```
Pemodelan deep learning ini menggunakan arsitektur **Artificial Neural Network** dengan **Multi-Layer Percepton (MLP)** yang dibangun menggunakan library **TensorFlow (Keras)**

Berikut arti dari susunan layer deep learning
| Urutan | Kode Layer / Komponen | Jenis Layer | Parameter Utama | Fungsi Utama |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `Sequential()` | Kerangka Model | - | Menyusun lapisan jaringan saraf secara berurutan dari atas ke bawah (output satu layer menjadi input layer berikutnya). |
| **2** | `Dense(32, activation='relu', input_shape=(n_features,))` | *Input* & *Hidden Layer* 1 | `32` neuron, `relu`, `input_shape` | Menerima data masukan sejumlah `n_features` kolom, memprosesnya dengan 32 neuron, dan menerapkan aktivasi ReLU (mengubah nilai negatif menjadi 0) untuk menangkap pola non-linear. |
| **3** | `Dense(32, activation='relu')` | *Hidden Layer* 2 | `32` neuron, `relu` | Mengekstrak kombinasi pola dan fitur yang lebih dalam dari output *hidden layer* pertama. |
| **4** | `Dropout(0.5)` | Regularisasi | `0.5` (50%) | Mematikan 50% neuron secara acak selama proses *training* untuk mencegah *overfitting* (agar model tidak hanya menghafal data latih). |
| **5** | `BatchNormalization(momentum=0.92)` | Normalisasi | `momentum=0.92` | Menstabilkan dan mempercepat proses pelatihan dengan menormalkan skala output dari layer sebelumnya, serta mengatur bobot rata-rata bergerak (*moving average*) saat prediksi. |
| **6** | `Dense(3, activation='softmax')` | *Output Layer* | `3` neuron, `softmax` | Menghasilkan prediksi akhir untuk **3 kelas/kategori** dalam bentuk nilai probabilitas (0 sampai 1) yang total ketiganya berjumlah 1 (100%). |

---
### Visualisasi Polaritas Sentiment
Berikut visualisasi polaritas sentiment yang terbentuk:

![altpolaritas](./data/visualisasi_sentimen.png)

![altkata](./data/grafik_kata.png)

Dari visualisasi dapat disimpulkan bahwa pengguna Google Classroom merespon positif dengan adanya aplikasi ini dengan kata **BAGUS** sebagai kata terbanyak yang digunakan dalam komentar. Hal ini dapat merujuk pada penilaian aplikasi yang berguna.

---
### Hasil Evaluasi

*Model Machine Learning*
Berikut hasil akurasi yang didapatkan pada model *Machine Learning* konvensional dengan mengkombinasikan tiga ekstraksi fitur dan empat model *Machine Learning*:

![altakurasi](./data/Hasil_evaluasi.png)

Dari hasil akurasi, diurutkan hasil test untuk melihat range dari masing-masing kombinasi:

![alttest](./data/tertinggi.png)

Hasil evaluasi menunjukkan bahwa model `Logistic Regression` dengan ekstraksi fitur `BoW` merupakan kombinasi yang stabil untuk projek ini dan tidak menunjukkan *overfitting* maupun *underfitting*.

*Model Deep Learning*
Berikut hasil evaluasi yang dihasilkan model **Deep Learning**:

![althasildl](./data/hasil_dl.png)

Pada model **Deep Learning** model juga menghasilkan evaluasi yang bagus dan tidak menunjukkan *overfitting* maupun *underfitting*.

---

### Tampilan Inference
Berikut tampilan Inference pada model **Machine Learning**

![altinference](./data/Inference.png)

Model inference menggunakan `Logistic Regression` dengan ekstraksi fitur `BoW` yang menunjukkan hasil yang stabil.

---

### Cara Menjalankan
Langkah singkat instalasi:

`pip install -r requirements.txt`
