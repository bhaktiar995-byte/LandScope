# LandScope AI
Klasifikasi pemandangan alam dan lingkungan berdasarkan citra digital menggunakan CNN dan ResNet50.

## Deskripsi Proyek
**Latar belakang.** Foto pemandangan yang jumlahnya banyak memakan waktu jika dikelompokkan satu per satu. Klasifikasi citra dapat membantu melakukannya secara otomatis.

**Tujuan.** Membangun aplikasi web yang mengenali 6 jenis pemandangan (bangunan, hutan, gletser, gunung, laut, jalan) dan membandingkan kinerja dua model deep learning.

## Dataset
[Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) (Kaggle). Sekitar 14.000 gambar latih (80% latih, 20% validasi) dan 3.000 gambar uji.

## Instalasi
Butuh Python 3.10 sampai 3.13.
```
git clone https://github.com/bhaktiar995-byte/LandScope.git
cd LandScope
pip install pdm
pdm install
pdm run python app.py
```
Buka http://127.0.0.1:5000

## Deskripsi Model
- **CNN:** dibangun dari nol, 4 blok konvolusi (32, 64, 128, 256 filter), global average pooling, dropout 0,3, dan output 6 kelas.
- **ResNet50:** transfer learning dengan bobot ImageNet (dibekukan), ditambah dropout 0,3 dan output 6 kelas.

Keduanya memakai augmentasi (flip, rotasi, zoom), optimizer Adam, dan early stopping.

## Hasil dan Analisis
| Model | Akurasi | F1 (macro) |
|---|---|---|
| CNN | 81,47% | 81,52% |
| ResNet50 | 91,00% | 91,17% |

ResNet50 unggul sekitar 9,5 poin, kemungkinan karena fitur yang sudah dipelajari dari ImageNet. Kesalahan yang menonjol pada ResNet50: gletser ditebak gunung (90 gambar), gunung ditebak gletser (41), dan jalan ditebak bangunan (35), kemungkinan karena tampilannya mirip.

![Grafik CNN](images/grafik_cnn.png)
![Grafik ResNet50](images/grafik_resnet50.png)
![Confusion matrix CNN](images/cm_cnn.png)
![Confusion matrix ResNet50](images/cm_resnet50.png)
![Tampilan web](images/demo.png)

## Demo Langsung
[Buka LandScope AI](https://landscope-uappm120.streamlit.app)

Demo online memakai Streamlit (`streamlit_app.py`). Versi Flask (`app.py`) dijalankan secara lokal.
