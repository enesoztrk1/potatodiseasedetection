# Plant Disease YSA Project

## Projenin Amacı

Bu proje, Bilgisayar Mühendisliği **Nöron Ağlarına Giriş** dersi için
hazırlanmaktadır. Amaç, patates yaprağı görüntülerinden hastalık
sınıflandırması yapılacak bir sonraki model aşamasına veri hazırlamaktır.

Bu aşamada yalnızca aşağıdaki işlemler tamamlanmıştır:

- Veri seti hazırlama
- Görüntü ön işleme
- Grayscale dönüşümü
- Normalization
- HOG feature extraction
- Eğitim verisi hazırlama

Model eğitimi henüz yapılmamıştır.

## Önemli Kısıt

Hocanın notu nedeniyle bu projede **CNN kullanılmamaktadır**.

Bu projede aşağıdaki yapılar yoktur:

- Conv2D
- Pooling
- Transfer learning
- TensorFlow
- Keras
- PyTorch
- CNN tabanlı mimariler

Sonraki model aşamasında CNN kullanılmadan klasik **YSA/MLP** modeli
geliştirilecektir.

## Ekip Görev Dağılımı

- **Enes**: Veri seti hazırlama, preprocessing, grayscale dönüşümü,
  normalization, HOG feature extraction, balanced CSV üretimi ve
  train/validation/test split hazırlama.
- **Ümit**: CNN kullanmadan klasik YSA/MLP modeli geliştirme, eğitim,
  validation/test değerlendirmesi ve performans metriklerinin raporlanması.
- **Erkam**: Proje raporu, sunum ve test/prediction arayüzü süreçleri.

## Proje Klasör Yapısı

```text
plant_disease_yasa_project/
|-- dataset/
|   |-- raw/
|   |   |-- Potato___Early_blight/
|   |   |-- Potato___Late_blight/
|   |   `-- Potato___healthy/
|   `-- processed/
|       |-- Potato___Early_blight/
|       |-- Potato___Late_blight/
|       `-- Potato___healthy/
|-- features/
|   |-- hog_grayscale_features.csv
|   |-- hog_grayscale_features_balanced.csv
|   |-- train_features.csv
|   |-- val_features.csv
|   `-- test_features.csv
|-- src/
|   |-- config.py
|   |-- dataset_preparation.py
|   |-- preprocessing.py
|   |-- feature_extraction.py
|   |-- download_dataset.py
|   |-- prepare_training_data.py
|   `-- main.py
|-- requirements.txt
`-- README.md
```

## Kullanılan Veri Seti

Dataset KaggleHub ile indirilmektedir.

KaggleHub dataset handle:

```text
faysalmiah1721758/potato-dataset
```

Dataset indirildikten sonra görüntüler `dataset/raw/` altındaki standart sınıf
klasörlerine kopyalanır.

## Desteklenen Sınıflar

- `Potato___Early_blight`
- `Potato___Late_blight`
- `Potato___healthy`

Desteklenen görüntü uzantıları:

- `.jpg`
- `.jpeg`
- `.png`

## Kurulum

Windows PowerShell veya CMD için:

```bat
cd C:\Users\ASUS\Desktop\NAGProje\plant_disease_yasa_project
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Bu projede Python alias problemi yaşandığı için alternatif olarak sanal ortam
Python'ı doğrudan kullanılabilir:

```bat
.\.venv\Scripts\python.exe src/main.py
```

## Kullanım Komutları

Tam pipeline:

```bat
.\.venv\Scripts\python.exe src/main.py
```

Sadece dataset indirme ve raw hazırlama:

```bat
.\.venv\Scripts\python.exe src/main.py --download-only
```

Sadece feature extraction:

```bat
.\.venv\Scripts\python.exe src/main.py --features-only
```

Sadece balanced dataset ve train/validation/test split hazırlama:

```bat
.\.venv\Scripts\python.exe src/main.py --prepare-training-data
```

## Pipeline Açıklaması

### A) Dataset Download & Preparation

- KaggleHub'dan dataset indirilir.
- Sınıf adları normalize edilir.
- Görüntüler `dataset/raw/` altına kopyalanır.

### B) Preprocessing

- Görüntü okunur.
- `128x128` boyutuna getirilir.
- Grayscale dönüşümü yapılır.
- `0-1` aralığına normalize edilir.
- İşlenmiş görüntüler `dataset/processed/` altına kaydedilir.

### C) Feature Extraction

- Grayscale istatistikleri çıkarılır:
  `gray_mean`, `gray_std`, `gray_min`, `gray_max`, `gray_median`
- HOG özellikleri çıkarılır.
- Sonuç `features/hog_grayscale_features.csv` dosyasına kaydedilir.

### D) Training Data Preparation

- Orijinal CSV dengesiz olduğu için undersampling yapılır.
- Her sınıftan 152 örnek seçilir.
- Balanced CSV üretilir.
- Stratified train/validation/test split yapılır.

## Üretilen Dosyalar

`features/hog_grayscale_features.csv`

- Tüm görüntülerden çıkarılan HOG + grayscale feature dosyası.
- Shape: `(2152, 8108)`

`features/hog_grayscale_features_balanced.csv`

- Dengelenmiş feature CSV.
- Shape: `(456, 8108)`
- Her sınıf: 152 örnek

`features/train_features.csv`

- Shape: `(319, 8108)`

`features/val_features.csv`

- Shape: `(68, 8108)`

`features/test_features.csv`

- Shape: `(69, 8108)`

## CSV Kolon Yapısı

Feature CSV dosyalarında kolon yapısı şu şekildedir:

- `image_path`
- `label`
- `label_id`
- `gray_mean`
- `gray_std`
- `gray_min`
- `gray_max`
- `gray_median`
- `hog_0`, `hog_1`, ...

Ümit için model geliştirme notu:

- Modelde feature olarak `image_path`, `label`, `label_id` kullanılmamalıdır.
- Hedef değişken `label_id` olmalıdır.
- `X` matrisi yalnızca numeric feature kolonlarından oluşmalıdır:
  `gray_mean`, `gray_std`, `gray_min`, `gray_max`, `gray_median`, `hog_0`,
  `hog_1`, ...
- `train_features.csv` eğitim için kullanılmalıdır.
- `val_features.csv` doğrulama için kullanılmalıdır.
- `test_features.csv` final test için kullanılmalıdır.

## Sınıf Dağılımları

Orijinal dağılım:

```text
Potato___Early_blight: 1000
Potato___Late_blight: 1000
Potato___healthy: 152
```

Balanced dağılım:

```text
Potato___Early_blight: 152
Potato___Late_blight: 152
Potato___healthy: 152
```

Train dağılımı:

```text
Potato___Early_blight: 107
Potato___Late_blight: 106
Potato___healthy: 106
```

Validation dağılımı:

```text
Potato___Early_blight: 22
Potato___Late_blight: 23
Potato___healthy: 23
```

Test dağılımı:

```text
Potato___Early_blight: 23
Potato___Late_blight: 23
Potato___healthy: 23
```

## HOG Parametreleri

```text
orientations=9
pixels_per_cell=(8, 8)
cells_per_block=(2, 2)
block_norm="L2-Hys"
visualize=False
feature_vector=True
```

## Ümit İçin MLP/YSA Geliştirme Notları

- CNN kullanılmayacaktır.
- Model klasik tam bağlantılı YSA/MLP yapısında olmalıdır.
- Giriş verisi HOG + grayscale numeric feature kolonları olmalıdır.
- Feature scaling için `StandardScaler` kullanılabilir.
- Değerlendirme metrikleri: accuracy, precision, recall, F1-score ve
  confusion matrix.
- Model çıktısı 3 sınıflı softmax olabilir; ancak CNN katmanı
  kullanılmamalıdır.

## Geliştirilen Python Dosyaları

- `config.py`: Proje dizinleri, CSV yolları, image size, sınıf isimleri ve
  KaggleHub dataset handle ayarlarını tutar.
- `dataset_preparation.py`: Klasörleri oluşturur, dataset yapısını kontrol eder
  ve raw görüntü yollarını toplar.
- `download_dataset.py`: KaggleHub datasetini indirir, sınıf adlarını normalize
  eder ve görüntüleri `dataset/raw/` altına kopyalar.
- `preprocessing.py`: Görüntü okuma, resize, grayscale dönüşümü, normalization
  ve işlenmiş görüntü kaydetme işlemlerini yapar.
- `feature_extraction.py`: Grayscale istatistikleri ve HOG özelliklerini
  çıkarır, feature CSV dosyasını üretir.
- `prepare_training_data.py`: Dengesiz feature CSV'yi dengeler ve stratified
  train/validation/test split CSV dosyalarını üretir.
- `main.py`: Komut satırı argümanlarını yönetir ve pipeline adımlarını
  çalıştırır.

## Doğrulama Komutları

Kod dosyalarını derleme kontrolü:

```bat
.\.venv\Scripts\python.exe -m compileall src
```

Ana feature CSV dosyasını kontrol etme:

```powershell
@'
import pandas as pd

df = pd.read_csv('features/hog_grayscale_features.csv')
print(df.shape)
print(df.columns[:12].tolist())
print(df['label'].value_counts().to_dict())
'@ | .\.venv\Scripts\python.exe -
```

Balanced ve split CSV dosyalarını kontrol etme:

```powershell
@'
import pandas as pd

files = [
    'features/hog_grayscale_features_balanced.csv',
    'features/train_features.csv',
    'features/val_features.csv',
    'features/test_features.csv',
]

for file_path in files:
    df = pd.read_csv(file_path)
    print(file_path, df.shape, df['label'].value_counts().to_dict())
'@ | .\.venv\Scripts\python.exe -
```

## Mevcut Proje Aşaması

- Dataset hazırlama tamamlandı.
- Preprocessing tamamlandı.
- HOG + grayscale feature extraction tamamlandı.
- Balanced dataset üretimi tamamlandı.
- Train/validation/test split üretimi tamamlandı.
- Model eğitimi henüz yapılmadı.

## Bir Sonraki Adım

Bir sonraki aşamada CNN kullanılmadan klasik YSA/MLP modeli geliştirilecektir.
Model `train_features.csv` ile eğitilecek, `val_features.csv` ile doğrulanacak
ve `test_features.csv` ile değerlendirilecektir.

## Windows Python Notu

Eğer `python` komutu Windows'ta yanlış alias'a gidiyorsa, sanal ortam Python'ı
kullanılabilir:

```bat
.\.venv\Scripts\python.exe src/main.py
```

Python yollarını kontrol etmek için:

```bat
where.exe python
```

Gerekirse Windows Settings > Apps > Advanced app settings > App execution
aliases kısmından `python.exe` ve `python3.exe` alias seçenekleri kapatılabilir.
