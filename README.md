# 🌸 Iris Classifier Web App

PyTorch sinir ağı ile eğitilmiş bir Iris çiçeği sınıflandırıcısının FastAPI + HTML/CSS/JS web arayüzü.

## 🚀 Başlarken

### 1. Bağımlılıkları kur
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Model dosyasını ekle
`iris_model.pth` dosyasını proje kök dizinine koy.

### 3. Sunucuyu başlat
```bash
uvicorn main:app --reload
```

### 4. Tarayıcıda aç
```
http://localhost:8000
```

---

## 📁 Proje Yapısı

```
IrisClassifierWebApp/
├── main.py              # FastAPI backend
├── model.py             # Sinir ağı mimarisi
├── requirements.txt     # Python bağımlılıkları
├── iris_model.pth       # Model ağırlıkları (git'e eklenmeyebilir)
└── static/
    └── index.html       # Web arayüzü (HTML + CSS + JS)
```

---

## 🧠 Model Mimarisi

```
Input (4)  →  Linear(4→10)  →  ReLU
           →  Linear(10→10) →  ReLU
           →  Linear(10→3)  →  Softmax
```

- **Optimizer:** Adam (lr=0.01)
- **Loss:** CrossEntropyLoss
- **Epochs:** 200
- **Sınıflar:** Iris Setosa · Iris Versicolor · Iris Virginica

---

## 🔌 API

| Method | Endpoint | Açıklama |
|--------|----------|----------|
| `POST` | `/predict` | Tahmin döndürür |
| `GET`  | `/health`  | Sunucu durumu |
| `GET`  | `/docs`    | Swagger UI |
