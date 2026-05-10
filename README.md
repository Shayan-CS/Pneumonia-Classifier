# Pneumonia Classifier

Chest X-ray **binary classifier** (NORMAL vs **PNEUMONIA**) using **PyTorch ResNet18** with **transfer learning**, exposed through a **FastAPI** service and a small **web demo** for uploads.

> **Medical disclaimer:** This project is for **education and portfolio use only**. It is not a medical device and must not be used for diagnosis or treatment decisions.

---

## Why this exists

- Demonstrates an end-to-end ML pipeline: dataset layout → training script → saved weights → HTTP inference → simple UI.
- API is **versioned** (`/api/v1/...`), **tested** (pytest), and **CI-ready** (GitHub Actions).

---

## Tech stack

| Layer | Choice |
|--------|--------|
| Model | ResNet18 (ImageNet backbone) |
| Training | PyTorch, torchvision, scikit-learn (metrics) |
| API | FastAPI, Uvicorn |
| UI | Jinja2 template + static CSS |

---

## Repository layout

```
├── main.py                 # FastAPI app (uvicorn main:app)
├── app/
│   └── inference.py        # Model load + preprocessing + forward pass
├── static/
│   └── style.css           # Demo UI styling
├── templates/
│   └── index.html          # Demo page (served at /demo)
├── scripts/
│   ├── train_model.py      # Full training loop → pneumonia_classifier.pth
│   └── smoke_test.py       # HTTP smoke test (needs server running)
├── tests/
│   └── test_api.py         # API contract tests
├── data/                   # Place extracted dataset here (see Training)
├── requirements.txt
├── pytest.ini
├── Dockerfile
└── .github/workflows/ci.yml
```

---

## Quick start

**1. Create a virtual environment and install dependencies**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

**2. Run the API**

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

- **Interactive demo (browser):** [http://127.0.0.1:8000/demo](http://127.0.0.1:8000/demo)
- **JSON root:** [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **OpenAPI docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**3. Model weights**

- If `pneumonia_classifier.pth` is **missing** in the project root, the service still runs: it loads ImageNet weights and a **fresh classifier head** (`model_loaded` will be `false` in `/api/v1/health`). Outputs are not clinically meaningful until you train or add weights.
- After training (below), copy or save weights to **`pneumonia_classifier.pth`** at the repo root (default), or set **`MODEL_PATH`** to your file.

**4. Environment variables (optional)**

| Variable | Purpose |
|----------|---------|
| `MODEL_PATH` | Path to `.pth` state dict (default: `./pneumonia_classifier.pth`) |
| `CORS_ORIGINS` | Comma-separated list for CORS; default `*` |

---

## Training

1. Obtain a labeled chest X-ray dataset with **NORMAL** / **PNEUMONIA** splits (e.g. public *Chest X-Ray Images* datasets on Kaggle).

2. Extract it so the layout matches:

```text
data/chest_xray/
  train/NORMAL, train/PNEUMONIA
  test/NORMAL, test/PNEUMONIA
  val/NORMAL, val/PNEUMONIA
```

3. Run:

```bash
python scripts/train_model.py --data-dir data/chest_xray --epochs 10 --output pneumonia_classifier.pth
```

Adjust `--epochs`, `--batch-size`, and `--lr` as needed.

---

## API (v1)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/health` | Status and whether custom weights loaded |
| GET | `/api/v1/model-info` | Model name, input size, class names |
| GET | `/api/v1/stats` | Uptime and endpoint list |
| POST | `/api/v1/predict` | Multipart file field **`file`** — one image |
| POST | `/api/v1/batch-predict` | Multipart field **`files`** — up to 100 images |

Example (curl):

```bash
curl -s -X POST "http://127.0.0.1:8000/api/v1/predict" -F "file=@your_image.png"
```

Response fields include `label`, `confidence` (0–100), `scores` (per-class probabilities 0–1), and `timestamp`.

---

## Tests

```bash
python -m pytest tests/ -v
```

---

## Docker (optional)

```bash
docker build -t pneumonia-api .
docker run --rm -p 8000:8000 pneumonia-api
```

Mount or copy trained weights if you use a non-default path:

```bash
docker run --rm -p 8000:8000 -e MODEL_PATH=/app/custom.pth pneumonia-api
```

---

## License

See [LICENSE](LICENSE).
