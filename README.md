# Parameter-Efficient Transfer Learning for Text Intelligence
## Adapting Foundation Models with Minimal Data

An end-to-end, academic-grade research platform for exploring, fine-tuning, evaluating, and deploying Parameter-Efficient Transfer Learning (PETL) on foundation language models (DistilBERT, BERT, RoBERTa) under minimal-data constraints.

Built according to the empirical workflows in **Reference Image 1** (Data Cleaning & Visualization Steps) and **Reference Image 2** (Data Training & Testing Steps).

---

## 🏛 Architecture Overview

```
Major Project/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI application with lifecycle & CORS
│   │   ├── core/                    # Security, configuration, logging
│   │   ├── api/                     # REST API endpoints (datasets, models, training, eval, predictions, reports)
│   │   ├── schemas/                 # Pydantic v2 validation models
│   │   ├── services/                # Business logic services
│   │   ├── ml/                      # PyTorch + Hugging Face PEFT training, LoRA config, metrics, inference
│   │   └── database/                # SQLite persistent models and schema
│   ├── data/                        # Raw, cleaned, and reproducible splits
│   ├── storage/                     # Model adapters, reports, and confusion matrix plots
│   ├── tests/                       # Automated Pytest suite
│   ├── requirements.txt             # PyTorch, PEFT, Transformers, FastAPI
│   └── venv/                        # Dedicated Python 3.12 virtual environment
├── frontend/
│   ├── src/
│   │   ├── components/              # Layout, Sidebar, Header, WorkflowIndicator
│   │   ├── pages/                   # 10 dedicated workflow pages
│   │   ├── services/                # Typed Axios API client
│   │   └── types/                   # TypeScript interfaces matching backend schemas
│   ├── package.json                 # React 18, Vite, Tailwind CSS, Recharts, Lucide Icons
│   └── dist/                        # Optimized production build
├── start_backend.bat                # 1-click backend runner
└── start_frontend.bat               # 1-click frontend runner
```

---

## 🔬 Core Academic Methodologies

### 1. Data Cleaning (Reference Image 1: 8 Steps)
1. **Load Data**: Imports raw CSV, TSV, JSON, or extracted ZIP archives safely without path traversal.
2. **Explore Data**: Reports missing null counts, duplicates, data types, and value distributions.
3. **Handle Missing Values**: Eliminates rows with null text or labels without artificial fabrication.
4. **Remove Duplicates**: Deduplicates text inputs to prevent data leakage between train/val/test partitions.
5. **Handle Outliers**: Flags or caps text length extremes (character bounds and token counts).
6. **Encode Categorical Data**: Encodes target categories to contiguous zero-indexed integers [0, C-1] for PyTorch CrossEntropyLoss.
7. **Scale Numerical Features**: Evaluates NLP domain rules: raw text token IDs and positional embeddings are preserved and discrete; continuous numerical scaling is bypassed.
8. **Final Check**: Rechecks summary statistics, validates class distributions, and exports cleaned dataset.

### 2. Data Splitting & Experimental Controls (Reference Image 2)
- **70% Training Data**: Learns representations from few-shot subsamples (e.g. 50, 100, 250, 500 examples) or the full partition.
- **15% Validation Data**: Used for hyperparameter tuning and early stopping checks.
- **15% Held-Out Testing Data**: Evaluated strictly once after model selection to ensure unbiased generalizability.
- **Stratified Partitioning**: Guarantees identical class balance across partitions using reproducible random seed `42`.

### 3. Parameter-Efficient Transfer Learning (PETL) Strategies
- **Approach A: Classification-Head Tuning**: Freezes all transformer backbone layers and updates only the linear classification head (~0.05% of parameters).
- **Approach B: Low-Rank Adaptation (LoRA via Hugging Face PEFT)**: Freezes foundation model weights and injects trainable rank decomposition matrices into attention projections (`q_lin`, `v_lin`) with configurable rank $r=8$, $\alpha=16$, and dropout $0.05$ (~0.8% - 1.2% trainable parameters).
- **Approach C: Full Fine-Tuning**: Trains 100% of the transformer weights with a conservative learning rate ($2\times 10^{-5}$) as an empirical baseline.

---

## 🚀 Quick Start Guide

### Prerequisites
- Windows 10/11
- Python 3.12 (64-bit)
- Node.js (v18+)

### Step 1: Start the Backend Server
Double-click `start_backend.bat` or run:
```powershell
cd backend
call venv\Scripts\activate.bat
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
The FastAPI backend will start at `http://127.0.0.1:8000`.  
Interactive API Swagger Docs: `http://127.0.0.1:8000/docs`.

### Step 2: Start the React Frontend
Double-click `start_frontend.bat` or run:
```powershell
cd frontend
npm run dev
```
Open your browser at `http://localhost:5173`.

---

## 🧪 Running Automated Tests

Run the backend Pytest suite:
```powershell
cd backend
venv\Scripts\python.exe -m pytest tests -v
```

Build the React frontend production bundle:
```powershell
cd frontend
npm run build
```

---

## 📊 Workflow Walkthrough

1. **Overview Dashboard**: Inspect total records, GPU hardware telemetry, workflow pipeline progress indicator, and latest test scores.
2. **Dataset Management**: View the detected **AG News** dataset (`train.csv` with 120,000 samples and `test.csv` with 7,600 samples across 4 classes: World, Sports, Business, Sci/Tech), preview first 15 records, or upload a new dataset.
3. **Data Cleaning**: Execute the 8-step cleaning pipeline and download the clean CSV.
4. **Data Visualization**: Explore class balance bar charts, token length histograms, and salient n-gram distributions.
5. **Model Training**: Configure stratified splitting, choose between LoRA, Head-Tuning, or Full fine-tuning, select sample size (e.g. 50, 100, 250, 500), and view real-time epoch progress and terminal logs.
6. **Experiments**: Compare parameter efficiency (trainable vs frozen weights), macro F1 curves, and training duration.
7. **Model Evaluation**: Run predictions on the held-out test subset, view the confusion matrix heatmap, and inspect misclassified examples.
8. **Text Prediction**: Test the trained adapter on custom text inputs with live confidence probability distributions, or run batch CSV inference.
9. **Reports & Exports**: View and download the comprehensive academic thesis report in Markdown, confusion matrix image PNG, and evaluation metrics.
