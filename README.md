# Fruit Disease Classification — Transfer Learning + Streamlit

A clean starter template for building a fruit disease image classifier with TensorFlow/Keras transfer learning and a Streamlit web app.

## Quick Start

1) **Create environment & install deps**
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2) **Put your dataset** (images in subfolders) here:
```
data/raw/
    apple_scab/
    apple_healthy/
    ... (one subfolder per class)
```

3) **Edit `configs/config.yaml`** (set paths, model name, image size, batch size, epochs, etc.).

4) **Train**
```bash
python -m src.training.train --config configs/config.yaml
```

5) **Evaluate**
```bash
python -m src.evaluation.evaluate --config configs/config.yaml
```

6) **Run the Streamlit app**
```bash
streamlit run app/app.py
```

## Project layout

```
.
├── app/                    # Streamlit UI
├── configs/                # YAML configs for experiments
├── notebooks/              # Exploration/EDA notebooks
├── src/                    # Source code package
│   ├── data/               # Data loading & augmentation
│   ├── models/             # Model factory & heads
│   ├── training/           # Train loop & callbacks
│   ├── evaluation/         # Metrics & reports
│   └── utils/              # Helpers (logging, config)
├── artifacts/              # Saved models & predictions
├── tensorboard/            # TensorBoard logs
├── tests/                  # Unit tests (basic sanity)
├── requirements.txt
└── README.md
```

See `docs/` for step-by-step guidance and best practices.
