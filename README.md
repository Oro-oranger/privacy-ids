# Privacy-Preserving IDS for SDN

Intrusion Detection System using **Paillier Homomorphic Encryption** + **ML models** (LR, RF, DT, DNN) for Software-Defined Networks.

Based on: *Naresh & Ayyappa, Journal of Information Security and Applications, 2025*

---

## Quick Install

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/privacy-ids.git
cd privacy-ids

# Install
pip install -e .
```

---

## Usage

### Train models on your dataset
```bash
ids-train --data path/to/InSDN.csv --output models/
```

### Run IDS on a single sample
```bash
ids-predict --models models/ --sample path/to/sample.csv
```

### Run IDS on a batch of traffic records
```bash
ids-predict --models models/ --batch path/to/traffic.csv --encrypt
```

### Start live monitoring (reads traffic CSV row by row)
```bash
ids-monitor --models models/ --data path/to/traffic.csv --interval 1
```

### Python API
```python
from ids import PrivacyPreservingIDS

# Load trained IDS
ids = PrivacyPreservingIDS.load("models/")

# Predict single flow
result = ids.predict(flow_record, use_encryption=True)
print(result)

# Batch predict
results = ids.predict_batch(X_samples, use_encryption=False)
```

---

## Repo Structure

```
privacy-ids/
├── ids/
│   ├── __init__.py          # Package entry point
│   ├── core.py              # PrivacyPreservingIDS class
│   ├── encryption.py        # Paillier HE helpers
│   ├── models.py            # LR, RF, DT, DNN builders
│   └── preprocessing.py     # Scaler, PCA, label encoder
├── models/                  # Saved trained models (after training)
├── scripts/
│   ├── train.py             # CLI: ids-train
│   ├── predict.py           # CLI: ids-predict
│   └── monitor.py           # CLI: ids-monitor
├── tests/
│   └── test_ids.py          # Unit tests
├── data/                    # Put your InSDN CSV here
├── requirements.txt
├── setup.py
└── README.md
```

---

## Requirements

- Python 3.8+
- tensorflow >= 2.10
- scikit-learn >= 1.0
- python-paillier >= 1.5
- numpy, pandas, matplotlib

---

## Dataset

Download InSDN dataset and place in `data/`:
- https://ieee-dataport.org/open-access/insdn-novel-sdn-intrusion-dataset

---

## Results (paper reference)

| Model | Unencrypted | Paillier Encrypted |
|-------|-------------|-------------------|
| LR    | ~98%        | ~98% (exact HE)   |
| RF    | ~99%        | ~95% (leaf embed) |
| DT    | ~99%        | ~99% (path PCA)   |
| DNN   | ~99%        | ~95% (hybrid HE)  |
"# privacy-ids" 
