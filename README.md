# Temporal Deep Learning for Stage-Wise Prognosis of Diabetic Retinopathy

A deep learning system that predicts both the **current stage** and the **likely next stage** of Diabetic Retinopathy from a single retinal fundus image, enabling proactive clinical planning without longitudinal data.

---

## Supported DR Stages

| Grade | Stage |
|-------|-------|
| 0 | No DR |
| 1 | Mild NPDR |
| 2 | Moderate NPDR |
| 3 | Severe NPDR |
| 4 | Proliferative DR (PDR) |

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | Streamlit |
| ML Model | PyTorch — EfficientNet-B0 / B4 |
| Image Processing | Pillow (PIL), TorchVision |
| Attention | Multi-Scale Cross-Attention (16 / 8 / 4 heads) |
| Visualization | Matplotlib |

---

## Project Structure

```
dr-prognosis/
├── app1.py                              # Streamlit web application
├── dr-b0.ipynb                          # Training notebook — EfficientNet-B0
├── dr-b4.ipynb                          # Training notebook — EfficientNet-B4
├── requirements.txt                     # Python dependencies
└── Attention_efficientnet_b0_final.pth  # Trained model weights (add manually)
```

---

## Setup & Installation

**Prerequisites**
- Python 3.10+
- pip

**1. Clone the repository**

```bash
git clone <repo-url>
cd dr-prognosis
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Add the model file**

Place the trained model checkpoint in the project root:

```
dr-prognosis/
└── Attention_efficientnet_b0_final.pth
```

**5. Run the app**

```bash
streamlit run app1.py
```

Open a browser and go to: `http://localhost:8501`

---

## Usage

1. **Sidebar** — Select backbone (`efficientnet_b0` recommended), verify the model path, and toggle TTA.
2. **Upload** — Drag and drop or browse a retinal fundus image (JPG, JPEG, PNG).
3. **Results** — View the predicted current stage, next stage, confidence scores, and clinical notes.
