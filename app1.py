import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image, ImageEnhance
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DR Prognosis System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.main { background-color: #0f1117; }

h1, h2, h3 {
    font-family: 'DM Serif Display', serif;
    color: #f0f0f0;
}

.stApp { background-color: #0f1117; }

.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem;
    color: #f0f0f0;
    letter-spacing: -0.5px;
    line-height: 1.2;
    margin-bottom: 0.2rem;
}

.hero-sub {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    color: #8b8fa8;
    font-weight: 300;
    letter-spacing: 0.5px;
    margin-bottom: 2rem;
}

.stage-card {
    background: #1a1d27;
    border-radius: 16px;
    padding: 1.5rem;
    border: 1px solid #2a2d3a;
    margin-bottom: 1rem;
}

.stage-label {
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #8b8fa8;
    margin-bottom: 0.3rem;
}

.stage-name {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    color: #f0f0f0;
    margin-bottom: 0.2rem;
}

.stage-confidence {
    font-size: 0.9rem;
    color: #8b8fa8;
}

.info-box {
    background: #1a1d27;
    border-left: 3px solid #4f8ef7;
    border-radius: 0 12px 12px 0;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
    font-size: 0.88rem;
    color: #c0c4d6;
}

.severity-pill {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 500;
    margin-top: 0.3rem;
}

.upload-hint {
    color: #8b8fa8;
    font-size: 0.85rem;
    text-align: center;
    margin-top: 0.5rem;
}

div[data-testid="stFileUploader"] {
    background: #1a1d27;
    border: 2px dashed #2a2d3a;
    border-radius: 16px;
    padding: 1rem;
}

.stProgress > div > div {
    border-radius: 10px;
}

.metric-row {
    display: flex;
    gap: 1rem;
    margin: 1rem 0;
}

.metric-box {
    background: #1a1d27;
    border-radius: 12px;
    padding: 1rem;
    flex: 1;
    border: 1px solid #2a2d3a;
    text-align: center;
}

.metric-val {
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem;
    color: #f0f0f0;
}

.metric-lbl {
    font-size: 0.75rem;
    color: #8b8fa8;
    letter-spacing: 1px;
    text-transform: uppercase;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
CLASS_NAMES = ['No DR', 'Mild NPDR', 'Moderate NPDR', 'Severe NPDR', 'PDR']
NUM_CLASSES  = 5
NEXT_STAGE   = {0: 1, 1: 2, 2: 3, 3: 4, 4: 4}

STAGE_COLORS = {
    0: '#22c55e',   # No DR — green
    1: '#84cc16',   # Mild — lime
    2: '#f59e0b',   # Moderate — amber
    3: '#ef4444',   # Severe — red
    4: '#7c3aed',   # PDR — purple
}

STAGE_INFO = {
    0: "No diabetic retinopathy detected. Regular monitoring recommended.",
    1: "Mild non-proliferative DR. Small microaneurysms present. Annual follow-up advised.",
    2: "Moderate NPDR. More widespread vascular changes. 6-month follow-up recommended.",
    3: "Severe NPDR. Significant vascular damage. Urgent referral to ophthalmologist.",
    4: "Proliferative DR. New blood vessel growth detected. Immediate treatment required.",
}

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

IMG_SIZE = 300

# ── Model definition (must match training) ───────────────────────────────────
def get_backbone(name):
    if name == 'efficientnet_b4':
        bb   = models.efficientnet_b4(weights=None)
        in_f = bb.classifier[1].in_features
        bb.classifier = nn.Identity()
    elif name == 'efficientnet_b0':
        bb   = models.efficientnet_b0(weights=None)
        in_f = bb.classifier[1].in_features
        bb.classifier = nn.Identity()
    #elif name == 'resnet50':
     #   bb   = models.resnet50(weights=None)
      #  in_f = bb.fc.in_features
       # bb.fc = nn.Identity()
    else:
        raise ValueError(f'Unknown backbone: {name}')
    return bb, in_f


def extract_features(backbone, x):
    feat = backbone(x)
    if feat.dim() == 4:
        feat = feat.mean([2, 3])
    return feat


def make_head(in_dim, num_classes, dropout=0.4):
    return nn.Sequential(
        nn.LayerNorm(in_dim), nn.Dropout(dropout),
        nn.Linear(in_dim, 512), nn.GELU(),
        nn.LayerNorm(512), nn.Dropout(dropout / 2),
        nn.Linear(512, 256), nn.GELU(),
        nn.Dropout(dropout / 4), nn.Linear(256, num_classes)
    )


class ImprovedDRAttentionModel(nn.Module):
    def __init__(self, backbone_name='efficientnet_b4', num_classes=5, dropout=0.4):
        super().__init__()
        self.backbone, in_f = get_backbone(backbone_name)
        self.attn_fine   = nn.MultiheadAttention(embed_dim=in_f, num_heads=16, dropout=0.1, batch_first=True)
        self.attn_medium = nn.MultiheadAttention(embed_dim=in_f, num_heads=8,  dropout=0.1, batch_first=True)
        self.attn_coarse = nn.MultiheadAttention(embed_dim=in_f, num_heads=4,  dropout=0.1, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(in_f * 4, 1024), nn.GELU(), nn.Dropout(dropout),
            nn.LayerNorm(1024), nn.Linear(1024, 512), nn.GELU(), nn.Dropout(dropout / 2),
        )
        self.head_current = make_head(512, num_classes, dropout)
        self.head_next    = make_head(512, num_classes, dropout)

    def forward(self, anchor, temporal=None):
        fa = extract_features(self.backbone, anchor)
        ft = extract_features(self.backbone, temporal) if temporal is not None else fa
        q  = fa.unsqueeze(1); kv = ft.unsqueeze(1)
        fine,   _ = self.attn_fine(q, kv, kv)
        medium, _ = self.attn_medium(q, kv, kv)
        coarse, _ = self.attn_coarse(q, kv, kv)
        fused = torch.cat([fa, fine.squeeze(1), medium.squeeze(1), coarse.squeeze(1)], dim=1)
        fused = self.fusion(fused)
        return self.head_current(fused), self.head_next(fused)

    def unfreeze_last_n(self, n=4):
        pass  # not needed at inference


# ── Preprstreamocessing ─────────────────────────────────────────────────────────────
def enhance_image(pil_image):
    img = pil_image.convert('RGB')
    r, g, b = img.split()
    g = g.point(lambda x: min(255, int(x * 1.2)))
    img = Image.merge('RGB', (r, g, b))
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img = ImageEnhance.Sharpness(img).enhance(1.3)
    return img


tta_transforms = [
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomVerticalFlip(p=1.0), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
    transforms.Compose([transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)), transforms.CenterCrop(IMG_SIZE), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]),
]

transform_single = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def is_valid_retinal_image(pil_image):
    """
    Basic validation to check if image looks like a retinal fundus image.
    Retinal images have:
    1. Roughly circular dark border (black corners)
    2. Orange/red dominant color in center
    3. Relatively dark overall with bright center
    """
    img = pil_image.convert('RGB').resize((224, 224))
    arr = np.array(img).astype(float)

    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]

    # Check 1: Green channel should be dominant or red (retinal vessels)
    # Random images tend to have balanced or blue-dominant channels
    mean_r = r.mean()
    mean_g = g.mean()
    mean_b = b.mean()

    # Retinal images are typically orange/red toned
    # Red and green channels should be higher than blue
    if mean_b > mean_r and mean_b > mean_g:
        return False, "Image appears to have a blue dominant tone. Retinal fundus images are typically orange/red toned."

    # Check 2: Image should not be mostly white or very bright
    brightness = arr.mean()
    if brightness > 200:
        return False, "Image appears too bright. Please upload a retinal fundus photograph."

    # Check 3: Retinal images have dark corners (circular crop)
    # Check corner pixels — they should be dark
    corner_size = 30
    corners = [
        arr[:corner_size, :corner_size],           # top-left
        arr[:corner_size, -corner_size:],           # top-right
        arr[-corner_size:, :corner_size],           # bottom-left
        arr[-corner_size:, -corner_size:],          # bottom-right
    ]
    corner_brightness = np.mean([c.mean() for c in corners])

    # Check 4: Image aspect ratio — fundus images are roughly square
    w, h = pil_image.size
    aspect_ratio = max(w, h) / min(w, h)
    if aspect_ratio > 2.5:
        return False, "Image appears to be a wide screenshot or document. Please upload a retinal fundus photograph."

    # Check 5: Center should be brighter than corners for fundus images
    center = arr[80:144, 80:144].mean()
    if corner_brightness > center * 0.85 and brightness > 80:
        return False, "Image does not appear to be a retinal fundus photograph. Corners should be darker than center."

    return True, "Valid"

# ── Model loader ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_path, backbone_name):
    model = ImprovedDRAttentionModel(
        backbone_name=backbone_name,
        num_classes=NUM_CLASSES
    ).to(DEVICE)
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, pil_image, use_tta=True):
    image = enhance_image(pil_image)
    if use_tta:
        probs_c = torch.zeros(NUM_CLASSES)
        probs_n = torch.zeros(NUM_CLASSES)
        for tfm in tta_transforms:
            tensor = tfm(image).unsqueeze(0).to(DEVICE)
            out_c, out_n = model(tensor)
            probs_c += F.softmax(out_c.cpu().squeeze(), dim=0)
            probs_n += F.softmax(out_n.cpu().squeeze(), dim=0)
        probs_c = (probs_c / len(tta_transforms)).numpy()
        probs_n = (probs_n / len(tta_transforms)).numpy()
    else:
        tensor = transform_single(image).unsqueeze(0).to(DEVICE)
        out_c, out_n = model(tensor)
        probs_c = F.softmax(out_c.cpu().squeeze(), dim=0).numpy()
        probs_n = F.softmax(out_n.cpu().squeeze(), dim=0).numpy()
    return probs_c, probs_n


def plot_confidence(probs, title, highlight_idx, ax):
    colors = ['#2a2d3a'] * NUM_CLASSES
    colors[highlight_idx] = STAGE_COLORS[highlight_idx]
    bars = ax.barh(CLASS_NAMES, probs, color=colors, height=0.55, edgecolor='none')
    ax.set_xlim(0, 1.15)
    ax.set_title(title, fontsize=13, fontweight='bold', color='#f0f0f0', pad=12)
    ax.set_facecolor('#0f1117')
    ax.tick_params(colors='#d0d4e8', labelsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#2a2d3a')
    ax.spines['bottom'].set_color('#2a2d3a')
    ax.xaxis.label.set_color('#8b8fa8')
    ax.tick_params(axis='x', colors='#8b8fa8', labelsize=9)
    for bar, v in zip(bars, probs):
        ax.text(
            v + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f'{v*100:.1f}%',
            va='center',
            fontsize=11,
            fontweight='500',
            color='#f0f0f0'
        )
    return ax


# ═══════════════════════════════════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════════════════════════════════

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Model Settings")

    backbone = st.selectbox(
    "Backbone",
    ["efficientnet_b4", "efficientnet_b0"],
    index=0
)

    model_path = st.text_input(
    "Model checkpoint path",
    value=f"Attention_{backbone}_final.pth",
    key=f"model_path_{backbone}",
    help="Path to your downloaded .pth file"
)

    use_tta = st.toggle("Use TTA (Test Time Augmentation)", value=True,
                        help="Averages predictions over 4 augmented views — improves accuracy by ~2-3%")

    st.divider()
    st.markdown("### ℹ️ About")
    st.markdown("""
    This system uses a **CNN + Cross-Attention** architecture trained on:
    - Your dataset
    - EAM (EyePACS + APTOS + Messidor)
    - IDRiD

    **5 DR stages:** No DR → Mild → Moderate → Severe → PDR

    The model predicts both the **current stage** and the **likely next stage** — enabling proactive clinical planning.
    """)

    st.divider()
    st.markdown("### 📊 Stage Reference")
    for i, name in enumerate(CLASS_NAMES):
        color = STAGE_COLORS[i]
        st.markdown(f'<span style="color:{color}">●</span> **{name}**', unsafe_allow_html=True)


# ── Main content ──────────────────────────────────────────────────────────────
st.markdown('<p class="hero-title">Diabetic Retinopathy<br>Prognosis System</p>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">TEMPORAL DEEP LEARNING · CNN + CROSS-ATTENTION · 5-STAGE GRADING</p>', unsafe_allow_html=True)

# Load model
model_loaded = False
if os.path.exists(model_path):
    try:
        with st.spinner('Loading model...'):
            model = load_model(model_path, backbone)
        st.success(f'✔ Model loaded: `{backbone}`')
        model_loaded = True
    except Exception as e:
        st.error(f'Failed to load model: {e}')
else:
    st.warning(f'⚠ Model file not found: `{model_path}`\n\nUpdate the path in the sidebar.')

st.divider()

# ── Upload section ────────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1.6], gap="large")

with col_upload:
    st.markdown("#### Upload Retinal Image")
    uploaded = st.file_uploader(
        "Choose a retinal fundus image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )
    st.markdown('<p class="upload-hint">Supports JPG, JPEG, PNG · Fundus photography recommended</p>',
                unsafe_allow_html=True)

    if uploaded:
        image = Image.open(uploaded).convert('RGB')
        st.image(image, caption="Uploaded image", use_container_width=True)
        st.markdown(f"**Size:** {image.size[0]} × {image.size[1]} px")

with col_result:
    if uploaded and model_loaded:

        # ── Validate image first ──────────────────────────────────────────
        is_valid, reason = is_valid_retinal_image(image)

        if not is_valid:
            st.error(f"⚠️ **Invalid Image Detected**\n\n{reason}")
            st.markdown("""
            <div style="background:#1a1d27; border-radius:16px; padding:1.5rem;
                        border:1px solid #ef4444; margin-top:1rem;">
                <div style="color:#ef4444; font-size:0.9rem; font-weight:500;
                            margin-bottom:0.5rem;">Please upload a valid retinal fundus image</div>
                <div style="color:#8b8fa8; font-size:0.82rem;">
                    A retinal fundus photograph typically shows:<br>
                    • Circular field of view with dark corners<br>
                    • Orange/red background from retinal tissue<br>
                    • Visible blood vessels and optic disc<br>
                    • Roughly square aspect ratio
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            with st.spinner('Analysing retinal image...'):
                probs_c, probs_n = predict(model, image, use_tta=use_tta)

            pred_curr = int(probs_c.argmax())
            pred_next = int(probs_n.argmax())
            conf_curr = probs_c[pred_curr]
            conf_next = probs_n[pred_next]

        # ── Stage cards ───────────────────────────────────────────────────────
        c1, c2 = st.columns(2)
        with c1:
            color = STAGE_COLORS[pred_curr]
            st.markdown(f"""
            <div class="stage-card" style="border-top: 3px solid {color};">
                <div class="stage-label">Current Stage</div>
                <div class="stage-name">{CLASS_NAMES[pred_curr]}</div>
                <div class="stage-confidence">Confidence: {conf_curr*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            color_n = STAGE_COLORS[pred_next]
            st.markdown(f"""
            <div class="stage-card" style="border-top: 3px solid {color_n};">
                <div class="stage-label">Predicted Next Stage</div>
                <div class="stage-name">{CLASS_NAMES[pred_next]}</div>
                <div class="stage-confidence">Confidence: {conf_next*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Clinical info ─────────────────────────────────────────────────────
        st.markdown(f"""
        <div class="info-box">
            📋 <strong>Clinical Note:</strong> {STAGE_INFO[pred_curr]}
        </div>
        """, unsafe_allow_html=True)

        # ── Confidence charts ─────────────────────────────────────────────────
        st.markdown("#### Confidence Distribution")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        fig.patch.set_facecolor('#0f1117')
        plot_confidence(probs_c, 'Current Stage', pred_curr, axes[0])
        plot_confidence(probs_n, 'Predicted Next Stage', pred_next, axes[1])
        plt.tight_layout(pad=2)
        st.pyplot(fig)
        plt.close()

        # ── TTA indicator ─────────────────────────────────────────────────────
        if use_tta:
            st.caption("✔ Prediction averaged over 4 TTA augmentations")

    elif uploaded and not model_loaded:
        st.info("Please load a valid model checkpoint from the sidebar to run predictions.")
    else:
        st.markdown("""
        <div style="background:#1a1d27; border-radius:16px; padding:3rem; text-align:center; border:1px solid #2a2d3a; margin-top:1rem;">
            <div style="font-size:3rem; margin-bottom:1rem;">🔬</div>
            <div style="color:#8b8fa8; font-size:0.95rem;">Upload a retinal fundus image<br>to get started</div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center; color:#4a4d5a; font-size:0.8rem; padding:1rem 0;">
    Diabetic Retinopathy Temporal Prognosis System · CNN + Cross-Attention · EfficientNet Backbone
</div>
""", unsafe_allow_html=True)
