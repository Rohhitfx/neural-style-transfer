# StyleForge AI — Arbitrary Neural Style Transfer (AdaIN)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2%20(CPU)-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.2-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Railway](https://img.shields.io/badge/Deployed%20on-Railway-0B0D0E?logo=railway&logoColor=white)](https://neural-style-transfer-production.up.railway.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Live App:** [https://neural-style-transfer-production.up.railway.app](https://neural-style-transfer-production.up.railway.app)

An end-to-end **Arbitrary Neural Style Transfer** web application powered by **Adaptive Instance Normalization (AdaIN)**, **PyTorch**, and **Flask**. Upload any content photo and any artistic style reference, tune the **Style Strength (α)** slider, and generate a stylized result in seconds on CPU — no per-style retraining required.

---

## ✨ Features

- **Arbitrary Style Transfer:** Applies any painting, sketch, or abstract artwork style to any photo in a single forward pass using AdaIN.
- **Interactive Style Strength (`α`):** Smoothly interpolate between original content features (`0.0`) and full style transfer (`1.0`).
- **Production-Hardened Flask Backend:**
  - Environment-configurable `SECRET_KEY`, `PORT`, `FLASK_DEBUG`, and `MAX_UPLOAD_MB`.
  - CPU-safe checkpoint loading (`map_location=device, weights_only=True`).
  - Automatic EXIF orientation fix and aspect-ratio-preserving resizing (saved ≤ 1024px, inference ≤ 512px) for memory-safe CPU execution.
  - Cryptographic UUID filenames, strict filename validation, and automatic upload cleanup.
  - Built-in `/health` endpoint for container orchestration and Railway healthchecks.
- **Responsive Glassmorphism UI:** Drag-ready file inputs with live image previews, animated neural network background, processing overlay, and downloadable output.
- **Containerized Deployment:** Lightweight Python 3.11 + CPU-only PyTorch Docker image served by Gunicorn (1 worker, 120s timeout).

---

## 🏗️ Architecture

```mermaid
flowchart LR
    U[User Browser] -->|POST / multipart form| G[Gunicorn + Flask App]
    G -->|Validate, EXIF fix, Resize| P[PIL Preprocessor]
    P -->|Content & Style Tensors| E[Frozen VGG-19 Encoder]
    E -->|relu4_1 feature maps| A[AdaIN Layer + Alpha Blend]
    A -->|Aligned feature map| D[Trained Decoder Network]
    D -->|Clamp & JPEG encode| O[Static Uploads Store]
    O -->|GET /uploads/uuid.jpg| U
    R[Railway Healthcheck] -->|GET /health| G
```

---

## 🧠 How AdaIN Style Transfer Works

This app implements the **Adaptive Instance Normalization (AdaIN)** architecture introduced by Huang & Belongie (ICCV 2017):

1. **Encoder (`VGGEncoder`):** Uses a frozen, pretrained normalized **VGG-19** network truncated at `relu4_1` to extract spatial feature maps for both the content image $c$ and the style image $s$.
2. **Feature Alignment (`adaptive_instance_normalization`):** Shifts and scales the normalized content features to match the channel-wise mean $\mu(s)$ and standard deviation $\sigma(s)$ of the style features:

$$\mathrm{AdaIN}(c, s) = \sigma(s) \left( \frac{c - \mu(c)}{\sigma(c)} \right) + \mu(s)$$

3. **Style Strength Interpolation:** Linearly blends the stylized features $t = \mathrm{AdaIN}(c, s)$ with the original content features:

$$t_{\alpha} = \alpha \cdot t + (1 - \alpha) \cdot c, \quad \alpha \in [0, 1]$$

4. **Decoder (`Decoder`):** Mirrors the encoder up to `relu4_1` using nearest-neighbor upsampling and reflection-padded convolutions to reconstruct the RGB image from $t_{\alpha}$.
5. **Training Objective (`NST_Code/train.py`):** Minimizes a weighted sum of content loss (MSE between encoded output and $t$) and style loss (MSE between channel-wise means and standard deviations across `relu1_1` through `relu4_1`).

![AdaIN Architecture Diagram](NST_Code/adain_algo.png)

---

## 🖼️ Sample Input & Output

| Content Image | Style Reference | Stylized Output |
| :---: | :---: | :---: |
| <img src="NST_Code/examples/brad_pitt.jpg" width="220" alt="Content image" /> | <img src="NST_Code/examples/sketch.png" width="220" alt="Sketch style reference" /> | <img src="NST_Code/examples/stylized_brad_pitt.jpg" width="220" alt="Sketch stylized output" /> |
| <img src="NST_Code/examples/brad_pitt.jpg" width="220" alt="Content image" /> | <img src="NST_Code/examples/picasso_seated_nude_hr.jpg" width="220" alt="Picasso style reference" /> | <img src="NST_Code/examples/stylized_brad_pitt%20(1).jpg" width="220" alt="Picasso stylized output" /> |

---

## 🔌 Routes

| Route | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET`, `POST` | Main web studio UI; accepts content image, style image, and `alpha` strength to run inference. |
| `/health` | `GET` | Healthcheck endpoint returning JSON status (`{"status": "ok", "device": "cpu", "models_loaded": true}`). |
| `/uploads/<filename>` | `GET` | Serves validated UUID-named uploaded and stylized images from `NST_Code/static/uploads/`. |
| `/examples/<path:filename>` | `GET` | Serves built-in sample content/style/output images from `NST_Code/examples/`. |

---

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch 2.2.2 (CPU), torchvision 0.17.2, NumPy
- **Image Processing:** Pillow 12.0.0
- **Web Framework:** Flask 3.1.2, Flask-WTF, WTForms, Werkzeug
- **Frontend:** HTML5, CSS3 (Glassmorphism + Canvas animation), Bootstrap 5.3, Font Awesome
- **Production Server & Infra:** Gunicorn 23.0.0, Docker (`python:3.11-slim`), Railway

---

## 📁 Directory Structure

```text
neural-style-transfer/
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── LICENSE
├── Procfile.txt
├── README.md
├── requirements.txt
├── code.ipynb                          # Exploratory VGG feature visualization notebook
├── Demo_IO_Images/                     # Demo input/output image pairs
└── NST_Code/
    ├── adain_algo.png                  # AdaIN pipeline diagram
    ├── app.py                          # Production Flask application
    ├── train.py                        # AdaIN decoder training script
    ├── vgg_normalised.pth              # Pretrained normalized VGG-19 encoder weights (~76 MB)
    ├── examples/                       # Sample images served by the web UI
    ├── experiment/
    │   └── final_exp/
    │       ├── decoder_final.pth       # Trained AdaIN decoder weights (~13 MB)
    │       └── options.txt             # Training hyperparameters log
    ├── static/
    │   └── uploads/                    # Runtime user uploads (gitignored)
    ├── templates/
    │   └── index.html                  # Web UI template
    └── utils/
        ├── models.py                   # VGGEncoder and Decoder definitions
        └── utils.py                    # Dataset loader, transforms, and AdaIN math
```

---

## 💻 Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/Rohhitfx/neural-style-transfer.git
cd neural-style-transfer

# 2. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Install CPU-only PyTorch first (faster & smaller), then remaining dependencies
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2 torchvision==0.17.2
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and set a random SECRET_KEY:
# python -c "import secrets; print(secrets.token_hex(32))"

# 5. Run the app
cd NST_Code
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## ⚙️ Environment Variables

| Variable | Required | Default | Description |
| :--- | :---: | :---: | :--- |
| `SECRET_KEY` | Yes (prod) | Random per boot | Flask / CSRF session signing key. Set a persistent 64-hex string in production. |
| `PORT` | No | `5000` | Port bound by Flask / Gunicorn (injected automatically by Railway). |
| `FLASK_DEBUG` | No | `false` | Enables Flask debug mode when `true`. Keep `false` in production. |
| `MAX_UPLOAD_MB` | No | `10` | Maximum HTTP request upload size in megabytes. |

---

## 🚂 Railway Deployment Guide

1. Create a new project on [Railway](https://railway.com) and add a service linked to `Rohhitfx/neural-style-transfer` (`main` branch).
2. Under **Settings → Build**, select **Dockerfile** with path `Dockerfile` (installs CPU-only PyTorch 2.2.2 + torchvision 0.17.2 first and starts Gunicorn with `--workers 1 --timeout 120` bound to `$PORT`).
3. Under **Settings → Deploy**, set **Healthcheck Path** to `/health` (timeout `120` seconds).
4. Under **Variables**, add:
   - `SECRET_KEY` = output of `python -c "import secrets; print(secrets.token_hex(32))"`
   - `FLASK_DEBUG` = `false`
   - `MAX_UPLOAD_MB` = `10`
5. Under **Settings → Networking**, click **Generate Domain** to expose the public HTTPS URL.

> **Memory & Cost Note:** Idle RAM usage is roughly **450–800 MB** (~94 MB weights + PyTorch CPU runtime), peaking around **1.2–1.8 GB** during 512px inference. Single-worker Gunicorn keeps memory predictable on Railway's metered pricing (~$10/GB/month for RAM).

---

## 🙏 Credits & References

- **AdaIN Paper:** Xun Huang and Serge Belongie, *"Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization"*, ICCV 2017 ([arXiv:1703.06868](https://arxiv.org/abs/1703.06868)).
- **Pretrained Weights:** Normalized VGG-19 encoder weights (`vgg_normalised.pth`) from the official AdaIN release.
- **Original Training/Model Foundation:** Retains attribution to the original AdaIN PyTorch implementation and pretrained VGG-19 feature extractor.

---

## 👤 Author & License

- **Author:** Rohit Kailas Lande
- **GitHub:** [@Rohhitfx](https://github.com/Rohhitfx)
- **Email:** [rohhitlandefx@gmail.com](mailto:rohhitlandefx@gmail.com)
- **LinkedIn:** [Rohit Lande](https://www.linkedin.com/in/rohit-lande-46b979456/)

Licensed under the [MIT License](LICENSE) © 2026 Rohit Kailas Lande.
