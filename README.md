
# Image Captioning + Segmentation (One-Day Demo)

This is a **ready-to-run** demo that combines **Image Captioning** (BLIP) and **Semantic Segmentation** (DeepLabV3) using **pre-trained models**. It is designed so you can **finish and submit today** without training.

## 🔧 Quick Start

### 1) Install Python & create a virtual env (optional)
```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

> 💡 First run will download the pre-trained weights automatically (BLIP + DeepLabV3).

### 3) Run the app
```bash
streamlit run app.py
```

Open the local URL shown in the terminal. Upload your own image or tick **Use sample image**.

## 🧠 Models Used
- **Captioning**: `Salesforce/blip-image-captioning-base` (Hugging Face Transformers)
- **Segmentation**: `torchvision` `DeepLabV3_ResNet101` (official weights)

## 📦 Repo Structure
```
image_captioning_segmentation/
│── app.py
│── captioning.py
│── segmentation.py
│── requirements.txt
│── README.md
│── outputs/           # generated results
│── sample_images/
│    └── sample.jpg
│── static/
```

## 📝 What to Submit
- **GitHub repo**: push these files.
- **Short report** (1-2 pages): include project overview, models used, screenshots of results, and learnings.
- **(Optional) Demo video**: screen-record the app running.

## ⚙️ Notes
- GPU is optional; it will run on CPU (slower).
- BLIP caption quality can be improved with larger checkpoints; swap the model id if needed.
- DeepLabV3 provides **semantic** segmentation. If you also need **instance** segmentation, you can add Mask R-CNN from `torchvision` similarly.
```python
# example (not wired into app)
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
detector = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT).eval()
```

## 📚 References
- BLIP: https://huggingface.co/Salesforce/blip-image-captioning-base
- torchvision segmentation: https://pytorch.org/vision/stable/models
```

