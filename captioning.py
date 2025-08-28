
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
from PIL import Image

# Load once at import time
_device = "cuda" if torch.cuda.is_available() else "cpu"
_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(_device).eval()

def generate_caption(image):
    """
    Accepts a PIL.Image.Image or an image path, returns a caption string.
    """
    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")
    inputs = _processor(images=image, return_tensors="pt").to(_device)
    with torch.no_grad():
        out = _model.generate(**inputs, max_new_tokens=30)
    return _processor.decode(out[0], skip_special_tokens=True)
