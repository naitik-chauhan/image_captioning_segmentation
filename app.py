
import streamlit as st
from PIL import Image
from pathlib import Path
from captioning import generate_caption
from segmentation import segment_image

st.set_page_config(page_title="Image Captioning + Segmentation", page_icon="🖼️")
st.title("🖼️ Image Captioning + Segmentation (Demo)")

st.write(
    "Upload an image to generate a natural-language caption (BLIP) and a semantic "
    "segmentation mask (DeepLabV3). This demo uses **pre-trained** models so you can "
    "show results without training."
)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Use sample if nothing uploaded
use_sample = st.checkbox("Use sample image", value=not bool(uploaded))

if uploaded:
    img_path = Path("outputs") / "uploaded_image.png"
    img_path.write_bytes(uploaded.getbuffer())
elif use_sample:
    img_path = Path("sample_images") / "sample.jpg"
else:
    st.info("Please upload an image or tick 'Use sample image'.")
    st.stop()

image = Image.open(img_path).convert("RGB")
st.image(image, caption="Input Image", use_column_width=True)

with st.spinner("Generating caption with BLIP…"):
    caption = generate_caption(image)

st.success("Caption generated!")
st.write(f"**Caption:** {caption}")

with st.spinner("Running semantic segmentation (DeepLabV3)…"):
    overlay_path, mask_path = segment_image(img_path, alpha=0.55)

st.success("Segmentation done!")
st.image(str(overlay_path), caption="Overlay (mask on original image)", use_column_width=True)
with st.expander("Show raw mask"):
    st.image(str(mask_path), caption="Raw class-index mask (colored)", use_column_width=True)

st.download_button("Download overlay image", data=open(overlay_path, "rb").read(),
                   file_name=Path(overlay_path).name)
st.download_button("Download mask image", data=open(mask_path, "rb").read(),
                   file_name=Path(mask_path).name)

st.caption("Models: Salesforce/BLIP (captioning), torchvision DeepLabV3-ResNet101 (segmentation).")
