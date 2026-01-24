import os
import streamlit as st
import torch
import torch.nn as nn
import torchvision
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from huggingface_hub import hf_hub_download

# ======================================================
# CONFIG
# ======================================================
HF_REPO_ID = "default006/mutli_view_model"
HF_FILENAME = "model_for_app.pth"

CLASS_NAMES = [
    "background", "Gun", "Knife", "Wrench", "Pliers", "Scissors",
    "Hammer", "Screwdriver", "Drill", "Saw", "Lighter", "Battery", "Laptop"
]

# ======================================================
# MODEL DEFINITION
# ======================================================
class MultiModalFusionRCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        base_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)

        self.backbone_gray_a = resnet_fpn_backbone("resnet50", pretrained=True, trainable_layers=3)
        self.backbone_material_a = resnet_fpn_backbone("resnet50", pretrained=True, trainable_layers=3)
        self.backbone_gray_b = resnet_fpn_backbone("resnet50", pretrained=True, trainable_layers=3)
        self.backbone_material_b = resnet_fpn_backbone("resnet50", pretrained=True, trainable_layers=3)

        out_channels = self.backbone_gray_a.out_channels
        self.fusion_conv = nn.Conv2d(out_channels * 4, out_channels, kernel_size=1)

        self.rpn = base_model.rpn
        self.roi_heads = base_model.roi_heads

        in_features = self.roi_heads.box_predictor.cls_score.in_features
        self.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    def forward(self, gray_a, material_a, gray_b, material_b, targets=None):
        from torchvision.models.detection.image_list import ImageList

        image_list = ImageList(
            torch.stack(gray_a),
            [img.shape[1:] for img in gray_a]
        )

        fa = self.backbone_gray_a(torch.stack(gray_a))
        fb = self.backbone_material_a(torch.stack(material_a))
        fc = self.backbone_gray_b(torch.stack(gray_b))
        fd = self.backbone_material_b(torch.stack(material_b))

        fused = {
            k: self.fusion_conv(torch.cat([fa[k], fb[k], fc[k], fd[k]], dim=1))
            for k in fa
        }

        proposals, _ = self.rpn(image_list, fused, targets)
        detections, _ = self.roi_heads(fused, proposals, image_list.image_sizes, targets)

        return detections

# ======================================================
# LOAD MODEL (SAFE & CACHED)
# ======================================================
@st.cache_resource
def load_model():
    st.info("⬇️ Downloading model from Hugging Face (first run only)...")

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME
    )

    model = MultiModalFusionRCNN(num_classes=len(CLASS_NAMES))

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    st.success("✅ Model loaded successfully")
    return model

# ======================================================
# UTILS
# ======================================================
def create_pseudo_color_map(gray):
    color_map = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
    color_map[gray < 85] = [0, 165, 255]
    color_map[(gray >= 85) & (gray < 170)] = [0, 255, 0]
    color_map[gray >= 170] = [255, 0, 0]
    return color_map

# ======================================================
# STREAMLIT APP
# ======================================================
st.set_page_config(layout="wide", page_title="Multi-Modal X-Ray Scanner")
st.title("🛡️ Multi-Modal X-Ray Security Scanner")

try:
    model = load_model()
except Exception as e:
    st.error("❌ Model failed to load")
    st.error(str(e))
    st.stop()

with st.sidebar:
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.3, 0.05)

col1, col2 = st.columns(2)
with col1:
    file_a = st.file_uploader("Upload View A", type=["jpg", "png", "jpeg"])
with col2:
    file_b = st.file_uploader("Upload View B", type=["jpg", "png", "jpeg"])

if file_a and file_b:
    img_a = Image.open(file_a).convert("L")
    img_b = Image.open(file_b).convert("L")

    col1.image(img_a, caption="View A", use_column_width=True)
    col2.image(img_b, caption="View B", use_column_width=True)

    if st.button("Scan Luggage"):
        with st.spinner("Scanning..."):
            size = (224, 224)

            t_gray = transforms.Compose([
                transforms.ToTensor(),
                transforms.Resize(size),
                transforms.Normalize([0.5]*3, [0.5]*3)
            ])

            t_mat = transforms.Compose([
                transforms.ToTensor(),
                transforms.Resize(size)
            ])

            a_np, b_np = np.array(img_a), np.array(img_b)
            material_a = create_pseudo_color_map(a_np)
            material_b = create_pseudo_color_map(b_np)

            ga = t_gray(cv2.cvtColor(a_np, cv2.COLOR_GRAY2RGB))
            gb = t_gray(cv2.cvtColor(b_np, cv2.COLOR_GRAY2RGB))
            ma = t_mat(material_a)
            mb = t_mat(material_b)

            with torch.no_grad():
                preds = model([ga], [ma], [gb], [mb])[0]

            output = cv2.cvtColor(np.array(img_a.resize(size)), cv2.COLOR_GRAY2RGB)

            for box, label, score in zip(preds["boxes"], preds["labels"], preds["scores"]):
                if score > confidence_threshold:
                    x1, y1, x2, y2 = box.int().tolist()
                    name = CLASS_NAMES[label.item()]
                    cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(
                        output,
                        f"{name}: {score:.2f}",
                        (x1, max(y1 - 10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 0),
                        2
                    )

            st.image(output, caption="Detection Result", use_column_width=True)

            st.subheader("🧪 Simulated Material Maps")
            m1, m2 = st.columns(2)
            m1.image(material_a, caption="Material Map – View A", use_column_width=True)
            m2.image(material_b, caption="Material Map – View B", use_column_width=True)
