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

# --- 1. MODEL CLASS DEFINITION (Must match the training script exactly) ---
# This block defines the 'blueprint' of your model so Streamlit can load the saved weights.
class MultiModalFusionRCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        try: # Modern torchvision
            weights_a = 'ResNet50_Weights.DEFAULT'
            weights_b = 'FasterRCNN_ResNet50_FPN_Weights.DEFAULT'
            self.backbone_gray_a = resnet_fpn_backbone('resnet50', weights=weights_a, trainable_layers=3)
            self.backbone_material_a = resnet_fpn_backbone('resnet50', weights=weights_a, trainable_layers=3)
            self.backbone_gray_b = resnet_fpn_backbone('resnet50', weights=weights_a, trainable_layers=3)
            self.backbone_material_b = resnet_fpn_backbone('resnet50', weights=weights_a, trainable_layers=3)
            temp_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights_b)
        except: # Fallback for older torchvision versions on some local machines
            self.backbone_gray_a = resnet_fpn_backbone('resnet50', pretrained=True, trainable_layers=3)
            self.backbone_material_a = resnet_fpn_backbone('resnet50', pretrained=True, trainable_layers=3)
            self.backbone_gray_b = resnet_fpn_backbone('resnet50', pretrained=True, trainable_layers=3)
            self.backbone_material_b = resnet_fpn_backbone('resnet50', pretrained=True, trainable_layers=3)
            temp_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)

        out_channels = self.backbone_gray_a.out_channels
        self.fusion_conv = nn.Conv2d(out_channels * 4, out_channels, kernel_size=1)
        self.rpn, self.roi_heads = temp_model.rpn, temp_model.roi_heads
        in_features = self.roi_heads.box_predictor.cls_score.in_features
        self.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
    def forward(self, gray_a, material_a, gray_b, material_b, targets=None):
        from torchvision.models.detection.image_list import ImageList
        image_tensors_gray_a = torch.stack(gray_a, 0)
        image_list_a = ImageList(image_tensors_gray_a, [img.shape[1:] for img in gray_a])
        features_gray_a = self.backbone_gray_a(image_tensors_gray_a)
        features_material_a = self.backbone_material_a(torch.stack(material_a, 0))
        features_gray_b = self.backbone_gray_b(torch.stack(gray_b, 0))
        features_material_b = self.backbone_material_b(torch.stack(material_b, 0))
        fused_features = {}
        for key in features_gray_a.keys():
            concatenated = torch.cat([features_gray_a[key], features_material_a[key], features_gray_b[key], features_material_b[key]], dim=1)
            fused_features[key] = self.fusion_conv(concatenated)
        proposals, proposal_losses = self.rpn(image_list_a, fused_features, targets)
        detections, detector_losses = self.roi_heads(fused_features, proposals, image_list_a.image_sizes, targets)
        losses = {}
        losses.update(proposal_losses); losses.update(detector_losses)
        return losses if self.training else detections

# --- 2. APP HELPER FUNCTIONS ---
def create_pseudo_color_map(gray_image):
    """Simulates dual-energy material coloring based on pixel intensity."""
    color_map = np.zeros((gray_image.shape[0], gray_image.shape[1], 3), dtype=np.uint8)
    orange, green, blue = [0, 165, 255], [0, 255, 0], [255, 0, 0] # BGR format for OpenCV
    color_map[gray_image < 85] = orange
    color_map[(gray_image >= 85) & (gray_image < 170)] = green
    color_map[gray_image >= 170] = blue
    return color_map

@st.cache_resource # This caches the model loading for faster re-runs
def load_model(model_path, num_classes):
    """Loads the trained model weights."""
    model = MultiModalFusionRCNN(num_classes=num_classes)
    try:
        # Load the weights onto the CPU. The app will run on CPU.
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        st.success("✅ Model loaded successfully!")
    except FileNotFoundError:
        st.error(f"Model file not found at '{model_path}'. Please make sure it's in the same folder as app.py.")
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None
    model.eval() # Set model to evaluation mode
    return model

# --- 3. MAIN APP UI AND LOGIC ---
st.set_page_config(layout="wide", page_title="Multi-Modal X-Ray Scanner")
st.title("🛡️ Multi-Modal X-Ray Security Scanner")

# Define class names from the dataset (Background is class 0, so it must be first)
CLASS_NAMES = ["background", "Gun", "Knife", "Wrench", "Pliers", "Scissors", "Hammer", "Screwdriver", "Drill", "Saw", "Lighter", "Battery", "Laptop"]
MODEL_PATH = "model_for_app.pth"

# Load the model
model = load_model(MODEL_PATH, num_classes=len(CLASS_NAMES))

with st.sidebar:
    st.header("⚙️ Scan Controls")
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.3, 0.05)
    st.info("Adjust the threshold to control the sensitivity of the detection.")

col1, col2 = st.columns(2)
with col1:
    uploaded_file_a = st.file_uploader("Upload View A (e.g., Top-Down)", type=["jpg", "png"], key="A")
with col2:
    uploaded_file_b = st.file_uploader("Upload View B (e.g., Side-View)", type=["jpg", "png"], key="B")

if uploaded_file_a and uploaded_file_b and model:
    image_a_pil = Image.open(uploaded_file_a).convert("L") # Load as grayscale
    image_b_pil = Image.open(uploaded_file_b).convert("L")

    col1.image(image_a_pil, caption="Uploaded View A", use_column_width=True)
    col2.image(image_b_pil, caption="Uploaded View B", use_column_width=True)

    if st.button("Scan Luggage"):
        with st.spinner('Scanning... This may take a moment.'):
            # Preprocess images
            image_size = (224, 224)
            transform_grayscale = transforms.Compose([transforms.ToTensor(), transforms.Resize(image_size), transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])
            transform_material = transforms.Compose([transforms.ToTensor(), transforms.Resize(image_size)])
            
            gray_a_np = np.array(image_a_pil)
            gray_b_np = np.array(image_b_pil)
            material_a_np = create_pseudo_color_map(gray_a_np)
            material_b_np = create_pseudo_color_map(gray_b_np)
            gray_a_3c = cv2.cvtColor(gray_a_np, cv2.COLOR_GRAY2RGB)
            gray_b_3c = cv2.cvtColor(gray_b_np, cv2.COLOR_GRAY2RGB)
            
            gray_a, material_a = transform_grayscale(gray_a_3c), transform_material(material_a_np)
            gray_b, material_b = transform_grayscale(gray_b_3c), transform_material(material_b_np)
            
            # Model Inference
            with torch.no_grad():
                prediction = model([gray_a], [material_a], [gray_b], [material_b])[0]
            
            # Display Results
            st.header("Scan Results")
            output_image = cv2.cvtColor(np.array(image_a_pil.resize(image_size)), cv2.COLOR_GRAY2RGB)
            items_found = False
            
            for box, label, score in zip(prediction['boxes'], prediction['labels'], prediction['scores']):
                if score > confidence_threshold:
                    items_found = True
                    box, class_name = box.numpy().astype(int), CLASS_NAMES[label.item()]
                    
                    # Draw the bounding box
                    cv2.rectangle(output_image, (box[0], box[1]), (box[2], box[3]), (255, 0, 0), 2)
                    # Draw the label and score
                    cv2.putText(output_image, f"{class_name}: {score:.2f}", (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
            
            if items_found:
                st.error(f"🚨 ALERT: {sum(prediction['scores'] > confidence_threshold)} Prohibited Item(s) Detected! 🚨")
            else:
                st.success(f"✅ Scan Complete: No items found above the {confidence_threshold} confidence threshold.")
            
            st.subheader("Detections on View A")
            st.image(output_image, use_column_width=True)
            
            st.subheader("Diagnostic Views")
            mat_col1, mat_col2 = st.columns(2)
            mat_col1.image(material_a_np, caption="Simulated Material Map (View A)", use_column_width=True)
            mat_col2.image(material_b_np, caption="Simulated Material Map (View B)", use_column_width=True)

elif not model:
    st.header("Model Not Loaded")
    st.write("Could not load the model. Please ensure the `.pth` file is present and the model class is defined correctly in `app.py`.")