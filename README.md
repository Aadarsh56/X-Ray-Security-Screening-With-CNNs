[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-brightgreen)](https://aadarsh56-x-ray-security-screening-with-cnns-app-ulbx7f.streamlit.app/) 
**Deployment:** Model hosted on **Hugging Face** · App deployed on **Streamlit Cloud**


# 🛡️ Multi-Modal X-Ray Threat Detection System

An **Applied Deep Learning project** that detects prohibited items in X-ray baggage scans using **dual-view geometry** and **multi-modal feature fusion**, deployed as an interactive **Streamlit application**.

This project is based on a research-driven approach and focuses on **occlusion-robust threat detection**, a major challenge in real-world airport and logistics security systems.

---

## 🔍 Problem Statement

Automated X-ray security screening is difficult due to:

* Heavy **object occlusion** in cluttered baggage
* Limited information from **single-view** X-ray scans
* Scarcity of public **dual-energy material datasets**

Traditional single-image detectors often fail to identify threats hidden behind other objects.

---

## 💡 Proposed Solution

This project implements a **Multi-Modal Fusion Faster R-CNN** that combines:

* **Dual-view geometry** (Top view + Side view)
* **Simulated material information** generated from grayscale intensity

Each X-ray scan is converted into **four input streams**:

1. View A – Grayscale
2. View A – Simulated Material Map
3. View B – Grayscale
4. View B – Simulated Material Map

These streams are processed by **four ResNet-50 backbones**, fused at the feature level, and passed to a Faster R-CNN detection head.

---

## 🧠 Model Architecture

* Backbone: ResNet-50 + FPN (4 parallel streams)
* Fusion: Feature concatenation + 1×1 convolution
* Detector: Faster R-CNN (RPN + RoI Heads)
* Framework: PyTorch + Torchvision

This early **feature-level fusion** allows the model to reason jointly about geometry and material properties.

---

## ⚙️ Key Features

* Multi-modal, multi-view object detection
* Occlusion-robust threat localization
* Interactive Streamlit web interface
* Adjustable confidence threshold
* CPU-compatible inference
---

## 🧪 Dataset

* **LDXray Dataset** (Large-scale Dual-view X-ray dataset)
* 12 classes of prohibited items
* Smoke-test training on a 5,000 image subset
<img width="1348" height="831" alt="image" src="https://github.com/user-attachments/assets/8b61a93b-885d-4d55-b192-460a1fd9befe" />
<img width="1396" height="831" alt="Screenshot 2026-01-24 145354" src="https://github.com/user-attachments/assets/a0063ec5-75c7-4088-a9ce-8e34652247ec" />


---

## 📊 Results (Smoke Test)

| Metric         | Score      |
| -------------- | ---------- |
| mAP@50         | **0.2072** |
| mAP@75         | 0.1053     |
| mAP (0.5:0.95) | 0.1126     |

Despite limited training (5 epochs, subset only), results demonstrate strong **proof-of-concept learning**.

---

## 🖥️ Web Application

A **Streamlit-based interface** allows users to:

* Upload dual-view X-ray images
* Run real-time threat detection
* Visualize bounding boxes
* Adjust detection sensitivity
* View simulated material maps
<img width="1919" height="946" alt="Screenshot 2026-01-24 145956" src="https://github.com/user-attachments/assets/e548109f-26bd-4bee-a895-8078a5a902f5" />
<img width="1919" height="856" alt="Screenshot 2026-01-24 150016" src="https://github.com/user-attachments/assets/eeb50a64-3bb0-4964-b591-0e6a1170c2ef" />
<img width="1919" height="869" alt="Screenshot 2026-01-24 150035" src="https://github.com/user-attachments/assets/47e3a3be-2512-4287-a429-e1802835a856" />
<img width="1919" height="861" alt="Screenshot 2026-01-24 150049" src="https://github.com/user-attachments/assets/ff731757-c8b6-47ef-9c3e-ef076bb45880" />
<img width="1918" height="857" alt="Screenshot 2026-01-24 150113" src="https://github.com/user-attachments/assets/d808d94c-03b4-47dc-a8fd-9d39297008e0" />
<img width="1919" height="871" alt="Screenshot 2026-01-24 150128" src="https://github.com/user-attachments/assets/e1e6c586-b684-4d10-82bf-432c14cb9447" />

---

## 📁 Project Structure

```
project/
│── app.py                  # Streamlit application
│── requirements.txt        # Dependencies
│── model_for_app.pth       # Trained model weights
│── best_smoke_test_model.pth
│── IMD_Research_paper.pdf  # Project research paper
│── .gitignore
│── README.md
```

---

## ▶️ How to Run

```bash
git clone <repository-url>
cd project
pip install -r requirements.txt
streamlit run app.py
```

---

## 🚀 Future Improvements

* Train on the **full LDXray dataset**
* Replace fusion layer with **cross-attention mechanisms**
* Add **Grad-CAM** for explainability
* Optimize inference speed

---

## 📄 Research Reference

This project is based on the paper:
**“Multi-Modal Fusion Network for Occlusion-Robust Threat Detection in Dual-View X-Ray Baggage Scans”**

---

## 👤 Author

**Aadarsh Vidyarthi**
  AI Engineer (in progress)

---

⭐ *Built to understand and engineer real-world AI systems — not just demos.*
