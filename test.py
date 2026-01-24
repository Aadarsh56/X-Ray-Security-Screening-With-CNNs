import torch

model_path = "model_for_app.pth"

state_dict = torch.load(model_path, map_location="cpu")
print("Model loaded successfully")
