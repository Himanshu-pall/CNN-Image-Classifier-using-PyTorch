import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import CNN

# CIFAR-10 Classes
classes = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Load Model
model = CNN()

state_dict = torch.load("cnn_model.pth", map_location=torch.device("cpu"))

print(state_dict.keys())

model.load_state_dict(state_dict)

# Image Transform
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

# Streamlit UI
st.set_page_config(page_title="CNN Image Classifier", layout="wide")

st.title("🧠 CNN Image Classifier")
st.write("Upload an image and let the CNN model classify it into one of the CIFAR-10 classes.")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    with col2:
        st.success(f"Prediction: *{classes[predicted.item()]}*")
        st.info(f"Confidence: *{confidence.item()*100:.2f}%*")

        prob_df = pd.DataFrame({
            "Class": classes,
            "Probability": probabilities.squeeze().numpy()
        })

        st.bar_chart(prob_df.set_index("Class"))

st.markdown("---")
st.subheader("About the Model")

st.write("""
- Framework: *PyTorch*
- Dataset: *CIFAR-10*
- Architecture: *CNN*
- Classes: 10
- Image Size: 32 × 32
""")