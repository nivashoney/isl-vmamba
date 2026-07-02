import torch
from PIL import Image
from torchvision import transforms
from model import ISLVMamba
from dataset import class_names

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ISLVMamba(num_classes=35, in_chans=3).to(DEVICE)
model.load_state_dict(torch.load("best_model.pth",
                                 map_location=DEVICE))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        confidence, predicted = probs.max(1)

    print(f"Predicted Sign: {class_names[predicted.item()]}")
    print(f"Confidence:     {confidence.item() * 100:.2f}%")


predict("train/Indian/A/1.jpg")