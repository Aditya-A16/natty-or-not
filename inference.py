import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

CHECKPOINT_PATH = "checkpoints/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["natty", "not_natty"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


@torch.no_grad()
def predict(model, image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)

    outputs = model(tensor)
    probs = torch.softmax(outputs, dim=1)[0]
    predicted = probs.argmax().item()

    return CLASSES[predicted], probs[predicted].item()


def main():
    if len(sys.argv) < 2:
        print("usage: python inference.py <image_path> [image_path2 ...]")
        sys.exit(1)

    model = load_model()

    for path in sys.argv[1:]:
        label, confidence = predict(model, path)
        print(f"{path}: {label} ({confidence:.1%})")


if __name__ == "__main__":
    main()
