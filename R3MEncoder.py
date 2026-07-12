import torch
import torchvision.transforms as T
from PIL import Image
from r3m import load_r3m


class R3MEncoder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_r3m("resnet50")
        self.model.eval()
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
        ])

    def encode_image(self, image):
        pil_image = Image.fromarray(image.numpy())
        tensor = self.transform(pil_image).unsqueeze(0)  # (1, 3, 224, 224) in [0, 1]
        tensor = tensor.to(self.device)
        with torch.no_grad():
            embedding = self.model(tensor * 255.0)  # R3M expects [0, 255]
        return embedding.squeeze(0).detach().cpu().numpy()  # (2048,) numpy array
