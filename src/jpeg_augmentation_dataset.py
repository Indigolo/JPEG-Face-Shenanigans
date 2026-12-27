import torch.utils.data
from torchvision import transforms
from PIL import Image
from io import BytesIO
import numpy as np

class JpegAugmentationDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.D = dataset
        self.comp_levels = [100, 90, 70, 50, 30]

        self.to_pil = transforms.ToPILImage()
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.D)

    def __getitem__(self, item):
        image, label = self.D[item]

        image = self.to_pil(image)

        idx = int(torch.randint(len(self.comp_levels), (1,)).item())
        quality = self.comp_levels[idx]

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=quality,
            optimize=True,
            progressive=True
        )

        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")

        image = self.transform(image)

        return image, label