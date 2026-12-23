import torch.utils.data
from torchvision import transforms
from PIL import Image
from io import BytesIO

class JpegAugmentationDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, comp_level):
        self.D = dataset
        self.comp = comp_level

        self.to_pil = transforms.ToPILImage()
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.D)

    def __getitem__(self, item):
        image, label = self.D[item]
        image = self.to_pil(image)

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=self.comp,
            optimize=True,
            progressive=True
        )

        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")

        image = self.transform(image)

        return image, label