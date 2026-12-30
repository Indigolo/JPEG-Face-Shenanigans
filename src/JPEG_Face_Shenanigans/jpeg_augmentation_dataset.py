import torch.utils.data
from torchvision import transforms
from torchvision.transforms.v2 import functional as jpg


class JpegAugmentationDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, comp_levels=None):
        if comp_levels is None:
            comp_levels = [-1, 100, 90, 70, 50, 30]
        self.D = dataset
        self.comp_levels = comp_levels

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.D)

    def __getitem__(self, item):
        image, label = self.D[item]

        image = (image * 255).round().to(torch.uint8)

        idx = int(torch.randint(len(self.comp_levels), (1,)).item())
        
        if idx != 0:
            quality = self.comp_levels[idx]
            image = jpg.jpeg(image, quality=quality)

        image = image.float().div_(255)

        image = self.normalize(image)

        return image, label
