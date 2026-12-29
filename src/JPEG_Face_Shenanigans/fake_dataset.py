import torch
import pickle
import sys
from pathlib import Path

# sys.path.insert(0, "./external/stylegan2_ada_pytorch")
SG2_DIR = Path(__file__).resolve().parent / "external" / "stylegan2_ada_pytorch"
sys.path.insert(0, str(SG2_DIR))
from torchvision import transforms
import matplotlib.pyplot

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from torch_utils.ops import upfirdn2d, bias_act

# Mark the plugins as already initialized, so StyleGAN goes straight to the fallback
for op in (upfirdn2d, bias_act):
    op._inited = True
    op._plugin = None


class FakeImageDataset(torch.utils.data.Dataset):
    def __init__(self, len) -> None:
        super().__init__()
        self.length = len

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        with open(
                f"{SG2_DIR}/celebahq-res256-mirror-paper256-kimg100000-ada-target0.5.pkl",
                "rb",
        ) as f:
            self.G = pickle.load(f)["G_ema"].to(device)  # torch.nn.Module
            self.G.eval()

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        seed = index + 4267
        gen = torch.Generator(device).manual_seed(seed)
        z = torch.randn([1, self.G.z_dim], device=device, generator=gen)  # latent codes
        img = self.G(z, None)[0]  # NCHW, float32, dynamic range [-1, +1]

        # img = self.resize(img)
        img = (img + 1.0) / 2.0
        img = self.normalize(img)
        img = img.cpu()

        return img, 0


if __name__ == "__main__":
    d = FakeImageDataset(len=2)
    img = d[1][0]
    from PIL import Image

    out = (
        ((img.permute(1, 2, 0) + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
    )

    image = Image.fromarray(out)
    matplotlib.pyplot.imshow(image.resize((256, 256)))
    matplotlib.pyplot.show()
