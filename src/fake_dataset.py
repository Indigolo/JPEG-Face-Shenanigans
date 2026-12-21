import torch
import pickle
import sys
sys.path.insert(0, "external/stylegan2_ada_pytorch")
import matplotlib.pyplot
DATASET_LENGTH = 42


class FakeImageDataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        super().__init__()
        with open('external/stylegan2_ada_pytorch/ffhq.pkl', 'rb') as f:
            self.G = pickle.load(f)['G_ema'].cuda()  # torch.nn.Module

    def __len__(self):
        return DATASET_LENGTH

    def __getitem__(self, index):
        seed = index + 4267
        gen = torch.Generator('cuda').manual_seed(seed)
        z = torch.randn([1, self.G.z_dim], device='cuda', generator=gen)  # latent codes
        img = self.G(z, None)  # NCHW, float32, dynamic range [-1, +1]
        return img, "fake"

if __name__ == "__main__":
    d = FakeImageDataset()
    img = d[1]
    from PIL import Image

    out = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()
    image = Image.fromarray(out)
    matplotlib.pyplot.imshow(image.resize((256, 256)))