import torch
import pickle
import sys
sys.path.insert(0, "external/stylegan2_ada_pytorch")
import matplotlib.pyplot


class FakeImageDataset(torch.utils.data.Dataset):
    def __init__(self, len) -> None:
        super().__init__()
        self.length = len
        with open('external/stylegan2_ada_pytorch/ffhq.pkl', 'rb') as f:
            self.G = pickle.load(f)['G_ema'].cuda()  # torch.nn.Module

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        seed = index + 4267
        gen = torch.Generator('cuda').manual_seed(seed)
        z = torch.randn([1, self.G.z_dim], device='cuda', generator=gen)  # latent codes
        img = self.G(z, None)[0]  # NCHW, float32, dynamic range [-1, +1]
        return img, 0

if __name__ == "__main__":
    d = FakeImageDataset(len = 2)
    img = d[1][0]
    from PIL import Image

    out = (
        (img.permute(1, 2, 0) + 1) * 127.5
    ).clamp(0, 255).to(torch.uint8).cpu().numpy()
    
    image = Image.fromarray(out)
    matplotlib.pyplot.imshow(image.resize((256, 256)))