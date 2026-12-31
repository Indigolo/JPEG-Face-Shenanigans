import torch
from diffusers import DDPMPipeline, DDIMScheduler

class FakeDiffImageDataset(torch.utils.data.Dataset):
    def __init__(self, len) -> None:
        super().__init__()     
        self.length = len

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model_id = "google/ddpm-celebahq-256"
        pipe = DDPMPipeline.from_pretrained(model_id)

        self.p = DDIMScheduler.from_config(
            pipe.scheduler.config
        )

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        generator = torch.Generator(
            device=self.device
        ).manual_seed(index + 4267)
        
        img = self.p(
            batch_size=1,
            generator=generator,
            num_inference_steps=100,
            output_type="pt"
        ).images[0]

        img = img.cpu()

        return img, 0