# Setup

Get stylegan2-ada-pytorch via the submodule:

```
git submodule update --init --recursive
```

create a venv and

```
pip install -r requirements.txt
```

download the StyleGAN2 checkpoint from

```
https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/celebahq-res256-mirror-paper256-kimg100000-ada-target0.5.pkl
```

and put it in external/stylegan2_ada_pytorch

# Real Images

Download the celebA dataset images and all .txt files and put them in ./data folder

```
https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg
```
