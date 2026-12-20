"""
Download the original ImageNet-trained VGG16 weights and convert them to a
torchvision VGG16 state_dict.

Why this script exists
----------------------
`models.vgg16(weights=...)` downloads weights from download.pytorch.org. That server was not reachable from the environment used
for this project, so the same architecture is initialised from the original
VGG16 ImageNet weights (Simonyan & Zisserman, 2015) as distributed with Keras
Applications on GitHub. The file is converted once to PyTorch layout:

* conv kernels  (kh, kw, in, out)  ->  (out, in, kh, kw)
* first conv    BGR input channels  ->  RGB (channel axis reversed)
* fc1           Keras flattens (7, 7, 512) channels-last; torchvision flattens
                (512, 7, 7) channels-first, so the 25088 input rows are reordered
* dense layers  (in, out)  ->  (out, in)

These weights expect "caffe" preprocessing: RGB pixel values in 0-255 minus the
ImageNet channel means, without division by a standard deviation. In
torchvision terms that is
    Normalize(mean=[123.68, 116.779, 103.939] / 255, std=[1/255] * 3)
applied after ToTensor(). See IMAGENET_MEAN / IMAGENET_STD below.

Usage:  python 03_get_vgg16_weights.py      -> weights/vgg16_imagenet_converted.pth
"""
import os
import sys
import urllib.request

import h5py
import numpy as np
import torch
import torchvision.models as models

URL = ("https://github.com/fchollet/deep-learning-models/releases/download/"
       "v0.1/vgg16_weights_tf_dim_ordering_tf_kernels.h5")
H5 = "weights/vgg16_weights_tf_dim_ordering_tf_kernels.h5"
OUT = "weights/vgg16_imagenet_converted.pth"
H5_MD5 = "64373286793e3c8b2b4e3219cbf3544b"

# Preprocessing that matches these weights (used by every other script)
IMAGENET_MEAN = [123.68 / 255, 116.779 / 255, 103.939 / 255]
IMAGENET_STD = [1 / 255, 1 / 255, 1 / 255]

CONV_NAMES = ["block1_conv1", "block1_conv2", "block2_conv1", "block2_conv2",
              "block3_conv1", "block3_conv2", "block3_conv3",
              "block4_conv1", "block4_conv2", "block4_conv3",
              "block5_conv1", "block5_conv2", "block5_conv3"]
CONV_IDX = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28]   # positions in vgg16.features


def md5(path, chunk=1 << 20):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def convert():
    os.makedirs("weights", exist_ok=True)
    if not os.path.exists(H5):
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, H5)
    assert md5(H5) == H5_MD5, "unexpected checksum for the downloaded weight file"

    model = models.vgg16(weights=None)
    sd = model.state_dict()
    f = h5py.File(H5, "r")

    def wb(layer):
        g = f[layer]
        names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs["weight_names"]]
        return np.array(g[names[0]]), np.array(g[names[1]])

    for name, idx in zip(CONV_NAMES, CONV_IDX):
        w, b = wb(name)
        w = np.transpose(w, (3, 2, 0, 1))          # -> (out, in, kh, kw)
        if idx == 0:
            w = w[:, ::-1, :, :]                     # BGR -> RGB input channels
        sd[f"features.{idx}.weight"] = torch.from_numpy(np.ascontiguousarray(w))
        sd[f"features.{idx}.bias"] = torch.from_numpy(b)

    w, b = wb("fc1")                                 # (25088, 4096), rows in (7,7,512) order
    w = w.reshape(7, 7, 512, 4096).transpose(2, 0, 1, 3).reshape(25088, 4096)
    sd["classifier.0.weight"] = torch.from_numpy(np.ascontiguousarray(w.T))
    sd["classifier.0.bias"] = torch.from_numpy(b)
    w, b = wb("fc2")
    sd["classifier.3.weight"] = torch.from_numpy(np.ascontiguousarray(w.T))
    sd["classifier.3.bias"] = torch.from_numpy(b)
    w, b = wb("predictions")
    sd["classifier.6.weight"] = torch.from_numpy(np.ascontiguousarray(w.T))
    sd["classifier.6.bias"] = torch.from_numpy(b)

    model.load_state_dict(sd)
    torch.save(model.state_dict(), OUT)
    print("Saved", OUT)
    return model


def sanity_check(model):
    """Classify two standard photos; a correct conversion gives sensible ImageNet labels."""
    from skimage import data
    import torchvision.transforms as T
    from PIL import Image
    cats = models.VGG16_Weights.IMAGENET1K_V1.meta["categories"]
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    model.eval()
    for name, arr in [("chelsea (a cat)", data.chelsea()), ("coffee (a cup)", data.coffee())]:
        x = tf(Image.fromarray(arr)).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0]
        top = p.topk(3)
        print(f"{name}: " + ", ".join(f"{cats[i]} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))


if __name__ == "__main__":
    m = convert()
    if "--no-check" not in sys.argv:
        sanity_check(m)
