"""Export the pretrained model, fixed balanced sample and PyTorch reference."""
import argparse
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--per-class", type=int, default=10)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
data, out = root / "work/data", root / "work/build"
sys.path.insert(0, str(data))
from resnet import resnet20

weights_file = data / "resnet20.th"
assert hashlib.sha256(weights_file.read_bytes()).hexdigest() == "12fca82f0bebc4135bf1f32f6e3710e61d5108578464b84fd6d7f5c1b04036c8"
torch.set_num_threads(1)
model = resnet20().eval()
params = torch.load(weights_file, map_location="cpu", weights_only=True)["state_dict"]
model.load_state_dict({k.removeprefix("module."): v for k, v in params.items()})

weights = []
def export_conv(conv, bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    weights.extend((conv.weight * scale[:, None, None, None],
                    bn.bias - bn.running_mean * scale))

with torch.no_grad():
    export_conv(model.conv1, model.bn1)
    for stage in (model.layer1, model.layer2, model.layer3):
        for block in stage:
            export_conv(block.conv1, block.bn1)
            export_conv(block.conv2, block.bn2)
    weights.extend((model.linear.weight, model.linear.bias))
    np.concatenate([w.numpy().ravel() for w in weights]).astype("<f4").tofile(out / "weights.bin")

table = pq.read_table(data / "test.parquet")
labels = np.array(table["label"])
rng = np.random.default_rng(2026)
indices = np.stack([rng.choice(np.flatnonzero(labels == c), args.per_class, replace=False)
                    for c in range(10)]).T.ravel()
images = []
for i in indices:
    raw = table["img"][int(i)].as_py()["bytes"]
    images.append(np.array(Image.open(io.BytesIO(raw)).convert("RGB")).transpose(2, 0, 1))
images = np.array(images, dtype=np.float32) / 255
mean = np.array([.485, .456, .406], dtype=np.float32).reshape(3, 1, 1)
std = np.array([.229, .224, .225], dtype=np.float32).reshape(3, 1, 1)
images = np.ascontiguousarray((images - mean) / std)
images.tofile(out / "images.bin")
with torch.no_grad():
    ref = model(torch.from_numpy(images)).numpy()
np.savez(out / "reference.npz", indices=indices, labels=labels[indices], logits=ref)
(out / "dataset.h").write_text(f"#define IMAGE_COUNT {len(images)}\n")
with (out / "blobs.S").open("w") as asm:
    for name in ("weights", "images"):
        asm.write(f'.section .rodata\n.balign 64\n.global {name}\n{name}:\n.incbin "work/build/{name}.bin"\n')
print(f"Prepared {len(images)} images. PyTorch accuracy {(ref.argmax(1)==labels[indices]).mean():.1%}")
