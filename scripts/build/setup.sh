#!/usr/bin/env bash
# Reproduce the Linux x86-64 build in a project-local directory (Ubuntu 22.04).
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p work/{build,tools,src,data}
fetch() {
  local url=$1 path=$2 digest=$3
  if [[ ! -e $path ]]; then
    curl --fail --location --retry 3 "$url" -o "$path.part"
    mv "$path.part" "$path"
  fi
  echo "$digest  $path" | sha256sum -c -
}
pkg() {
  local rel=$1 digest=$2 file="work/tools/${1##*/}"
  fetch "https://archive.ubuntu.com/ubuntu/pool/$rel" "$file" "$digest"
  dpkg-deb -x "$file" work/tools
}
pkg main/d/device-tree-compiler/device-tree-compiler_1.6.1-1_amd64.deb 57dfb282f956fed9e32b92849acbc00ed08feca868a5d21f95afaa75d254243b
pkg universe/b/binutils-riscv64-unknown-elf/binutils-riscv64-unknown-elf_2.35.1-0ubuntu1_amd64.deb e843ec1406f5ddfd19fb517c6328ec2ec71481949126986bd9d2502cfb347267
pkg universe/g/gcc-riscv64-unknown-elf/gcc-riscv64-unknown-elf_10.2.0-0ubuntu1_amd64.deb 3385ad3d2e8f9b076fe73a2559393ff34f14c51556ec2f3595f042d6e6e06bfb

if [[ ! -d work/src/spike ]]; then
  git clone --depth 1 --branch v1.1.0 https://github.com/riscv-software-src/riscv-isa-sim.git work/src/spike
fi
test "$(git -C work/src/spike rev-parse HEAD)" = 530af85d83781a3dae31a4ace84a573ec255fefa
if [[ ! -x work/build/spike-stock ]]; then
  # Always build the baseline from pristine upstream source in a separate worktree.
  if [[ ! -d work/src/stock ]]; then
    git -C work/src/spike worktree add --detach ../stock HEAD
  fi
  SPIKE_SOURCE="$PWD/work/src/stock" SPIKE_BUILD="$PWD/work/build/stock" scripts/build/build-spike.sh
  cp work/build/stock/spike work/build/spike-stock
fi
python3 scripts/build/patch_spike.py
scripts/build/build-spike.sh
cp work/build/spike/spike work/build/spike-approx

url=https://raw.githubusercontent.com/akamaster/pytorch_resnet_cifar10/d5489e8995e81e91ce6b1d69dcc98ad579b0b153
fetch "$url/resnet.py" work/data/resnet.py 1a63f7c761a0bb0323119d33a5e32d7bddb15c217c4a5f22da7c89a5d9fe8036
fetch "$url/pretrained_models/resnet20-12fca82f.th" work/data/resnet20.th 12fca82f0bebc4135bf1f32f6e3710e61d5108578464b84fd6d7f5c1b04036c8
fetch https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet work/data/test.parquet 841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de
if [[ ! -x work/venv/bin/python ]]; then python3 -m venv work/venv; fi
work/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu'
work/venv/bin/pip install 'numpy==1.24.3' 'pyarrow==11.0.0' 'Pillow==9.4.0' 'ml_dtypes==0.5.4' 'matplotlib==3.7.2'
work/venv/bin/python scripts/build/prepare_network.py
scripts/build/build-guest.sh dot
scripts/build/build-guest.sh dot-speed
scripts/build/build-guest.sh network
work/venv/bin/python tests/check_rounding.py
