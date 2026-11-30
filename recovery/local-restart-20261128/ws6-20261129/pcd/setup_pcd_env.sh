#!/usr/bin/env bash
# Point-cloud build env for the hd2 chain, exactly as built on ws6 (RTX 3090, CUDA 12.4 driver) on 2026-11-29.
# One uv venv inside the Fast-FoundationStereo checkout serves stereo depth, RGB-D rows, gaze export and the hd2 builder.
# Full freeze: pcd-env.lock.txt (166 packages).
set -euo pipefail
ROOT=${ROOT:-/media/czhang883/PORTABLE_SSD/warp_extension_ws}
FS=$ROOT/third_party/Fast-FoundationStereo
export UV_CACHE_DIR=${UV_CACHE_DIR:-$ROOT/.uv-cache}

# 1. Fast-FoundationStereo (NVlabs, CVPR 2026) at the commit used here
[ -d "$FS" ] || git clone https://github.com/NVlabs/Fast-FoundationStereo "$FS"
git -C "$FS" checkout 476f4249561f7c79ca707326954f9255643412a6

# 2. Research checkpoints (NVIDIA research licence; the Nov Skynet pipeline used 23-36-37). gdown nests them in weights/weights/.
uvx gdown --folder "https://drive.google.com/drive/folders/1HuTt7UIp7gQsMiDvJwVuWmKpvFzIIMap" -O "$FS/weights/"
(cd "$FS" && sha256sum -c - <<'EOF'
af0658f289ec840b292645f8d5538978f06e8cabaa1fd31e84acc91af268e990  weights/weights/23-36-37/model_best_bp2_serialize.pth
d45afe99b176454d5aff416edf16c8da6a99579f8f374b927f37907442a7d6bc  weights/weights/23-36-37/cfg.yaml
EOF
)

# 3. The env. FastFS compiles with torch.compile, so it needs triton (3.2.0 pairs with torch 2.6.0) and setuptools (uv venvs
#    ship without it, and triton imports it). xformers / open3d / TensorRT are not needed for PyTorch inference.
uv venv --python 3.11 "$FS/.venv"
uv pip install --python "$FS/.venv/bin/python" torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$FS/.venv/bin/python" timm einops omegaconf scipy "numpy<2.3" scikit-image opencv-contrib-python \
    imageio pyyaml projectaria-tools==2.1.3 h5py pandas pyarrow mujoco==3.6.0 triton==3.2.0 setuptools
"$FS/.venv/bin/python" -c "import torch, triton, projectaria_tools, mujoco; print('torch', torch.__version__, torch.cuda.is_available(), '| triton', triton.__version__, '| mujoco', mujoco.__version__)"

# 4. aria_gen2_scripts as the builder imports it (src.export_frames_as_csv, src.utils.stereo_utils): branch rby_mobile_manip @ ca40147
#    (only 2 of its 60 Skynet commits were ever pushed; the depth driver is identical on main).
A2=${A2:-$ROOT/aria_gen2_scripts}
mkdir -p "$ROOT/third_party/aria_gen2_scripts_rby_mobile_manip"
git -C "$A2" archive ca40147 | tar -x -C "$ROOT/third_party/aria_gen2_scripts_rby_mobile_manip"
