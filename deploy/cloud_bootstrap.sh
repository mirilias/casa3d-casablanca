#!/usr/bin/env bash
# One-command Cloud GPU bootstrapper for GCP G4/A3/A2, RunPod, Vast.ai, and Lambda
# Verified 2026 stack: CUDA 12.8+ / PyTorch 2.9.1 / COLMAP 4.2.1 CUDA / gsplat v1.6+ / SAM2 / hloc / DA3 / Difix3D+ venv / SPZ
set -euo pipefail

ZONE="${1:-twin_center_massira}"
echo "=== Casa3D 2026 Cloud GPU Bootstrap (Zone: $ZONE) ==="

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERREUR: Aucun GPU NVIDIA detecte. Lancez ce script sur une instance GCP G4 (96GB) / L40S (48GB) / A100 / H100."
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
echo ">>> GPU detecte: $GPU_NAME (${GPU_MEM_MIB} MiB VRAM)"
df -h . | tail -n1 || true
free -h | head -n2 || true

if [ -d "/usr/local/cuda/bin" ]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  export PATH="/usr/local/cuda/bin:${PATH}"
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fi

GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ' || true)"
if [[ "$GPU_CC" =~ ^[0-9]+\.[0-9]+$ ]]; then
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$GPU_CC}"
  COLMAP_CUDA_ARCHS="${COLMAP_CUDA_ARCHS:-${GPU_CC//./}}"
else
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0;12.0+PTX}"
  COLMAP_CUDA_ARCHS="${COLMAP_CUDA_ARCHS:-80;86;89;90;120}"
fi
export CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-$COLMAP_CUDA_ARCHS}"

CPU_CORES="$(nproc 2>/dev/null || echo 4)"
MEM_GB="$(awk '/MemTotal:/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 16)"
if [ -z "${MAX_JOBS:-}" ]; then
  if [ "${MEM_GB:-16}" -ge 64 ]; then
    MAX_JOBS=$(( CPU_CORES < 16 ? CPU_CORES : 16 ))
  else
    MAX_JOBS=$(( CPU_CORES < 4 ? CPU_CORES : 4 ))
  fi
fi
export MAX_JOBS
echo ">>> Build config: TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST | COLMAP_CUDA_ARCHS=$COLMAP_CUDA_ARCHS | MAX_JOBS=$MAX_JOBS"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"
mkdir -p "$HF_HOME" "$TORCH_HOME"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

# 1. System packages: ffmpeg, zlib/zstd (for SPZ), build toolchain, COLMAP 4.2.x libs (incl. OpenGL/GLEW + BLAS/LAPACK for FAISS), Node 22 + splat-transform
if command -v apt-get >/dev/null 2>&1; then
  $SUDO apt-get update
  $SUDO apt-get install -y --no-install-recommends \
    git curl wget ca-certificates gnupg build-essential cmake ninja-build pkg-config \
    python3-venv python3-dev python3-pip ffmpeg zlib1g-dev libzstd-dev \
    libboost-program-options-dev libboost-graph-dev libboost-system-dev \
    libeigen3-dev libopenimageio-dev openimageio-tools libmetis-dev \
    libgoogle-glog-dev libsqlite3-dev libcgal-dev libceres-dev libsuitesparse-dev \
    libopenblas-dev liblapack-dev \
    libglew-dev libgl-dev libglx-dev libopengl-dev libglu1-mesa-dev libglm-dev \
    libcurl4-openssl-dev libssl-dev libgl1 libglib2.0-0
  $SUDO mkdir -p /usr/include/opencv4

  NODE_MAJOR="$(node -v 2>/dev/null | sed -E 's/^v([0-9]+).*/\1/' || echo 0)"
  if [ "${NODE_MAJOR:-0}" -lt 22 ]; then
    curl -fsSL https://deb.nodesource.com/setup_22.x | $SUDO bash -
    $SUDO apt-get install -y --no-install-recommends nodejs
  fi
  if ! command -v splat-transform >/dev/null 2>&1; then
    $SUDO npm install -g @playcanvas/splat-transform
  fi
fi

# 2. Build COLMAP 4.2.1 with CUDA (includes merged GLOMAP as `colmap global_mapper`) if absent or < 4.0
NEED_COLMAP=1
if command -v colmap >/dev/null 2>&1; then
  if colmap global_mapper --help >/dev/null 2>&1; then
    NEED_COLMAP=0
    echo ">>> COLMAP 4.x (global_mapper) deja installe."
  fi
fi
if [ "$NEED_COLMAP" -eq 1 ]; then
  echo ">>> Compilation COLMAP 4.2.1 CUDA (avec global_mapper / GLOMAP integre)..."
  $SUDO rm -rf /opt/colmap
  $SUDO git clone --depth 1 --branch 4.2.1 https://github.com/colmap/colmap.git /opt/colmap
  $SUDO cmake -S /opt/colmap -B /opt/colmap/build -GNinja \
    -DCUDA_ENABLED=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$COLMAP_CUDA_ARCHS" \
    -DGUI_ENABLED=OFF \
    -DOPENGL_ENABLED=OFF \
    -DMVS_ENABLED=OFF \
    -DONNX_ENABLED=OFF \
    -DCMAKE_BUILD_TYPE=Release
  $SUDO ninja -C /opt/colmap/build -j"$MAX_JOBS" install
  $SUDO rm -rf /opt/colmap/build
fi

# 3. PyTorch 2.9.1 + cu128 (aligned with gsplat/examples/requirements.txt) + build prereqs for --no-build-isolation
PIP_FLAGS=""
if pip3 install --help 2>&1 | grep -q -- "--break-system-packages"; then
  PIP_FLAGS="--break-system-packages"
fi

pip3 install $PIP_FLAGS --ignore-installed -U pip setuptools wheel
pip3 install $PIP_FLAGS torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip3 install $PIP_FLAGS --ignore-installed \
  ninja "numpy>=2.0,<3.0" rich pyyaml requests packaging typing-extensions \
  "hatchling>=1.25" "hatch-vcs>=0.4" editables

# 4. gsplat v1.6+ (main) + PPISP + fused-ssim + fused-bilagrid (requires glm git submodule!)
if [ ! -d "/opt/gsplat" ]; then
  $SUDO git clone --depth 1 --recursive https://github.com/nerfstudio-project/gsplat.git /opt/gsplat
  $SUDO chown -R "$(id -u):$(id -g)" /opt/gsplat
fi
git -C /opt/gsplat submodule update --init --recursive
if ! python3 -c "from gsplat import csrc" >/dev/null 2>&1; then
  pip3 install $PIP_FLAGS --no-build-isolation -e /opt/gsplat
else
  echo ">>> gsplat CUDA (csrc) deja compile et installe."
fi
if ! python3 -c "import fused_ssim, fused_bilagrid, ppisp, viser, nerfview" >/dev/null 2>&1; then
  pip3 install $PIP_FLAGS --no-build-isolation \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r /opt/gsplat/examples/requirements.txt
else
  echo ">>> gsplat examples (PPISP/fused-ssim/fused-bilagrid/viser) deja installes."
fi

# 5. Vision / Masking / Depth / SfM / Export Python stack (3dgsconverter installed from GitHub — not on PyPI!)
#    Includes pycolmap>=4.2.0 (COLMAP 4.2.1 rigs/frames schema & hloc@main), hatchling/hatch-vcs/editables + moviepy/evo (DA3),
#    geffnet (DSINE surface normals), hydra-core/iopath (SAM2), and yt-dlp[default] (2026 YouTube EJS solver with Node 22).
if ! python3 -c "import yt_dlp, pycolmap, geffnet, transformers, kornia, trimesh, splatreg" >/dev/null 2>&1; then
  pip3 install $PIP_FLAGS \
    "yt-dlp[default]" opencv-python-headless pillow pillow_heif numpy scipy requests plyfile \
    "pycolmap>=4.2.0,<5" "hatchling>=1.25" "hatch-vcs>=0.4" editables \
    "hydra-core>=1.3.2" "iopath>=0.1.10" "moviepy==1.0.3" evo geffnet \
    "transformers>=4.46.0" accelerate timm huggingface_hub \
    kornia einops omegaconf safetensors h5py addict trimesh gdown plotly splatreg \
    git+https://github.com/francescofugazzi/3dgsconverter.git
else
  echo ">>> Stack Python Vision/SfM/Export deja installe."
fi

if ! python3 -c "import sam2" >/dev/null 2>&1; then
  SAM2_BUILD_CUDA=0 pip3 install $PIP_FLAGS --no-build-isolation \
    git+https://github.com/facebookresearch/sam2.git
else
  echo ">>> SAM2 deja installe."
fi

if ! python3 -c "import lightglue, hloc" >/dev/null 2>&1; then
  pip3 install $PIP_FLAGS --no-deps \
    git+https://github.com/cvg/LightGlue.git \
    git+https://github.com/cvg/Hierarchical-Localization.git
else
  echo ">>> LightGlue + hloc deja installes."
fi

if [ ! -d "/opt/Depth-Anything-3" ]; then
  $SUDO git clone --depth 1 --recursive https://github.com/ByteDance-Seed/Depth-Anything-3.git /opt/Depth-Anything-3
  $SUDO chown -R "$(id -u):$(id -g)" /opt/Depth-Anything-3
fi
git -C /opt/Depth-Anything-3 submodule update --init --recursive
if ! python3 -c "import depth_anything_3" >/dev/null 2>&1; then
  pip3 install $PIP_FLAGS --no-build-isolation --no-deps -e /opt/Depth-Anything-3
else
  echo ">>> Depth-Anything-3 deja installe."
fi

# 6. Isolated /opt/difix_venv for NVIDIA Difix3D+ (prevents diffusers==0.25.1 / transformers==4.38.0 clash with SAM2)
if [ ! -d "/opt/Difix3D" ]; then
  $SUDO git clone --depth 1 https://github.com/nv-tlabs/Difix3D.git /opt/Difix3D
  $SUDO chown -R "$(id -u):$(id -g)" /opt/Difix3D
fi
if [ ! -x "/opt/difix_venv/bin/python" ]; then
  $SUDO python3 -m venv /opt/difix_venv
  $SUDO chown -R "$(id -u):$(id -g)" /opt/difix_venv
fi
if ! /opt/difix_venv/bin/python -c "import torch, diffusers, transformers, peft, accelerate" >/dev/null 2>&1; then
  /opt/difix_venv/bin/pip install -U pip
  /opt/difix_venv/bin/pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
  /opt/difix_venv/bin/pip install \
    diffusers==0.25.1 transformers==4.38.0 huggingface-hub==0.25.1 peft==0.9.0 \
    accelerate==0.27.2 "numpy<2" einops safetensors pillow tqdm imageio
else
  echo ">>> /opt/difix_venv deja pret."
fi

# 6b. Isolated /opt/seedvr2_venv for ByteDance SeedVR2 (ICLR 2026) standalone VAE-tiled CLI
if [ ! -d "/opt/SeedVR2" ]; then
  $SUDO git clone --depth 1 https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git /opt/SeedVR2
  $SUDO chown -R "$(id -u):$(id -g)" /opt/SeedVR2
fi
if [ ! -x "/opt/seedvr2_venv/bin/python" ]; then
  $SUDO python3 -m venv /opt/seedvr2_venv
  $SUDO chown -R "$(id -u):$(id -g)" /opt/seedvr2_venv
fi
if ! /opt/seedvr2_venv/bin/python -c "import torch, diffusers, peft, rotary_embedding_torch, omegaconf, gguf" >/dev/null 2>&1; then
  /opt/seedvr2_venv/bin/pip install -U pip
  /opt/seedvr2_venv/bin/pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
  /opt/seedvr2_venv/bin/pip install \
    "diffusers>=0.33.1" "peft>=0.17.0" "rotary_embedding_torch>=0.5.3" \
    "omegaconf>=2.3.0" safetensors einops gguf psutil tqdm numpy \
    opencv-python-headless pillow matplotlib huggingface_hub
else
  echo ">>> /opt/seedvr2_venv deja pret."
fi

# 7. Niantic SPZ CLI (exact CMake flag -DSPZ_BUILD_TOOLS=ON, no silent || true)
if ! command -v ply_to_spz >/dev/null 2>&1; then
  $SUDO rm -rf /opt/spz
  $SUDO git clone --depth 1 https://github.com/nianticlabs/spz.git /opt/spz
  $SUDO cmake -S /opt/spz -B /opt/spz/build -DSPZ_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
  $SUDO cmake --build /opt/spz/build -j"$MAX_JOBS"
  $SUDO cmake --install /opt/spz/build
  command -v ply_to_spz
fi

# 8. Install Casa3D package
pip3 install $PIP_FLAGS --no-build-isolation --no-deps -e .

export GSPLAT_EXAMPLES=/opt/gsplat/examples
export GSPLAT_TRAINER=/opt/gsplat/examples/simple_trainer.py
export DIFIX_REPO=/opt/Difix3D
export DIFIX_PYTHON=/opt/difix_venv/bin/python
export SEEDVR2_REPO=/opt/SeedVR2
export SEEDVR2_PYTHON=/opt/seedvr2_venv/bin/python
export SEEDVR2_MODEL_DIR="${SEEDVR2_MODEL_DIR:-$HF_HOME/seedvr2}"
mkdir -p "$SEEDVR2_MODEL_DIR"

# Auto-detect matching estimator GPU profile from live hardware
DETECTED_GPU="rtx4090"
if echo "$GPU_NAME" | grep -qiE "RTX PRO 6000|Blackwell"; then
  DETECTED_GPU="gcp_g4"
elif echo "$GPU_NAME" | grep -qi "H100"; then
  DETECTED_GPU="h100"
elif echo "$GPU_NAME" | grep -qi "A100"; then
  DETECTED_GPU="a100"
elif echo "$GPU_NAME" | grep -qi "L40"; then
  DETECTED_GPU="l40s"
elif echo "$GPU_NAME" | grep -qi "L4"; then
  DETECTED_GPU="gcp_l4"
fi

echo ">>> Estimation des ressources GPU pour $ZONE (profil detecte: $DETECTED_GPU) :"
casa3d estimate --zone "$ZONE" --gpu "$DETECTED_GPU"

echo ">>> Lancement complet en mode LIVE (Etapes 0 -> 3.5 SeedVR2 -> 6) :"
echo "    export GSPLAT_EXAMPLES=/opt/gsplat/examples DIFIX_REPO=/opt/Difix3D DIFIX_PYTHON=/opt/difix_venv/bin/python SEEDVR2_REPO=/opt/SeedVR2 SEEDVR2_PYTHON=/opt/seedvr2_venv/bin/python SEEDVR2_MODEL_DIR=$SEEDVR2_MODEL_DIR HF_HOME=$HF_HOME"
echo "    casa3d run --zone $ZONE --live                  # ULTRA (4K / 6.5M splats / SeedVR2-3B)"
echo "    casa3d run --zone $ZONE --quality max --live    # ONLINE-MAX (4K / 10M splats / 60k steps / SeedVR2-7B / 4x Fixer — 80-96GB GPU)"
