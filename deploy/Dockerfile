# Casa3D 2026 GPU Image — CUDA 12.8 + PyTorch 2.9.1 + COLMAP 4.2.1 CUDA (global_mapper)
# + gsplat v1.6+ (3DGUT/MCMC/PPISP) + Grounded-SAM2 + hloc + Depth-Anything-3 + isolated Difix3D+ venv + SPZ + SplatTransform
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
# Covers A100 (8.0), RTX 3090/A6000 (8.6), RTX 4090/L40S/L4 (8.9), H100 (9.0), RTX 5090 / RTX PRO 6000 Blackwell (12.0+PTX)
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0+PTX"
ENV MAX_JOBS=4
ENV HF_HOME=/cache/huggingface
ENV TORCH_HOME=/cache/torch

# 1. Core system deps, zlib/zstd (required by nianticlabs/spz), ffmpeg, and COLMAP 4.2.x CUDA build libraries (incl. OpenGL/GLEW + BLAS/LAPACK for FAISS)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget ca-certificates gnupg build-essential cmake ninja-build pkg-config \
    python3.12 python3.12-venv python3.12-dev python3-pip ffmpeg \
    zlib1g-dev libzstd-dev \
    libboost-program-options-dev libboost-graph-dev libboost-system-dev \
    libeigen3-dev libopenimageio-dev openimageio-tools libmetis-dev \
    libgoogle-glog-dev libsqlite3-dev libcgal-dev libceres-dev libsuitesparse-dev \
    libopenblas-dev liblapack-dev \
    libglew-dev libgl-dev libglx-dev libopengl-dev libglu1-mesa-dev libglm-dev \
    libcurl4-openssl-dev libssl-dev libgl1 libglib2.0-0 \
    && mkdir -p /usr/include/opencv4 /cache/huggingface /cache/torch \
    && rm -rf /var/lib/apt/lists/*

# 2. Node.js 22 LTS + PlayCanvas SplatTransform CLI (@playcanvas/splat-transform requires Node 22+)
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && \
    apt-get install -y --no-install-recommends nodejs && \
    npm install -g @playcanvas/splat-transform && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt

# 3. COLMAP 4.2.1 built with CUDA (includes merged GLOMAP as `colmap global_mapper` + GPU SIFT + Caspar GPU BA)
RUN git clone --depth 1 --branch 4.2.1 https://github.com/colmap/colmap.git /opt/colmap && \
    cmake -S /opt/colmap -B /opt/colmap/build -GNinja \
      -DCUDA_ENABLED=ON \
      -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120" \
      -DGUI_ENABLED=OFF \
      -DOPENGL_ENABLED=OFF \
      -DMVS_ENABLED=OFF \
      -DONNX_ENABLED=OFF \
      -DCMAKE_BUILD_TYPE=Release && \
    ninja -C /opt/colmap/build -j"${MAX_JOBS}" install && \
    rm -rf /opt/colmap/build && \
    colmap --help >/dev/null

# 4. PyTorch 2.9.1 + torchvision 0.24.1 (cu128 — pinned to match gsplat/examples/requirements.txt) + build prereqs
RUN pip3 install --break-system-packages --ignore-installed --upgrade pip setuptools wheel && \
    pip3 install --break-system-packages \
      torch==2.9.1 torchvision==0.24.1 \
      --index-url https://download.pytorch.org/whl/cu128 && \
    pip3 install --break-system-packages --ignore-installed \
      ninja "numpy>=2.0,<3.0" rich pyyaml requests packaging typing-extensions \
      "hatchling>=1.25" "hatch-vcs>=0.4" editables

# 5. nerfstudio-project/gsplat (main -> 3DGUT + MCMC + PPISP + fused-ssim + fused-bilagrid; requires glm git submodule!)
# Use --extra-index-url cu128 + --no-build-isolation so PyTorch cu128 is preserved and CUDA extensions compile cleanly.
RUN git clone --depth 1 --recursive https://github.com/nerfstudio-project/gsplat.git /opt/gsplat && \
    pip3 install --break-system-packages --no-build-isolation -e /opt/gsplat && \
    pip3 install --break-system-packages --no-build-isolation \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      -r /opt/gsplat/examples/requirements.txt

# 6. Video harvesting, Grounded-SAM2, hloc/LightGlue, Depth Anything 3, splatreg, and 3dgsconverter (GitHub — not on PyPI)
#    Explicitly include:
#    - pycolmap>=4.2.0,<5 (matches COLMAP 4.2.1 rigs/frames DB schema & hloc@main pycolmap.Database)
#    - hatchling + hatch-vcs + editables (required by Depth-Anything-3 pyproject.toml under --no-build-isolation)
#    - moviepy==1.0.3 + evo (imported at module top-level by depth_anything_3.api -> utils.export/pose_align)
#    - hydra-core + iopath (required by facebookresearch/sam2)
#    - geffnet (required by hugoycj/DSINE-hub calibrated surface normal estimation)
#    - yt-dlp[default] (bundles yt-dlp-ejs JS challenge solver for 2026 YouTube + Node 22)
RUN pip3 install --break-system-packages \
    "yt-dlp[default]" opencv-python-headless pillow pillow_heif numpy scipy requests plyfile \
    "pycolmap>=4.2.0,<5" "hatchling>=1.25" "hatch-vcs>=0.4" editables \
    "hydra-core>=1.3.2" "iopath>=0.1.10" "moviepy==1.0.3" evo geffnet \
    "transformers>=4.46.0" accelerate timm huggingface_hub \
    kornia einops omegaconf safetensors h5py addict trimesh gdown plotly splatreg \
    git+https://github.com/francescofugazzi/3dgsconverter.git && \
    SAM2_BUILD_CUDA=0 pip3 install --break-system-packages --no-build-isolation \
      git+https://github.com/facebookresearch/sam2.git && \
    pip3 install --break-system-packages --no-deps \
      git+https://github.com/cvg/LightGlue.git \
      git+https://github.com/cvg/Hierarchical-Localization.git && \
    git clone --depth 1 --recursive https://github.com/ByteDance-Seed/Depth-Anything-3.git /opt/Depth-Anything-3 && \
    pip3 install --break-system-packages --no-build-isolation --no-deps -e /opt/Depth-Anything-3

# 7. NVIDIA Difix3D+ in an isolated venv (/opt/difix_venv) so diffusers==0.25.1 / transformers==4.38.0
#    required by DifixPipeline never conflict with Grounded-SAM2's transformers>=4.46 in system Python.
RUN git clone --depth 1 https://github.com/nv-tlabs/Difix3D.git /opt/Difix3D && \
    python3.12 -m venv /opt/difix_venv && \
    /opt/difix_venv/bin/pip install --upgrade pip && \
    /opt/difix_venv/bin/pip install \
      torch==2.9.1 torchvision==0.24.1 \
      --index-url https://download.pytorch.org/whl/cu128 && \
    /opt/difix_venv/bin/pip install \
      diffusers==0.25.1 transformers==4.38.0 huggingface-hub==0.25.1 peft==0.9.0 \
      accelerate==0.27.2 "numpy<2" einops safetensors pillow tqdm imageio

# 7b. ByteDance SeedVR2 (ICLR 2026) standalone VAE-tiled CLI in isolated /opt/seedvr2_venv
#     (requires diffusers>=0.33.1 + peft>=0.17.0, isolated from /opt/difix_venv's diffusers==0.25.1).
RUN git clone --depth 1 https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git /opt/SeedVR2 && \
    python3.12 -m venv /opt/seedvr2_venv && \
    /opt/seedvr2_venv/bin/pip install --upgrade pip && \
    /opt/seedvr2_venv/bin/pip install \
      torch==2.9.1 torchvision==0.24.1 \
      --index-url https://download.pytorch.org/whl/cu128 && \
    /opt/seedvr2_venv/bin/pip install \
      "diffusers>=0.33.1" "peft>=0.17.0" "rotary_embedding_torch>=0.5.3" \
      "omegaconf>=2.3.0" safetensors einops gguf psutil tqdm numpy \
      opencv-python-headless pillow matplotlib huggingface_hub

# 8. Niantic SPZ CLI (exact CMake flag -DSPZ_BUILD_TOOLS=ON; system zlib1g-dev + libzstd-dev avoid FetchContent 404)
RUN git clone --depth 1 https://github.com/nianticlabs/spz.git /opt/spz && \
    cmake -S /opt/spz -B /opt/spz/build -DSPZ_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /opt/spz/build -j"${MAX_JOBS}" && \
    cmake --install /opt/spz/build && \
    command -v ply_to_spz

WORKDIR /workspace/casa3d-pipeline
COPY . /workspace/casa3d-pipeline
RUN pip3 install --break-system-packages --no-deps -e .

ENV GSPLAT_EXAMPLES=/opt/gsplat/examples
ENV GSPLAT_TRAINER=/opt/gsplat/examples/simple_trainer.py
ENV DIFIX_REPO=/opt/Difix3D
ENV DIFIX_PYTHON=/opt/difix_venv/bin/python
ENV SEEDVR2_REPO=/opt/SeedVR2
ENV SEEDVR2_PYTHON=/opt/seedvr2_venv/bin/python
ENV SEEDVR2_MODEL_DIR=/cache/huggingface/seedvr2

ENTRYPOINT ["casa3d"]
CMD ["zones"]
