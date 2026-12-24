# Casa3D 2026 GPU Image — CUDA 12.8 + PyTorch 2.7 + gsplat 3DGUT + GLOMAP + Grounded-SAM2 + Difix3D+ + SPZ
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9;9.0"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget build-essential cmake ninja-build pkg-config \
    python3.12 python3.12-venv python3-pip ffmpeg \
    colmap libgl1 libglib2.0-0 libceres-dev libeigen3-dev libboost-all-dev \
    nodejs npm \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt

# 1. PyTorch 2.7+ (CUDA 12.8)
RUN pip3 install --break-system-packages --upgrade pip && \
    pip3 install --break-system-packages torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. nerfstudio-project/gsplat (main -> 3DGUT + MCMC + PPISP)
RUN git clone --depth 1 https://github.com/nerfstudio-project/gsplat.git /opt/gsplat && \
    pip3 install --break-system-packages --no-build-isolation -e /opt/gsplat && \
    pip3 install --break-system-packages -r /opt/gsplat/examples/requirements.txt

# 3. Video harvesting, masking (Grounded-SAM2 / Transformers), and compression tools
RUN pip3 install --break-system-packages \
    yt-dlp opencv-python-headless pillow numpy scipy requests plyfile \
    transformers diffusers accelerate timm huggingface_hub \
    git+https://github.com/facebookresearch/sam2.git \
    splatreg 3dgsconverter

# 4. NVIDIA Difix3D+ (Single-step diffusion 3DGS artifact cleaner)
RUN git clone --depth 1 https://github.com/nv-tlabs/Difix3D.git /opt/Difix3D

# 5. Niantic SPZ CLI (90% Gaussian Splatting compression)
RUN git clone --depth 1 https://github.com/nianticlabs/spz.git /opt/spz && \
    cmake -S /opt/spz -B /opt/spz/build -DBUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /opt/spz/build -j"$(nproc)" && \
    cp /opt/spz/build/ply_to_spz /usr/local/bin/ 2>/dev/null || true

WORKDIR /workspace/casa3d-pipeline
COPY . /workspace/casa3d-pipeline
RUN pip3 install --break-system-packages -e .

ENV GSPLAT_TRAINER=/opt/gsplat/examples/simple_trainer.py
ENV DIFIX_REPO=/opt/Difix3D

ENTRYPOINT ["casa3d"]
CMD ["zones"]
