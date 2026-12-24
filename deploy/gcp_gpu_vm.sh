#!/usr/bin/env bash
# Script de creation d'une VM GPU Google Cloud Compute Engine pour Casa3D (Edition 2026)
# Prerequis : projet GCP avec facturation activee + quota GPU dans la zone choisie.
# Usage :
#   bash deploy/gcp_gpu_vm.sh <GCP_PROJECT_ID> [g4|a100-80gb|h100|a100|l4] [zone_gcp] [--spot|--flex]
set -euo pipefail

PROVISIONING_MODEL=""
FLEX_DURATION="${FLEX_DURATION:-6h}"
FLEX_WAIT="${FLEX_WAIT:-30m}"
POSITIONAL=()

for arg in "$@"; do
  case "$arg" in
    --spot)
      PROVISIONING_MODEL="SPOT"
      ;;
    --flex|--flex-start)
      PROVISIONING_MODEL="FLEX_START"
      ;;
    --flex-duration=*)
      FLEX_DURATION="${arg#*=}"
      ;;
    -h|--help)
      echo "Usage: bash deploy/gcp_gpu_vm.sh <GCP_PROJECT_ID> [g4|a100-80gb|h100|a100|l4] [gcp_zone] [--spot|--flex]"
      echo ""
      echo "Tiers GPU (defaut: g4 dans europe-west4-b — supporte G4, A2 Ultra/Std, A3 High, G2) :"
      echo "  g4         : g4-standard-48  (1x RTX PRO 6000 Blackwell 96GB + RT cores, 48 vCPU, 180GB RAM) [RECOMMANDE ULTRA]"
      echo "  a100-80gb  : a2-ultragpu-1g  (1x A100 80GB HBM2e, 12 vCPU, 170GB RAM) [ULTRA]"
      echo "  h100       : a3-highgpu-1g   (1x H100 80GB SXM, 26 vCPU, 234GB RAM — SPOT ou FLEX_START requis)"
      echo "  a100       : a2-highgpu-1g   (1x A100 40GB, 12 vCPU, 85GB RAM — serre en 4K ULTRA)"
      echo "  l4         : g2-standard-8   (1x L4 24GB, 8 vCPU, 32GB RAM — mode --quality standard 1080p uniquement)"
      echo ""
      echo "Options de facturation :"
      echo "  --spot                : Spot VM (-60% a -80%, arret propre STOP conservant le disque boot)"
      echo "  --flex                : Flex-start DWS (tarif reduit, --max-run-duration=${FLEX_DURATION}, --flex-duration=Xh)"
      exit 0
      ;;
    -*)
      echo "Option inconnue: $arg (utilisez --help)" >&2
      exit 1
      ;;
    *)
      POSITIONAL+=("$arg")
      ;;
  esac
done

PROJECT_ID="${POSITIONAL[0]:-}"
GPU_TIER="${POSITIONAL[1]:-g4}"
GCP_ZONE="${POSITIONAL[2]:-europe-west4-b}"
VM_NAME="casa3d-gpu-${GPU_TIER}"

if [ -z "$PROJECT_ID" ]; then
  echo "Usage: bash deploy/gcp_gpu_vm.sh <GCP_PROJECT_ID> [g4|a100-80gb|h100|a100|l4] [gcp_zone] [--spot|--flex]"
  echo "Exemple (ULTRA recommande): bash deploy/gcp_gpu_vm.sh mon-projet-gcp g4 europe-west4-b --flex"
  echo "Exemple (H100 Spot):        bash deploy/gcp_gpu_vm.sh mon-projet-gcp h100 europe-west4-b --spot"
  exit 1
fi

BOOT_DISK_TYPE="pd-ssd"
HAS_DEFAULT_LOCAL_SSD=0

case "$GPU_TIER" in
  g4)
    # NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB VRAM + 4th-gen RT cores (3DGRUT) — best GCP ULTRA choice
    # Note GCP : la serie G4 interdit les Persistent Disks (pd-ssd) -> hyperdisk-balanced obligatoire
    MACHINE_TYPE="g4-standard-48"
    BOOT_DISK_TYPE="hyperdisk-balanced"
    HAS_DEFAULT_LOCAL_SSD=1
    ;;
  a100-80gb)
    # NVIDIA A100 80GB VRAM — ideal pour ULTRA 4K / 6.5M splats (disponible dans europe-west4-b)
    MACHINE_TYPE="a2-ultragpu-1g"
    BOOT_DISK_TYPE="pd-ssd"
    HAS_DEFAULT_LOCAL_SSD=1
    ;;
  h100)
    # NVIDIA H100 80GB SXM — vitesse maximale sur gsplat
    # Note GCP : a3-highgpu-1g/-2g/-4g ne sont PAS disponibles en on-demand standard -> SPOT ou FLEX_START obligatoire
    MACHINE_TYPE="a3-highgpu-1g"
    BOOT_DISK_TYPE="pd-ssd"
    HAS_DEFAULT_LOCAL_SSD=1
    if [ -z "$PROVISIONING_MODEL" ]; then
      echo ">>> Info: a3-highgpu-1g exige SPOT ou FLEX_START sur GCP -> activation automatique de --provisioning-model=SPOT"
      PROVISIONING_MODEL="SPOT"
    fi
    ;;
  a100)
    # NVIDIA A100 40GB VRAM — utilisable en ULTRA avec --packed --sh_fp16 (marge VRAM serree)
    MACHINE_TYPE="a2-highgpu-1g"
    BOOT_DISK_TYPE="pd-ssd"
    ;;
  l4)
    # NVIDIA L4 24GB VRAM — uniquement pour le mode standard (1080p / <= 3.5M splats; OOM en 4K ULTRA!)
    MACHINE_TYPE="g2-standard-8"
    BOOT_DISK_TYPE="pd-ssd"
    echo ">>> Attention: NVIDIA L4 (24GB VRAM) est recommande pour --quality standard (1080p)."
    echo "    Pour le profil ULTRA (4K / 6.5M splats), utilisez 'g4', 'a100-80gb' ou 'h100'."
    ;;
  *)
    echo "GPU_TIER inconnu: $GPU_TIER (valeurs: g4, a100-80gb, h100, a100, l4)" >&2
    exit 1
    ;;
esac

PROV_FLAGS=()
if [ "$PROVISIONING_MODEL" = "SPOT" ]; then
  PROV_FLAGS+=(
    "--provisioning-model=SPOT"
    "--instance-termination-action=STOP"
  )
elif [ "$PROVISIONING_MODEL" = "FLEX_START" ]; then
  PROV_FLAGS+=(
    "--provisioning-model=FLEX_START"
    "--instance-termination-action=STOP"
    "--max-run-duration=${FLEX_DURATION}"
    "--request-valid-for-duration=${FLEX_WAIT}"
  )
  if [ "$HAS_DEFAULT_LOCAL_SSD" -eq 1 ]; then
    PROV_FLAGS+=("--discard-local-ssds-at-termination-timestamp=true")
  fi
fi

echo ">>> Creation de la VM GPU '$VM_NAME' ($MACHINE_TYPE, disque=${BOOT_DISK_TYPE}/700GB, mode=${PROVISIONING_MODEL:-STANDARD}) dans $GCP_ZONE (projet: $PROJECT_ID)"
gcloud compute instances create "$VM_NAME" \
  --project="$PROJECT_ID" \
  --zone="$GCP_ZONE" \
  --machine-type="$MACHINE_TYPE" \
  --maintenance-policy=TERMINATE \
  --boot-disk-size=700GB \
  --boot-disk-type="$BOOT_DISK_TYPE" \
  --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --scopes=storage-rw \
  "${PROV_FLAGS[@]}"

echo ""
echo ">>> Connexion SSH et lancement du pipeline Casablanca (v1.1.0 ONLINE-MAX) :"
echo "    gcloud compute ssh $VM_NAME --project=$PROJECT_ID --zone=$GCP_ZONE"
echo "    git clone https://github.com/mirilias/casa3d-casablanca.git && cd casa3d-casablanca"
echo "    bash deploy/cloud_bootstrap.sh twin_center_massira"
echo "    casa3d run --zone twin_center_massira --quality max --live"
echo ""
echo ">>> Sauvegarde GCS recommandee (avec --scopes=storage-rw) avant arret/suppression :"
echo "    gcloud storage cp -r runs/twin_center_massira/06_export gs://<VOTRE_BUCKET>/casa3d/"
echo "    gcloud compute instances delete $VM_NAME --project=$PROJECT_ID --zone=$GCP_ZONE"
