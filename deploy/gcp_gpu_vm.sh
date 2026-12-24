#!/usr/bin/env bash
# Script de creation d'une VM GPU Google Cloud Compute Engine pour Casa3D
# Prerequis : projet GCP avec facturation activee + quota GPU dans la zone choisie.
# Usage :
#   bash deploy/gcp_gpu_vm.sh <GCP_PROJECT_ID> [l4|a100|h100] [zone_gcp]
set -euo pipefail

PROJECT_ID="${1:-}"
GPU_TIER="${2:-l4}"
GCP_ZONE="${3:-europe-west4-a}"
VM_NAME="casa3d-gpu-${GPU_TIER}"

if [ -z "$PROJECT_ID" ]; then
  echo "Usage: bash deploy/gcp_gpu_vm.sh <GCP_PROJECT_ID> [l4|a100|h100] [gcp_zone]"
  echo "Exemple: bash deploy/gcp_gpu_vm.sh mon-projet-gcp l4 europe-west4-a"
  exit 1
fi

case "$GPU_TIER" in
  l4)
    # NVIDIA L4 24GB VRAM — meilleur rapport qualite/prix sur Google Cloud (~0.70-0.95 USD/h, Spot encore moins cher)
    MACHINE_TYPE="g2-standard-8"
    ACCEL_FLAGS=""
    ;;
  a100)
    # NVIDIA A100 40GB VRAM — ideal pour boulevards > 600m ou multi-tuiles
    MACHINE_TYPE="a2-highgpu-1g"
    ACCEL_FLAGS=""
    ;;
  h100)
    # NVIDIA H100 80GB VRAM — vitesse maximale (~55 min pour 550m + 2 passes Difix3D+)
    MACHINE_TYPE="a3-highgpu-1g"
    ACCEL_FLAGS=""
    ;;
  *)
    echo "GPU_TIER inconnu: $GPU_TIER (valeurs: l4, a100, h100)"
    exit 1
    ;;
esac

echo ">>> Creation de la VM GPU '$VM_NAME' ($MACHINE_TYPE) dans $GCP_ZONE (projet: $PROJECT_ID)"
gcloud compute instances create "$VM_NAME" \
  --project="$PROJECT_ID" \
  --zone="$GCP_ZONE" \
  --machine-type="$MACHINE_TYPE" \
  --maintenance-policy=TERMINATE \
  --boot-disk-size=200GB \
  --boot-disk-type=pd-ssd \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --metadata="install-nvidia-driver=True" \
  $ACCEL_FLAGS

echo ""
echo ">>> Connexion SSH et lancement du pipeline Casablanca :"
echo "    gcloud compute ssh $VM_NAME --project=$PROJECT_ID --zone=$GCP_ZONE"
echo "    git clone https://github.com/mirilias/casa3d-casablanca.git && cd casa3d-casablanca"
echo "    bash deploy/cloud_bootstrap.sh twin_center_massira"
echo "    casa3d run --zone twin_center_massira --live"
echo ""
echo ">>> Pensez a arreter ou supprimer la VM apres export du .spz/.ply :"
echo "    gcloud compute instances delete $VM_NAME --project=$PROJECT_ID --zone=$GCP_ZONE"
