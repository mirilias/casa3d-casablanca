#!/usr/bin/env bash
set -euo pipefail

# Prevent concurrent execution
exec 9>/run/pilot100m_startup.lock
flock -n 9 || exit 0

GCS_BASE="gs://casa3d-casablanca-3dgs-assets/pilot_100m_twin"
RUN_DIR="/opt/casa3d-work/casa3d-casablanca/runs/pilot_100m_twin"
SCR_DIR="/opt/casa3d-work/casa3d-casablanca/scripts"
LOG="${RUN_DIR}/pipeline_run.log"
mkdir -p "${RUN_DIR}" "${SCR_DIR}"

# Background log uploader (every 20s) so progress is visible in GCS without SSH
(
  while true; do
    sleep 20
    if [ -f "${LOG}" ]; then
      tail -n 120 "${LOG}" > /tmp/status_tail.txt 2>/dev/null || true
      gcloud storage cp /tmp/status_tail.txt "${GCS_BASE}/status_log.txt" --quiet >/dev/null 2>&1 || true
    fi
  done
) &
HB_PID=$!
trap 'kill ${HB_PID} >/dev/null 2>&1 || true; if [ -f "${LOG}" ]; then tail -n 120 "${LOG}" > /tmp/status_tail.txt 2>/dev/null || true; gcloud storage cp /tmp/status_tail.txt "${GCS_BASE}/status_log.txt" --quiet >/dev/null 2>&1 || true; fi' EXIT

exec >> "${LOG}" 2>&1
echo "=== BOOT STARTUP $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# Pull latest scripts from GCS (fast, zero SSH overhead)
gcloud storage cp "${GCS_BASE}/scripts/pilot100m_step1_sfm.py" "${SCR_DIR}/pilot100m_step1_sfm.py" --quiet
gcloud storage cp "${GCS_BASE}/scripts/pilot100m_step2_solid_mesh.py" "${SCR_DIR}/pilot100m_step2_solid_mesh.py" --quiet

# Ensure Step 2 solid-mesh Python stack is available to root (user pip installs live in /home/*/.local)
USER_SP=$(ls -d /home/*/.local/lib/python3.*/site-packages 2>/dev/null | paste -sd: - || true)
if [ -n "${USER_SP}" ]; then
  export PYTHONPATH="${USER_SP}${PYTHONPATH:+:${PYTHONPATH}}"
fi
python3 -c "import open3d, xatlas, pymeshlab, pygltflib, skimage; print('MESH_STACK_READY')" 2>/dev/null || {
  echo "Installing solid-mesh Python stack for root (--ignore-installed)..."
  pip install --break-system-packages --ignore-installed -q open3d xatlas pymeshlab pygltflib scikit-image
}

# Skip automatically if a DONE flag is explicitly set on disk and no re-run requested
if [ -f "${RUN_DIR}/.pilot_v3_all_done" ]; then
  echo "=== Already finished (.pilot_v3_all_done present); idling for manual inspection/rebake ==="
  exit 0
fi

HWORK="${RUN_DIR}/poses/hloc_work"
POSES="${RUN_DIR}/poses"
if [ ! -f "${POSES}/.step1c_db_ready.ok" ]; then
  # Clear old top-k=50 pair lists so top-k=20 runs cleanly; verify matches_lightglue.h5 integrity
  rm -f "${HWORK}/pairs_all.txt" "${HWORK}/pairs_retrieval.txt" "${POSES}/colmap.db"
  if [ -f "${HWORK}/matches_lightglue.h5" ]; then
    python3 -c "import h5py; f=h5py.File('${HWORK}/matches_lightglue.h5','r'); print('Resuming valid matches_lightglue.h5 keys:', len(f.keys())); f.close()" || {
      echo "matches_lightglue.h5 was interrupted mid-write; removing to rebuild cleanly."
      rm -f "${HWORK}/matches_lightglue.h5"
    }
  fi
fi

# Step 1 (resumes from .step1a/.step1b/.step1c checkpoints)
python3 -u "${SCR_DIR}/pilot100m_step1_sfm.py"
if [ -f "${POSES}/pilot_sfm_report.json" ]; then
  gcloud storage cp "${POSES}/pilot_sfm_report.json" "${GCS_BASE}/pilot_sfm_report.json" --quiet || true
fi

# Step 2 (resumes from da3_depths/, solid_tsdf_clean.ply, uv_cache/)
python3 -u "${SCR_DIR}/pilot100m_step2_solid_mesh.py"

# Upload all exports + verification renders + detected trees to GCS
gcloud storage cp -r "${RUN_DIR}/export" "${GCS_BASE}/" --quiet
gcloud storage cp "${RUN_DIR}/mesh_work/detected_trees_100m.json" "${GCS_BASE}/detected_trees_100m.json" --quiet

date -u +%Y-%m-%dT%H:%M:%SZ > "${RUN_DIR}/.pilot_v3_all_done"
gcloud storage cp "${RUN_DIR}/.pilot_v3_all_done" "${GCS_BASE}/DONE.txt" --quiet
echo "=== PIPELINE_ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
