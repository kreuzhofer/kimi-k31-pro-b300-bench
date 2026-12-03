#!/usr/bin/env bash
# Manage model weights between Hugging Face, local NVMe (fast, ephemeral) and the persistent
# optional persistent shared filesystem (durable; single-stream writes are slow, so copies run in parallel).
#   scripts/02-weights.sh mount     mount the virtiofs share 'data' at /mnt/shared (needs sudo)
#   scripts/02-weights.sh fetch     HF -> /mnt/nvme/models            
#   scripts/02-weights.sh backup    /mnt/nvme/models -> /mnt/shared/models (parallel, resumable)
#   scripts/02-weights.sh restore   /mnt/shared/models -> /mnt/nvme/models (after NVMe is wiped)
set -euo pipefail

NVME=/mnt/nvme/models; SHARED=/mnt/shared/models; TAG=${SHARED_TAG:-data}
REPOS=(moonshotai/Kimi-K3.1-Pro Inferact/Kimi-K3.1-Pro-DSpark)
HF=${HF:-$HOME/venv-hf/bin/hf}
JOBS=${JOBS:-16}

mount_share() {
  sudo mkdir -p /mnt/shared
  mountpoint -q /mnt/shared || sudo mount -t virtiofs "$TAG" /mnt/shared
  grep -q " /mnt/shared " /etc/fstab || echo "$TAG /mnt/shared virtiofs defaults,nofail 0 0" | sudo tee -a /etc/fstab >/dev/null
  sudo chown "$USER":"$USER" /mnt/shared
  df -h /mnt/shared
}

# Parallel copy: one rsync per file (a single stream to the share is slow). Resumable.
copy_tree() {  # src dst
  mkdir -p "$2"
  (cd "$1" && find . -type f -print0) | xargs -0 -P "$JOBS" -I{} \
    rsync -a --inplace --relative --partial "$1"/./{} "$2"/
}

case "${1:-}" in
  mount)   mount_share ;;
  fetch)
    mkdir -p "$NVME"
    for r in "${REPOS[@]}"; do
      HF_HOME=/mnt/nvme/hf HF_XET_HIGH_PERFORMANCE=1 "$HF" download "$r" --local-dir "$NVME/${r#*/}"
    done ;;
  backup)  mount_share >/dev/null; copy_tree "$NVME" "$SHARED" ;;
  restore) mount_share >/dev/null; copy_tree "$SHARED" "$NVME" ;;
  *) echo "usage: $0 mount|fetch|backup|restore" >&2; exit 2 ;;
esac
