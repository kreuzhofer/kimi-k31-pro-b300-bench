#!/usr/bin/env bash
# Stripe the local NVMe drives into one RAID0 XFS volume at /mnt/nvme and keep Docker's
# data-root on it. Idempotent, and safe to re-run after a stop/start that wipes local NVMe.
#   ssh USER@HOST 'sudo bash -s' < scripts/01-storage.sh
#
# SAFETY: only blank NVMe drives (no signatures, not mounted, not in an array) are used.
# Drives that carry anything are skipped and reported, never wiped.
set -euo pipefail

MNT=/mnt/nvme
MD=/dev/md0
OWNER=${SUDO_USER:?run with sudo from your normal user}

mountpoint -q "$MNT" && echo "$MNT already mounted" || {
  # Stale state from before a wipe: old fstab line / array definitions / docker data-root.
  systemctl stop docker docker.socket 2>/dev/null || true
  sed -i "\# $MNT #d" /etc/fstab
  if [ ! -e "$MD" ]; then
    DRIVES=()
    for d in $(lsblk -dn -o NAME,TYPE | awk '$2=="disk" && $1 ~ /^nvme/ {print "/dev/"$1}'); do
      if [ -n "$(wipefs -n "$d")" ] || lsblk -no MOUNTPOINT "$d" | grep -q . || mdadm --examine "$d" >/dev/null 2>&1; then
        echo "skipping $d (has signatures, is mounted or is an array member)"; continue
      fi
      DRIVES+=("$d")
    done
    [ "${#DRIVES[@]}" -ge 2 ] || { echo "need >=2 blank NVMe drives, found ${#DRIVES[@]}" >&2; exit 1; }
    echo "using: ${DRIVES[*]}"
    command -v mkfs.xfs >/dev/null || apt-get install -y xfsprogs
    mdadm --create "$MD" --level=0 --raid-devices=${#DRIVES[@]} --chunk=512 --run "${DRIVES[@]}"
    mkfs.xfs -f -L nvme-scratch "$MD"
  fi
  mkdir -p "$MNT"
  UUID=$(blkid -s UUID -o value "$MD")
  echo "UUID=$UUID $MNT xfs defaults,noatime,nofail 0 2" >> /etc/fstab
  mdadm --detail --scan > /etc/mdadm/mdadm.conf
  update-initramfs -u >/dev/null
  systemctl daemon-reload
  mount "$MNT"
}

mkdir -p "$MNT/hf" "$MNT/docker" "$MNT/models" "$MNT/logs"
chown "$OWNER":"$OWNER" "$MNT"
chown -R "$OWNER":"$OWNER" "$MNT/hf" "$MNT/models" "$MNT/logs"

# Docker data-root on NVMe (merge into existing daemon.json, keep the nvidia runtime config).
CFG=/etc/docker/daemon.json
[ -f "$CFG" ] || echo '{}' > "$CFG"
jq --arg r "$MNT/docker" '. + {"data-root": $r}' "$CFG" > "$CFG.new" && mv "$CFG.new" "$CFG"
systemctl restart docker
usermod -aG docker "$OWNER" || true

df -h "$MNT"; docker info 2>/dev/null | grep -E "Docker Root Dir"; cat /proc/mdstat
