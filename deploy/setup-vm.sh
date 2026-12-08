#!/usr/bin/env bash
# One-time setup of the Azure Ubuntu VM. Run ON THE VM as the user GitHub will log in with:
#   bash setup-vm.sh <domain>        e.g.  bash setup-vm.sh ev-gap.switzerlandnorth.cloudapp.azure.com
#   bash setup-vm.sh :80             (test without a domain: plain HTTP on the IP)
set -euo pipefail
DOMAIN="${1:?usage: bash setup-vm.sh <domain>|:80}"

if ! command -v docker >/dev/null 2>&1; then
  echo "installing Docker ..."
  curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker

# Ubuntu firewall (inactive on Azure images by default); Azure's network security group is separate
if sudo ufw status 2>/dev/null | grep -q "Status: active"; then
  sudo ufw allow 80/tcp
  sudo ufw allow 443/tcp
  sudo ufw allow 443/udp
fi

mkdir -p ~/ev-charging-gap
touch ~/ev-charging-gap/.env
grep -v '^DOMAIN=' ~/ev-charging-gap/.env > ~/ev-charging-gap/.env.tmp || true
echo "DOMAIN=${DOMAIN}" >> ~/ev-charging-gap/.env.tmp
mv ~/ev-charging-gap/.env.tmp ~/ev-charging-gap/.env

echo
echo "Done. Log out and in again once (docker group), then push to main or start the workflow by hand."
echo "Architecture of this VM: $(uname -m)  (aarch64 = ARM: set the GitHub variable IMAGE_PLATFORMS=linux/arm64)"
