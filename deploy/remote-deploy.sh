#!/usr/bin/env bash
# Runs ON THE VM, started by the GitHub workflow:  ssh vm 'bash -s' -- <image> < deploy/remote-deploy.sh
# Expects: docker login to ghcr.io already done; docker-compose.yml + Caddyfile copied to ~/ev-charging-gap.
set -euo pipefail
IMAGE="${1:?image missing}"
cd ~/ev-charging-gap

# remember the image in .env, so 'docker compose' also works by hand and after a reboot
touch .env
grep -v '^IMAGE=' .env > .env.tmp || true
echo "IMAGE=${IMAGE}" >> .env.tmp
mv .env.tmp .env

docker compose pull --quiet
docker compose up -d --remove-orphans
# apply a changed Caddyfile (copied by the workflow) without restarting Caddy; if the new file is
# invalid, Caddy keeps the running config and the deploy only warns
if ! docker compose exec -T caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile; then
  echo "WARNING: Caddy did not accept the new Caddyfile and keeps the previous config" >&2
fi
docker logout ghcr.io >/dev/null 2>&1 || true

# wait until the new container reports healthy (max. ~2 min)
for _ in $(seq 1 24); do
  status=$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q app)" 2>/dev/null || echo starting)
  if [ "$status" = "healthy" ]; then
    echo "app is healthy: ${IMAGE}"
    docker image prune -f >/dev/null
    exit 0
  fi
  sleep 5
done
echo "app did not become healthy" >&2
docker compose logs --tail 80 app >&2
exit 1
