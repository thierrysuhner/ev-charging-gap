# Deployment

The published app runs as one Docker container on an Azure VM behind Caddy (HTTPS with Let's Encrypt):
<https://ev-gap.tsuhner.com> (also <https://ev-gap.austriaeast.cloudapp.azure.com>). Every push to `main` builds and
deploys it automatically.

## The image

`Dockerfile`, two stages:

1. **Frontend:** `node:24-slim`, `npm ci`, `npm run build` → static export in `app/frontend/out` (the API is on the
   same origin, so `NEXT_PUBLIC_API_URL` is empty).
2. **Backend:** `python:3.12-slim` with `app/backend/requirements.txt`. Copies `app/backend/`, `scripts/` (business
   case and live model are imported at runtime), `docs/SOURCES.md` and `data/app/`, plus the static frontend. Runs
   `uvicorn` on port 8000 (or `$PORT`) as a non-root user.

The container reads only `data/app/` (17 MB, of which 11 MB is the live model), never raw data. Keep `data/app/` below
about 20 MB.

```bash
docker build -t ev-charging-gap .
docker run -p 8000:8000 ev-charging-gap      # http://localhost:8000
```

## CI/CD: `.github/workflows/deploy.yml`

In the public copy of the repository only the test job runs. The build and deploy jobs need the repository variable
`DEPLOY=true` and the repository secrets of the VM, which only the team's private repository has; the live app is
deployed from there.

On every push to `main` (or by hand: *Actions* → *Test, build and deploy* → *Run workflow*):

1. **test:** backend tests (Python 3.12, pandas 3), frontend typecheck and lint.
2. **build:** Docker image to the GitHub Container Registry, `ghcr.io/<owner>/ev-charging-network`, tagged with the
   first 12 characters of the commit and `latest`.
3. **deploy:** SSH to the VM, copy `deploy/docker-compose.yml` and `deploy/Caddyfile`, run `deploy/remote-deploy.sh`:
   note the image in `.env`, pull it, `docker compose up -d`, reload Caddy with the new Caddyfile, wait up to about
   two minutes until the container reports healthy (`/api/health`). Otherwise the job fails and prints the logs.

Deploys never run in parallel (`concurrency: deploy-production`). A newer push may cancel a queued one.

## One-time setup of the VM

1. **Azure:** VM → *Networking*: allow inbound TCP 80 and 443, and 22 for GitHub Actions (key-only SSH). Public IP →
   *Configuration* → DNS name label, e.g. `ev-gap` → `ev-gap.<region>.cloudapp.azure.com`.
2. **VM:** `scp deploy/setup-vm.sh <user>@<vm>:`, then on the VM `bash setup-vm.sh ev-gap.<region>.cloudapp.azure.com`
   (installs Docker, writes `~/ev-charging-gap/.env`). Log out and in once.
3. **Deploy key and secrets** (on your laptop):
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/ev-gap-deploy -N "" -C github-actions-deploy
   ssh-copy-id -i ~/.ssh/ev-gap-deploy.pub <user>@<vm>
   gh secret set VM_HOST --body "<vm ip or dns name>"
   gh secret set VM_USER --body "<user>"
   gh secret set VM_SSH_KEY < ~/.ssh/ev-gap-deploy
   ssh-keyscan <vm> | gh secret set VM_KNOWN_HOSTS     # optional, pins the host key
   ```
   Optional: `VM_PORT` (default 22). For an ARM VM: `gh variable set IMAGE_PLATFORMS --body linux/arm64`.
4. Push to `main`.

## Custom domain

Add the name to the site address in `deploy/Caddyfile` and create a DNS record `CNAME <name> →
ev-gap.<region>.cloudapp.azure.com` without a proxy, so Let's Encrypt can reach the VM. Every deploy copies the
Caddyfile and reloads Caddy, which fetches the certificate by itself.

## Operations

```bash
cd ~/ev-charging-gap && docker compose ps          # status
docker compose logs -f app                         # logs
```

**Roll back:** in `~/ev-charging-gap/.env` set `IMAGE=` to an older tag
(`ghcr.io/<owner>/ev-charging-network:<commit>`) and run `docker compose up -d`.

**Known issues:** a deploy can hang while pulling images, and the VM then stops responding. A restart of the VM in
the Azure portal fixes it, and the next deploys run through. A pull can also time out at ghcr.io (`failed to do
request`); that has nothing to do with the code, and the next push or a rerun of the job deploys normally.

## Updating the data

1. Rebuild locally (see [pipeline.md](pipeline.md)), then `python3 scripts/export_app_data.py`.
2. Check locally (`make serve` or `make check`).
3. Commit `data/app/` on a branch, open a pull request, merge into `main`: the workflow deploys it.

New business-case assumptions in `scripts/business_case.py` need no export. They apply with the next deploy.
