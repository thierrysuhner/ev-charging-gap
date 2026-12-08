# EV Charging Gap – app

FastAPI backend (`backend/`) and Next.js frontend (`frontend/`, static export served by the backend in production).

```bash
make install   # once, from the project folder
make dev       # backend http://localhost:8000 + frontend http://localhost:3000
```

Documentation:

- [docs/app.md](../docs/app.md): structure, configuration, where to change things, design, accessibility
- [docs/api.md](../docs/api.md): REST endpoints
- [docs/architecture.md](../docs/architecture.md): data contracts and how the app loads its data
- [docs/deployment.md](../docs/deployment.md): Docker image, CI/CD, Azure VM
