# CM-FaceID Web Demo

Live demo: **https://demo.acprtech.com**

Docker-based deployment of the CM-FaceID privacy-preserving face identification system, served via Cloudflare Tunnel.

## Deploy

### Prerequisites
- Docker & Docker Compose
- A Cloudflare account with a domain
- A Cloudflare Tunnel token

### Steps

```bash
# 1. Clone
git clone https://github.com/acpk-hash/face-demo.git
cd face-demo

# 2. Set tunnel token
cp .env.example .env
# Edit .env and set CLOUDFLARE_TUNNEL_TOKEN=your-token

# 3. Add data files (optional, for pre-loaded database)
mkdir -p data
# Place lfw_all_features.npz, lfw_kmeans.pkl, face_decoder.pth in data/

# 4. Build and run
docker compose up -d --build

# 5. Check logs
docker compose logs -f
```

### Cloudflare Tunnel Setup

See [deploy/cloudflare-tunnel.md](deploy/cloudflare-tunnel.md) for detailed instructions.

## Architecture

```
Internet → Cloudflare Edge → Tunnel → Docker Network
                                         ├── cm-faceid (Gradio + Rust TFHE)
                                         └── cloudflared (tunnel connector)
```

## Features

- **Database Browser** — View enrolled identities with cluster assignments
- **Enrollment** — Upload face → encrypt with CM-GGSW → store
- **Identification** — Upload query → encrypted 1-to-N matching → show result with ciphertext

## Project Structure

```
face-demo/
├── Dockerfile            # Multi-stage (Rust build + Python runtime)
├── docker-compose.yml    # App + Cloudflare Tunnel
├── .env.example          # Tunnel token template
├── rust_engine/          # TFHE cryptographic engine
├── python_app/           # Gradio web interface
└── deploy/               # Deployment guides
```
