# Cloudflare Tunnel Deployment Guide

## Prerequisites

- A Cloudflare account with `acprtech.com` domain
- A VPS with Docker and Docker Compose installed
- SSH access to the VPS

## Step 1: Create Cloudflare Tunnel

1. Go to [Cloudflare Zero Trust Dashboard](https://one.dash.cloudflare.com/)
2. Navigate to **Networks → Tunnels**
3. Click **Create a tunnel**
4. Name it: `cm-faceid-demo`
5. Copy the tunnel token (starts with `eyJ...`)

## Step 2: Configure DNS

In the tunnel configuration, add a public hostname:

| Field | Value |
|-------|-------|
| Subdomain | `demo` |
| Domain | `acprtech.com` |
| Type | HTTP |
| URL | `cm-faceid:7860` |

This automatically creates a CNAME record: `demo.acprtech.com → <tunnel-id>.cfargotunnel.com`

## Step 3: Deploy on VPS

```bash
# Clone or copy the project to VPS
scp -r cm-faceid-src/ user@your-vps:/opt/cm-faceid/

# SSH into VPS
ssh user@your-vps

# Set tunnel token
cd /opt/cm-faceid
echo "CLOUDFLARE_TUNNEL_TOKEN=eyJ..." > .env

# Build and start
docker-compose up -d --build

# Check logs
docker-compose logs -f
```

## Step 4: Verify

Visit https://demo.acprtech.com — should show the Gradio interface.

## Troubleshooting

**Tunnel not connecting:**
```bash
docker logs cm-faceid-tunnel
```

**App not starting:**
```bash
docker logs cm-faceid-demo
```

**Rebuild after code changes:**
```bash
docker-compose down
docker-compose up -d --build
```

## Architecture

```
Internet → Cloudflare Edge → Tunnel → Docker Network → cm-faceid:7860
                                         ↑
                              cloudflared container
```

All traffic is encrypted end-to-end. No ports need to be opened on the VPS firewall (Cloudflare Tunnel uses outbound connections only).

## Data Preparation

Before first deployment, prepare the LFW data:

```bash
# On a machine with GPU (or CPU, slower):
cd python_app
python precompute_lfw.py

# Copy generated files to data/:
cp lfw_all_features.npz ../data/
cp lfw_kmeans.pkl ../data/
```

If you don't have LFW data, the system will start with a random K-Means model and an empty database. Users can register faces through the web interface.
