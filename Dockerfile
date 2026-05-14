# Stage 1: Build Rust TFHE engine
FROM rust:1.82-slim AS rust-builder

WORKDIR /build
COPY rust_engine/ .

RUN apt-get update && apt-get install -y pkg-config libssl-dev && \
    cargo build --release && \
    strip target/release/cm-biovite-server

# Stage 2: Python runtime
FROM python:3.10-slim

RUN useradd -m -u 1000 user && \
    apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /home/user/app

COPY --from=rust-builder /build/target/release/cm-biovite-server .
RUN chmod +x cm-biovite-server

COPY python_app/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY python_app/ .
COPY data/*.npz data/*.pkl data/*.pth ./
COPY data/20180402-114759-vggface2.pt /home/user/.cache/torch/checkpoints/

RUN chown -R user:user /home/user

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:/home/user/app:$PATH

EXPOSE 7860

CMD ["python", "app.py"]
