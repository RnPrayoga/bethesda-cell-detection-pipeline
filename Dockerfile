FROM ghcr.io/prefix-dev/pixi:latest

WORKDIR /app

# Salin manifest & lockfile dulu agar build cache Docker efisien
COPY pixi.toml pixi.lock ./
RUN pixi install --locked

# Salin seluruh kode sumber & metadata proyek
COPY . .

# Jalankan reproduksi penuh saat container dieksekusi
CMD ["pixi", "run", "reproduce"]
