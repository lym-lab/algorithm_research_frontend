#!/bin/sh
# Install the separately verified candidate and checkpoint into the isolated neural service.
set -eu
umask 022
test "$(id -u)" -eq 0
test "$#" -eq 4 || { echo "Usage: $0 RELEASE_TAR SHA256 RELEASE_ID STAGE2_PT" >&2; exit 2; }
archive=$(realpath "$1")
digest=$2
release_id=$3
checkpoint=$(realpath "$4")
case "$release_id" in *[!0-9a-f]*|'') exit 2;; esac
test "${#digest}" -eq 64
test "${#release_id}" -eq 40
weight_sha=df42f51be7ccbcb67aa6ea80b9ae86dae6d609f399e54bf34d9adee0649e6129
revision=3acd44666656dcbb31a2a67f042bea5dbe8c8d29
printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
printf '%s  %s\n' "$weight_sha" "$checkpoint" | sha256sum -c -
systemctl is-active a046-watermark
base=/opt/a046/neural
python="$base/.venv/bin/python"
test -x "$python"
release="$base/releases/$release_id"
test ! -e "$release"
install -d -m 0755 "$base/releases" "$base/weights"
mkdir "$release"
tar -xf "$archive" -C "$release" --no-same-owner --no-same-permissions
test -f "$release/dist-neural/index.html"
test -f "$release/discretewm_lite/api.py"
weight="$base/weights/$weight_sha.pt"
if [ ! -f "$weight" ]; then install -o root -g a046 -m 0640 "$checkpoint" "$weight"; fi
printf '%s  %s\n' "$weight_sha" "$weight" | sha256sum -c -
app="$release/algorithms/group_a046_discretewm"
cd "$app"
runuser -u a046 -- env PYTHONPATH="$release:$app" TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "$python" -c 'import sys,torch; from discretewm_lite.checkpoint import load_checkpoint; assert torch.version.cuda is None; model,meta=load_checkpoint(sys.argv[1],"cpu"); assert meta["stage"]==2 and meta["step"]==5000 and meta["manipulator_trained"] is True; print(torch.__version__,model.config.sample_rate,{k:meta[k] for k in ("stage","step","manipulator_trained")})' "$weight"
unit=/etc/systemd/system/a046-neural.service
test ! -e "$unit"
cat > "$unit" <<EOF
[Unit]
Description=A046 isolated CPU Stage2 neural demo
After=network.target
[Service]
Type=simple
User=a046
Group=a046
WorkingDirectory=$app
Environment=PYTHONPATH=$release:$app
Environment=A046_CHECKPOINT_PATH=$weight
Environment=A046_CHECKPOINT_SHA256=$weight_sha
Environment=A046_MODEL_REVISION=$revision
Environment=DISCRETEWM_DEVICE=cpu TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 PYTHONDONTWRITEBYTECODE=1
Environment=OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 A046_MAX_WORKERS=1 A046_MODEL_MAX_SECONDS=4
ExecStart=$python -m deploy.stage4.serve --frontend $release/dist-neural --host 127.0.0.1 --port 8001
Restart=on-failure
RestartSec=3
CPUQuota=150%
MemoryHigh=1200M
MemoryMax=1600M
TasksMax=64
PrivateTmp=true
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now a046-neural.service
for i in $(seq 1 30); do
    if curl --fail --silent http://127.0.0.1:8001/readyz; then break; fi
    sleep 1
done
curl -fsS http://127.0.0.1:8001/healthz
systemctl is-active a046-neural a046-watermark
systemctl is-enabled a046-neural
ss -ltnp
