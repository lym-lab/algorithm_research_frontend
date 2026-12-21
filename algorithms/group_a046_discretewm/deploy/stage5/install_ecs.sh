#!/bin/sh
# Run on the authorized Ubuntu ECS after SSH host verification. Requires root/sudo.
set -eu
umask 022
test "$(id -u)" -eq 0 || { echo 'Run this script with sudo.' >&2; exit 1; }
test "$#" -eq 3 || { echo 'Usage: install_stage5_ecs.sh RELEASE_TAR SHA256 RELEASE_ID' >&2; exit 2; }
archive=$(realpath "$1")
expected=$2
release_id=$3
case "$release_id" in *[!0-9a-f]*|'') echo 'Invalid release ID' >&2; exit 2;; esac
test "${#expected}" -eq 64
printf '%s  %s\n' "$expected" "$archive" | sha256sum -c -
test ! -e "/opt/a046/releases/$release_id" || { echo 'Release already exists; inspect instead of replacing.' >&2; exit 2; }
. /etc/os-release
test "$ID" = ubuntu
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-venv git ffmpeg ca-certificates curl
if ! id a046 >/dev/null 2>&1; then
    useradd --system --user-group --home-dir /opt/a046 --shell /usr/sbin/nologin a046
fi
install -d -m 0755 /opt/a046/releases
release="/opt/a046/releases/$release_id"
mkdir "$release"
# The package is generated from reviewed tracked files plus dist and verified SHA256.
tar -xzf "$archive" -C "$release" --no-same-owner --no-same-permissions
test -f "$release/dist/index.html"
test -f "$release/algorithms/group_a046_discretewm/deploy/stage4/serve.py"
python3 -m venv "$release/.venv"
"$release/.venv/bin/python" -m pip install --only-binary=:all: -r "$release/algorithms/group_a046_discretewm/requirements.txt"
"$release/.venv/bin/python" -m pip check
chown -R root:root "$release"
cd "$release/algorithms/group_a046_discretewm"
runuser -u a046 -- "$release/.venv/bin/python" -m deploy.stage4.preflight --frontend "$release/dist"
# Unit and application are immutable to the service user. No external bind or firewall changes.
unit=/etc/systemd/system/a046-watermark.service
if [ -e "$unit" ]; then cp -p "$unit" "$release/previous-systemd.service"; fi
cat > "$unit" <<EOF
[Unit]
Description=A046 internal speech watermark demo
After=network.target
[Service]
Type=simple
User=a046
Group=a046
WorkingDirectory=$release/algorithms/group_a046_discretewm
Environment=OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ExecStart=$release/.venv/bin/python -m deploy.stage4.serve --frontend $release/dist --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=3
PrivateTmp=true
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now a046-watermark.service
systemctl restart a046-watermark.service
for i in $(seq 1 30); do
    if curl --fail --silent http://127.0.0.1:8000/readyz; then break; fi
    sleep 1
done
curl --fail --silent http://127.0.0.1:8000/healthz
runuser -u a046 -- "$release/.venv/bin/python" -m deploy.stage4.verify_http --base http://127.0.0.1:8000 --wav "$release/public/samples/group_a046_discretewm/input.wav"
systemctl is-enabled a046-watermark.service
systemctl is-active a046-watermark.service
ss -ltnp
"$release/.venv/bin/python" -m pip freeze > "$release/requirements-installed.txt"
