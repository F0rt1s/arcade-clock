#!/bin/bash
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo 'Run with sudo.' >&2; exit 1; }
SOURCE=$(cd "$(dirname "$0")/.." && pwd)
[ "$(uname -m)" = aarch64 ] || { echo 'Requires Raspberry Pi OS 64-bit.' >&2; exit 1; }
apt-get update
apt-get install -y python3-venv python3-dev build-essential cmake ninja-build git libjpeg-dev zlib1g-dev
install -d /opt/arcade-clock /var/lib/arcade-clock
python3 -m venv /opt/arcade-clock/venv
/opt/arcade-clock/venv/bin/pip install "$SOURCE"
/opt/arcade-clock/venv/bin/python "$SOURCE/install/prepare_pillow_headers.py" /opt/arcade-clock/pillow-headers
export CFLAGS="${CFLAGS:-} -I/opt/arcade-clock/pillow-headers"
/opt/arcade-clock/venv/bin/pip install 'git+https://github.com/hzeller/rpi-rgb-led-matrix.git@faa35bb36e7bccee78dd8b433216f172d4a1a2d2'
if [ ! -e /var/lib/arcade-clock/config.toml ]; then
    install -m 644 "$SOURCE/config.toml" /var/lib/arcade-clock/config.toml
fi
install -m 644 "$SOURCE/install/arcade-clock.service" /etc/systemd/system/arcade-clock.service
python3 "$SOURCE/install/configure_hardware.py" /boot/firmware/config.txt
systemctl daemon-reload
systemctl enable arcade-clock
echo 'Installed. Onboard audio is disabled for matrix PWM. Verify Bonnet PWM/E-line wiring and board slowdown, then reboot with sudo reboot.'
