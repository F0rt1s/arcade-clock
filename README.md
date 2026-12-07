# Arcade Clock

Raspberry Pi runtime for a 64 x 64 RGB LED matrix clock. Ten automatic arcade
faces tell the time through their scores; Weather Landscape adds eleven scenes.
This repository contains the Pi software only. OS images belong in Releases.

## Hardware and status

Waveshare 64 x 64 P2.5 panel, Adafruit RGB Matrix Bonnet 3211, 40-pin Pi.
The software uses `adafruit-hat-pwm`: follow the Bonnet's E-line and GPIO 4/18
PWM modification instructions. Pi 4 enclosure fit is tested. Zero 2 W needs a
different mounting adapter; Pi 5 cooling/power and both alternative boards'
complete runtime installations still require physical validation.

## Install on Raspberry Pi OS Lite 64-bit

From this directory: `sudo bash install/install.sh`. The installer disables onboard
audio because it conflicts with matrix PWM. Inspect hardware wiring, power and
`/var/lib/arcade-clock/config.toml`, then reboot with `sudo reboot`.
GPIO slowdown 6 is an initial Pi 4 value, not universal. Keep arcade FPS at 30.

Open `http://<Pi-IP-address>:8080` on your home network. Save settings to change
faces, brightness, rotation, timezone and night hours. The interface has no login;
do not expose port 8080 to the internet. Saved settings are in
`/var/lib/arcade-clock/web-settings.json` and override corresponding TOML options.

`sudo systemctl status arcade-clock` reports service state.
`sudo journalctl -u arcade-clock -b` shows diagnostics.
`sudo systemctl stop arcade-clock` stops the display.

For updates, stop the service, back up `/var/lib/arcade-clock`, install the new
source with the installer, then restart. Installing preserves existing settings.
Back up the SD card before OS updates. Never unplug power during a write/update.

## Licence

The project's own software is GPL-3.0-or-later; see LICENSE. Bundled third-party
components retain their licences; see THIRD-PARTY-NOTICES.md. This software
licence does not license the separately distributed enclosure files.
