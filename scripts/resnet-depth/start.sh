#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p work/depth results/resnet-depth
test -s results/resnet-depth/manifest.json
if [[ ! -s work/depth/deadline ]]; then echo $(( $(date +%s) + 86400 )) >work/depth/deadline; fi
end=$(cat work/depth/deadline)
(( end > $(date +%s) )) || { echo 'The original deadline has passed.'; exit 1; }
name=sim-depth-$end
dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$dir"
cp work/depth/deadline results/resnet-depth/deadline.txt
cat >"$dir/$name.service" <<EOF
[Unit]
Description=One bounded ResNet depth experiment
ConditionPathExists=!$PWD/work/depth/finished
[Service]
WorkingDirectory=$PWD
Nice=10
ExecStart=/bin/bash -c 'exec work/venv/bin/python -u scripts/resnet-depth/supervise.py >>work/depth/run.log 2>&1'
ExecStopPost=/bin/bash -c 'if test -e work/depth/finished; then rm -f "$dir/default.target.wants/$name.service" "$dir/$name.service"; fi'
TimeoutStopSec=12
RuntimeMaxSec=86400
[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now "$name.service"
echo "$name"
