#!/usr/bin/env bash
# One foreground supervisor, suitable for a transient systemd user service.
set -eu
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1
mkdir -p work/k1000
exec 9>work/k1000/background.lock
flock -n 9 || exit 1
power_ok() {
    local b a
    for b in /sys/class/power_supply/*; do
        [[ -r $b/status && -r $b/capacity ]] || continue
        if [[ $(cat "$b/status") == Discharging ]] && (( $(cat "$b/capacity") <= 35 )); then
            return 1
        fi
    done
    return 0
}
while ! power_ok; do
    echo "$(date) Waiting for AC power before resuming"
    sleep 30
done
setsid work/venv/bin/python -u scripts/resnet-1000/run_spike.py --workers 4 >>work/k1000/guest.log 2>&1 &
guest=$!
setsid work/venv/bin/python -u scripts/resnet-1000/run_host.py --workers 2 >>work/k1000/host.log 2>&1 &
host=$!
signal_jobs() {
    for pid in "$guest" "$host"; do
        if kill -0 "$pid" 2>/dev/null; then kill -s "$1" -- "-$pid" 2>/dev/null || true; fi
    done
}
trap 'signal_jobs CONT; signal_jobs TERM; exit 143' INT TERM
paused=0
while kill -0 "$guest" 2>/dev/null || kill -0 "$host" 2>/dev/null; do
    if power_ok; then
        if ((paused)); then signal_jobs CONT; paused=0; echo "$(date) Resumed"; fi
        work/venv/bin/python scripts/resnet-1000/report.py || echo 'Report failed, inspect log'
    elif ((!paused)); then
        signal_jobs STOP
        paused=1
        echo "$(date) Waiting for AC power"
    fi
    sleep 60
done
status=0
wait "$guest" || status=1
wait "$host" || status=1
work/venv/bin/python scripts/resnet-1000/report.py
make package
exit "$status"
