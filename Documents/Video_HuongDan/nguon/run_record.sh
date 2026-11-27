#!/bin/bash
# dựng lại sandbox sạch + server 8766 rồi quay. Dùng: run_record.sh [--until beat_id]
cd /Users/m1/Documents/VKU/Python_ES/Final_Project/Software/Labeling
pkill -f "app.py --port 8766" 2>/dev/null; sleep 1
.venv/bin/python /tmp/video_build/sandbox_setup.py 2>&1 | grep -v -E "Warning|warnings.warn"
LPR_SANDBOX=/tmp/lpr_video_sandbox nohup .venv/bin/python app.py --port 8766 > /tmp/video_build/server.log 2>&1 &
sleep 3
rm -rf /tmp/video_build/frames && mkdir -p /tmp/video_build/frames
cd /tmp/video_build && node record.js "$@"
