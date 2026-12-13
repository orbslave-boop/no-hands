#!/bin/bash
cd /home/ultron/Documents/dictate
nohup .venv/bin/python -m uvicorn nohands_web:app --host 0.0.0.0 --port 8765 --log-level info > /home/ultron/Documents/dictate/nohands_web.log 2>&1 &
disown
echo "Server PID: $!"
