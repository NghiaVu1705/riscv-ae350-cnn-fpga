#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec "$ROOT/Software/Dataset/.venv/bin/python" "$ROOT/Software/Demo/demo_camera.py" "$@"
