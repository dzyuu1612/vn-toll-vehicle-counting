#!/bin/sh
set -eu

python -m alembic -c database/alembic.ini upgrade head
exec uvicorn backend.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips=*
