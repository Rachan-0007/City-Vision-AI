"""Gunicorn configuration for CityVision AI on Render.

Uses a single worker process with multiple threads (gthread) so:
- Only one TrafficSimulator, tracker, and analytics engine instance runs.
- Long-lived MJPEG /video_feed/<camera_id> streams never starve /api/* requests.
"""

import os

bind = f"0.0.0.0:{os.environ.get('PORT', '5000')}"
workers = 1
worker_class = "gthread"
threads = int(os.environ.get("GUNICORN_THREADS", "16"))
timeout = 120
keepalive = 5
