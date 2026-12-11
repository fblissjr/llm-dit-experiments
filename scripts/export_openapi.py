"""Export OpenAPI spec from FastAPI app without starting the server.

Usage:
    uv run scripts/export_openapi.py > web/frontend-v2/openapi.json

The spec is used by openapi-ts to generate TypeScript types.
"""

import json
import sys

from web.server import create_app

app = create_app()
spec = app.openapi()
sys.stdout.buffer.write(json.dumps(spec, indent=2, ensure_ascii=False).encode("utf-8"))
sys.stdout.buffer.write(b"\n")
