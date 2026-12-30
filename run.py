"""Development / Gunicorn entry point.

Usage
-----
Development::

    python run.py

Production (Linux)::

    gunicorn "run:app" --bind 0.0.0.0:8000 --workers 4

The application factory is invoked here so both paths share one bootstrap.
"""

from __future__ import annotations

import logging
import os

from app import create_app

app = create_app(os.environ.get("FLASK_ENV", "development"))


if __name__ == "__main__":
    logging.getLogger(__name__).info("Starting development server on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=app.config.get("DEBUG", False))
