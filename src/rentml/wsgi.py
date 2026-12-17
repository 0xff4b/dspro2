"""WSGI entry point for hosting the Dash app behind gunicorn (Docker image, Azure).

Start with ``gunicorn "rentml.wsgi:create_server()"``; the bundle and data are the same as for
``python -m rentml.app`` (``$RENTML_MODEL_BUNDLE`` or ``config.APP_BUNDLE``, ``config.APP_DATA``).
"""

import logging

from flask import Flask

from rentml.app import create_app, load_resources


def create_server() -> Flask:
    """Load the served model bundle and app data and return the app's Flask server.

    Returns:
        The Flask server of the RentLens Dash app, ready for a WSGI server.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return create_app(load_resources()).server
