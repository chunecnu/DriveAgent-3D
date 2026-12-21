"""Serve the visitor workbench with compressed frontend assets for mobile links."""
from pathlib import Path

from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
import streamlit as st

from deploy.waymo_device_routes import routes
from deploy.study_questions import routes as study_routes

app = st.App(
    Path(__file__).resolve().parents[1] / "app.py",
    routes=[*routes, *study_routes],
    middleware=[Middleware(GZipMiddleware, minimum_size=1024, compresslevel=3)],
)
