"""Cluster compute server (optional ``[server]`` extra: FastAPI + Uvicorn).

Import :func:`lightening_fdtd.server.app.create_app` to build the ASGI app. This
package is never imported by the light client; ``lfdtd serve`` imports it lazily
and fails fast with an install hint when FastAPI is absent.
"""
