"""Entry point for the DI Streamlit server."""

from runpy import run_module

if __name__ == "__main__":
    run_module("dashboard.app", run_name="__main__")
