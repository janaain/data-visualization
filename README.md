# Data visualization

Run the dashboard from this directory:

```bash
python -m pip install -r dashboard/config/requirements.txt
python -m streamlit run dashboard/final_dashboard.py
```

- `dashboard/Questions/` contains the RQ1–RQ8 pages, their analysis code, and individual notebooks.
- `dashboard/config/` contains the Overview, shared theme, data loaders, map helpers, and dependencies.
- `dashboard/notebook.ipynb` contains the combined project notebook.
- `.streamlit/config.toml` configures the Streamlit theme and local static serving. The map asset served to the browser lives in `dashboard/static/`.
