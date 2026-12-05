# Full AudioMoth browser demo

This entry point runs the original Streamlit dashboard, minus preprocessing and project creation. It starts with a temporary database made only from the six Copenhagen example recordings already checked into the repository. It does not read a local user database or install detection engines. Maps, charts, species and temporal views, highlights, listening and the detection inspector are the original views. The normal desktop entry point is unchanged.

Run locally from the repository root in an isolated Python environment:

```sh
python -m pip install -r web_streamlit/requirements.txt
python -m streamlit run web_streamlit/app.py
```

For Streamlit Community Cloud, select repository floriansmit/audiomoth-dashboard, branch web-viewer-demo, and entry point web_streamlit/app.py. Use Python 3.12. Confirm the app is public, uses only the example datasets, and loads all views and audio before embedding. A static Cloudflare Pages build cannot itself run the Streamlit server. Once the live Streamlit URL is verified, use its `?embed=true` route for the GGS integration.
