"""Run from the repo root: python web_streamlit/smoke_test.py."""
from unittest.mock import patch
import requests
from streamlit.testing.v1 import AppTest

tabs = ["Overview", "Histogram", "Matrix", "Species", "Temporal Pattern", "Detection Inspector"]

def assert_clean(app):
    assert not app.exception, [x.message for x in app.exception]
    assert not app.error, [x.value for x in app.error]
    assert not {"Processing", "Create Project"} & {x.label for x in app.button}

with patch("requests.get", side_effect=requests.ConnectionError("Offline test")):
    app = AppTest.from_file("app.py", default_timeout=120).run()
    assert_clean(app)
    assert [x.label for x in app.tabs] == tabs
    projects = next(w for w in app.selectbox if w.label == "Selected project")
    assert len(projects.options) == 2, projects.options
    for target in projects.options:
        next(w for w in app.selectbox if w.label == "Selected project").select(target).run()
        assert_clean(app)
        assert [x.label for x in app.tabs] == tabs
        assert app.get("audio"), f"No playback widget for {target}"
        assert app.get("plotly_chart"), f"No plots for {target}"
    for label in ("Bird highlights", "Bat highlights", "Dashboard"):
        next(w for w in app.button if w.label == label).click().run()
        assert_clean(app)
    app.session_state["view_mode"] = "Processing"
    app.run()
    assert_clean(app)
    assert app.session_state["view_mode"] == "Dashboard"
    assert [x.label for x in app.tabs] == tabs

print("Passed: both datasets, six tabs, plots, audio widgets, highlights navigation, and rejected Processing state.")
