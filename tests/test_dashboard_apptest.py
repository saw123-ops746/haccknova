"""Headless Streamlit AppTest verification for entrypoint and all active dashboard pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_ENTRY = Path(__file__).resolve().parent.parent / "streamlit_app.py"

ACTIVE_PAGES = [
    "app_pages/01_home.py",
    "app_pages/02_ai_search.py",
    "app_pages/03_image_search.py",
    "app_pages/04_product_intelligence.py",
    "app_pages/05_color_intelligence.py",
    "app_pages/06_alt_color_discovery.py",
    "app_pages/08_forecasting.py",
    "app_pages/09_recommendations.py",
]


def test_all_pages_render_without_exception() -> None:
    at = AppTest.from_file(APP_ENTRY, default_timeout=25).run()
    assert not at.exception

    for page_path in ACTIVE_PAGES[1:]:
        at.switch_page(page_path).run()
        assert not at.exception, f"Exception on page {page_path}: {at.exception}"


def test_forecasting_and_recommendation_interactions() -> None:
    at = AppTest.from_file(APP_ENTRY, default_timeout=25).run()
    at.switch_page("app_pages/08_forecasting.py").run()
    assert not at.exception
    at.selectbox(key="fc_dim").select("baseColour").run()
    assert not at.exception
    assert len(at.metric) >= 4

    at.switch_page("app_pages/09_recommendations.py").run()
    assert not at.exception
    at.segmented_control(key="rec_input_mode").set_value("Custom product input").run()
    assert not at.exception
