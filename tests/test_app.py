"""Headless Streamlit AppTest UI smoke tests for DocuCite-RAG."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tests.test_core import DeterministicHashEmbedder

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_boots_loads_samples_and_switches_views() -> None:
    with patch("src.vector_store.MultilingualEmbedder", return_value=DeterministicHashEmbedder()):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        assert not at.exception

        # Initial empty state shows info alert and load button
        assert at.info
        assert at.session_state["vector_store"] is None

        # Click 1-click sample docs loader in sidebar
        at.button(key="sidebar_load_samples_btn").click().run()
        assert not at.exception
        assert at.session_state["vector_store"] is not None
        assert at.session_state["ingestion_report"].files_processed == 2

        # Switch to Evaluation suite view and run offline benchmark
        at.segmented_control(key="workspace_view_control").set_value("Evaluation suite").run()
        assert not at.exception
        at.button(key="run_eval_btn").click().run()
        assert not at.exception
        assert at.session_state["eval_summary"] is not None
        assert at.session_state["eval_summary"]["total_questions"] == 15

        # Switch to Knowledge base & privacy view and check PII tester metrics
        at.segmented_control(key="workspace_view_control").set_value(
            "Knowledge base & privacy"
        ).run()
        assert not at.exception
        assert len(at.metric) == 3
        assert at.metric[0].value == "2"  # 2 emails masked in default sample
        assert at.metric[1].value == "3"  # 3 phones masked in default sample
