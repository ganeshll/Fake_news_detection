"""Single-command research workflow runner."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.config import load_config
from fake_news_detection.pipeline import FakeNewsResearchPipeline
from fake_news_detection.utils import setup_logging


def main() -> None:
    setup_logging()
    config = load_config(Path(__file__).resolve().parents[3] / "configs" / "default.yaml")
    pipeline = FakeNewsResearchPipeline(config)
    pipeline.run_end_to_end()


if __name__ == "__main__":
    main()
