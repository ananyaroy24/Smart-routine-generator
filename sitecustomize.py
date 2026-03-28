from __future__ import annotations

import os
import warnings


# Streamlit inspects module paths during startup. With transformers 5.x on Python
# 3.14, that inspection can touch optional vision modules and emit noisy
# torchvision import tracebacks. Apply the watcher setting before Streamlit loads.
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")

# Keep Streamlit from trying to trigger save-based reload behavior when the
# watcher is intentionally disabled.
os.environ.setdefault("STREAMLIT_SERVER_RUN_ON_SAVE", "false")

# LangChain still imports parts of Pydantic v1 internally on Python 3.14.
warnings.filterwarnings(
    "ignore",
    message="Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater.",
    category=UserWarning,
)
