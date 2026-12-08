"""Test-wide setup: keep unit tests out of LangSmith.

config.py loads .env, which turns tracing on for real runs. Without this, every
test run would upload traces of fake models and deliberately failing runs into
the real project. load_dotenv() never overrides a variable that is already set,
so setting it here, before any project import, wins.
"""

import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"  # legacy name, in case a shell still sets it
