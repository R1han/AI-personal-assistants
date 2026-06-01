"""
HuggingFace Spaces entry point for the OSS Assistant.
Reads HF_TOKEN from Spaces secrets automatically.
Deploy to: https://huggingface.co/spaces/<your-username>/oss-assistant
"""
import sys
import os

# HF Spaces mounts the repo root — add it to path
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../"))

# Re-use the oss_assistant app directly
exec(open(os.path.join(os.path.dirname(__file__), "../../oss_assistant/app.py")).read())
