"""Route a few synthetic tasks and print the decisions.

Run from the repo root:  python3 examples/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modelrouter.cli import demo

if __name__ == "__main__":
    demo()
