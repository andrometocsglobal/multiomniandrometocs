import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import _checks


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"brute-force checks passed: {_checks.COUNT[0]}")
