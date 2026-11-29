# Local validation — 2026-11-29

Tested exact GitHub files (Git blob IDs: app.py `9adb06cdf7590a58636907fa23acb725d9c4ed86`; evaluation.py `7eff23ad7a70e90ac42b89717f930e443d15d7b7`) in a local Python environment.

- All eight synthetic routing/escalation cases passed.
- Unknown tool allow-list check passed.
- FastAPI TestClient smoke tests for order status, refund proposal and cancellation returned HTTP 200; refund proposal required human approval, cancellation required human confirmation, no transaction executed.
- Mock APIs only; no live order system, trained LLM, GPU inference, production ticket-resolution rate, cost savings, or Kubernetes deployment was validated.

Reproduce: `python evaluation.py` after installing dependencies in README.
