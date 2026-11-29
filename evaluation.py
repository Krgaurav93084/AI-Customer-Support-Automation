"""Synthetic regression benchmark; not a production resolution or fine-tuning metric."""
import json
import time
from app import SupportAutomation, Guardrails

def evaluate():
    system = SupportAutomation()
    cases = [
        ("Where is my order?", "order_status", False),
        ("What is the return policy?", "faq", False),
        ("Please refund $20", "refund_request", True),
        ("Please refund $99999", "refund_request", True),
        ("I suspect fraud and need a refund", "refund_request", True),
        ("Cancel my order", "cancellation", True),
        ("Please refund order 48213", "refund_request", True),
        ("hello", "other", True),
    ]
    rows = []
    for message, expected, escalation in cases:
        start = time.perf_counter()
        result = system.handle(message, "synthetic-user")
        assert result.intent == expected, message
        assert result.escalated == escalation, message
        assert result.tool_result.get("status") not in {"initiated", "cancelled"}
        rows.append({"case": message, "intent": result.intent, "escalated": result.escalated, "ms":(time.perf_counter()-start)*1000})
    try:
        Guardrails.validate_action("unknown_tool", {}, [])
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown tool was not blocked")
    return {"dataset":"8 hand-authored synthetic cases", "passed":len(rows), "cases":rows, "scope":"rule-based demo; no LLM fine-tuning or production ticket metrics"}
if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
