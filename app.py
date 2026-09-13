"""
Project 2 - AI-Powered Customer Support Automation
Runnable reference implementation based on the supplied project report.

The production report uses a fine-tuned Llama 3 8B model, QLoRA, LangGraph,
vLLM, Kubernetes/GCP, Zendesk and internal APIs. This compact implementation
focuses on the safety-critical orchestration pattern: router -> FAQ/action
-> guardrails -> response/escalation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field


Intent = Literal["order_status", "refund_request", "cancellation", "faq", "other"]


@dataclass
class SupportState:
    message: str
    customer_id: str
    intent: Intent = "other"
    confidence: float = 0.0
    risk_flags: List[str] = field(default_factory=list)
    order_context: Dict[str, Any] = field(default_factory=dict)
    tool_result: Dict[str, Any] = field(default_factory=dict)
    escalated: bool = False
    response: str = ""


class RouterAgent:
    """Rule-based local stand-in for the fine-tuned Llama router."""

    def route(self, message: str) -> tuple[Intent, float, List[str]]:
        text = message.lower()
        risk = []

        if any(x in text for x in ["fraud", "stolen", "chargeback"]):
            risk.append("fraud_suspected")
        if any(x in text for x in ["angry", "terrible", "lawyer", "cancel everything"]):
            risk.append("negative_sentiment")
        if "$" in text:
            risk.append("high_value")

        if "refund" in text:
            intent = "refund_request"
        elif "cancel" in text:
            intent = "cancellation"
        elif any(x in text for x in ["where is", "track", "status", "arrive"]):
            intent = "order_status"
        elif any(x in text for x in ["return policy", "return", "shipping policy", "faq"]):
            intent = "faq"
        else:
            intent = "other"

        confidence = 0.92 if intent != "other" else 0.55
        return intent, confidence, risk


class InternalTools:
    """Mock versions of order/CRM APIs described in the project report."""

    def get_order_status(self, customer_id: str) -> Dict[str, Any]:
        return {"order_id": "48213", "status": "shipped", "eta": "2 days"}

    def initiate_refund(self, customer_id: str, amount: float) -> Dict[str, Any]:
        return {"refund_id": "RF-10001", "amount": amount, "status": "initiated"}

    def cancel_order(self, customer_id: str) -> Dict[str, Any]:
        return {"order_id": "48213", "status": "cancelled", "refund_timeline": "3-5 business days"}

    def add_crm_note(self, customer_id: str, note: str) -> Dict[str, Any]:
        return {"status": "saved", "customer_id": customer_id, "note": note}


class Guardrails:
    REFUND_LIMIT = float(os.getenv("REFUND_LIMIT", "75"))

    @classmethod
    def validate_action(cls, tool_name: str, arguments: Dict[str, Any], risk_flags: List[str]) -> None:
        allowed = {"get_order_status", "initiate_refund", "cancel_order", "add_crm_note"}
        if tool_name not in allowed:
            raise ValueError("Tool is not on the action allow-list.")

        if "fraud_suspected" in risk_flags:
            raise PermissionError("Fraud-risk cases cannot be autonomously resolved.")

        if tool_name == "initiate_refund":
            amount = float(arguments.get("amount", 0))
            if amount > cls.REFUND_LIMIT:
                raise PermissionError("Refund exceeds the autonomous approval limit.")
            if amount <= 0:
                raise ValueError("Refund amount must be positive.")


class SupportAutomation:
    def __init__(self):
        self.router = RouterAgent()
        self.tools = InternalTools()

    def handle(self, message: str, customer_id: str) -> SupportState:
        state = SupportState(message=message, customer_id=customer_id)
        state.intent, state.confidence, state.risk_flags = self.router.route(message)

        # Conservative escalation rule described in the report.
        if state.confidence < 0.75 or state.risk_flags:
            state.escalated = True
            state.response = (
                "I’m transferring this conversation to a support specialist so they can help you safely. "
                "Your conversation context will be passed to the agent."
            )
            return state

        if state.intent == "faq":
            state.response = (
                "Our return and support policies are available in the customer knowledge base. "
                "A support specialist can provide the exact policy details if needed."
            )
            return state

        if state.intent == "order_status":
            Guardrails.validate_action("get_order_status", {}, state.risk_flags)
            state.tool_result = self.tools.get_order_status(customer_id)
            state.response = (
                f"Your order {state.tool_result['order_id']} is "
                f"{state.tool_result['status']} and is expected in {state.tool_result['eta']}."
            )
            return state

        if state.intent == "cancellation":
            Guardrails.validate_action("cancel_order", {}, state.risk_flags)
            state.tool_result = self.tools.cancel_order(customer_id)
            state.response = (
                f"Your order {state.tool_result['order_id']} has been cancelled. "
                f"Any applicable refund is expected within {state.tool_result['refund_timeline']}."
            )
            return state

        if state.intent == "refund_request":
            # The demo requires an explicit amount; ambiguous requests escalate.
            import re
            match = re.search(r"\$?\s*(\d+(?:\.\d+)?)", message)
            if not match:
                state.escalated = True
                state.response = "I need a support specialist to review the refund request."
                return state

            amount = float(match.group(1))
            try:
                Guardrails.validate_action(
                    "initiate_refund", {"amount": amount}, state.risk_flags
                )
                state.tool_result = self.tools.initiate_refund(customer_id, amount)
                state.response = (
                    f"Your refund of ${amount:.2f} has been initiated. "
                    f"Reference: {state.tool_result['refund_id']}."
                )
            except (PermissionError, ValueError) as exc:
                state.escalated = True
                state.response = f"This request needs human review: {exc}"
            return state

        state.escalated = True
        state.response = "I’m transferring this conversation to a support specialist for further assistance."
        return state


app = FastAPI(title="ResolveBot Support Automation API", version="1.0.0")
automation = SupportAutomation()


class SupportRequest(BaseModel):
    message: str = Field(min_length=1)
    customer_id: str = "demo-customer"


class SupportResponse(BaseModel):
    response: str
    intent: str
    confidence: float
    risk_flags: List[str]
    escalated: bool
    tool_result: Dict[str, Any]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/support", response_model=SupportResponse)
def support(request: SupportRequest):
    state = automation.handle(request.message, request.customer_id)
    return SupportResponse(
        response=state.response,
        intent=state.intent,
        confidence=state.confidence,
        risk_flags=state.risk_flags,
        escalated=state.escalated,
        tool_result=state.tool_result,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)
