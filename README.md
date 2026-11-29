# AI-Powered Customer Support Automation

This repository is a compact Python reference implementation derived from the supplied project report for the **AI-Powered Customer Support Automation** system using a fine-tuned LLM and multi-agent architecture.

The report describes a production system based on Llama 3 8B, LoRA/QLoRA, LangGraph, vLLM, Kubernetes/GCP, Zendesk and internal APIs.

## What this demo implements

- Intent routing
- Confidence-based escalation
- Risk flags
- FAQ handling
- Order-status action
- Cancellation escalation
- Refund proposal with required human approval
- Tool allow-list
- Server-side refund proposal limit
- Human-in-the-loop escalation
- FastAPI API
- Mock internal APIs

The supplied report also describes QLoRA training on about 15,000 curated conversations, vLLM serving, 4-bit AWQ quantization, GKE deployment, Zendesk integration, monitoring, A/B testing and continuous fine-tuning. Those production components are intentionally represented as extension points rather than pretending this small demo is the complete production platform.

## Architecture

```text
Customer / Zendesk
       |
       v
    FastAPI
       |
       v
  Router Agent
       |
   +---+---------+
   |             |
  FAQ          Action
   |             |
   |       Tool / Function Call
   |             |
   |        Guardrails
   |             |
   +-------> Response
                 |
          Escalate if unsafe
                 |
                 v
           Human Agent
```

## Project structure

```text
Project2_AI_Customer_Support_Automation/
├── app.py
└── README.md
```

## Requirements

Python 3.10+ recommended.

```bash
pip install fastapi uvicorn pydantic
```

## Run

```bash
python app.py
```

API:

```text
POST http://localhost:8001/support
```

Example order-status request:

```bash
curl -X POST http://localhost:8001/support \
  -H "Content-Type: application/json" \
  -d '{"message":"Where is my order?","customer_id":"customer-123"}'
```

Example refund request:

```bash
curl -X POST http://localhost:8001/support \
  -H "Content-Type: application/json" \
  -d '{"message":"Please refund $50","customer_id":"customer-123"}'
```

Example unsafe/high-risk request:

```bash
curl -X POST http://localhost:8001/support \
  -H "Content-Type: application/json" \
  -d '{"message":"I suspect fraud and need a refund","customer_id":"customer-123"}'
```

Swagger UI:

```text
http://localhost:8001/docs
```

## Safety design

The project report emphasizes that business rules must not depend only on model reasoning. This demo follows the same principle:

- Only approved tools can be called.
- Refund amounts above the configured limit are blocked; all eligible refund proposals and cancellations still require human approval. No real transactions execute.
- Fraud-risk requests are escalated.
- Low-confidence intents are escalated.
- Unknown or ambiguous requests are escalated.
- The response contains whether escalation occurred.

Configure the demo refund limit with:

```bash
export REFUND_LIMIT=75
```

## Mapping to the supplied report

The report specifies a fine-tuned Llama 3 8B model, QLoRA, LangGraph specialized agents, structured tool calling, guardrails, human escalation, vLLM, 4-bit quantization, GKE/GCP, Zendesk, CI/CD and monitoring. The demo focuses on the most interview-relevant orchestration and safety logic and uses local mock components so it can run without proprietary systems.

## Reproducible evaluation

Run `python evaluation.py` for eight synthetic routing, escalation and no-mutation cases plus a tool allow-list check. This is a rule-based demo benchmark, not LLM fine-tuning, live API testing, or a production resolution-rate measurement. Customer identifiers are mock inputs; real authentication and durable approval workflows remain unimplemented.

## Suggested production extensions

1. Replace `RouterAgent` with the fine-tuned Llama 3 8B model.
2. Implement the graph with LangGraph.
3. Add QLoRA training using Hugging Face Transformers, PEFT and bitsandbytes.
4. Serve the model with vLLM.
5. Replace mock tools with authenticated order/refund/CRM APIs.
6. Add Zendesk webhook integration.
7. Add Prometheus/Grafana metrics and structured audit logs.
8. Add adversarial/red-team tests and A/B evaluation.
9. Deploy inference and orchestration on GKE with separate GPU/CPU node pools.
10. Add MLflow/W&B experiment and model tracking.
