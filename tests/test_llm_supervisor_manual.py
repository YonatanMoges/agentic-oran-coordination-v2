from agentic_supervisor import (
    build_supervisor_context,
)

from llm_supervisor import (
    select_policy_with_llm,
)


context = build_supervisor_context(
    operator_intent={
        "priority": "balanced_qos",
        "max_interference": 4.0,
        "max_energy": 8.0,
        "max_delay": 30.0,
    },
    recent_kpis={
        "throughput": 15.0,
        "interference": 2.5,
        "energy": 5.0,
        "delay": 35.0,
        "fairness": 0.89,
    },
    trends={
        "throughput": "falling",
        "interference": "stable",
        "energy": "stable",
        "delay": "rising",
        "fairness": "stable",
    },
    current_policy="original",
)


decision, metadata = (
    select_policy_with_llm(context)
)

print("\n===== Gemini Decision =====")
print(decision)

print("\n===== LLM Metadata =====")
print(metadata)