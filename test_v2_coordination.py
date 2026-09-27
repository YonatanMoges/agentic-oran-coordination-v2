# test_v2_coordination.py

from environment import ORANEnvironment
from coordination import proposed_coordination


env = ORANEnvironment()

current_power = {
    "BS1": 2.0,
    "BS2": 2.0,
}

current_allocation = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE3",
    "RBG4": "UE3",
}

power_message = {
    "agent": "PowerAgent",
    "proposal": {
        "BS1": 2.0,
        "BS2": 3.0,
    },
    "reason": (
        "Increase BS2 power to improve the service "
        "of its attached user."
    ),
}

resource_message = {
    "agent": "ResourceAgent",
    "proposal": {
        "RBG1": "UE1",
        "RBG2": "UE1",
        "RBG3": "UE1",
        "RBG4": "UE3",
    },
    "reason": (
        "Allocate more radio resources to UE1 "
        "because it has higher demand."
    ),
}


final_power, final_allocation, log = (
    proposed_coordination(
        power_message=power_message,
        resource_message=resource_message,
        env=env,
        current_power=current_power,
        current_allocation=current_allocation,
    )
)


print("\n=== FINAL RESULT ===")
print("Conflict:", log["conflict_detected"])
print(
    "Severity:",
    f"{log['conflict_severity'] * 100:.2f}%"
)
print("Final power:", final_power)
print("Final allocation:", final_allocation)

assert log["conflict_detected"] is True

assert abs(
    log["throughput_comparison"]["T0"]
    - 9.2877
) < 1e-3

assert abs(
    log["throughput_comparison"]["TP"]
    - 9.5098
) < 1e-3

assert abs(
    log["throughput_comparison"]["TR"]
    - 9.2877
) < 1e-3

assert abs(
    log["throughput_comparison"]["TJ"]
    - 8.6500
) < 1e-3

print("\nAll V2 coordination checks passed.")
