from environment import ORANEnvironment


env = ORANEnvironment()

# --------------------------------------------------
# Original allocation:
# UE1 gets 2 RBGs
# UE3 gets 2 RBGs
# --------------------------------------------------

original_allocation = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE3",
    "RBG4": "UE3",
}

# --------------------------------------------------
# Resource Agent proposal:
# UE1 gets 3 RBGs
# UE3 gets 1 RBG
# --------------------------------------------------

resource_proposal = {
    "RBG1": "UE1",
    "RBG2": "UE1",
    "RBG3": "UE1",
    "RBG4": "UE3",
}


# 1. Original configuration
original = env.evaluate_action(
    {"BS1": 2.0, "BS2": 2.0},
    original_allocation,
)

# 2. Power Agent proposal only
power_only = env.evaluate_action(
    {"BS1": 2.0, "BS2": 3.0},
    original_allocation,
)

# 3. Resource Agent proposal only
resource_only = env.evaluate_action(
    {"BS1": 2.0, "BS2": 2.0},
    resource_proposal,
)

# 4. Both proposals together
joint = env.evaluate_action(
    {"BS1": 2.0, "BS2": 3.0},
    resource_proposal,
)


print("\n=== V2 RADIO MODEL CHECK ===")

print(
    f"Original throughput:      {original['throughput']}"
)
print(
    f"Power only throughput:    {power_only['throughput']}"
)
print(
    f"Resource only throughput: {resource_only['throughput']}"
)
print(
    f"Joint throughput:         {joint['throughput']}"
)


print("\n=== UE1 DETAILS ===")

for name, result in [
    ("Original", original),
    ("Power only", power_only),
    ("Resource only", resource_only),
    ("Joint", joint),
]:
    ue1 = result["per_user_metrics"]["UE1"]

    print(
        f"{name:15} | "
        f"SINR={ue1['sinr']} | "
        f"RBGs={ue1['num_rbgs']} | "
        f"Throughput={ue1['throughput']}"
    )


print("\n=== UE3 DETAILS ===")

for name, result in [
    ("Original", original),
    ("Power only", power_only),
    ("Resource only", resource_only),
    ("Joint", joint),
]:
    ue3 = result["per_user_metrics"]["UE3"]

    print(
        f"{name:15} | "
        f"SINR={ue3['sinr']} | "
        f"RBGs={ue3['num_rbgs']} | "
        f"Throughput={ue3['throughput']}"
    )


# Expected approximate totals:
#
# Original      ≈ 9.29
# Power only    ≈ 9.51
# Resource only ≈ 9.29
# Joint         ≈ 8.65