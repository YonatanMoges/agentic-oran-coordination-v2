from environment import ORANEnvironment
from agents import PowerAgent, ResourceAgent


env = ORANEnvironment()

power_agent = PowerAgent()
resource_agent = ResourceAgent()

state = env.get_state()

power_message = power_agent.propose_action(state)
resource_message = resource_agent.propose_action(state)


print("\n=== V2 DYNAMIC AGENTS ===")

print("\nPower Agent:")
print(power_message)

print("\nResource Agent:")
print(resource_message)


# Basic structural checks

assert set(
    power_message["proposal"].keys()
) == {"BS1", "BS2"}

assert set(
    resource_message["proposal"].keys()
) == set(env.rbgs)

assert all(
    power in {1.0, 2.0, 3.0}
    for power in power_message["proposal"].values()
)

assert all(
    ue in env.users
    for ue in resource_message["proposal"].values()
)


print("\nAll V2 dynamic-agent checks passed.")