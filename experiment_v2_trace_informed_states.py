from pathlib import Path
import random

import numpy as np
import pandas as pd

from environment import ORANEnvironment


DATA_ROOT = Path("../external_datasets/oran_original")
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 20260928
NUM_STATES = 5000

rng = random.Random(SEED)
np_rng = np.random.default_rng(SEED)


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def parse_metadata(path):
    scenario = path.parent.parent.name
    trial = path.parent.name
    ue = path.stem.replace("_metrics", "")

    parts = scenario.replace("users_", "").split("_")

    metadata = {
        "scenario": scenario,
        "trial": trial,
        "ue": ue,
    }

    if len(parts) == 3:
        try:
            metadata["mmtc_users"] = int(parts[0])
            metadata["urllc_users"] = int(parts[1])
            metadata["embb_users"] = int(parts[2])
            metadata["total_users"] = sum(map(int, parts))
        except ValueError:
            metadata["total_users"] = None

    return metadata


def clip(value, low, high):
    return max(low, min(high, value))


def scale_quantile(value, low_q, high_q, target_low, target_high):
    """
    Robust linear mapping using empirical lower/upper quantiles.

    Values outside the empirical interval are clipped so extreme
    trace outliers do not create extreme simulator parameters.
    """
    if high_q <= low_q:
        return (target_low + target_high) / 2.0

    normalized = (value - low_q) / (high_q - low_q)
    normalized = clip(normalized, 0.0, 1.0)

    return target_low + normalized * (target_high - target_low)


# ------------------------------------------------------------
# Load active measured observations
# ------------------------------------------------------------

print("=== V2 STAGE 3B: TRACE-INFORMED STATE GENERATION ===")

files = sorted(DATA_ROOT.rglob("*_metrics.csv"))

frames = []

required = [
    "dl_buffer [bytes]",
    "tx_brate downlink [Mbps]",
    "dl_cqi",
    "ul_sinr",
    "sum_requested_prbs",
    "sum_granted_prbs",
]

for i, path in enumerate(files, start=1):
    try:
        df = pd.read_csv(path)
    except Exception:
        continue

    if not all(column in df.columns for column in required):
        continue

    metadata = parse_metadata(path)

    keep = df[required].copy()

    keep["scenario"] = metadata["scenario"]
    keep["trial"] = metadata["trial"]
    keep["trace_ue"] = metadata["ue"]
    keep["total_users"] = metadata.get("total_users")

    if "Timestamp" in df.columns:
        keep["Timestamp"] = df["Timestamp"]

    frames.append(keep)

    if i % 100 == 0:
        print(f"Loaded {i}/{len(files)} files...")


trace = pd.concat(frames, ignore_index=True)

for column in required:
    trace[column] = pd.to_numeric(trace[column], errors="coerce")

# Treat +/- infinity as invalid measurements.
trace[required] = trace[required].replace(
    [np.inf, -np.inf],
    np.nan,
)

trace = trace.dropna(subset=[
    "dl_buffer [bytes]",
    "dl_cqi",
    "sum_requested_prbs",
    "sum_granted_prbs",
])


# Same transparent active-state definition as Stage 3A.
active_mask = (
    (trace["dl_buffer [bytes]"] > 0)
    | (trace["tx_brate downlink [Mbps]"] > 0)
    | (trace["sum_requested_prbs"] > 0)
    | (trace["sum_granted_prbs"] > 0)
)

active = trace.loc[active_mask].copy().reset_index(drop=True)

nonfinite_dl_bitrate = (
    ~np.isfinite(active["tx_brate downlink [Mbps]"])
).sum()

print(
    "Active observations with non-finite DL bitrate:",
    nonfinite_dl_bitrate,
)

print(f"Metric files: {len(files)}")
print(f"All observations: {len(trace)}")
print(f"Active observations: {len(active)}")


# ------------------------------------------------------------
# Empirical calibration ranges
#
# Use robust 5th-95th percentile ranges rather than min/max.
# ------------------------------------------------------------

BUFFER_Q05 = active["dl_buffer [bytes]"].quantile(0.05)
BUFFER_Q95 = active["dl_buffer [bytes]"].quantile(0.95)

CQI_Q05 = active["dl_cqi"].quantile(0.05)
CQI_Q95 = active["dl_cqi"].quantile(0.95)

REQUEST_Q05 = active["sum_requested_prbs"].quantile(0.05)
REQUEST_Q95 = active["sum_requested_prbs"].quantile(0.95)


print("\nEmpirical calibration ranges:")
print(f"DL buffer p05-p95: {BUFFER_Q05:.4f} - {BUFFER_Q95:.4f}")
print(f"DL CQI p05-p95: {CQI_Q05:.4f} - {CQI_Q95:.4f}")
print(f"Requested PRBs p05-p95: {REQUEST_Q05:.4f} - {REQUEST_Q95:.4f}")


# ------------------------------------------------------------
# Mapping
#
# IMPORTANT:
# These are trace-informed transformations, not claims that
# simulator units equal the physical units in the dataset.
#
# buffer:
#   measured DL buffer -> normalized simulator demand
#
# CQI:
#   measured DL CQI -> serving-link channel quality
#
# requested PRBs:
#   measured resource demand -> normalized arrival pressure
#
# Power remains simulation-controlled because Stage 3A showed
# power_multiplier == 1 throughout the source traces.
# ------------------------------------------------------------

def map_trace_row(row):
    sim_buffer = scale_quantile(
        row["dl_buffer [bytes]"],
        BUFFER_Q05,
        BUFFER_Q95,
        20.0,
        100.0,
    )

    serving_gain = scale_quantile(
        row["dl_cqi"],
        CQI_Q05,
        CQI_Q95,
        0.60,
        1.40,
    )

    arrival_rate = scale_quantile(
        row["sum_requested_prbs"],
        REQUEST_Q05,
        REQUEST_Q95,
        2.0,
        10.0,
    )

    return sim_buffer, serving_gain, arrival_rate


# ------------------------------------------------------------
# Generate 2-BS / 4-UE trace-informed V2 states.
#
# We sample four actual active observations for each state.
# Their measured KPI relationships remain intact within each UE.
#
# Cross-cell interference is still simulation-controlled because
# the traces do not directly provide V2's cross-channel matrix.
# ------------------------------------------------------------

records = []

for state_id in range(NUM_STATES):

    sampled_indices = np_rng.choice(
        len(active),
        size=4,
        replace=False,
    )

    sampled = active.iloc[sampled_indices]

    env = ORANEnvironment()

    ue_ids = list(env.users.keys())

    # Power is intentionally not assigned here.
    # Stage 3B generates trace-informed network states only.
    # Power remains a simulation-controlled action dimension and
    # will be introduced explicitly in the Stage 3C experiment.

    # One shared cross/direct ratio per generated state.
    # This dimension remains explicitly simulation-controlled because
    # the source traces do not provide V2's cross-cell channel matrix.
    cross_ratio = rng.uniform(0.05, 0.60)

    for ue_id, (_, trace_row) in zip(ue_ids, sampled.iterrows()):

        sim_buffer, serving_gain, arrival_rate = map_trace_row(trace_row)

        env.users[ue_id]["buffer"] = sim_buffer
        env.users[ue_id]["arrival_rate"] = arrival_rate
        env.users[ue_id]["previous_throughput"] = 0.0

        serving_bs = env.serving_bs[ue_id]

        for bs_id in env.base_stations:
            if bs_id == serving_bs:
                env.channel_gains[ue_id][bs_id] = serving_gain
            else:
                env.channel_gains[ue_id][bs_id] = (
                    serving_gain * cross_ratio
                )

        records.append({
            "state_id": state_id,
            "sim_ue": ue_id,

            "trace_scenario": trace_row["scenario"],
            "trace_trial": trace_row["trial"],
            "trace_ue": trace_row["trace_ue"],
            "trace_total_users": trace_row["total_users"],

            "trace_dl_buffer_bytes":
                trace_row["dl_buffer [bytes]"],

            "trace_dl_throughput_mbps":
                trace_row["tx_brate downlink [Mbps]"],

            "trace_dl_cqi":
                trace_row["dl_cqi"],

            "trace_ul_sinr":
                trace_row["ul_sinr"],

            "trace_requested_prbs":
                trace_row["sum_requested_prbs"],

            "trace_granted_prbs":
                trace_row["sum_granted_prbs"],

            "sim_buffer":
                sim_buffer,

            "sim_arrival_rate":
                arrival_rate,

            "sim_serving_gain":
                serving_gain,

            "sim_cross_ratio":
                cross_ratio,
        })


result = pd.DataFrame(records)

output_path = OUTPUT_DIR / "v2_trace_informed_states.csv"
result.to_csv(output_path, index=False)


# ------------------------------------------------------------
# Validation summaries
# ------------------------------------------------------------

print("\n=== GENERATED STATE SUMMARY ===")

for column in [
    "sim_buffer",
    "sim_arrival_rate",
    "sim_serving_gain",
    "sim_cross_ratio",
]:
    print(f"\n{column}")
    print(
        result[column]
        .describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        .to_string()
    )


print("\n=== SOURCE TRACE SUMMARY OF SAMPLED ROWS ===")

for column in [
    "trace_dl_buffer_bytes",
    "trace_dl_throughput_mbps",
    "trace_dl_cqi",
    "trace_ul_sinr",
    "trace_requested_prbs",
    "trace_granted_prbs",
]:
    print(f"\n{column}")
    print(
        result[column]
        .describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        .to_string()
    )


print("\n=== BASIC VALIDATION ===")

print("Generated states:", result["state_id"].nunique())
print("Generated UE-state rows:", len(result))

print(
    "Buffer within [20,100]:",
    result["sim_buffer"].between(20, 100).all(),
)

print(
    "Arrival within [2,10]:",
    result["sim_arrival_rate"].between(2, 10).all(),
)

print(
    "Serving gain within [0.6,1.4]:",
    result["sim_serving_gain"].between(0.6, 1.4).all(),
)

print(
    "Cross ratio within [0.05,0.60]:",
    result["sim_cross_ratio"].between(0.05, 0.60).all(),
)

print(f"\nSaved: {output_path}")