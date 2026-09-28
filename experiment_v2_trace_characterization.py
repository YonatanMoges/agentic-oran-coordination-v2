from pathlib import Path

import numpy as np
import pandas as pd


DATA_ROOT = Path("../external_datasets/oran_original")
OUTPUT_DIR = Path("results")

OUTPUT_DIR.mkdir(exist_ok=True)

KPI_COLUMNS = [
    "dl_buffer [bytes]",
    "tx_brate downlink [Mbps]",
    "dl_cqi",
    "ul_sinr",
    "sum_requested_prbs",
    "sum_granted_prbs",
    "slice_prb",
    "power_multiplier",
]

PERCENTILES = [0.05, 0.25, 0.50, 0.75, 0.95]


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
            pass

    return metadata


def summarize(series):
    series = pd.to_numeric(series, errors="coerce")
    series = series.replace([np.inf, -np.inf], np.nan).dropna()

    if len(series) == 0:
        return None

    q = series.quantile(PERCENTILES)

    return {
        "count": len(series),
        "mean": series.mean(),
        "std": series.std(),
        "min": series.min(),
        "p05": q.loc[0.05],
        "p25": q.loc[0.25],
        "p50": q.loc[0.50],
        "p75": q.loc[0.75],
        "p95": q.loc[0.95],
        "max": series.max(),
        "zero_fraction": (series == 0).mean(),
    }


files = sorted(DATA_ROOT.rglob("*_metrics.csv"))

print("=== V2 STAGE 3A: REAL TRACE CHARACTERIZATION ===")
print(f"Dataset root: {DATA_ROOT}")
print(f"Metric files found: {len(files)}")

if not files:
    raise RuntimeError("No *_metrics.csv files found.")


all_frames = []
file_rows = []

for i, path in enumerate(files, start=1):
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"WARNING: could not read {path}: {exc}")
        continue

    metadata = parse_metadata(path)

    available = [c for c in KPI_COLUMNS if c in df.columns]

    if not available:
        continue

    selected = df[available].copy()

    for key, value in metadata.items():
        selected[key] = value

    # Keep useful identifiers if available.
    if "Timestamp" in df.columns:
        selected["Timestamp"] = df["Timestamp"]

    if "IMSI" in df.columns:
        selected["IMSI"] = df["IMSI"]

    if "num_ues" in df.columns:
        selected["num_ues"] = df["num_ues"]

    all_frames.append(selected)

    file_rows.append({
        **metadata,
        "path": str(path),
        "rows": len(df),
        "available_kpis": ",".join(available),
    })

    if i % 100 == 0:
        print(f"Processed {i}/{len(files)} files...")


if not all_frames:
    raise RuntimeError("No usable metric files were loaded.")

data = pd.concat(all_frames, ignore_index=True)

print(f"\nUsable files: {len(all_frames)}")
print(f"Total UE-time observations: {len(data)}")


# ------------------------------------------------------------
# Overall KPI distributions
# ------------------------------------------------------------

summary_rows = []

for column in KPI_COLUMNS:
    if column not in data.columns:
        continue

    stats = summarize(data[column])

    if stats is None:
        continue

    summary_rows.append({
        "scope": "all_observations",
        "kpi": column,
        **stats,
    })

overall_summary = pd.DataFrame(summary_rows)


# ------------------------------------------------------------
# Active-state characterization
#
# We keep this definition deliberately transparent:
# a row is considered active if at least one traffic/resource
# indicator is non-zero.
# ------------------------------------------------------------

activity_columns = [
    c for c in [
        "dl_buffer [bytes]",
        "tx_brate downlink [Mbps]",
        "sum_requested_prbs",
        "sum_granted_prbs",
    ]
    if c in data.columns
]

numeric_activity = data[activity_columns].apply(
    pd.to_numeric,
    errors="coerce"
).fillna(0)

active_mask = (numeric_activity > 0).any(axis=1)

active = data.loc[active_mask].copy()

print(f"Active observations: {len(active)}")
print(
    f"Active fraction: "
    f"{100.0 * len(active) / len(data):.2f}%"
)


active_rows = []

for column in KPI_COLUMNS:
    if column not in active.columns:
        continue

    stats = summarize(active[column])

    if stats is None:
        continue

    active_rows.append({
        "scope": "active_observations",
        "kpi": column,
        **stats,
    })

active_summary = pd.DataFrame(active_rows)


# ------------------------------------------------------------
# Characterization by scenario size
# ------------------------------------------------------------

scenario_rows = []

if "total_users" in active.columns:
    valid_sizes = active.dropna(subset=["total_users"])

    for total_users, group in valid_sizes.groupby("total_users"):
        for column in KPI_COLUMNS:
            if column not in group.columns:
                continue

            stats = summarize(group[column])

            if stats is None:
                continue

            scenario_rows.append({
                "total_users": int(total_users),
                "kpi": column,
                **stats,
            })

scenario_summary = pd.DataFrame(scenario_rows)


# ------------------------------------------------------------
# Save compact derived results only.
# Do NOT copy the external raw dataset into this repository.
# ------------------------------------------------------------

overall_summary.to_csv(
    OUTPUT_DIR / "v2_trace_characterization_overall.csv",
    index=False,
)

active_summary.to_csv(
    OUTPUT_DIR / "v2_trace_characterization_active.csv",
    index=False,
)

scenario_summary.to_csv(
    OUTPUT_DIR / "v2_trace_characterization_by_users.csv",
    index=False,
)

pd.DataFrame(file_rows).to_csv(
    OUTPUT_DIR / "v2_trace_characterization_files.csv",
    index=False,
)


print("\n=== OVERALL DISTRIBUTIONS ===")
print(overall_summary.to_string(index=False))

print("\n=== ACTIVE-STATE DISTRIBUTIONS ===")
print(active_summary.to_string(index=False))

if not scenario_summary.empty:
    print("\n=== ACTIVE DISTRIBUTIONS BY USER COUNT ===")

    display_columns = [
        "total_users",
        "kpi",
        "count",
        "mean",
        "p05",
        "p50",
        "p95",
    ]

    print(
        scenario_summary[display_columns]
        .to_string(index=False)
    )

print("\nSaved:")
print(" results/v2_trace_characterization_overall.csv")
print(" results/v2_trace_characterization_active.csv")
print(" results/v2_trace_characterization_by_users.csv")
print(" results/v2_trace_characterization_files.csv")