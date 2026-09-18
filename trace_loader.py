from pathlib import Path

import pandas as pd


SLICE_NAMES = {
    0: "mMTC",
    1: "URLLC",
    2: "eMBB",
}

REQUIRED_COLUMNS = [
    "Timestamp",
    "IMSI",
    "slice_id",
    "dl_buffer [bytes]",
    "tx_brate downlink [Mbps]",
    "dl_cqi",
    "ul_sinr",
    "sum_requested_prbs",
    "sum_granted_prbs",
]


def load_ue_trace(path):
    """
    Load and clean one UE KPI trace.
    """
    path = Path(path)

    df = pd.read_csv(path)

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]

    if missing:
        raise ValueError(
            f"{path} is missing required columns: {missing}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    # Remove rows without a timestamp.
    df = df.dropna(subset=["Timestamp"])

    df["Timestamp"] = df["Timestamp"].astype("int64")

    # A metrics file represents one UE.
    imsi_values = df["IMSI"].dropna().unique()

    if len(imsi_values) != 1:
        raise ValueError(
            f"Expected exactly one IMSI in {path}, found {len(imsi_values)}"
        )

    slice_values = df["slice_id"].dropna().unique()

    if len(slice_values) != 1:
        raise ValueError(
            f"Expected exactly one slice_id in {path}, found {len(slice_values)}"
        )

    imsi = int(imsi_values[0])
    slice_id = int(slice_values[0])

    if slice_id not in SLICE_NAMES:
        raise ValueError(
            f"Unknown slice_id {slice_id} in {path}"
        )

    return df, imsi, slice_id


def load_trial(trial_directory):
    """
    Load all UE metric files from one trial and synchronize them
    using timestamps shared by every UE.

    Returns
    -------
    synchronized : pandas.DataFrame
        Wide time-ordered table containing one set of KPI columns
        for each UE.

    metadata : pandas.DataFrame
        Mapping between local UE name, IMSI, slice ID and slice name.
    """
    trial_directory = Path(trial_directory)

    metric_files = sorted(trial_directory.glob("*_metrics.csv"))

    if not metric_files:
        raise FileNotFoundError(
            f"No *_metrics.csv files found in {trial_directory}"
        )

    synchronized = None
    metadata_rows = []

    for index, path in enumerate(metric_files, start=1):
        df, imsi, slice_id = load_ue_trace(path)

        ue_name = f"UE{index}"

        metadata_rows.append({
            "ue": ue_name,
            "imsi": imsi,
            "slice_id": slice_id,
            "slice_name": SLICE_NAMES[slice_id],
            "source_file": str(path),
        })

        renamed = df[
            [
                "Timestamp",
                "dl_buffer [bytes]",
                "tx_brate downlink [Mbps]",
                "dl_cqi",
                "ul_sinr",
                "sum_requested_prbs",
                "sum_granted_prbs",
            ]
        ].rename(
            columns={
                "dl_buffer [bytes]": f"{ue_name}_dl_buffer",
                "tx_brate downlink [Mbps]": f"{ue_name}_throughput",
                "dl_cqi": f"{ue_name}_dl_cqi",
                "ul_sinr": f"{ue_name}_ul_sinr",
                "sum_requested_prbs": f"{ue_name}_requested_prbs",
                "sum_granted_prbs": f"{ue_name}_granted_prbs",
            }
        )

        # If duplicate timestamps occur in one UE trace,
        # preserve one observation per timestamp.
        renamed = (
            renamed
            .sort_values("Timestamp")
            .drop_duplicates(subset=["Timestamp"], keep="first")
        )

        if synchronized is None:
            synchronized = renamed
        else:
            synchronized = synchronized.merge(
                renamed,
                on="Timestamp",
                how="inner",
            )

    synchronized = (
        synchronized
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

    metadata = pd.DataFrame(metadata_rows)

    return synchronized, metadata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Load and synchronize one O-RAN KPI trial."
    )

    parser.add_argument(
        "trial_directory",
        help="Path to a Trial_* directory containing UE metrics CSV files.",
    )

    args = parser.parse_args()

    trace, metadata = load_trial(args.trial_directory)

    print("\n=== UE METADATA ===")
    print(metadata.to_string(index=False))

    print("\n=== SYNCHRONIZED TRACE ===")
    print("Rows:", len(trace))
    print("Columns:", len(trace.columns))

    if len(trace) > 0:
        duration_ms = trace["Timestamp"].iloc[-1] - trace["Timestamp"].iloc[0]

        print(f"Duration: {duration_ms / 1000:.2f} seconds")

    print("\nFirst 5 synchronized observations:")
    print(trace.head().to_string(index=False))

    print("\nMissing values:")
    print(trace.isna().sum().to_string())