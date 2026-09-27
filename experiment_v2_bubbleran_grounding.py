from pathlib import Path
from datetime import datetime
import urllib.request
import csv
import statistics
import math

import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "bubbleran/open-telco-datasets/main/"
    "datasets/ran-kpi-configuration/data/raw"
)

TX_GAIN_SETTINGS = [50, 60, 70, 80, 90]
PRB_SETTINGS = [25, 51, 52, 78, 106, 133]

RESULTS_DIR = Path("results")
DATA_DIR = RESULTS_DIR / "bubbleran_data"

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

RESULTS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


# ============================================================
# Helpers
# ============================================================

def parse_bitrate(value):
    """
    Convert BubbleRAN bitrate strings to bits/s.

    Examples:
        500     -> 500 bps
        1.23k   -> 1,230 bps
        3.96M   -> 3,960,000 bps
    """

    if value is None:
        return None

    value = str(value).strip()

    if value in ("", "-", "nan", "NaN"):
        return None

    multiplier = 1.0

    if value.endswith("k"):
        multiplier = 1e3
        value = value[:-1]

    elif value.endswith("M"):
        multiplier = 1e6
        value = value[:-1]

    elif value.endswith("G"):
        multiplier = 1e9
        value = value[:-1]

    try:
        return float(value) * multiplier
    except ValueError:
        return None


def download_file(group, setting):
    """
    Download one official BubbleRAN CSV.
    """

    url = f"{BASE_URL}/{group}/{setting}.csv"
    destination = DATA_DIR / f"{group}_{setting}.csv"

    if not destination.exists():
        print(f"Downloading: {url}")
        urllib.request.urlretrieve(url, destination)
    else:
        print(f"Using cached file: {destination}")

    return destination


def percentile(values, p):
    """
    Linear-interpolated percentile.
    """

    values = sorted(values)

    if not values:
        return float("nan")

    index = (len(values) - 1) * p
    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return values[lower]

    fraction = index - lower

    return (
        values[lower]
        + (values[upper] - values[lower]) * fraction
    )


def analyze_file(group, setting, path):
    """
    Calculate descriptive statistics for one BubbleRAN file.
    """

    bitrates = []
    dl_ack_total = 0
    dl_nack_total = 0
    row_count = 0

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            row_count += 1

            bitrate = parse_bitrate(row.get("dl_bitrate"))

            if bitrate is not None:
                bitrates.append(bitrate)

            try:
                dl_ack_total += int(float(row.get("dl_ack", 0) or 0))
            except ValueError:
                pass

            try:
                dl_nack_total += int(float(row.get("dl_nack", 0) or 0))
            except ValueError:
                pass

    active = [x for x in bitrates if x > 0]

    if not active:
        raise RuntimeError(
            f"No active DL bitrate samples found in {path}"
        )

    active_mbps = [x / 1e6 for x in active]

    total_dl_feedback = dl_ack_total + dl_nack_total

    if total_dl_feedback > 0:
        nack_share = (
            100.0 * dl_nack_total / total_dl_feedback
        )
    else:
        nack_share = float("nan")

    return {
        "parameter": group,
        "setting": setting,
        "total_rows": row_count,
        "active_samples": len(active),
        "active_percent": 100.0 * len(active) / row_count,
        "mean_dl_bitrate_mbps": statistics.mean(active_mbps),
        "p25_dl_bitrate_mbps": percentile(active_mbps, 0.25),
        "median_dl_bitrate_mbps": statistics.median(active_mbps),
        "p75_dl_bitrate_mbps": percentile(active_mbps, 0.75),
        "dl_nack_share_percent": nack_share,
    }


def save_csv(rows, path):
    fieldnames = [
        "parameter",
        "setting",
        "total_rows",
        "active_samples",
        "active_percent",
        "mean_dl_bitrate_mbps",
        "p25_dl_bitrate_mbps",
        "median_dl_bitrate_mbps",
        "p75_dl_bitrate_mbps",
        "dl_nack_share_percent",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def make_plot(rows, group, xlabel, output_stem):
    selected = [
        row for row in rows
        if row["parameter"] == group
    ]

    selected.sort(key=lambda x: x["setting"])

    x = [row["setting"] for row in selected]
    y = [
        row["median_dl_bitrate_mbps"]
        for row in selected
    ]

    plt.figure(figsize=(6.2, 4.0))
    plt.plot(x, y, marker="o")

    plt.xlabel(xlabel)
    plt.ylabel("Median DL bitrate (Mbps)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    png_path = RESULTS_DIR / f"{output_stem}.png"
    pdf_path = RESULTS_DIR / f"{output_stem}.pdf"

    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    return png_path, pdf_path


def format_row(row):
    return (
        f"{row['parameter']:8s} "
        f"{row['setting']:>5} | "
        f"rows={row['total_rows']:>4} | "
        f"active={row['active_percent']:6.2f}% | "
        f"median={row['median_dl_bitrate_mbps']:8.2f} Mbps | "
        f"mean={row['mean_dl_bitrate_mbps']:8.2f} Mbps | "
        f"P25={row['p25_dl_bitrate_mbps']:8.2f} | "
        f"P75={row['p75_dl_bitrate_mbps']:8.2f} | "
        f"DL NACK share={row['dl_nack_share_percent']:6.2f}%"
    )


# ============================================================
# Main experiment
# ============================================================

def main():

    rows = []
    log_lines = []

    header = [
        "=== V2 BUBBLERAN EMPIRICAL GROUNDING ===",
        f"Timestamp: {TIMESTAMP}",
        "",
        "Dataset:",
        "BubbleRAN RAN KPI & Configuration Dataset",
        "5G NR n78 laboratory measurements",
        "",
        "Purpose:",
        "Empirically examine measured downlink performance",
        "across transmit-gain and DL-PRB configuration datasets.",
        "",
        "Important methodological limitation:",
        "This experiment does NOT validate the V2 conflict detector.",
        "The recorded dataset does not provide matched",
        "T0 / TP / TR / TJ counterfactual outcomes from the same state.",
        "",
    ]

    log_lines.extend(header)

    print("\n".join(header))

    # --------------------------------------------------------
    # TX gain sweep
    # --------------------------------------------------------

    print("=== TX GAIN SWEEP ===")
    log_lines.append("=== TX GAIN SWEEP ===")

    for setting in TX_GAIN_SETTINGS:

        path = download_file(
            "tx_gain",
            setting
        )

        result = analyze_file(
            "tx_gain",
            setting,
            path
        )

        rows.append(result)

        line = format_row(result)

        print(line)
        log_lines.append(line)

    # --------------------------------------------------------
    # PRB sweep
    # --------------------------------------------------------

    print("\n=== DL PRB SWEEP ===")
    log_lines.extend([
        "",
        "=== DL PRB SWEEP ==="
    ])

    for setting in PRB_SETTINGS:

        path = download_file(
            "prb",
            setting
        )

        result = analyze_file(
            "prb",
            setting,
            path
        )

        rows.append(result)

        line = format_row(result)

        print(line)
        log_lines.append(line)

    # --------------------------------------------------------
    # Save tables
    # --------------------------------------------------------

    timestamped_csv = (
        RESULTS_DIR
        / f"v2_bubbleran_grounding_{TIMESTAMP}.csv"
    )

    latest_csv = (
        RESULTS_DIR
        / "v2_bubbleran_grounding_latest.csv"
    )

    save_csv(rows, timestamped_csv)
    save_csv(rows, latest_csv)

    # --------------------------------------------------------
    # Figures
    # --------------------------------------------------------

    tx_png, tx_pdf = make_plot(
        rows,
        "tx_gain",
        "Transmit gain setting (dB)",
        f"v2_bubbleran_tx_gain_{TIMESTAMP}",
    )

    prb_png, prb_pdf = make_plot(
        rows,
        "prb",
        "Configured DL PRBs",
        f"v2_bubbleran_prb_{TIMESTAMP}",
    )

    # Latest figure copies

    latest_tx_png = (
        RESULTS_DIR
        / "v2_bubbleran_tx_gain_latest.png"
    )

    latest_tx_pdf = (
        RESULTS_DIR
        / "v2_bubbleran_tx_gain_latest.pdf"
    )

    latest_prb_png = (
        RESULTS_DIR
        / "v2_bubbleran_prb_latest.png"
    )

    latest_prb_pdf = (
        RESULTS_DIR
        / "v2_bubbleran_prb_latest.pdf"
    )

    latest_tx_png.write_bytes(tx_png.read_bytes())
    latest_tx_pdf.write_bytes(tx_pdf.read_bytes())

    latest_prb_png.write_bytes(prb_png.read_bytes())
    latest_prb_pdf.write_bytes(prb_pdf.read_bytes())

    # --------------------------------------------------------
    # Interpretation summary
    # --------------------------------------------------------

    tx_rows = sorted(
        [r for r in rows if r["parameter"] == "tx_gain"],
        key=lambda r: r["setting"]
    )

    prb_rows = sorted(
        [r for r in rows if r["parameter"] == "prb"],
        key=lambda r: r["setting"]
    )

    tx_best = max(
        tx_rows,
        key=lambda r: r["median_dl_bitrate_mbps"]
    )

    prb_best = max(
        prb_rows,
        key=lambda r: r["median_dl_bitrate_mbps"]
    )

    summary = [
        "",
        "=== SUMMARY ===",
        (
            "Highest median TX-gain dataset: "
            f"{tx_best['setting']} -> "
            f"{tx_best['median_dl_bitrate_mbps']:.2f} Mbps"
        ),
        (
            "Highest median PRB dataset: "
            f"{prb_best['setting']} PRBs -> "
            f"{prb_best['median_dl_bitrate_mbps']:.2f} Mbps"
        ),
        "",
        "Interpretation:",
        (
            "The real 5G measurements show substantial changes in "
            "DL performance across transmit-gain and DL-PRB "
            "configuration datasets."
        ),
        (
            "The relationships are not assumed to be monotonic, "
            "and these observational/configuration sweeps are not "
            "used as matched counterfactual conflict experiments."
        ),
        (
            "They provide empirical grounding for the radio-control "
            "dimensions used in the V2 simulator."
        ),
    ]

    print("\n".join(summary))
    log_lines.extend(summary)

    # --------------------------------------------------------
    # Save terminal log
    # --------------------------------------------------------

    timestamped_log = (
        RESULTS_DIR
        / f"v2_bubbleran_grounding_{TIMESTAMP}_log.txt"
    )

    latest_log = (
        RESULTS_DIR
        / "v2_bubbleran_grounding_latest_log.txt"
    )

    log_text = "\n".join(log_lines) + "\n"

    timestamped_log.write_text(
        log_text,
        encoding="utf-8"
    )

    latest_log.write_text(
        log_text,
        encoding="utf-8"
    )

    print("\n=== FILES SAVED ===")
    print(timestamped_csv)
    print(timestamped_log)
    print(tx_png)
    print(tx_pdf)
    print(prb_png)
    print(prb_pdf)
    print("\nLatest copies also saved under results/.")


if __name__ == "__main__":
    main()