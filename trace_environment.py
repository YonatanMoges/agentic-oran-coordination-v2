from pathlib import Path

from environment import ORANEnvironment
from trace_loader import load_trial
from config import RBGS


class TraceDrivenORANEnvironment(ORANEnvironment):
    """
    O-RAN environment driven by measured UE KPI traces instead of
    synthetic scenario transitions.

    The dataset supplies the exogenous network state at each trace step.
    Existing ORANEnvironment methods continue to evaluate candidate
    power/resource-allocation actions on that state.

    Important:
    - trace rows are treated as externally observed network conditions;
    - actions affect the KPI evaluation for the current step;
    - the next state is taken from the next measured trace observation;
    - therefore this is a trace-replay validation environment, not a
      learned model of how actions alter future real-world network states.

    The external dataset and the synthetic simulator use different
    numerical ranges. Therefore, measured aggregate demand and throughput
    are explicitly mapped onto the approximate decision scale expected by
    the existing PowerAgent.

    The normalization is applied only to the aggregate state supplied to
    the PowerAgent. Per-UE demand values remain trace-derived so that the
    ResourceAgent can continue comparing relative UE demand directly.
    """

    # ------------------------------------------------------------------
    # Trace-to-agent calibration anchors
    # ------------------------------------------------------------------
    #
    # These anchors were derived from the initial mixed O-RAN trace
    # users_1_1_2/Trial_5.
    #
    # Aggregate demand distribution:
    # P25  ~= 153
    # P50  ~= 506
    # P95  ~= 7876
    #
    # These values are mapped onto the semantic range already used by
    # PowerAgent:
    #
    #   < 40     relatively low demand
    #   40--60   moderate demand
    #   > 60     high demand
    #
    # This is an interface normalization rather than a physical unit
    # conversion.
    DEMAND_NORMALIZATION_POINTS = (
        (0.0, 0.0),
        (153.0, 40.0),
        (506.0, 60.0),
        (7876.15, 100.0),
    )

    # Measured downlink throughput distribution:
    #
    # P25 ~= 0.0948 Mbps
    # P50 ~= 0.2878 Mbps
    # P75 ~= 1.8451 Mbps
    # P95 ~= 5.5879 Mbps
    #
    # These measurements are mapped onto the approximate throughput
    # decision range expected by PowerAgent.
    THROUGHPUT_NORMALIZATION_POINTS = (
        (0.0, 0.0),
        (0.0948, 5.0),
        (0.287776, 10.0),
        (1.845102, 15.0),
        (5.587863, 25.0),
        (38.144, 30.0),
    )

    def __init__(
        self,
        trial_directory,
        buffer_scale=1000.0,
        channel_scale=2.0,
        prb_demand_scale=1.0,
    ):
        self.trial_directory = Path(trial_directory)

        self.trace, self.metadata = load_trial(
            self.trial_directory
        )

        if self.trace.empty:
            raise ValueError(
                f"No synchronized observations found in "
                f"{self.trial_directory}"
            )

        self.buffer_scale = float(buffer_scale)
        self.channel_scale = float(channel_scale)
        self.prb_demand_scale = float(
            prb_demand_scale
        )

        if self.buffer_scale <= 0:
            raise ValueError(
                "buffer_scale must be greater than zero."
            )

        if self.channel_scale <= 0:
            raise ValueError(
                "channel_scale must be greater than zero."
            )

        if self.prb_demand_scale <= 0:
            raise ValueError(
                "prb_demand_scale must be greater than zero."
            )

        self.scenario = "trace_driven"
        self.scenario_config = None

        self.rbgs = list(RBGS)

        self.current_trace_index = 0
        self.users = {}

        self._load_trace_row(
            self.current_trace_index
        )

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    def _dataset_value(
        self,
        row,
        ue_name,
        field,
    ):
        column = f"{ue_name}_{field}"

        if column not in row.index:
            raise KeyError(
                f"Expected trace column '{column}' "
                f"was not found."
            )

        return row[column]

    @staticmethod
    def _piecewise_linear_map(
        value,
        points,
    ):
        """
        Map a value between explicitly defined calibration anchors using
        piecewise-linear interpolation.

        Values below the first anchor are clipped to the first mapped
        value. Values above the final anchor are clipped to the final
        mapped value.
        """
        value = float(value)

        if value <= points[0][0]:
            return float(points[0][1])

        if value >= points[-1][0]:
            return float(points[-1][1])

        for index in range(
            len(points) - 1
        ):
            x1, y1 = points[index]
            x2, y2 = points[index + 1]

            if x1 <= value <= x2:
                if x2 == x1:
                    return float(y1)

                fraction = (
                    (value - x1)
                    / (x2 - x1)
                )

                return float(
                    y1
                    + fraction
                    * (y2 - y1)
                )

        return float(points[-1][1])

    # ------------------------------------------------------------------
    # Per-UE trace mappings
    # ------------------------------------------------------------------

    def _map_channel_quality(
        self,
        dl_cqi,
    ):
        """
        Map measured downlink CQI into the simulator's positive
        channel-quality scale.

        CQI is retained proportionally rather than transformed using
        a learned model. A scale factor is exposed explicitly so that
        sensitivity analysis can later test this assumption.
        """
        return max(
            1.0,
            float(dl_cqi)
            * self.channel_scale,
        )

    def _map_buffer(
        self,
        dl_buffer_bytes,
        requested_prbs,
    ):
        """
        Map measured traffic/resource demand into the simulator's
        per-UE queue-demand proxy.

        Raw downlink buffer bytes are scaled to the simulator range.
        Requested PRBs are also included because measured traces may
        report zero DL buffer while the UE is actively requesting radio
        resources.

        This value is intentionally NOT normalized to the PowerAgent
        decision scale. It preserves relative per-UE demand for the
        ResourceAgent.

        This is an explicit demand proxy rather than a physical unit
        conversion.
        """
        buffer_component = (
            max(
                0.0,
                float(dl_buffer_bytes),
            )
            / self.buffer_scale
        )

        prb_component = (
            max(
                0.0,
                float(requested_prbs),
            )
            * self.prb_demand_scale
        )

        return max(
            buffer_component,
            prb_component,
        )

    # ------------------------------------------------------------------
    # PowerAgent interface normalization
    # ------------------------------------------------------------------

    def _normalize_poweragent_buffer(
        self,
        raw_aggregate_buffer,
    ):
        """
        Convert trace-derived aggregate demand onto the approximate
        0--100 decision scale expected by PowerAgent.
        """
        return self._piecewise_linear_map(
            raw_aggregate_buffer,
            self.DEMAND_NORMALIZATION_POINTS,
        )

    def _normalize_poweragent_throughput(
        self,
        measured_throughput,
    ):
        """
        Convert measured aggregate DL throughput onto the approximate
        decision scale expected by PowerAgent.

        The original measured throughput remains separately available
        in the trace state for reporting and validation.
        """
        return self._piecewise_linear_map(
            measured_throughput,
            self.THROUGHPUT_NORMALIZATION_POINTS,
        )

    # ------------------------------------------------------------------
    # Trace loading
    # ------------------------------------------------------------------

    def _load_trace_row(
        self,
        index,
    ):
        """
        Replace the persistent UE state with one synchronized measured
        KPI observation.
        """
        if (
            index < 0
            or index >= len(self.trace)
        ):
            raise IndexError(
                f"Trace index {index} is outside "
                f"the available range "
                f"0..{len(self.trace) - 1}."
            )

        row = self.trace.iloc[index]

        new_users = {}

        for _, meta in self.metadata.iterrows():
            ue_name = meta["ue"]

            dl_buffer = self._dataset_value(
                row,
                ue_name,
                "dl_buffer",
            )

            dl_cqi = self._dataset_value(
                row,
                ue_name,
                "dl_cqi",
            )

            measured_throughput = (
                self._dataset_value(
                    row,
                    ue_name,
                    "throughput",
                )
            )

            requested_prbs = (
                self._dataset_value(
                    row,
                    ue_name,
                    "requested_prbs",
                )
            )

            granted_prbs = (
                self._dataset_value(
                    row,
                    ue_name,
                    "granted_prbs",
                )
            )

            ul_sinr = self._dataset_value(
                row,
                ue_name,
                "ul_sinr",
            )

            new_users[
                ue_name
            ] = self._make_user(
                channel_quality=(
                    self._map_channel_quality(
                        dl_cqi
                    )
                ),
                buffer=self._map_buffer(
                    dl_buffer,
                    requested_prbs,
                ),
                arrival_rate=0.0,
                previous_throughput=max(
                    0.0,
                    float(
                        measured_throughput
                    ),
                ),
            )

            # Preserve measured trace KPIs separately so that they are
            # available for validation without changing the interface
            # expected by the existing agents.

            new_users[
                ue_name
            ]["slice_id"] = int(
                meta["slice_id"]
            )

            new_users[
                ue_name
            ]["slice_name"] = (
                meta["slice_name"]
            )

            new_users[
                ue_name
            ]["measured_dl_cqi"] = float(
                dl_cqi
            )

            new_users[
                ue_name
            ]["measured_ul_sinr"] = float(
                ul_sinr
            )

            new_users[
                ue_name
            ][
                "measured_throughput"
            ] = max(
                0.0,
                float(
                    measured_throughput
                ),
            )

            new_users[
                ue_name
            ][
                "requested_prbs"
            ] = max(
                0.0,
                float(
                    requested_prbs
                ),
            )

            new_users[
                ue_name
            ][
                "granted_prbs"
            ] = max(
                0.0,
                float(
                    granted_prbs
                ),
            )

            new_users[
                ue_name
            ][
                "raw_dl_buffer_bytes"
            ] = max(
                0.0,
                float(
                    dl_buffer
                ),
            )

        self.users = new_users
        self.current_timestamp = int(
            row["Timestamp"]
        )

    # ------------------------------------------------------------------
    # Trace progression
    # ------------------------------------------------------------------

    def update_network_state(self):
        """
        Advance to the next measured trace observation.

        Unlike ORANEnvironment, this method introduces no random channel
        or traffic variation.
        """
        next_index = (
            self.current_trace_index
            + 1
        )

        if next_index >= len(self.trace):
            return False

        self.current_trace_index = (
            next_index
        )

        self._load_trace_row(
            self.current_trace_index
        )

        return True

    def has_next_trace_step(self):
        return (
            self.current_trace_index + 1
            < len(self.trace)
        )

    def get_trace_progress(self):
        return {
            "current_index": (
                self.current_trace_index
            ),
            "total_rows": len(
                self.trace
            ),
            "timestamp": (
                self.current_timestamp
            ),
            "has_next": (
                self.has_next_trace_step()
            ),
        }

    # ------------------------------------------------------------------
    # Measured KPI aggregation
    # ------------------------------------------------------------------

    def _measured_total_throughput(
        self,
    ):
        return sum(
            user[
                "measured_throughput"
            ]
            for user
            in self.users.values()
        )

    def _measured_interference_proxy(
        self,
    ):
        """
        Use inverse average measured uplink SINR as a simple
        trace-derived interference proxy.

        This is an observational interface proxy for PowerAgent rather
        than a physical interference reconstruction.

        Conflict detection itself uses the predicted consequence of the
        candidate joint action from evaluate_action().
        """
        sinr_values = [
            user["measured_ul_sinr"]
            for user
            in self.users.values()
            if user[
                "measured_ul_sinr"
            ] > 0
        ]

        if not sinr_values:
            return 0.0

        avg_sinr = (
            sum(sinr_values)
            / len(sinr_values)
        )

        return (
            10.0
            / avg_sinr
        )

    def _aggregate_buffer_proxy(
        self,
    ):
        """
        Aggregate current UE demand.

        Mean demand across active UEs is used so that the aggregate value
        does not automatically increase solely because the number of UEs
        increases.

        This method returns the RAW trace-derived aggregate demand.
        Normalization for PowerAgent is performed separately.
        """
        active_buffers = [
            user["buffer"]
            for user
            in self.users.values()
            if user["buffer"] > 0
        ]

        if not active_buffers:
            return 0.0

        return (
            sum(active_buffers)
            / len(active_buffers)
        )

    def _aggregate_channel_quality(
        self,
    ):
        """
        Aggregate measured channel quality across currently active UEs.
        """
        active_channel_values = [
            user["channel_quality"]
            for user
            in self.users.values()
            if user["buffer"] > 0
        ]

        if not active_channel_values:
            channel_values = [
                user["channel_quality"]
                for user
                in self.users.values()
            ]

            if not channel_values:
                return 10.0

            return (
                sum(channel_values)
                / len(channel_values)
            )

        return (
            sum(active_channel_values)
            / len(
                active_channel_values
            )
        )

    # ------------------------------------------------------------------
    # Agent-visible state
    # ------------------------------------------------------------------

    def get_state(self):
        state = super().get_state()

        measured_throughput = (
            self._measured_total_throughput()
        )

        raw_buffer_proxy = (
            self._aggregate_buffer_proxy()
        )

        normalized_throughput = (
            self._normalize_poweragent_throughput(
                measured_throughput
            )
        )

        normalized_buffer = (
            self._normalize_poweragent_buffer(
                raw_buffer_proxy
            )
        )

        # Values used by the existing PowerAgent decision rules.
        state["throughput"] = (
            normalized_throughput
        )

        state["buffer"] = (
            normalized_buffer
        )

        state["channel_quality"] = (
            self._aggregate_channel_quality()
        )

        state["interference"] = (
            self._measured_interference_proxy()
        )

        # Preserve the original measured / pre-normalization quantities
        # separately for analysis and reporting.
        state["measured_throughput"] = (
            measured_throughput
        )

        state[
            "raw_aggregate_buffer_proxy"
        ] = raw_buffer_proxy

        state[
            "normalized_throughput"
        ] = normalized_throughput

        state[
            "normalized_buffer"
        ] = normalized_buffer

        state["trace"] = {
            "trial_directory": str(
                self.trial_directory
            ),
            "trace_index": (
                self.current_trace_index
            ),
            "timestamp": (
                self.current_timestamp
            ),
            "total_rows": len(
                self.trace
            ),
        }

        return state