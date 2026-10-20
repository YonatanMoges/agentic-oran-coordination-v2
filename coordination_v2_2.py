# coordination_v2_2.py
#
# Deterministic mitigation coordinator for the
# negotiation-augmented agentic O-RAN architecture.
#
# Gemini provides only:
#
#     selected_policy
#     selected_strategy
#
# Deterministic code remains responsible for:
#
#     - conflict verification
#     - radio-level candidate generation
#     - throughput feasibility
#     - utility calculation
#     - final action selection
#
# Safety rule:
#
#     T(candidate) >= T0
#
# Important design properties:
#
# 1. All strategy families use the SAME normalization
#    reference for a given network state.
#
# 2. If Gemini fails and used_fallback=True, the system
#    falls back to the validated original four-candidate
#    deterministic coordinator.
#
# Core principle:
#
#     Gemini can change what the system tries,
#     but it cannot change what the system considers safe.


from copy import deepcopy


from coordination import (
    EPSILON,
    evaluate_interaction,
    classify_interaction,
    calculate_conflict_severity,
    proposed_coordination,
)


from agentic_supervisor import (
    get_policy_settings,
)


from mitigation_strategies import (
    validate_strategy_name,
)


from mitigation_candidate_generator import (
    create_original_candidate,
    create_power_only_candidate,
    create_resource_only_candidate,
    generate_candidates_for_strategy,
)


# ============================================================
# SUPERVISORY DECISION VALIDATION
# ============================================================

def validate_supervisory_decision(
    decision,
):
    """
    Validate bounded policy + strategy decision.
    """

    if not isinstance(
        decision,
        dict,
    ):
        raise ValueError(
            "Supervisory decision must be a dictionary."
        )


    if (
        "selected_policy"
        not in decision
    ):
        raise ValueError(
            "Supervisory decision is missing "
            "'selected_policy'."
        )


    if (
        "selected_strategy"
        not in decision
    ):
        raise ValueError(
            "Supervisory decision is missing "
            "'selected_strategy'."
        )


    # Raises ValueError if policy is unsupported.
    get_policy_settings(
        decision[
            "selected_policy"
        ]
    )


    if not validate_strategy_name(
        decision[
            "selected_strategy"
        ]
    ):

        raise ValueError(
            "Unsupported mitigation strategy: "
            f"{decision['selected_strategy']}"
        )


    return True


# ============================================================
# BASIC CANDIDATES
# ============================================================

def create_joint_candidate(
    power_proposal,
    resource_proposal,
):
    """
    First-round joint proposal.
    """

    return {
        "name": "joint",
        "source": "original_candidate",
        "strategy": "joint",

        "power": deepcopy(
            power_proposal
        ),

        "allocation": deepcopy(
            resource_proposal
        ),

        "metadata": {},
    }


# ============================================================
# STRATEGY CANDIDATE SET
# ============================================================

def build_strategy_candidate_set(
    selected_strategy,
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
):
    """
    Build the candidates allowed to compete under the
    selected mitigation strategy.

    The strategy controls candidate ELIGIBILITY.

    It does NOT control safety.
    """

    original = (
        create_original_candidate(
            current_power=(
                current_power
            ),
            current_allocation=(
                current_allocation
            ),
        )
    )


    power_only = (
        create_power_only_candidate(
            power_proposal=(
                power_proposal
            ),
            current_allocation=(
                current_allocation
            ),
        )
    )


    resource_only = (
        create_resource_only_candidate(
            current_power=(
                current_power
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    # --------------------------------------------------------
    # RETAIN ORIGINAL
    # --------------------------------------------------------

    if (
        selected_strategy
        == "retain_original"
    ):

        return [
            original
        ]


    # --------------------------------------------------------
    # PREFER POWER
    # --------------------------------------------------------

    if (
        selected_strategy
        == "prefer_power"
    ):

        return [
            original,
            power_only,
        ]


    # --------------------------------------------------------
    # PREFER RESOURCE
    # --------------------------------------------------------

    if (
        selected_strategy
        == "prefer_resource"
    ):

        return [
            original,
            resource_only,
        ]


    # --------------------------------------------------------
    # MODERATE POWER
    # --------------------------------------------------------

    if (
        selected_strategy
        == "moderate_power"
    ):

        negotiated = (
            generate_candidates_for_strategy(
                selected_strategy=(
                    selected_strategy
                ),
                current_power=(
                    current_power
                ),
                power_proposal=(
                    power_proposal
                ),
                current_allocation=(
                    current_allocation
                ),
                resource_proposal=(
                    resource_proposal
                ),
            )
        )


        return [
            original,
            resource_only,
            *negotiated,
        ]


    # --------------------------------------------------------
    # MODERATE RESOURCE
    # --------------------------------------------------------

    if (
        selected_strategy
        == "moderate_resource"
    ):

        negotiated = (
            generate_candidates_for_strategy(
                selected_strategy=(
                    selected_strategy
                ),
                current_power=(
                    current_power
                ),
                power_proposal=(
                    power_proposal
                ),
                current_allocation=(
                    current_allocation
                ),
                resource_proposal=(
                    resource_proposal
                ),
            )
        )


        return [
            original,
            power_only,
            *negotiated,
        ]


    # --------------------------------------------------------
    # REVISE BOTH
    # --------------------------------------------------------

    if (
        selected_strategy
        == "revise_both"
    ):

        negotiated = (
            generate_candidates_for_strategy(
                selected_strategy=(
                    selected_strategy
                ),
                current_power=(
                    current_power
                ),
                power_proposal=(
                    power_proposal
                ),
                current_allocation=(
                    current_allocation
                ),
                resource_proposal=(
                    resource_proposal
                ),
            )
        )


        return [
            original,
            power_only,
            resource_only,
            *negotiated,
        ]


    raise RuntimeError(
        "Validated mitigation strategy has no mapping."
    )


# ============================================================
# CANDIDATE IDENTITY / DEDUPLICATION
# ============================================================

def candidate_key(
    candidate,
):
    """
    Create a hashable identity for a radio configuration.

    Candidate names do not matter here.

    Two candidates are identical if their Power and Resource
    configurations are identical.
    """

    power_key = tuple(
        sorted(
            (
                bs,
                float(value),
            )
            for bs, value
            in candidate[
                "power"
            ].items()
        )
    )


    allocation_key = tuple(
        sorted(
            candidate[
                "allocation"
            ].items()
        )
    )


    return (
        power_key,
        allocation_key,
    )


def deduplicate_candidates(
    candidates,
):
    """
    Remove physically identical radio configurations.
    """

    unique = []

    seen = set()


    for candidate in candidates:

        key = candidate_key(
            candidate
        )


        if key in seen:

            continue


        seen.add(
            key
        )


        unique.append(
            candidate
        )


    return unique


# ============================================================
# COMPLETE BOUNDED CANDIDATE UNIVERSE
# ============================================================

def build_complete_candidate_universe(
    current_power,
    power_proposal,
    current_allocation,
    resource_proposal,
):
    """
    Build the complete bounded action universe used ONLY
    to establish common normalization references.

    This does NOT mean all candidates are eligible for final
    selection.

    Gemini's selected strategy still determines which subset
    may compete.

    Universe includes:

        original
        power_only
        resource_only
        joint
        moderate_power family
        moderate_resource family
        revise_both family
    """

    original = (
        create_original_candidate(
            current_power=(
                current_power
            ),
            current_allocation=(
                current_allocation
            ),
        )
    )


    power_only = (
        create_power_only_candidate(
            power_proposal=(
                power_proposal
            ),
            current_allocation=(
                current_allocation
            ),
        )
    )


    resource_only = (
        create_resource_only_candidate(
            current_power=(
                current_power
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    joint = (
        create_joint_candidate(
            power_proposal=(
                power_proposal
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    moderate_power = (
        generate_candidates_for_strategy(
            selected_strategy=(
                "moderate_power"
            ),
            current_power=(
                current_power
            ),
            power_proposal=(
                power_proposal
            ),
            current_allocation=(
                current_allocation
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    moderate_resource = (
        generate_candidates_for_strategy(
            selected_strategy=(
                "moderate_resource"
            ),
            current_power=(
                current_power
            ),
            power_proposal=(
                power_proposal
            ),
            current_allocation=(
                current_allocation
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    revise_both = (
        generate_candidates_for_strategy(
            selected_strategy=(
                "revise_both"
            ),
            current_power=(
                current_power
            ),
            power_proposal=(
                power_proposal
            ),
            current_allocation=(
                current_allocation
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    complete = [
        original,
        power_only,
        resource_only,
        joint,
        *moderate_power,
        *moderate_resource,
        *revise_both,
    ]


    return deduplicate_candidates(
        complete
    )


# ============================================================
# NORMALIZATION REFERENCES
# ============================================================

def calculate_shared_normalization(
    env,
    complete_candidate_universe,
):
    """
    Evaluate the complete bounded candidate universe and
    obtain one common Tmax and Emax.

    Every strategy uses these same values.
    """

    if not complete_candidate_universe:

        raise ValueError(
            "Complete candidate universe cannot be empty."
        )


    results = []


    for candidate in (
        complete_candidate_universe
    ):

        result = env.evaluate_action(
            candidate[
                "power"
            ],
            candidate[
                "allocation"
            ],
        )


        results.append(
            result
        )


    max_throughput = max(
        result[
            "throughput"
        ]
        for result in results
    )


    max_energy = max(
        result[
            "energy"
        ]
        for result in results
    )


    return (
        max_throughput,
        max_energy,
    )


# ============================================================
# RADIO EVALUATION
# ============================================================

def evaluate_candidate_family(
    env,
    candidates,
    baseline_throughput,
    throughput_weight,
    energy_weight,
    normalization_max_throughput,
    normalization_max_energy,
):
    """
    Evaluate the Gemini-selected candidate family.

    IMPORTANT:

    Utility normalization comes from the COMPLETE bounded
    candidate universe, not from the selected strategy subset.

    Therefore the same physical action receives the same
    utility score under the same policy and network state.
    """

    if not candidates:

        raise ValueError(
            "Candidate family cannot be empty."
        )


    if (
        throughput_weight < 0
        or energy_weight < 0
    ):

        raise ValueError(
            "Utility weights must be non-negative."
        )


    if abs(
        (
            throughput_weight
            + energy_weight
        )
        - 1.0
    ) > 1e-9:

        raise ValueError(
            "Utility weights must sum to 1.0."
        )


    if (
        normalization_max_throughput
        <= 0
    ):

        raise ValueError(
            "Shared maximum throughput must be positive."
        )


    if (
        normalization_max_energy
        <= 0
    ):

        raise ValueError(
            "Shared maximum energy must be positive."
        )


    evaluated = []


    for candidate in candidates:

        result = env.evaluate_action(
            candidate[
                "power"
            ],
            candidate[
                "allocation"
            ],
        )


        throughput = (
            result[
                "throughput"
            ]
        )


        energy = (
            result[
                "energy"
            ]
        )


        normalized_throughput = (
            throughput
            / normalization_max_throughput
        )


        normalized_energy = (
            energy
            / normalization_max_energy
        )


        utility = (
            throughput_weight
            * normalized_throughput
            -
            energy_weight
            * normalized_energy
        )


        evaluated.append({

            **deepcopy(
                candidate
            ),

            "result": result,

            "throughput_feasible": (
                throughput
                + EPSILON
                >= baseline_throughput
            ),

            "normalized_throughput": (
                normalized_throughput
            ),

            "normalized_energy": (
                normalized_energy
            ),

            "utility": (
                utility
            ),
        })


    return evaluated


# ============================================================
# FINAL SELECTION
# ============================================================

def select_best_feasible_candidate(
    evaluated_candidates,
):
    """
    Select highest-utility throughput-feasible candidate.
    """

    best = None


    for item in (
        evaluated_candidates
    ):

        if not item[
            "throughput_feasible"
        ]:

            continue


        if (
            best is None
            or item[
                "utility"
            ]
            > best[
                "utility"
            ]
            + EPSILON
        ):

            best = item


    if best is None:

        raise RuntimeError(
            "No throughput-feasible candidate was found."
        )


    return best


# ============================================================
# GEMINI FAILURE FALLBACK
# ============================================================

def execute_deterministic_fallback(
    supervisory_decision,
    power_message,
    resource_message,
    env,
    current_power,
    current_allocation,
):
    """
    If Gemini is unavailable or invalid, fall back to the
    original validated deterministic four-candidate
    coordination mechanism.

    The policy contained in the fallback decision is still
    used to supply the deterministic utility weights.

    Current Gemini fallback policy:
        balanced
    """

    selected_policy = (
        supervisory_decision[
            "selected_policy"
        ]
    )


    policy_settings = (
        get_policy_settings(
            selected_policy
        )
    )


    (
        final_power,
        final_allocation,
        original_log,

    ) = proposed_coordination(

        power_message=(
            power_message
        ),

        resource_message=(
            resource_message
        ),

        env=env,

        current_power=(
            current_power
        ),

        current_allocation=(
            current_allocation
        ),

        throughput_weight=(
            policy_settings[
                "throughput_weight"
            ]
        ),

        energy_weight=(
            policy_settings[
                "energy_weight"
            ]
        ),
    )


    log = {

        "coordination_type": (
            "deterministic_fallback"
        ),

        "gemini_fallback": True,

        "fallback_reason": (
            supervisory_decision.get(
                "reason"
            )
        ),

        "selected_policy": (
            selected_policy
        ),

        "selected_strategy": None,

        "final_power": deepcopy(
            final_power
        ),

        "final_allocation": deepcopy(
            final_allocation
        ),

        "original_coordinator_log": (
            original_log
        ),
    }


    return (
        final_power,
        final_allocation,
        log,
    )


# ============================================================
# MAIN MITIGATION COORDINATOR
# ============================================================

def coordinate_with_mitigation(
    supervisory_decision,
    power_message,
    resource_message,
    env,
    current_power,
    current_allocation,
):
    """
    Execute one bounded supervisory decision.

    If Gemini failed:

        original deterministic four-candidate coordinator

    Otherwise:

        verify interaction
            ↓
        selected policy + strategy
            ↓
        shared normalization universe
            ↓
        selected strategy candidate family
            ↓
        throughput safety gate
            ↓
        policy-weighted utility
            ↓
        final safe candidate
    """

    validate_supervisory_decision(
        supervisory_decision
    )


    # ========================================================
    # GRACEFUL GEMINI FAILURE
    # ========================================================

    if supervisory_decision.get(
        "used_fallback",
        False,
    ):

        return execute_deterministic_fallback(
            supervisory_decision=(
                supervisory_decision
            ),
            power_message=(
                power_message
            ),
            resource_message=(
                resource_message
            ),
            env=env,
            current_power=(
                current_power
            ),
            current_allocation=(
                current_allocation
            ),
        )


    selected_policy = (
        supervisory_decision[
            "selected_policy"
        ]
    )


    selected_strategy = (
        supervisory_decision[
            "selected_strategy"
        ]
    )


    policy_settings = (
        get_policy_settings(
            selected_policy
        )
    )


    throughput_weight = (
        policy_settings[
            "throughput_weight"
        ]
    )


    energy_weight = (
        policy_settings[
            "energy_weight"
        ]
    )


    power_proposal = deepcopy(
        power_message[
            "proposal"
        ]
    )


    resource_proposal = deepcopy(
        resource_message[
            "proposal"
        ]
    )


    # ========================================================
    # FIRST-ROUND INTERACTION
    # ========================================================

    interaction = (
        evaluate_interaction(
            env=env,
            current_power=(
                current_power
            ),
            current_allocation=(
                current_allocation
            ),
            power_proposal=(
                power_proposal
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    classification = (
        classify_interaction(
            interaction
        )
    )


    t0 = (
        interaction[
            "original"
        ][
            "throughput"
        ]
    )


    tp = (
        interaction[
            "power_only"
        ][
            "throughput"
        ]
    )


    tr = (
        interaction[
            "resource_only"
        ][
            "throughput"
        ]
    )


    tj = (
        interaction[
            "joint"
        ][
            "throughput"
        ]
    )


    # ========================================================
    # SAFE JOINT
    # ========================================================

    if (
        classification
        == "safe_joint"
    ):

        final_power = deepcopy(
            power_proposal
        )


        final_allocation = deepcopy(
            resource_proposal
        )


        final_result = (
            interaction[
                "joint"
            ]
        )


        log = {

            "coordination_type": (
                "agentic_mitigation"
            ),

            "interaction_classification": (
                classification
            ),

            "mitigation_triggered": False,

            "selected_policy": (
                selected_policy
            ),

            "selected_strategy": None,

            "throughput_comparison": {
                "T0": t0,
                "TP": tp,
                "TR": tr,
                "TJ": tj,
            },

            "final_candidate": (
                "joint"
            ),

            "final_throughput": (
                final_result[
                    "throughput"
                ]
            ),

            "final_energy": (
                final_result[
                    "energy"
                ]
            ),

            "throughput_feasible": (
                final_result[
                    "throughput"
                ]
                + EPSILON
                >= t0
            ),

            "candidate_evaluations": [],
        }


        return (
            final_power,
            final_allocation,
            log,
        )


    # ========================================================
    # CURRENT GEMINI MITIGATION SCOPE:
    # CONFIRMED INDIRECT CONFLICTS
    # ========================================================

    if (
        classification
        != "indirect_conflict"
    ):

        raise ValueError(
            "Agentic mitigation strategy was requested "
            "for an interaction classified as "
            f"'{classification}'. "
            "The current Gemini mitigation layer is "
            "designed for confirmed indirect conflicts."
        )


    severity = (
        calculate_conflict_severity(
            interaction
        )
    )


    # ========================================================
    # COMPLETE ACTION UNIVERSE
    #
    # Used ONLY to establish common normalization.
    # ========================================================

    complete_universe = (
        build_complete_candidate_universe(
            current_power=(
                current_power
            ),
            power_proposal=(
                power_proposal
            ),
            current_allocation=(
                current_allocation
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    (
        shared_tmax,
        shared_emax,

    ) = calculate_shared_normalization(
        env=env,
        complete_candidate_universe=(
            complete_universe
        ),
    )


    # ========================================================
    # GEMINI-SELECTED STRATEGY FAMILY
    # ========================================================

    candidates = (
        build_strategy_candidate_set(
            selected_strategy=(
                selected_strategy
            ),
            current_power=(
                current_power
            ),
            power_proposal=(
                power_proposal
            ),
            current_allocation=(
                current_allocation
            ),
            resource_proposal=(
                resource_proposal
            ),
        )
    )


    # ========================================================
    # DETERMINISTIC EVALUATION
    # ========================================================

    evaluated = (
        evaluate_candidate_family(
            env=env,
            candidates=(
                candidates
            ),
            baseline_throughput=(
                t0
            ),
            throughput_weight=(
                throughput_weight
            ),
            energy_weight=(
                energy_weight
            ),
            normalization_max_throughput=(
                shared_tmax
            ),
            normalization_max_energy=(
                shared_emax
            ),
        )
    )


    best = (
        select_best_feasible_candidate(
            evaluated
        )
    )


    final_power = deepcopy(
        best[
            "power"
        ]
    )


    final_allocation = deepcopy(
        best[
            "allocation"
        ]
    )


    # ========================================================
    # AUDIT LOG
    # ========================================================

    candidate_log = []


    for item in evaluated:

        candidate_log.append({

            "name": (
                item[
                    "name"
                ]
            ),

            "source": (
                item[
                    "source"
                ]
            ),

            "strategy": (
                item[
                    "strategy"
                ]
            ),

            "throughput": round(
                item[
                    "result"
                ][
                    "throughput"
                ],
                6,
            ),

            "energy": round(
                item[
                    "result"
                ][
                    "energy"
                ],
                6,
            ),

            "normalized_throughput": round(
                item[
                    "normalized_throughput"
                ],
                6,
            ),

            "normalized_energy": round(
                item[
                    "normalized_energy"
                ],
                6,
            ),

            "utility": round(
                item[
                    "utility"
                ],
                6,
            ),

            "throughput_feasible": (
                item[
                    "throughput_feasible"
                ]
            ),

            "metadata": deepcopy(
                item[
                    "metadata"
                ]
            ),
        })


    log = {

        "coordination_type": (
            "agentic_mitigation"
        ),

        "interaction_classification": (
            classification
        ),

        "mitigation_triggered": True,

        "conflict_severity": round(
            severity,
            6,
        ),

        "throughput_comparison": {
            "T0": t0,
            "TP": tp,
            "TR": tr,
            "TJ": tj,
        },

        "selected_policy": (
            selected_policy
        ),

        "utility_weights": {
            "throughput": (
                throughput_weight
            ),
            "energy": (
                energy_weight
            ),
        },

        "selected_strategy": (
            selected_strategy
        ),

        "shared_normalization": {
            "Tmax": (
                shared_tmax
            ),
            "Emax": (
                shared_emax
            ),
            "universe_size": len(
                complete_universe
            ),
        },

        "supervisor_used_fallback": False,

        "final_candidate": (
            best[
                "name"
            ]
        ),

        "final_candidate_source": (
            best[
                "source"
            ]
        ),

        "final_power": deepcopy(
            final_power
        ),

        "final_allocation": deepcopy(
            final_allocation
        ),

        "final_throughput": (
            best[
                "result"
            ][
                "throughput"
            ]
        ),

        "final_energy": (
            best[
                "result"
            ][
                "energy"
            ]
        ),

        "final_utility": (
            best[
                "utility"
            ]
        ),

        "throughput_feasible": (
            best[
                "throughput_feasible"
            ]
        ),

        "candidate_count": len(
            evaluated
        ),

        "candidate_evaluations": (
            candidate_log
        ),
    }


    return (
        final_power,
        final_allocation,
        log,
    )