import warnings
from pathlib import Path

import numpy as np
import pytest

from epydemix.model import EpiModel, simulate
from epydemix.model.epimodel import compute_mediated_transition_rate
from epydemix.model.predefined_models import create_sir
from epydemix.population import Population


def test_non_living_from_constructor():
    m = EpiModel(compartments=["S", "I", "R", "Dead"], non_living=["Dead"])
    assert m.non_living == {"Dead"}
    assert m.living_compartments == ["S", "I", "R"]


def test_non_living_from_add_compartments():
    m = EpiModel(compartments=["S", "I"])
    m.add_compartments(["Dead"], alive=False)
    m.add_compartments("R")
    assert m.non_living == {"Dead"}


def test_non_living_unknown_compartment_rejected():
    with pytest.raises(ValueError, match="Dead"):
        EpiModel(compartments=["S", "I"], non_living=["Dead"])


def test_default_has_no_non_living():
    assert EpiModel(compartments=["S", "I"]).non_living == set()


def test_remove_compartment_updates_non_living():
    m = EpiModel(compartments=["S", "I", "Dead"], non_living=["Dead"])
    m.remove_compartment("Dead")
    assert m.non_living == set()
    m.add_compartments("Dead")  # re-added as living
    assert m.non_living == set()


def test_clear_compartments_empties_non_living():
    m = EpiModel(compartments=["S", "Dead"], non_living=["Dead"])
    m.clear_compartments()
    assert m.non_living == set()


def test_copy_non_living_is_independent():
    m = EpiModel(compartments=["S", "Dead"], non_living=["Dead"])
    c = m.copy()
    c.remove_compartment("Dead")
    assert m.non_living == {"Dead"}


REFERENCE_FIXTURE = Path(__file__).parent / "fixtures" / "sir_seed42_reference.npz"


def _hand_built_population(sizes, contacts):
    pop = Population()
    pop.add_population(sizes, Nk_names=[f"g{i}" for i in range(len(sizes))])
    pop.add_contact_matrix(np.array(contacts))
    return pop


def _reference_trajectory():
    """2-group SIR, seed 42. The reference fixture was generated from this on pre-change code."""
    model = create_sir(transmission_rate=0.05, recovery_rate=0.1)
    model.set_population(_hand_built_population([6000, 4000], [[2.0, 1.0], [1.0, 3.0]]))
    return simulate(
        model,
        start_date="2023-01-01",
        end_date="2023-03-01",
        initial_conditions_dict={
            "Susceptible": np.array([5990, 3995]),
            "Infected": np.array([10, 5]),
            "Recovered": np.array([0, 0]),
        },
        rng=42,
    )


def _recording_kind(record):
    def rate(params, data):
        record.append(np.array(data["pop_sizes"], dtype=float))
        return 0.0

    return rate


def _death_model(non_living):
    model = EpiModel(
        compartments=["S", "I", "R", "Dead"],
        non_living=non_living,
        parameters={"beta": 0.3},
    )
    model.add_transition("S", "I", params=("beta", "I"), kind="mediated")
    model.add_transition("I", "Dead", params=0.5, kind="spontaneous")
    record = []
    model.register_transition_kind("record", _recording_kind(record))
    model.add_transition("S", "R", kind="record", params=None)
    model.set_population(_hand_built_population([600, 400], [[1.0, 0.5], [0.5, 1.0]]))
    return model, record


def _death_run(non_living):
    model, record = _death_model(non_living)
    traj = simulate(
        model,
        start_date="2023-01-01",
        end_date="2023-01-11",
        initial_conditions_dict={
            "S": np.array([500, 300]),
            "I": np.array([50, 50]),
            "R": np.array([0, 0]),
            "Dead": np.array([50, 50]),
        },
        rng=1,
    )
    return traj, record


def test_unchanged_output_without_non_living():
    traj = _reference_trajectory()
    ref = np.load(REFERENCE_FIXTURE)
    for key, arr in traj.compartments.items():
        np.testing.assert_array_equal(arr, ref[f"compartments/{key}"])
    for key, arr in traj.transitions.items():
        np.testing.assert_array_equal(arr, ref[f"transitions/{key}"])


def test_pop_sizes_is_Nk_without_non_living():
    record = []
    model = create_sir(transmission_rate=0.05, recovery_rate=0.1)
    model.set_population(_hand_built_population([6000, 4000], [[2.0, 1.0], [1.0, 3.0]]))

    def kind(params, data):
        assert data["pop_sizes"] is model.population.Nk
        record.append(np.array(data["pop_sizes"], dtype=float))
        return 0.0

    model.register_transition_kind("record", kind)
    model.add_transition("Susceptible", "Recovered", kind="record", params=None)
    simulate(
        model,
        start_date="2023-01-01",
        end_date="2023-01-06",
        initial_conditions_dict={
            "Susceptible": np.array([5990, 3995]),
            "Infected": np.array([10, 5]),
            "Recovered": np.array([0, 0]),
        },
        rng=3,
    )
    assert record
    for r in record:
        np.testing.assert_array_equal(r, model.population.Nk)


def test_dead_excluded_from_pop_sizes():
    traj, record = _death_run(["Dead"])
    assert np.array_equal(record[0], [550, 350])
    for t in range(1, len(record)):
        for g, name in enumerate(["g0", "g1"]):
            living = sum(
                traj.compartments[f"{c}_{name}"][t - 1] for c in ["S", "I", "R"]
            )
            assert record[t][g] == living


def test_unmarked_dead_still_counts():
    _, record = _death_run(None)
    assert record
    for r in record:
        np.testing.assert_array_equal(r, [600, 400])


def test_zero_size_group_gives_zero_rate():
    data = {
        "parameters": {},
        "t": 0,
        "comp_indices": {"S": 0, "Dead": 1},
        "contact_matrix": {"overall": np.ones((2, 2))},
        "pop": np.array([[90.0, 0.0], [10.0, 5.0]]),
        "pop_sizes": np.array([100.0, 0.0]),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rate = compute_mediated_transition_rate((0.3, "Dead"), data)
    np.testing.assert_allclose(rate, [0.3 * 0.1, 0.3 * 0.1])


def test_all_dead_group_runs_clean():
    model = EpiModel(compartments=["S", "I", "Dead"], non_living=["Dead"])
    model.add_transition("S", "I", params=(0.3, "Dead"), kind="mediated")
    model.set_population(_hand_built_population([600, 400], [[1.0, 0.5], [0.5, 1.0]]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        traj = simulate(
            model,
            start_date="2023-01-01",
            end_date="2023-01-11",
            initial_conditions_dict={
                "S": np.array([590, 0]),
                "I": np.array([10, 0]),
                "Dead": np.array([0, 400]),
            },
            rng=2,
        )
    for arr in list(traj.compartments.values()) + list(traj.transitions.values()):
        assert not np.isnan(arr).any()


def test_mediated_rate_bit_identical_to_original_formula():
    rng = np.random.default_rng(12345)
    C = rng.random((12, 12)) * 5
    p = rng.random(12) * 1000
    N = rng.random(12) * 5000 + 100
    data = {
        "parameters": {},
        "t": 0,
        "comp_indices": {"S": 0, "Dead": 1},
        "contact_matrix": {"overall": C},
        "pop": np.vstack([np.zeros(12), p]),
        "pop_sizes": N,
    }
    rate = compute_mediated_transition_rate((0.37, "Dead"), data)
    assert np.array_equal(rate, 0.37 * np.sum(C * p / N, axis=1))


def test_non_living_single_string_is_one_name():
    m = EpiModel(compartments=["S", "I", "Dead"], non_living="Dead")
    assert m.non_living == {"Dead"}
