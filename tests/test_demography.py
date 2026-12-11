import pytest

from epydemix.model import EpiModel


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
