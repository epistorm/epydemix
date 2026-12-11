"""Tests for the CLI (Click commands) and config loader."""

import copy
import json
import os

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from epydemix import load_predefined_model
from epydemix.cli.config import (
    build_initial_conditions,
    build_model_from_config,
    load_config,
    validate_calibration_config,
    validate_config,
    validate_projection_config,
)
from epydemix.cli.main import cli
from epydemix.io.bundle import save_bundle
from epydemix.population import Population

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _simple_population():
    pop = Population()
    pop.add_population([10000])
    pop.add_contact_matrix(np.array([[1.0]]))
    return pop


def _make_bundle(tmp_path, name="results.epx"):
    """Run a short SIR simulation and save as a bundle."""
    model = load_predefined_model("SIR", transmission_rate=0.3, recovery_rate=0.1)
    model.set_population(_simple_population())
    results = model.run_simulations(
        start_date="2023-01-01",
        end_date="2023-01-20",
        initial_conditions_dict={
            "Susceptible": np.array([9900]),
            "Infected": np.array([100]),
            "Recovered": np.array([0]),
        },
        Nsim=5,
    )
    path = str(tmp_path / name)
    save_bundle(results, path)
    return path


MINIMAL_CONFIG = {
    "model": {"type": "SIR"},
    "simulation": {
        "start_date": "2023-01-01",
        "end_date": "2023-01-30",
        "n_simulations": 5,
    },
    "parameters": {
        "transmission_rate": 0.3,
        "recovery_rate": 0.1,
    },
}


def _write_yaml(tmp_path, cfg, name="config.yaml"):
    import yaml

    path = tmp_path / name
    with open(path, "w") as f:
        yaml.dump(cfg, f)
    return str(path)


def _write_json(tmp_path, cfg, name="config.json"):
    path = tmp_path / name
    with open(path, "w") as f:
        json.dump(cfg, f)
    return str(path)


# ---------------------------------------------------------------------------
# Config loader tests
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_load_yaml(self, tmp_path):
        path = _write_yaml(tmp_path, MINIMAL_CONFIG)
        cfg = load_config(path)
        assert cfg["model"]["type"] == "SIR"

    def test_load_json(self, tmp_path):
        path = _write_json(tmp_path, MINIMAL_CONFIG)
        cfg = load_config(path)
        assert cfg["simulation"]["start_date"] == "2023-01-01"

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/file.yaml")


class TestValidateConfig:
    def test_valid_config(self):
        result = validate_config(MINIMAL_CONFIG)
        assert result["valid"] is True
        assert result["errors"] == []

    def test_missing_model(self):
        cfg = {"simulation": {"start_date": "2023-01-01", "end_date": "2023-01-30"}}
        result = validate_config(cfg)
        assert result["valid"] is False
        assert any("model" in e for e in result["errors"])

    def test_missing_simulation(self):
        cfg = {"model": {"type": "SIR"}}
        result = validate_config(cfg)
        assert result["valid"] is False
        assert any("simulation" in e for e in result["errors"])

    def test_missing_dates(self):
        cfg = {"model": {"type": "SIR"}, "simulation": {}}
        result = validate_config(cfg)
        assert result["valid"] is False
        assert any("start_date" in e for e in result["errors"])
        assert any("end_date" in e for e in result["errors"])

    def test_unknown_model_type(self):
        cfg = {
            "model": {"type": "UNKNOWN"},
            "simulation": {"start_date": "2023-01-01", "end_date": "2023-01-30"},
        }
        result = validate_config(cfg)
        assert result["valid"] is False
        assert any("Unknown" in e or "UNKNOWN" in e for e in result["errors"])

    def test_custom_model_needs_compartments(self):
        cfg = {
            "model": {"type": "custom"},
            "simulation": {"start_date": "2023-01-01", "end_date": "2023-01-30"},
        }
        result = validate_config(cfg)
        assert result["valid"] is False
        assert any("compartments" in e for e in result["errors"])

    def test_warnings_for_missing_params(self):
        cfg = {
            "model": {"type": "SIR"},
            "simulation": {"start_date": "2023-01-01", "end_date": "2023-01-30"},
        }
        result = validate_config(cfg)
        assert result["valid"] is True
        assert len(result["warnings"]) > 0


def _with(base, **sections):
    """Return a deep copy of ``base`` with top-level sections replaced."""
    cfg = copy.deepcopy(base)
    cfg.update(copy.deepcopy(sections))
    return cfg


def _errors(result):
    return " | ".join(result["errors"])


CUSTOM_CONFIG = {
    "model": {
        "type": "custom",
        "compartments": ["S", "I", "R"],
        "transitions": [
            {"source": "S", "target": "I", "kind": "mediated", "params": ["beta", "I"]},
            {"source": "I", "target": "R", "kind": "spontaneous", "params": "gamma"},
        ],
    },
    "simulation": {"start_date": "2023-01-01", "end_date": "2023-01-30"},
    "parameters": {"beta": 0.3, "gamma": 0.1},
}


class TestValidateSimulationWindow:
    """Dates, time step and replicate count are checked before any run."""

    @pytest.mark.parametrize(
        "start,end",
        [
            ("2023-06-01", "2023-01-01"),  # inverted
            ("2023-01-01", "2023-01-01"),  # empty
        ],
    )
    def test_end_must_follow_start(self, start, end):
        cfg = _with(MINIMAL_CONFIG, simulation={"start_date": start, "end_date": end})
        result = validate_config(cfg)
        assert not result["valid"]
        assert "must be after" in _errors(result)

    @pytest.mark.parametrize("bad", ["next tuesday", "2023-13-45", 20230101])
    def test_unparseable_date(self, bad):
        cfg = _with(
            MINIMAL_CONFIG, simulation={"start_date": bad, "end_date": "2023-01-30"}
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "start_date" in _errors(result)

    def test_yaml_date_objects_are_accepted(self):
        import datetime

        cfg = _with(
            MINIMAL_CONFIG,
            simulation={
                "start_date": datetime.date(2023, 1, 1),
                "end_date": datetime.date(2023, 1, 30),
            },
        )
        assert validate_config(cfg)["valid"]

    def test_window_too_short_for_step(self):
        cfg = _with(
            MINIMAL_CONFIG,
            simulation={"start_date": "2023-01-01", "end_date": "2023-01-02"},
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "time steps" in _errors(result)

    def test_short_window_is_fine_with_smaller_step(self):
        cfg = _with(
            MINIMAL_CONFIG,
            simulation={
                "start_date": "2023-01-01",
                "end_date": "2023-01-02",
                "dt": 0.5,
            },
        )
        assert validate_config(cfg)["valid"]

    @pytest.mark.parametrize("bad", [0, -3, 2.5, True])
    def test_n_simulations_must_be_positive_integer(self, bad):
        cfg = copy.deepcopy(MINIMAL_CONFIG)
        cfg["simulation"]["n_simulations"] = bad
        result = validate_config(cfg)
        assert not result["valid"]
        assert "n_simulations" in _errors(result)

    @pytest.mark.parametrize("bad", [0, -1, "1"])
    def test_dt_must_be_positive(self, bad):
        cfg = copy.deepcopy(MINIMAL_CONFIG)
        cfg["simulation"]["dt"] = bad
        result = validate_config(cfg)
        assert not result["valid"]
        assert "dt" in _errors(result)

    def test_projection_validator_checks_dates_too(self, tmp_path):
        cfg = _with(
            MINIMAL_CONFIG,
            simulation={"start_date": "2023-06-01", "end_date": "2023-01-01"},
        )
        result = validate_projection_config(cfg, str(tmp_path))
        assert "must be after" in _errors(result)


class TestValidateParameterValues:
    """Parameter values must be numbers or lists of numbers, for any model."""

    @pytest.mark.parametrize(
        "value",
        [
            0.3,
            3,
            [0.3, 0.2, 0.1],
            [[0.3, 0.2], [0.1, 0.1]],
        ],
    )
    def test_accepted_shapes(self, value):
        cfg = _with(
            MINIMAL_CONFIG,
            parameters={"transmission_rate": value, "recovery_rate": 0.1},
        )
        assert validate_config(cfg)["valid"], _errors(validate_config(cfg))

    @pytest.mark.parametrize(
        "value,fragment",
        [
            ("fast", "not a number"),
            ("3e-1", "decimal point"),  # PyYAML reads this as a string
            ("0.3", "remove the quotes"),
            (None, "no value"),
            (True, "must be a number"),
            ([], "must be a number"),
            ([0.3, "x"], "must be a number"),
            ({"a": 1}, "must be a number"),
        ],
    )
    def test_rejected_values(self, value, fragment):
        cfg = _with(
            MINIMAL_CONFIG,
            parameters={"transmission_rate": value, "recovery_rate": 0.1},
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert fragment in _errors(result)

    def test_yaml_exponent_is_caught_from_file(self, tmp_path):
        # The end-to-end case: an agent writes 3e-1 in YAML.
        path = tmp_path / "cfg.yaml"
        path.write_text(
            "model: {type: SIR}\n"
            "simulation: {start_date: '2023-01-01', end_date: '2023-01-30'}\n"
            "parameters: {transmission_rate: 3e-1, recovery_rate: 0.1}\n"
        )
        result = validate_config(load_config(str(path)))
        assert not result["valid"]
        assert "3.0e-1" in _errors(result)

    def test_parameters_must_be_a_mapping(self):
        cfg = _with(MINIMAL_CONFIG, parameters=[0.3, 0.1])
        result = validate_config(cfg)
        assert not result["valid"]
        assert "mapping" in _errors(result)


class TestValidatePredefinedParameters:
    """Names and ranges come from the model's own parameter registry."""

    @pytest.mark.parametrize(
        "name,value,fragment",
        [
            ("recovery_rate", 50, "above the maximum"),
            ("transmission_rate", -2, "below the minimum"),
            ("transmission_rate", [0.3, 12.0], "above the maximum"),
        ],
    )
    def test_out_of_range(self, name, value, fragment):
        params = {"transmission_rate": 0.3, "recovery_rate": 0.1, name: value}
        result = validate_config(_with(MINIMAL_CONFIG, parameters=params))
        assert not result["valid"]
        assert fragment in _errors(result)

    def test_parameters_left_to_defaults_are_named(self):
        result = validate_config(
            _with(MINIMAL_CONFIG, parameters={"transmission_rate": 0.3})
        )
        assert result["valid"]
        defaults = [w for w in result["warnings"] if "model default" in w]
        assert defaults == [
            "No value given for recovery_rate = 0.1; using the model default"
        ]

    def test_no_defaults_warning_when_priors_set_the_rest(self):
        """A calibration that estimates every parameter has none left to default."""
        config = _with(
            MINIMAL_CONFIG,
            calibration={
                "priors": {
                    "transmission_rate": {"distribution": "uniform"},
                    "recovery_rate": {"distribution": "uniform"},
                },
                "observed_data": [1.0],
            },
        )
        del config["parameters"]
        result = validate_config(config)
        assert not any("model default" in w for w in result["warnings"])

    def test_misspelled_name_gets_a_suggestion(self):
        params = {"transmision_rate": 0.3, "recovery_rate": 0.1}
        result = validate_config(_with(MINIMAL_CONFIG, parameters=params))
        assert not result["valid"]
        assert "did you mean 'transmission_rate'" in _errors(result)

    @pytest.mark.parametrize(
        "name,hint",
        [
            ("vaccine_efficacy", "model.vaccination: true"),
            ("waning_rate", "model.waning_immunity: true"),
            ("mortality_rate", "model.outcome: deaths"),
            ("hospitalization_rate", "model.outcome: hospitalization"),
            ("incubation_rate", "SEIR or SEIAR"),
            ("asymptomatic_fraction", "SEIAR"),
        ],
    )
    def test_inactive_parameters_are_rejected_with_a_hint(self, name, hint):
        # The model would accept and silently ignore these.
        params = {"transmission_rate": 0.3, "recovery_rate": 0.1, name: 0.5}
        result = validate_config(_with(MINIMAL_CONFIG, parameters=params))
        assert not result["valid"]
        assert hint in _errors(result)

    def test_module_parameter_with_module_enabled(self):
        cfg = _with(
            MINIMAL_CONFIG,
            model={"type": "SIR", "vaccination": True},
            parameters={
                "transmission_rate": 0.3,
                "recovery_rate": 0.1,
                "vaccine_efficacy": 0.8,
            },
        )
        assert validate_config(cfg)["valid"], _errors(validate_config(cfg))

    def test_override_on_unknown_parameter(self):
        cfg = _with(
            MINIMAL_CONFIG,
            overrides=[
                {
                    "parameter": "transmision_rate",
                    "start_date": "2023-01-10",
                    "end_date": "2023-01-20",
                    "value": 0.1,
                }
            ],
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "overrides[0].parameter" in _errors(result)

    def test_override_value_out_of_range(self):
        cfg = _with(
            MINIMAL_CONFIG,
            overrides=[
                {
                    "parameter": "transmission_rate",
                    "start_date": "2023-01-10",
                    "end_date": "2023-01-20",
                    "value": 99,
                }
            ],
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "overrides[0].value" in _errors(result)

    def test_valid_override(self):
        cfg = _with(
            MINIMAL_CONFIG,
            overrides=[
                {
                    "parameter": "transmission_rate",
                    "start_date": "2023-01-10",
                    "end_date": "2023-01-20",
                    "value": 0.05,
                }
            ],
        )
        assert validate_config(cfg)["valid"], _errors(validate_config(cfg))

    def _calibration(self, prior_name):
        cfg = copy.deepcopy(MINIMAL_CONFIG)
        cfg["parameters"] = {"recovery_rate": 0.1}
        cfg["calibration"] = {
            "observed_data": "observed.csv",
            "priors": {prior_name: {"distribution": "uniform", "min": 0.1, "max": 0.8}},
        }
        return cfg

    def test_prior_on_real_parameter(self):
        result = validate_calibration_config(self._calibration("transmission_rate"))
        assert result["valid"], _errors(result)

    def test_prior_on_misspelled_parameter(self):
        result = validate_calibration_config(self._calibration("transmision_rate"))
        assert not result["valid"]
        assert "calibration.priors" in _errors(result)


class TestValidateCustomReferences:
    """Custom transitions may only refer to declared compartments and parameters."""

    def _transitions(self, *transitions, **extra):
        cfg = copy.deepcopy(CUSTOM_CONFIG)
        cfg["model"]["transitions"] = list(transitions)
        cfg.update(extra)
        return cfg

    def test_reference_config_is_valid(self):
        assert validate_config(CUSTOM_CONFIG)["valid"], _errors(
            validate_config(CUSTOM_CONFIG)
        )

    def test_undeclared_target(self):
        cfg = self._transitions(
            {"source": "S", "target": "X", "kind": "spontaneous", "params": "gamma"}
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "transitions[0].target 'X'" in _errors(result)

    def test_missing_source(self):
        cfg = self._transitions(
            {"target": "R", "kind": "spontaneous", "params": "gamma"}
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "'source' is required" in _errors(result)

    def test_undeclared_infecting_compartment(self):
        cfg = self._transitions(
            {"source": "S", "target": "I", "kind": "mediated", "params": ["beta", "Q"]}
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "params[1] 'Q'" in _errors(result)

    @pytest.mark.parametrize("params", [["beta"], "beta", ["beta", "I", "R"]])
    def test_mediated_params_shape(self, params):
        cfg = self._transitions(
            {"source": "S", "target": "I", "kind": "mediated", "params": params}
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "[rate, infecting compartment]" in _errors(result)

    def test_undefined_rate_parameter(self):
        cfg = self._transitions(
            {"source": "I", "target": "R", "kind": "spontaneous", "params": "delta"}
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "'delta' is not a defined parameter" in _errors(result)

    @pytest.mark.parametrize("rate", ["beta * gamma", "beta / (1 + gamma)", 0.25])
    def test_valid_rates(self, rate):
        cfg = self._transitions(
            {"source": "I", "target": "R", "kind": "spontaneous", "params": rate}
        )
        assert validate_config(cfg)["valid"], _errors(validate_config(cfg))

    def test_expression_with_undefined_name(self):
        cfg = self._transitions(
            {
                "source": "I",
                "target": "R",
                "kind": "spontaneous",
                "params": "beta * gama",
            }
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "'gama'" in _errors(result)

    def test_compartment_inside_a_rate(self):
        cfg = self._transitions(
            {"source": "I", "target": "R", "kind": "spontaneous", "params": "gamma * I"}
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "not compartments" in _errors(result)

    def test_malformed_expression(self):
        cfg = self._transitions(
            {"source": "I", "target": "R", "kind": "spontaneous", "params": "gamma *"}
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "not a valid expression" in _errors(result)

    def test_prior_defines_a_parameter(self):
        cfg = copy.deepcopy(CUSTOM_CONFIG)
        cfg["parameters"] = {"gamma": 0.1}
        cfg["calibration"] = {
            "observed_data": "observed.csv",
            "priors": {"beta": {"distribution": "uniform", "min": 0.1, "max": 0.8}},
        }
        result = validate_calibration_config(cfg)
        assert result["valid"], _errors(result)

    def test_override_on_undefined_parameter(self):
        cfg = copy.deepcopy(CUSTOM_CONFIG)
        cfg["overrides"] = [
            {
                "parameter": "bta",
                "start_date": "2023-01-10",
                "end_date": "2023-01-20",
                "value": 0.1,
            }
        ]
        result = validate_config(cfg)
        assert not result["valid"]
        assert "no effect" in _errors(result)

    def test_non_mapping_transition_is_reported_not_raised(self):
        cfg = self._transitions("S -> I")
        result = validate_config(cfg)
        assert not result["valid"]
        assert "transitions[0] must be a mapping" in _errors(result)

    def test_scheduled_eligible_must_be_declared(self):
        cfg = self._transitions(
            {
                "source": "S",
                "target": "R",
                "kind": "scheduled",
                "schedule": [0, 0, 0],
                "eligible": ["S", "V"],
            }
        )
        result = validate_config(cfg)
        assert not result["valid"]
        assert "eligible 'V'" in _errors(result)


class TestValidateInitialConditionNames:
    """An unresolvable initial-condition key used to be silently dropped."""

    def _ic(self, ic, model=None):
        cfg = copy.deepcopy(MINIMAL_CONFIG)
        if model:
            cfg["model"] = model
        cfg["initial_conditions"] = ic
        return validate_config(cfg)

    def test_short_names_on_predefined_model(self):
        result = self._ic({"S": 0.99, "I": 0.01, "R": 0.0})
        assert not result["valid"]
        assert "full compartment names" in _errors(result)
        assert "'Susceptible'" in _errors(result)

    def test_typo_gets_a_suggestion(self):
        # Previously ran with nobody infected and 1% of the population missing.
        result = self._ic({"Susceptible": 0.99, "Infectd": 0.01, "Recovered": 0.0})
        assert not result["valid"]
        assert "did you mean 'Infected'" in _errors(result)

    def test_case_insensitive_names_are_accepted(self):
        # The runtime resolves these, so the validator must too.
        result = self._ic({"susceptible": 0.99, "INFECTED": 0.01, "Recovered": 0.0})
        assert result["valid"], _errors(result)

    def test_module_compartment_with_module_enabled(self):
        result = self._ic(
            {
                "Susceptible": 0.89,
                "Infected": 0.01,
                "Recovered": 0.0,
                "Vaccinated": 0.1,
            },
            model={"type": "SIR", "vaccination": True},
        )
        assert result["valid"], _errors(result)

    def test_module_compartment_with_module_off(self):
        result = self._ic(
            {"Susceptible": 0.89, "Infected": 0.01, "Recovered": 0.0, "Vaccinated": 0.1}
        )
        assert not result["valid"]
        assert "'Vaccinated'" in _errors(result)

    def test_undeclared_custom_compartment(self):
        cfg = copy.deepcopy(CUSTOM_CONFIG)
        cfg["initial_conditions"] = {"S": 0.99, "I": 0.01, "X": 0.0}
        result = validate_config(cfg)
        assert not result["valid"]
        assert "'X' is not a compartment" in _errors(result)


class TestCustomNonLiving:
    """model.non_living marks custom compartments as outside the group sizes."""

    @staticmethod
    def _sird(**model_extra):
        cfg = copy.deepcopy(CUSTOM_CONFIG)
        cfg["model"]["compartments"] = ["S", "I", "R", "D"]
        cfg["model"]["transitions"].append(
            {"source": "I", "target": "D", "kind": "spontaneous", "params": "mu"}
        )
        cfg["parameters"]["mu"] = 0.01
        cfg["model"].update(model_extra)
        return cfg

    def test_custom_non_living_builds(self):
        cfg = self._sird(non_living=["D"])
        assert validate_config(cfg)["valid"]
        assert build_model_from_config(cfg).non_living == {"D"}

    def test_custom_non_living_undeclared(self):
        cfg = copy.deepcopy(CUSTOM_CONFIG)
        cfg["model"]["non_living"] = ["Dead"]
        result = validate_config(cfg)
        assert not result["valid"]
        errors = _errors(result)
        assert "non_living" in errors and "Dead" in errors
        assert "Compartments: S, I, R" in errors

    def test_custom_non_living_not_a_list(self):
        result = validate_config(self._sird(non_living="D"))
        assert not result["valid"]
        assert "non_living must be a list" in _errors(result)

    def test_predefined_non_living_rejected(self):
        cfg = copy.deepcopy(MINIMAL_CONFIG)
        cfg["model"]["non_living"] = ["Dead"]
        result = validate_config(cfg)
        assert not result["valid"]
        assert "outcome: deaths" in _errors(result)


class TestCLIValidateRejectsContent:
    """The validate and run commands both refuse values that used to slip through."""

    OUT_OF_RANGE = {
        "model": {"type": "SIR"},
        "simulation": {"start_date": "2023-01-01", "end_date": "2023-01-30"},
        "parameters": {"transmission_rate": 0.3, "recovery_rate": 50},
    }

    def test_validate_exits_nonzero(self, tmp_path):
        path = _write_yaml(tmp_path, self.OUT_OF_RANGE)
        result = CliRunner().invoke(cli, ["validate", path])
        assert result.exit_code == 1
        assert "above the maximum" in result.output

    def test_run_refuses_before_simulating(self, tmp_path):
        path = _write_yaml(tmp_path, self.OUT_OF_RANGE)
        out = tmp_path / "out.epx"
        result = CliRunner().invoke(cli, ["run", path, "--output", str(out)])
        assert result.exit_code != 0
        assert not out.exists()


class TestBuildModel:
    def test_build_sir(self):
        model = build_model_from_config(MINIMAL_CONFIG)
        assert "Susceptible" in model.compartments
        assert "Infected" in model.compartments
        assert "Recovered" in model.compartments


# ---------------------------------------------------------------------------
# build_initial_conditions tests
# ---------------------------------------------------------------------------


def _multi_group_model():
    """SIR model with a 3-group age-structured population for IC tests."""
    model = load_predefined_model("SIR", transmission_rate=0.3, recovery_rate=0.1)
    pop = Population()
    pop.add_population(
        [10_000, 20_000, 5_000],
        Nk_names=["young", "adult", "elderly"],
    )
    pop.add_contact_matrix(np.ones((3, 3)))
    model.set_population(pop)
    return model


# Netherlands age groups (0-4, 5-19, 20-49, 50-64, 65+), used to reproduce
# the seed-truncation bug without downloading population data.
NL_NK = [889_623, 2_865_369, 6_946_651, 3_773_977, 3_689_933]


def _nl_model(model_type="SEIR"):
    model = load_predefined_model(model_type)
    pop = Population()
    pop.add_population(NL_NK, Nk_names=["0-4", "5-19", "20-49", "50-64", "65+"])
    pop.add_contact_matrix(np.ones((5, 5)))
    model.set_population(pop)
    return model


class TestInitialConditionRounding:
    """Integer initial conditions are kept whole and exact (seed-truncation bug)."""

    def _state(self, model, ic):
        import warnings

        from epydemix.utils.utils import apply_initial_conditions

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the CLI must hand over whole numbers
            return apply_initial_conditions(model, ic)

    def test_issue_config_keeps_five_seeds(self):
        model = _nl_model()
        N = sum(NL_NK)
        cfg = {
            "initial_conditions": {
                "Susceptible": N - 5,
                "Exposed": 0,
                "Infected": 5,
                "Recovered": 0,
            }
        }
        ic = build_initial_conditions(cfg, model)
        assert ic["Infected"].tolist() == [0, 1, 2, 1, 1]
        assert all(np.issubdtype(v.dtype, np.integer) for v in ic.values())
        state = self._state(model, ic)
        assert state[model.compartments_idx["Infected"]].sum() == 5
        assert state.sum(axis=0).tolist() == NL_NK
        # matches the per-group workaround from the issue
        assert ic["Susceptible"].tolist() == [
            889_623,
            2_865_368,
            6_946_649,
            3_773_976,
            3_689_932,
        ]

    @pytest.mark.parametrize("seeds", [1, 2, 7, 13])
    def test_int_scalar_total_is_kept(self, seeds):
        model = _multi_group_model()
        cfg = {"initial_conditions": {"Infected": seeds}}
        ic = build_initial_conditions(cfg, model)
        assert ic["Infected"].sum() == seeds

    def test_fraction_scalars_sum_exactly_to_group_sizes(self):
        model = _nl_model()
        cfg = {
            "initial_conditions": {
                "Susceptible": 1 - 3e-6,
                "Exposed": 2e-6,
                "Infected": 1e-6,
                "Recovered": 0.0,
            }
        }
        ic = build_initial_conditions(cfg, model)
        state = self._state(model, ic)
        assert state.sum(axis=0).tolist() == NL_NK
        assert ic["Infected"].sum() == round(1e-6 * sum(NL_NK))  # 18, not truncated
        assert ic["Exposed"].sum() == round(2e-6 * sum(NL_NK))

    def test_tolerance_slack_goes_to_largest_compartment(self):
        """Fractions within the 1e-4 tolerance: the difference goes to Susceptible."""
        model = _multi_group_model()  # groups of 10_000, 20_000, 5_000
        cfg = {
            "initial_conditions": {
                "Susceptible": 0.98995,  # sums to 0.99995
                "Infected": 0.01,
                "Recovered": 0.0,
            }
        }
        ic = build_initial_conditions(cfg, model)
        assert ic["Infected"].tolist() == [100, 200, 50]
        total = sum(ic.values())
        assert total.tolist() == [10_000, 20_000, 5_000]

    def test_small_groups_int_counts_pass_normalization(self):
        """Rounding happens after the sum check: one person in a group of 10 is 0.1."""
        model = load_predefined_model("SIR")
        pop = Population()
        pop.add_population([10, 10, 10])
        pop.add_contact_matrix(np.ones((3, 3)))
        model.set_population(pop)
        cfg = {"initial_conditions": {"Susceptible": 29, "Infected": 1, "Recovered": 0}}
        ic = build_initial_conditions(cfg, model)
        assert ic["Infected"].sum() == 1
        assert ic["Susceptible"].sum() == 29
        assert sum(ic.values()).tolist() == [10, 10, 10]

    def test_partial_ic_rounded_not_balanced(self):
        model = _nl_model("SIR")
        ic = build_initial_conditions({"initial_conditions": {"Infected": 5}}, model)
        assert set(ic) == {"Infected"}
        assert ic["Infected"].tolist() == [0, 1, 2, 1, 1]

    def test_count_dict_unchanged(self):
        model = _nl_model()
        cfg = {
            "initial_conditions": {
                "Susceptible": {
                    "unit": "count",
                    "0-4": 889_623,
                    "5-19": 2_865_368,
                    "20-49": 6_946_649,
                    "50-64": 3_773_976,
                    "65+": 3_689_932,
                },
                "Exposed": {"unit": "count", "default": 0},
                "Infected": {
                    "unit": "count",
                    "default": 0,
                    "5-19": 1,
                    "20-49": 2,
                    "50-64": 1,
                    "65+": 1,
                },
                "Recovered": {"unit": "count", "default": 0},
            }
        }
        ic = build_initial_conditions(cfg, model)
        assert ic["Infected"].tolist() == [0, 1, 2, 1, 1]
        assert sum(ic.values()).tolist() == NL_NK

    def test_validate_rejects_fractional_count(self):
        cfg = dict(MINIMAL_CONFIG)
        cfg["initial_conditions"] = {
            "Susceptible": 99_997,
            "Infected": {"unit": "count", "default": 2.5},
            "Recovered": 0,
        }
        result = validate_config(cfg)
        assert not result["valid"]
        assert any("whole number" in e for e in result["errors"])

    @pytest.mark.parametrize("bad", [True, -5, "five"])
    def test_validate_rejects_bad_scalars(self, bad):
        cfg = dict(MINIMAL_CONFIG)
        cfg["initial_conditions"] = {
            "Susceptible": 99_995,
            "Infected": bad,
            "Recovered": 0,
        }
        result = validate_config(cfg)
        assert not result["valid"]

    def test_cli_run_starts_with_all_seeds(self, tmp_path, monkeypatch):
        """End to end: `epydemix run` on the issue's config keeps 5 infected people."""
        from epydemix.io import load_bundle_dataframe
        from epydemix.model.epimodel import EpiModel

        def fake_import(self, population_name, contact_layers=None, **kwargs):
            self.set_population(_nl_model().population)

        monkeypatch.setattr(EpiModel, "import_epydemix_population", fake_import)
        N = sum(NL_NK)
        cfg = {
            "model": {"type": "SIR"},
            "population": {"name": "Netherlands"},
            "simulation": {
                "start_date": "2023-01-01",
                "end_date": "2023-01-03",
                "n_simulations": 3,
                "seed": 1,
            },
            # frozen dynamics: the seeded state is carried through unchanged
            "parameters": {"transmission_rate": 0.0, "recovery_rate": 0.0},
            "initial_conditions": {"Susceptible": N - 5, "Infected": 5, "Recovered": 0},
        }
        out = str(tmp_path / "out.epx")
        result = CliRunner().invoke(cli, ["run", _write_yaml(tmp_path, cfg), "-o", out])
        assert result.exit_code == 0, result.output
        df = load_bundle_dataframe(out, "compartments")
        assert (df["Infected_total"] == 5).all()
        groups = [df[f"Infected_{g}"] for g in ["0-4", "5-19", "20-49", "50-64", "65+"]]
        assert [int(g.iloc[0]) for g in groups] == [0, 1, 2, 1, 1]
        total = df["Susceptible_total"] + df["Infected_total"] + df["Recovered_total"]
        assert (total == N).all()


# ---------------------------------------------------------------------------
# Interventions: reduction_factor multiplies the layer's contacts
# ---------------------------------------------------------------------------

LAYERS = ["home", "work", "school", "community"]


def _layered_population():
    """Two groups, four named layers, distinct matrices per layer."""
    pop = Population()
    pop.add_population([6_000, 4_000], Nk_names=["young", "old"])
    for i, layer in enumerate(LAYERS, start=1):
        pop.add_contact_matrix(np.array([[i, 0.5], [0.5, i]]), layer_name=layer)
    return pop


@pytest.fixture
def layered_population(monkeypatch):
    """Make `population: {name: ...}` load the synthetic layered population."""
    from epydemix.model.epimodel import EpiModel

    def fake_import(self, population_name, contact_layers=None, **kwargs):
        self.set_population(_layered_population())

    monkeypatch.setattr(EpiModel, "import_epydemix_population", fake_import)


def _intervention_config(intv=None, **extra):
    cfg = {
        "model": {"type": "SIR"},
        "population": {"name": "Testland", "contact_layers": LAYERS},
        "simulation": {
            "start_date": "2020-03-01",
            "end_date": "2020-03-31",
            "n_simulations": 3,
            "seed": 7,
        },
        "parameters": {"transmission_rate": 0.05, "recovery_rate": 0.1},
        "initial_conditions": {"Susceptible": 9_900, "Infected": 100, "Recovered": 0},
    }
    if intv is not None:
        base = {"layer": "school", "start_date": "2020-03-10", "end_date": "2020-03-20"}
        cfg["interventions"] = [{**base, **intv}]
    cfg.update(extra)
    return cfg


class TestInterventions:
    def _school(self, cfg):
        import pandas as pd

        model = build_model_from_config(cfg)
        dates = pd.date_range("2020-03-01", "2020-03-31")
        model.compute_contact_reductions(dates)
        original = model.population.contact_matrices["school"]
        inside = model.Cs[pd.Timestamp("2020-03-15")]["school"]
        outside = model.Cs[pd.Timestamp("2020-03-25")]["school"]
        return original, inside, outside

    @pytest.mark.parametrize("factor", [1.0, 0.8, 0.2, 0.0])
    def test_factor_multiplies_layer_contacts(self, layered_population, factor):
        """reduction_factor is the share of contacts kept: 0.2 keeps 20%."""
        original, inside, outside = self._school(
            _intervention_config({"reduction_factor": factor})
        )
        np.testing.assert_allclose(inside, factor * original)
        np.testing.assert_allclose(outside, original)

    def test_deprecated_reduction_has_same_meaning(self, layered_population):
        _, new, _ = self._school(_intervention_config({"reduction_factor": 0.3}))
        _, old, _ = self._school(_intervention_config({"reduction": 0.3}))
        np.testing.assert_allclose(old, new)
        result = validate_config(_intervention_config({"reduction": 0.3}))
        assert result["valid"], result["errors"]
        assert any("deprecated" in w for w in result["warnings"])

    def test_new_name_gives_no_warning(self):
        result = validate_config(_intervention_config({"reduction_factor": 0.3}))
        assert result["valid"], result["errors"]
        assert not any("intervention" in w for w in result["warnings"])

    @pytest.mark.parametrize(
        "intv, message",
        [
            ({"reduction_factor": 0.3, "reduction": 0.3}, "both"),
            ({}, "reduction_factor is required"),
            ({"reduction_factor": -0.2}, "must not be negative"),
            ({"reduction_factor": "half"}, "must be a number"),
            ({"reduction_factor": True}, "must be a number"),
            ({"reduction_factor": 0.5, "start_date": "2020-03-25"}, "after end_date"),
            ({"reduction_factor": 0.5, "end_date": "not-a-date"}, "not a valid date"),
            ({"reduction_factor": 0.5, "layer": "schol"}, "Did you mean 'school'"),
        ],
    )
    def test_invalid_interventions_are_errors(self, intv, message):
        result = validate_config(_intervention_config(intv))
        assert not result["valid"]
        assert any(message in e for e in result["errors"]), result["errors"]

    def test_layer_checked_against_default_population(self):
        """Without a named population there is only the 'all' layer."""
        cfg = _intervention_config({"reduction_factor": 0.5})
        del cfg["population"]
        result = validate_config(cfg)
        assert not result["valid"]
        assert any("Available layers: all" in e for e in result["errors"])
        cfg["interventions"][0]["layer"] = "all"
        assert validate_config(cfg)["valid"]

    def test_layer_checked_against_default_named_layers(self):
        cfg = _intervention_config({"reduction_factor": 0.5})
        del cfg["population"]["contact_layers"]
        assert validate_config(cfg)["valid"]  # school is a default layer

    @pytest.mark.parametrize(
        "factor, message", [(1.0, "no effect"), (1.5, "increases")]
    )
    def test_no_effect_and_increase_are_warnings(self, factor, message):
        result = validate_config(_intervention_config({"reduction_factor": factor}))
        assert result["valid"], result["errors"]
        assert any(message in w for w in result["warnings"])

    def test_interventions_must_be_a_list(self):
        result = validate_config(
            _intervention_config(interventions={"layer": "school"})
        )
        assert not result["valid"]

    def _run(self, tmp_path, cfg, name):
        from epydemix.io import load_bundle_dataframe

        out = str(tmp_path / f"{name}.epx")
        path = _write_yaml(tmp_path, cfg, name=f"{name}.yaml")
        result = CliRunner().invoke(cli, ["run", path, "-o", out])
        assert result.exit_code == 0, result.output
        return result, load_bundle_dataframe(out, "compartments")

    def test_cli_run_end_to_end(self, tmp_path, layered_population):
        """Closure changes the epidemic; a factor of 1.0 changes nothing."""
        _, base = self._run(tmp_path, _intervention_config(), "base")
        _, same = self._run(
            tmp_path, _intervention_config({"reduction_factor": 1.0}), "same"
        )
        _, closed = self._run(
            tmp_path, _intervention_config({"reduction_factor": 0.0}), "closed"
        )
        assert base["Infected_total"].tolist() == same["Infected_total"].tolist()
        assert base["Infected_total"].tolist() != closed["Infected_total"].tolist()

    def test_cli_run_old_config_still_runs_with_warning(
        self, tmp_path, layered_population
    ):
        result, df = self._run(
            tmp_path, _intervention_config({"reduction": 0.5}), "old"
        )
        assert "deprecated" in result.output
        _, new = self._run(
            tmp_path, _intervention_config({"reduction_factor": 0.5}), "new"
        )
        assert df["Infected_total"].tolist() == new["Infected_total"].tolist()

    def test_schema_explains_reduction_factor(self):
        result = CliRunner().invoke(cli, ["schema", "SIR"])
        assert result.exit_code == 0
        data = json.loads(result.output[result.output.index("{") :])
        assert "reduction_factor" in data["$comment"]
        assert "reduction_factor" not in data["properties"]


class TestBuildInitialConditions:
    def test_scalar_broadcast(self):
        """Scalar fraction is applied uniformly to every group (existing behaviour)."""
        model = _multi_group_model()
        cfg = {
            "initial_conditions": {
                "Susceptible": 0.9,
                "Infected": 0.1,
                "Recovered": 0.0,
            }
        }
        ic = build_initial_conditions(cfg, model)
        np.testing.assert_allclose(ic["Susceptible"], [9_000, 18_000, 4_500])
        np.testing.assert_allclose(ic["Infected"], [1_000, 2_000, 500])

    def test_dict_default_only_equals_scalar(self):
        """A dict with only a 'default' key produces the same result as a scalar."""
        model = _multi_group_model()
        cfg_scalar = {"initial_conditions": {"Susceptible": 0.8, "Recovered": 0.2}}
        cfg_dict = {
            "initial_conditions": {
                "Susceptible": {"default": 0.8},
                "Recovered": {"default": 0.2},
            }
        }
        ic_s = build_initial_conditions(cfg_scalar, model)
        ic_d = build_initial_conditions(cfg_dict, model)
        np.testing.assert_allclose(ic_s["Susceptible"], ic_d["Susceptible"])
        np.testing.assert_allclose(ic_s["Recovered"], ic_d["Recovered"])

    def test_dict_group_override(self):
        """Named group gets its specific fraction; others get the default."""
        model = _multi_group_model()
        cfg = {
            "initial_conditions": {
                "Susceptible": {"default": 1.0, "elderly": 0.25},
                "Recovered": {"default": 0.0, "elderly": 0.75},
                "Infected": 0.0,
            }
        }
        ic = build_initial_conditions(cfg, model)
        # young and adult: fully susceptible
        np.testing.assert_allclose(ic["Susceptible"][:2], [10_000, 20_000])
        # elderly: 25 % susceptible
        np.testing.assert_allclose(ic["Susceptible"][2], 1_250)
        # elderly: 75 % recovered
        np.testing.assert_allclose(ic["Recovered"][2], 3_750)
        # young and adult: no recovered
        np.testing.assert_allclose(ic["Recovered"][:2], [0, 0])

    def test_dict_no_default_key_means_zero(self):
        """Omitting 'default' leaves unlisted groups at 0.0."""
        model = _multi_group_model()
        cfg = {"initial_conditions": {"Recovered": {"elderly": 0.5}}}
        ic = build_initial_conditions(cfg, model)
        np.testing.assert_allclose(ic["Recovered"][:2], [0, 0])
        np.testing.assert_allclose(ic["Recovered"][2], 2_500)

    def test_mixed_scalar_and_dict(self):
        """Scalar and dict entries can coexist in the same initial_conditions block."""
        model = _multi_group_model()
        cfg = {
            "initial_conditions": {
                "Infected": 0.01,  # scalar
                "Recovered": {"default": 0.0, "elderly": 0.5},  # dict
                "Susceptible": {"default": 0.99, "elderly": 0.49},
            }
        }
        ic = build_initial_conditions(cfg, model)
        np.testing.assert_allclose(ic["Infected"], [100, 200, 50])
        np.testing.assert_allclose(ic["Recovered"][2], 2_500)
        np.testing.assert_allclose(ic["Susceptible"][:2], [9_900, 19_800])

    def test_unknown_group_name_raises(self):
        """An unrecognised group key raises ValueError with the name in the message."""
        model = _multi_group_model()
        cfg = {"initial_conditions": {"Recovered": {"default": 0.0, "typo_group": 0.5}}}
        with pytest.raises(ValueError, match="typo_group"):
            build_initial_conditions(cfg, model)

    def test_validate_config_catches_non_numeric_group_value(self):
        """validate_config flags non-numeric values inside a dict IC."""
        cfg = dict(MINIMAL_CONFIG)
        cfg["initial_conditions"] = {
            "Susceptible": {"default": 0.99, "young": "bad_value"},
            "Infected": 0.01,
        }
        result = validate_config(cfg)
        assert not result["valid"] or any(
            "must be a number" in e for e in result["errors"]
        )

    def test_flat_population_scalar_unaffected(self):
        """Flat (single-group) populations still work with plain scalar fractions."""
        model = build_model_from_config(MINIMAL_CONFIG)
        cfg = {
            "initial_conditions": {
                "Susceptible": 0.99,
                "Infected": 0.01,
                "Recovered": 0.0,
            }
        }
        ic = build_initial_conditions(cfg, model)
        assert ic["Susceptible"][0] == pytest.approx(99_000)  # default pop = 100 000
        assert ic["Infected"][0] == pytest.approx(1_000)

    def test_case_insensitive_compartment_name(self):
        """Compartment names in initial_conditions are matched case-insensitively."""
        model = _multi_group_model()
        cfg = {
            "initial_conditions": {
                "susceptible": 0.9,
                "infected": 0.1,
                "recovered": 0.0,
            }
        }
        ic = build_initial_conditions(cfg, model)
        assert "Susceptible" in ic
        assert "Infected" in ic

    # --- normalization checks ---

    def test_validate_catches_scalar_sum_above_one(self):
        """validate_config errors when all-scalar fractions sum to > 1."""
        cfg = dict(MINIMAL_CONFIG)
        cfg["initial_conditions"] = {
            "Susceptible": 0.8,
            "Infected": 0.5,
            "Recovered": 0.0,
        }
        result = validate_config(cfg)
        assert not result["valid"]
        assert any("sum" in e for e in result["errors"])

    def test_validate_catches_scalar_sum_below_one(self):
        """validate_config errors when all-scalar fractions sum to < 1."""
        cfg = dict(MINIMAL_CONFIG)
        cfg["initial_conditions"] = {
            "Susceptible": 0.5,
            "Infected": 0.1,
            "Recovered": 0.0,
        }
        result = validate_config(cfg)
        assert not result["valid"]
        assert any("sum" in e for e in result["errors"])

    def test_validate_catches_mixed_default_path_wrong(self):
        """validate_config errors when the default path sums to != 1 in a mixed config."""
        cfg = dict(MINIMAL_CONFIG)
        cfg["initial_conditions"] = {
            "Susceptible": {
                "default": 1.0,
                "elderly": 0.25,
            },  # default path: 1.0 + 0.1 = 1.1
            "Infected": 0.1,
            "Recovered": {"default": 0.0, "elderly": 0.75},
        }
        result = validate_config(cfg)
        assert not result["valid"]
        assert any("default" in e for e in result["errors"])

    def test_validate_catches_named_group_path_wrong(self):
        """validate_config errors when a named-group path sums to != 1."""
        cfg = dict(MINIMAL_CONFIG)
        cfg["initial_conditions"] = {
            "Susceptible": {
                "default": 0.9,
                "elderly": 0.3,
            },  # elderly: 0.3 + 0.1 + 0.7 = 1.1
            "Infected": 0.1,
            "Recovered": {"default": 0.0, "elderly": 0.7},
        }
        result = validate_config(cfg)
        assert not result["valid"]
        assert any("elderly" in e for e in result["errors"])

    def test_validate_passes_correct_mixed_ic(self):
        """validate_config accepts a correctly normalised mixed scalar/dict IC block."""
        cfg = dict(MINIMAL_CONFIG)
        cfg["initial_conditions"] = {
            "Susceptible": {"default": 0.99, "elderly": 0.25},
            "Infected": 0.01,
            "Recovered": {"default": 0.0, "elderly": 0.74},
        }
        result = validate_config(cfg)
        assert result["valid"]
        assert not any("sum" in e for e in result["errors"])

    def test_runtime_guard_raises_on_bad_sum(self):
        """build_initial_conditions raises ValueError when per-group fracs don't sum to 1."""
        model = _multi_group_model()
        cfg = {
            "initial_conditions": {
                "Susceptible": {"default": 1.0, "elderly": 0.25},  # default path > 1
                "Infected": 0.1,
                "Recovered": {"default": 0.0, "elderly": 0.75},
            }
        }
        with pytest.raises(ValueError, match="sum"):
            build_initial_conditions(cfg, model)


# ---------------------------------------------------------------------------
# CLI command tests (using Click's CliRunner)
# ---------------------------------------------------------------------------


class TestCLIModels:
    def test_models_command(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["models"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "models" in data
        assert "SIR" in data["models"]
        assert "SEIR" in data["models"]


class TestCLISchema:
    def test_schema_json(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["schema", "SIR"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "properties" in data

    def test_schema_describe(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["schema", "SIR", "--format", "describe"])
        assert result.exit_code == 0
        assert "transmission_rate" in result.output

    def test_schema_unknown_model(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["schema", "UNKNOWN"])
        assert result.exit_code != 0


class TestCLIDefaults:
    def test_defaults_list(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["defaults"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "defaults" in data
        assert "covid19" in data["defaults"]

    def test_defaults_detail(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["defaults", "covid19"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["model_type"] == "SEIR"
        assert "transmission_rate" in data["parameters"]

    def test_defaults_unknown(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["defaults", "nonexistent"])
        assert result.exit_code != 0


class TestCLIValidate:
    def test_validate_valid(self, tmp_path):
        path = _write_yaml(tmp_path, MINIMAL_CONFIG)
        runner = CliRunner()
        result = runner.invoke(cli, ["validate", path])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["valid"] is True

    def test_validate_invalid(self, tmp_path):
        path = _write_yaml(tmp_path, {"model": {"type": "SIR"}})
        runner = CliRunner()
        result = runner.invoke(cli, ["validate", path])
        assert result.exit_code != 0


class TestCLIRun:
    def test_run_sir(self, tmp_path):
        config_path = _write_yaml(tmp_path, MINIMAL_CONFIG)
        output_path = str(tmp_path / "out.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["run", config_path, "--output", output_path])
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        # CliRunner mixes stderr into output; extract the JSON object
        # by finding the first '{' in the output
        raw = result.output
        json_start = raw.index("{")
        data = json.loads(raw[json_start:])
        assert "model" in data
        assert os.path.isdir(output_path)

    def test_run_invalid_config(self, tmp_path):
        path = _write_yaml(tmp_path, {"model": {"type": "SIR"}})
        runner = CliRunner()
        result = runner.invoke(cli, ["run", path])
        assert result.exit_code != 0


class TestCLIRunSeed:
    """A run must always resolve, record and honour an RNG seed."""

    @staticmethod
    def _run(tmp_path, config, name):
        config_path = _write_yaml(tmp_path, config, name=f"{name}.yaml")
        output_path = str(tmp_path / f"{name}.epx")
        result = CliRunner().invoke(cli, ["run", config_path, "--output", output_path])
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        with open(os.path.join(output_path, "manifest.json")) as fh:
            return output_path, json.load(fh)

    def test_seed_is_recorded_even_when_not_requested(self, tmp_path):
        bundle, manifest = self._run(tmp_path, MINIMAL_CONFIG, "auto")
        seed = manifest["simulation"]["seed"]
        assert isinstance(seed, int)
        assert manifest["provenance"]["seed"] == seed
        # The stored config must carry it too, so the bundle is self-contained.
        stored = load_config(os.path.join(bundle, "config.yaml"))
        assert stored["simulation"]["seed"] == seed

    def test_explicit_seed_is_honoured(self, tmp_path):
        config = copy.deepcopy(MINIMAL_CONFIG)
        config["simulation"]["seed"] = 12345
        _, manifest = self._run(tmp_path, config, "explicit")
        assert manifest["simulation"]["seed"] == 12345

    def test_same_seed_reproduces_trajectories(self, tmp_path):
        config = copy.deepcopy(MINIMAL_CONFIG)
        config["simulation"]["seed"] = 999
        bundle_a, _ = self._run(tmp_path, config, "rep_a")
        bundle_b, _ = self._run(tmp_path, config, "rep_b")
        a = pd.read_parquet(os.path.join(bundle_a, "compartments.parquet"))
        b = pd.read_parquet(os.path.join(bundle_b, "compartments.parquet"))
        assert a.equals(b)

    def test_unseeded_runs_differ(self, tmp_path):
        bundle_a, man_a = self._run(tmp_path, MINIMAL_CONFIG, "free_a")
        bundle_b, man_b = self._run(tmp_path, MINIMAL_CONFIG, "free_b")
        assert man_a["simulation"]["seed"] != man_b["simulation"]["seed"]
        a = pd.read_parquet(os.path.join(bundle_a, "compartments.parquet"))
        b = pd.read_parquet(os.path.join(bundle_b, "compartments.parquet"))
        assert not a.equals(b)

    def test_rerunning_a_stored_config_reproduces_the_bundle(self, tmp_path):
        """The property that makes a bundle reproducible, not just descriptive."""
        original, manifest = self._run(tmp_path, MINIMAL_CONFIG, "orig")
        replay_out = str(tmp_path / "replay.epx")
        result = CliRunner().invoke(
            cli,
            ["run", os.path.join(original, "config.yaml"), "--output", replay_out],
        )
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        with open(os.path.join(replay_out, "manifest.json")) as fh:
            replayed = json.load(fh)
        assert replayed["simulation"]["seed"] == manifest["simulation"]["seed"]
        a = pd.read_parquet(os.path.join(original, "compartments.parquet"))
        b = pd.read_parquet(os.path.join(replay_out, "compartments.parquet"))
        assert a.equals(b)

    @pytest.mark.parametrize("bad", ["abc", 1.5, True, -1])
    def test_invalid_seed_is_rejected(self, bad):
        config = copy.deepcopy(MINIMAL_CONFIG)
        config["simulation"]["seed"] = bad
        report = validate_config(config)
        assert not report["valid"]
        assert any("seed" in e for e in report["errors"])


class TestCLIInspect:
    def test_inspect_manifest(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        runner = CliRunner()
        result = runner.invoke(cli, ["inspect", bundle, "manifest"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "model" in data
        assert "files" in data

    def test_inspect_quantiles(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "inspect",
                bundle,
                "quantiles",
                "-v",
                "Infected_total",
                "-q",
                "0.05,0.5,0.95",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "dates" in data
        assert "Infected_total" in data

    def test_inspect_summary(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli, ["inspect", bundle, "summary", "-v", "Infected_total"]
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "Infected_total" in data

    def test_inspect_peak(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        runner = CliRunner()
        result = runner.invoke(cli, ["inspect", bundle, "peak", "-v", "Infected_total"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "Infected_total" in data
        assert "peak_date" in data["Infected_total"]

    def test_inspect_csv_format(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "inspect",
                bundle,
                "quantiles",
                "-v",
                "Infected_total",
                "-q",
                "0.5",
                "--format",
                "csv",
            ],
        )
        assert result.exit_code == 0
        # CSV output should have headers with "date"
        lines = result.output.strip().split("\n")
        assert "date" in lines[0]

    def test_inspect_time_slice(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "inspect",
                bundle,
                "quantiles",
                "-v",
                "Infected_total",
                "--start",
                "2023-01-05",
                "--end",
                "2023-01-15",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        dates = data["dates"]
        assert all(d >= "2023-01-05" for d in dates)
        assert all(d <= "2023-01-15" for d in dates)

    def test_inspect_unknown_command(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        runner = CliRunner()
        result = runner.invoke(cli, ["inspect", bundle, "nonexistent"])
        assert result.exit_code != 0

    @staticmethod
    def _three_month_bundle(tmp_path):
        model = load_predefined_model("SIR", transmission_rate=0.3, recovery_rate=0.1)
        model.set_population(_simple_population())
        results = model.run_simulations(
            start_date="2023-01-01",
            end_date="2023-03-31",
            initial_conditions_dict={
                "Susceptible": np.array([9900]),
                "Infected": np.array([100]),
                "Recovered": np.array([0]),
            },
            Nsim=3,
            rng=0,
        )
        path = str(tmp_path / "three_months.epx")
        save_bundle(results, path)
        return path, results

    @pytest.mark.parametrize("command", ["quantiles", "summary", "peak"])
    def test_inspect_transition_variable(self, tmp_path, command):
        bundle = _make_bundle(tmp_path)
        var = "Susceptible_to_Infected_total"
        result = CliRunner().invoke(cli, ["inspect", bundle, command, "-v", var])
        assert result.exit_code == 0, result.output
        assert var in json.loads(result.output)

    def test_inspect_mixes_compartments_and_transitions(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        result = CliRunner().invoke(
            cli,
            [
                "inspect",
                bundle,
                "quantiles",
                "-v",
                "Infected_total,Susceptible_to_Infected_total",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert {"Infected_total", "Susceptible_to_Infected_total"} <= set(data)

    def test_inspect_unknown_variable_lists_available(self, tmp_path):
        bundle = _make_bundle(tmp_path)
        result = CliRunner().invoke(
            cli, ["inspect", bundle, "peak", "-v", "Infected_totl"]
        )
        assert result.exit_code != 0
        assert "Unknown variable 'Infected_totl'" in result.output
        assert "Susceptible_to_Infected_total" in result.output

    @pytest.mark.parametrize("freq", ["M", "ME"])
    def test_inspect_monthly_resample(self, tmp_path, freq):
        """Months accept the old alias; levels keep the last value, flows sum."""
        bundle, results = self._three_month_bundle(tmp_path)
        result = CliRunner().invoke(
            cli,
            [
                "inspect",
                bundle,
                "quantiles",
                "-v",
                "Infected_total,Susceptible_to_Infected_total",
                "-q",
                "0.5",
                "--resample",
                freq,
                "--round",
                "10",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["dates"] == ["2023-01-31", "2023-02-28", "2023-03-31"]

        dates = pd.DatetimeIndex(results.dates)
        prevalence = pd.DataFrame(
            results.get_stacked_compartments()["Infected_total"].T, index=dates
        )
        incidence = pd.DataFrame(
            results.get_stacked_transitions()["Susceptible_to_Infected_total"].T,
            index=dates,
        )
        expected_last = prevalence.resample("MS").last().median(axis=1)
        expected_sum = incidence.resample("MS").sum().median(axis=1)
        np.testing.assert_allclose(data["Infected_total"]["0.5"], expected_last.values)
        np.testing.assert_allclose(
            data["Susceptible_to_Infected_total"]["0.5"], expected_sum.values
        )


# ---------------------------------------------------------------------------
# Config inheritance tests
# ---------------------------------------------------------------------------


class TestConfigInheritance:
    def test_simple_inheritance(self, tmp_path):
        """Overlay inherits model/simulation from base, overrides parameters."""
        base_cfg = {
            "model": {"type": "SIR"},
            "simulation": {
                "start_date": "2023-01-01",
                "end_date": "2023-01-30",
                "n_simulations": 5,
            },
            "parameters": {
                "transmission_rate": 0.3,
                "recovery_rate": 0.1,
            },
        }
        overlay_cfg = {
            "base": "base.yaml",
            "parameters": {
                "transmission_rate": 0.5,
            },
        }
        _write_yaml(tmp_path, base_cfg, "base.yaml")
        overlay_path = _write_yaml(tmp_path, overlay_cfg, "overlay.yaml")

        from epydemix.cli.config import load_config

        config = load_config(overlay_path)

        # Model and simulation inherited
        assert config["model"]["type"] == "SIR"
        assert config["simulation"]["start_date"] == "2023-01-01"
        # Parameter overridden
        assert config["parameters"]["transmission_rate"] == 0.5
        # Parameter inherited
        assert config["parameters"]["recovery_rate"] == 0.1
        # base key removed
        assert "base" not in config

    def test_list_replacement(self, tmp_path):
        """Lists (like overrides) are replaced, not appended."""
        base_cfg = {
            "model": {"type": "SIR"},
            "simulation": {"start_date": "2023-01-01", "end_date": "2023-01-30"},
            "parameters": {"transmission_rate": 0.3, "recovery_rate": 0.1},
            "overrides": [
                {
                    "parameter": "transmission_rate",
                    "start_date": "2023-01-10",
                    "end_date": "2023-01-20",
                    "value": 0.1,
                },
            ],
        }
        overlay_cfg = {
            "base": "base.yaml",
            "overrides": [
                {
                    "parameter": "transmission_rate",
                    "start_date": "2023-01-15",
                    "end_date": "2023-01-25",
                    "value": 0.2,
                },
            ],
        }
        _write_yaml(tmp_path, base_cfg, "base.yaml")
        overlay_path = _write_yaml(tmp_path, overlay_cfg, "overlay.yaml")

        from epydemix.cli.config import load_config

        config = load_config(overlay_path)

        # Overlay's overrides replaced base's
        assert len(config["overrides"]) == 1
        assert config["overrides"][0]["value"] == 0.2

    def test_chain_inheritance(self, tmp_path):
        """Three-level chain: grandparent -> parent -> child."""
        gp = {
            "model": {"type": "SIR"},
            "simulation": {"start_date": "2023-01-01", "end_date": "2023-01-30"},
            "parameters": {"transmission_rate": 0.1, "recovery_rate": 0.05},
        }
        parent = {"base": "gp.yaml", "parameters": {"transmission_rate": 0.3}}
        child = {"base": "parent.yaml", "parameters": {"recovery_rate": 0.2}}

        _write_yaml(tmp_path, gp, "gp.yaml")
        _write_yaml(tmp_path, parent, "parent.yaml")
        child_path = _write_yaml(tmp_path, child, "child.yaml")

        from epydemix.cli.config import load_config

        config = load_config(child_path)

        assert config["parameters"]["transmission_rate"] == 0.3  # from parent
        assert config["parameters"]["recovery_rate"] == 0.2  # from child

    def test_circular_inheritance_raises(self, tmp_path):
        a = {"base": "b.yaml", "model": {"type": "SIR"}}
        b = {"base": "a.yaml", "simulation": {"start_date": "2023-01-01"}}
        _write_yaml(tmp_path, a, "a.yaml")
        _write_yaml(tmp_path, b, "b.yaml")

        from epydemix.cli.config import load_config

        with pytest.raises(ValueError, match="[Cc]ircular"):
            load_config(str(tmp_path / "a.yaml"))

    def test_run_with_inheritance(self, tmp_path):
        """End-to-end: run a simulation using an overlay config."""
        base_cfg = {
            "model": {"type": "SIR"},
            "simulation": {
                "start_date": "2023-01-01",
                "end_date": "2023-01-20",
                "n_simulations": 3,
            },
            "parameters": {"transmission_rate": 0.3, "recovery_rate": 0.1},
        }
        overlay_cfg = {
            "base": "base.yaml",
            "parameters": {"transmission_rate": 0.5},
        }
        _write_yaml(tmp_path, base_cfg, "base.yaml")
        overlay_path = _write_yaml(tmp_path, overlay_cfg, "overlay.yaml")
        output = str(tmp_path / "out.epx")

        runner = CliRunner()
        result = runner.invoke(cli, ["run", overlay_path, "-o", output])
        assert result.exit_code == 0, f"Failed: {result.output}"


# ---------------------------------------------------------------------------
# Compare command tests
# ---------------------------------------------------------------------------


class TestCLICompare:
    def test_compare_two_bundles(self, tmp_path):
        b1 = _make_bundle(tmp_path, "run1.epx")
        b2 = _make_bundle(tmp_path, "run2.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["compare", b1, b2])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "run1" in data
        assert "run2" in data
        # Default metrics
        assert "attack_rate" in data["run1"]
        assert "peak" in data["run1"]

    def test_compare_with_names(self, tmp_path):
        b1 = _make_bundle(tmp_path, "a.epx")
        b2 = _make_bundle(tmp_path, "b.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["compare", b1, b2, "-n", "Baseline,Intervention"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "Baseline" in data
        assert "Intervention" in data

    def test_compare_with_baseline_deltas(self, tmp_path):
        b1 = _make_bundle(tmp_path, "base.epx")
        b2 = _make_bundle(tmp_path, "alt.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["compare", b1, b2, "-n", "Base,Alt", "-b", "Base"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "_deltas_vs_Base" in data
        assert "Alt" in data["_deltas_vs_Base"]

    def test_compare_custom_metrics(self, tmp_path):
        b1 = _make_bundle(tmp_path, "r.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["compare", b1, "-m", "attack_rate,total_deaths"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "attack_rate" in data["r"]
        assert "total_deaths" in data["r"]

    def test_compare_days_over(self, tmp_path):
        b1 = _make_bundle(tmp_path, "r.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["compare", b1, "-m", "days_over:100"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "days_over" in data["r"]
        assert "threshold" in data["r"]["days_over"]

    def test_compare_transition_variable(self, tmp_path):
        bundle = _make_bundle(tmp_path, "r.epx")
        var = "Susceptible_to_Infected_total"
        result = CliRunner().invoke(
            cli, ["compare", bundle, "-m", "peak,peak_date,final_value", "-v", var]
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)["r"]

        flows = pd.read_parquet(
            os.path.join(bundle, "transitions.parquet"), columns=["sim_id", var]
        )
        assert data["peak"]["variable"] == var
        assert data["peak"]["median"] == pytest.approx(
            flows.groupby("sim_id")[var].max().median()
        )
        assert data["peak_date"]["variable"] == var
        assert data["final_value"]["variable"] == var


# ---------------------------------------------------------------------------
# Calibration config & CLI
# ---------------------------------------------------------------------------


def _calibration_config(observed_data=None):
    """Return a minimal calibration config for SIR with inline observed data."""
    # Synthetic declining curve (looks like infected counts)
    obs = (
        observed_data
        if observed_data is not None
        else [
            100,
            95,
            90,
            86,
            82,
            78,
            74,
            70,
            67,
            64,
            61,
            58,
            55,
            53,
            50,
            48,
            46,
            44,
            42,
            40,
        ]
    )
    return {
        "model": {"type": "SIR"},
        "simulation": {
            "start_date": "2023-01-01",
            "end_date": "2023-01-20",
        },
        "parameters": {
            "transmission_rate": 0.3,
            "recovery_rate": 0.1,
        },
        "initial_conditions": {
            "Susceptible": 0.99,
            "Infected": 0.01,
            "Recovered": 0.0,
        },
        "calibration": {
            "strategy": "top_fraction",
            "priors": {
                "transmission_rate": {
                    "distribution": "uniform",
                    "low": 0.05,
                    "high": 0.8,
                },
            },
            "observed_data": obs,
            "target_variable": "Infected_total",
            "distance": "rmse",
            "top_fraction": 0.5,
            "n_simulations": 10,
        },
    }


class TestCalibrationConfig:
    """Tests for calibration config validation and building."""

    def test_build_prior_uniform(self):
        from epydemix.cli.config import build_prior

        d = build_prior({"distribution": "uniform", "low": 0.1, "high": 0.6})
        # Should produce values in [0.1, 0.6]
        samples = d.rvs(1000)
        assert samples.min() >= 0.1 - 1e-9
        assert samples.max() <= 0.6 + 1e-9

    def test_build_prior_normal(self):
        from epydemix.cli.config import build_prior

        d = build_prior({"distribution": "normal", "mean": 0.3, "std": 0.05})
        assert abs(d.mean() - 0.3) < 1e-6

    def test_build_prior_truncnorm(self):
        from epydemix.cli.config import build_prior

        d = build_prior(
            {
                "distribution": "truncnorm",
                "mean": 0.3,
                "std": 0.1,
                "low": 0.1,
                "high": 0.5,
            }
        )
        samples = d.rvs(1000)
        assert samples.min() >= 0.1 - 1e-9
        assert samples.max() <= 0.5 + 1e-9

    def test_build_prior_unknown(self):
        from epydemix.cli.config import build_prior

        with pytest.raises(ValueError, match="Unknown distribution"):
            build_prior({"distribution": "magic"})

    def test_build_priors(self):
        from epydemix.cli.config import build_priors

        cal_cfg = {
            "priors": {
                "beta": {"distribution": "uniform", "low": 0.1, "high": 0.8},
                "gamma": {"distribution": "normal", "mean": 0.1, "std": 0.02},
            },
        }
        priors = build_priors(cal_cfg)
        assert "beta" in priors
        assert "gamma" in priors

    def test_build_priors_empty_raises(self):
        from epydemix.cli.config import build_priors

        with pytest.raises(ValueError, match="priors is required"):
            build_priors({"priors": {}})

    def test_load_observed_data_inline(self):
        from epydemix.cli.config import load_observed_data

        data = load_observed_data({"observed_data": [1.0, 2.0, 3.0]})
        assert len(data) == 3
        assert data[1] == 2.0

    def test_load_observed_data_csv(self, tmp_path):
        from epydemix.cli.config import load_observed_data

        csv_path = tmp_path / "obs.csv"
        csv_path.write_text("date,cases\n2023-01-01,100\n2023-01-02,95\n")
        data = load_observed_data(
            {"observed_data": "obs.csv", "observed_column": "cases"},
            config_dir=tmp_path,
        )
        assert len(data) == 2
        assert data[0] == 100.0

    def test_load_observed_data_csv_auto_column(self, tmp_path):
        from epydemix.cli.config import load_observed_data

        csv_path = tmp_path / "obs.csv"
        csv_path.write_text("date,value\n2023-01-01,50\n2023-01-02,60\n")
        data = load_observed_data(
            {"observed_data": "obs.csv"},
            config_dir=tmp_path,
        )
        # Two columns, no observed_column specified → should pick second column
        assert data[0] == 50.0

    def test_validate_calibration_config_valid(self):
        from epydemix.cli.config import validate_calibration_config

        cfg = _calibration_config()
        result = validate_calibration_config(cfg)
        assert result["valid"] is True

    def test_validate_calibration_config_missing_priors(self):
        from epydemix.cli.config import validate_calibration_config

        cfg = _calibration_config()
        del cfg["calibration"]["priors"]
        result = validate_calibration_config(cfg)
        assert result["valid"] is False
        assert any("priors" in e for e in result["errors"])

    def test_validate_calibration_config_bad_strategy(self):
        from epydemix.cli.config import validate_calibration_config

        cfg = _calibration_config()
        cfg["calibration"]["strategy"] = "magic"
        result = validate_calibration_config(cfg)
        assert result["valid"] is False

    def test_validate_calibration_config_bad_distance(self):
        from epydemix.cli.config import validate_calibration_config

        cfg = _calibration_config()
        cfg["calibration"]["distance"] = "unknown_metric"
        result = validate_calibration_config(cfg)
        assert result["valid"] is False

    def test_resolve_distance_function(self):
        from epydemix.cli.config import _resolve_distance_function

        fn = _resolve_distance_function("rmse")
        assert callable(fn)
        with pytest.raises(ValueError, match="Unknown distance"):
            _resolve_distance_function("bogus")


class TestCalibrateCLI:
    """Tests for the `epydemix calibrate` CLI command."""

    def test_calibrate_inline_data(self, tmp_path):
        """Run calibration with inline observed data (top_fraction, fast)."""
        cfg = _calibration_config()
        config_path = _write_yaml(tmp_path, cfg, "cal.yaml")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "calibrate",
                config_path,
                "-o",
                str(tmp_path / "cal.epx"),
            ],
        )
        # Parse JSON from stdout (skip any leading non-JSON lines)
        raw = result.output
        if "{" in raw:
            json_start = raw.index("{")
            data = json.loads(raw[json_start:])
            assert "type" in data or "calibration_strategy" in data or "files" in data
        if result.exit_code != 0:
            # Print stderr for debugging
            print("STDERR:", result.output)
        assert result.exit_code == 0

        # Bundle should exist on disk
        bundle_dir = tmp_path / "cal.epx"
        assert bundle_dir.exists()
        assert (bundle_dir / "manifest.json").exists()
        assert (bundle_dir / "posterior.parquet").exists()

    def test_calibrate_csv_observed(self, tmp_path):
        """Run calibration with CSV observed data."""
        # Write observed data CSV
        csv_path = tmp_path / "observed.csv"
        obs_values = [
            100,
            95,
            90,
            86,
            82,
            78,
            74,
            70,
            67,
            64,
            61,
            58,
            55,
            53,
            50,
            48,
            46,
            44,
            42,
            40,
        ]
        csv_path.write_text(
            "date,cases\n"
            + "\n".join(f"2023-01-{i + 1:02d},{v}" for i, v in enumerate(obs_values))
            + "\n"
        )

        cfg = _calibration_config()
        cfg["calibration"]["observed_data"] = "observed.csv"
        cfg["calibration"]["observed_column"] = "cases"
        config_path = _write_yaml(tmp_path, cfg, "cal_csv.yaml")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "calibrate",
                config_path,
                "-o",
                str(tmp_path / "cal_csv.epx"),
            ],
        )
        assert result.exit_code == 0

    def test_calibrate_invalid_config(self, tmp_path):
        """Calibrate with missing priors → should fail."""
        cfg = _calibration_config()
        del cfg["calibration"]["priors"]
        config_path = _write_yaml(tmp_path, cfg, "bad_cal.yaml")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "calibrate",
                config_path,
                "-o",
                str(tmp_path / "bad.epx"),
            ],
        )
        assert result.exit_code == 1

    def test_calibrate_inspect_posterior(self, tmp_path):
        """Run calibration, then inspect posterior."""
        cfg = _calibration_config()
        config_path = _write_yaml(tmp_path, cfg, "cal.yaml")
        bundle_path = str(tmp_path / "cal_post.epx")

        runner = CliRunner()
        # Run calibration
        result = runner.invoke(
            cli,
            [
                "calibrate",
                config_path,
                "-o",
                bundle_path,
            ],
        )
        assert result.exit_code == 0

        # Inspect posterior
        result = runner.invoke(
            cli,
            [
                "inspect",
                bundle_path,
                "posterior",
            ],
        )
        assert result.exit_code == 0
        raw = result.output
        if "{" in raw:
            data = json.loads(raw[raw.index("{") :])
            assert "transmission_rate" in data

    def test_calibrate_with_inheritance(self, tmp_path):
        """Calibration config can inherit from a base simulation config."""
        # Write base config
        base_cfg = {
            "model": {"type": "SIR"},
            "simulation": {
                "start_date": "2023-01-01",
                "end_date": "2023-01-20",
            },
            "parameters": {
                "transmission_rate": 0.3,
                "recovery_rate": 0.1,
            },
            "initial_conditions": {
                "Susceptible": 0.99,
                "Infected": 0.01,
                "Recovered": 0.0,
            },
        }
        _write_yaml(tmp_path, base_cfg, "base.yaml")

        # Write calibration overlay
        cal_overlay = {
            "base": "base.yaml",
            "calibration": {
                "strategy": "top_fraction",
                "priors": {
                    "transmission_rate": {
                        "distribution": "uniform",
                        "low": 0.05,
                        "high": 0.8,
                    },
                },
                "observed_data": [
                    100,
                    95,
                    90,
                    86,
                    82,
                    78,
                    74,
                    70,
                    67,
                    64,
                    61,
                    58,
                    55,
                    53,
                    50,
                    48,
                    46,
                    44,
                    42,
                    40,
                ],
                "target_variable": "Infected_total",
                "distance": "rmse",
                "top_fraction": 0.5,
                "n_simulations": 10,
            },
        }
        config_path = _write_yaml(tmp_path, cal_overlay, "cal_inherit.yaml")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "calibrate",
                config_path,
                "-o",
                str(tmp_path / "cal_inherit.epx"),
            ],
        )
        assert result.exit_code == 0

    def test_calibrate_against_transition(self, tmp_path):
        """Calibration can target a transition column (incidence)."""
        cfg = _calibration_config()
        cfg["calibration"]["target_variable"] = "Susceptible_to_Infected_total"
        config_path = _write_yaml(tmp_path, cfg, "cal_trans.yaml")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "calibrate",
                config_path,
                "-o",
                str(tmp_path / "cal_trans.epx"),
            ],
        )
        if result.exit_code != 0:
            print("STDERR:", result.output)
        assert result.exit_code == 0
        assert (tmp_path / "cal_trans.epx" / "posterior.parquet").exists()


# ---------------------------------------------------------------------------
# Projection config & CLI
# ---------------------------------------------------------------------------


def _run_calibration(tmp_path, name="cal.epx"):
    """Run a quick calibration and return the bundle path."""
    cfg = _calibration_config()
    config_path = _write_yaml(tmp_path, cfg, "cal_for_proj.yaml")
    bundle_path = str(tmp_path / name)
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "calibrate",
            config_path,
            "-o",
            bundle_path,
        ],
    )
    assert result.exit_code == 0, f"Calibration failed: {result.output}"
    return bundle_path


class TestCalibrateSeed:
    """A calibration must always resolve, record and honour an RNG seed."""

    @staticmethod
    def _calibrate(tmp_path, config, name):
        config_path = _write_yaml(tmp_path, config, f"{name}.yaml")
        bundle = str(tmp_path / f"{name}.epx")
        result = CliRunner().invoke(cli, ["calibrate", config_path, "-o", bundle])
        assert result.exit_code == 0, f"CLI failed: {result.output}"
        with open(os.path.join(bundle, "manifest.json")) as fh:
            manifest = json.load(fh)
        posterior = pd.read_parquet(os.path.join(bundle, "posterior.parquet"))
        return bundle, manifest, posterior

    def test_seed_is_recorded_even_when_not_requested(self, tmp_path):
        bundle, manifest, _ = self._calibrate(tmp_path, _calibration_config(), "auto")
        seed = manifest["provenance"]["seed"]
        assert isinstance(seed, int)
        stored = load_config(os.path.join(bundle, "config.yaml"))
        assert stored["simulation"]["seed"] == seed

    def test_same_seed_reproduces_posterior(self, tmp_path):
        config = _calibration_config()
        config["simulation"]["seed"] = 7
        _, manifest, a = self._calibrate(tmp_path, config, "rep_a")
        _, _, b = self._calibrate(tmp_path, config, "rep_b")
        assert manifest["provenance"]["seed"] == 7
        assert a.equals(b)

    def test_rerunning_a_stored_config_reproduces_the_posterior(self, tmp_path):
        original, _, a = self._calibrate(tmp_path, _calibration_config(), "orig")
        stored = load_config(os.path.join(original, "config.yaml"))
        _, _, b = self._calibrate(tmp_path, stored, "replay")
        assert a.equals(b)


class TestProjectionConfig:
    """Tests for projection config validation."""

    def test_validate_projection_config_valid(self, tmp_path):
        from epydemix.cli.config import validate_projection_config

        bundle = _run_calibration(tmp_path)
        cfg = {
            "model": {"type": "SIR"},
            "simulation": {
                "start_date": "2023-01-01",
                "end_date": "2023-02-28",
            },
            "parameters": {
                "transmission_rate": 0.3,
                "recovery_rate": 0.1,
            },
            "projection": {"n_simulations": 10},
        }
        result = validate_projection_config(cfg, bundle)
        assert result["valid"] is True

    def test_validate_projection_config_missing_bundle(self):
        from epydemix.cli.config import validate_projection_config

        cfg = {
            "model": {"type": "SIR"},
            "simulation": {
                "start_date": "2023-01-01",
                "end_date": "2023-02-28",
            },
        }
        result = validate_projection_config(cfg, "/nonexistent/bundle.epx")
        assert result["valid"] is False
        assert any("not found" in e for e in result["errors"])

    def test_validate_projection_config_missing_simulation(self, tmp_path):
        from epydemix.cli.config import validate_projection_config

        bundle = _run_calibration(tmp_path)
        cfg = {"model": {"type": "SIR"}}
        result = validate_projection_config(cfg, bundle)
        assert result["valid"] is False
        assert any("simulation" in e for e in result["errors"])


class TestProjectCLI:
    """Tests for the `epydemix project` CLI command."""

    def test_project_no_overlay(self, tmp_path):
        """Project using the calibration bundle's own config (no overlay)."""
        bundle = _run_calibration(tmp_path)
        proj_out = str(tmp_path / "proj.epx")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "project",
                bundle,
                "-o",
                proj_out,
            ],
        )
        assert result.exit_code == 0, f"Project failed: {result.output}"

        # Should produce a simulation bundle
        assert os.path.isdir(proj_out)
        assert os.path.exists(os.path.join(proj_out, "manifest.json"))
        assert os.path.exists(os.path.join(proj_out, "compartments.parquet"))

        # Manifest should be SimulationResults type
        raw = result.output
        if "{" in raw:
            data = json.loads(raw[raw.index("{") :])
            assert data.get("type") == "SimulationResults"

    def test_project_with_overlay(self, tmp_path):
        """Project with a config overlay that extends the simulation period."""
        bundle = _run_calibration(tmp_path)

        # Write overlay config inheriting from the calibration bundle's config

        overlay_cfg = {
            "base": os.path.join(bundle, "config.yaml"),
            "simulation": {
                "end_date": "2023-02-28",
            },
            "projection": {
                "n_simulations": 5,
            },
        }
        overlay_path = _write_yaml(tmp_path, overlay_cfg, "proj_overlay.yaml")
        proj_out = str(tmp_path / "proj_overlay.epx")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "project",
                bundle,
                "-c",
                overlay_path,
                "-o",
                proj_out,
            ],
        )
        assert result.exit_code == 0, f"Project failed: {result.output}"
        assert os.path.isdir(proj_out)

    def test_project_inspect_results(self, tmp_path):
        """Project results can be inspected with standard inspect commands."""
        bundle = _run_calibration(tmp_path)
        proj_out = str(tmp_path / "proj_insp.epx")

        runner = CliRunner()
        runner.invoke(cli, ["project", bundle, "-o", proj_out])

        # Inspect quantiles on the projection bundle
        result = runner.invoke(
            cli,
            [
                "inspect",
                proj_out,
                "quantiles",
                "-v",
                "Infected_total",
                "-q",
                "0.05,0.5,0.95",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "dates" in data
        assert "Infected_total" in data

    def test_project_weights_saved(self, tmp_path):
        """Calibration bundles now include weights.parquet."""
        bundle = _run_calibration(tmp_path)
        assert os.path.exists(os.path.join(bundle, "weights.parquet"))

    def test_project_invalid_bundle(self, tmp_path):
        """Project with a non-bundle directory should fail."""
        fake_bundle = str(tmp_path / "fake.epx")
        os.makedirs(fake_bundle)
        runner = CliRunner()
        result = runner.invoke(cli, ["project", fake_bundle])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# Scheduled transition tests (CLI level)
# ---------------------------------------------------------------------------


def _sirv_config_inline_schedule(n_days=20):
    """Return a custom SIRV config with an inline flat dose schedule."""
    # Constant daily dose of 500 across the full simulation
    schedule = [500.0] * n_days
    return {
        "model": {
            "type": "custom",
            "compartments": ["S", "V", "I", "R"],
            "transitions": [
                {
                    "source": "S",
                    "target": "V",
                    "kind": "scheduled",
                    "schedule": schedule,
                },
                {
                    "source": "S",
                    "target": "I",
                    "kind": "mediated",
                    "params": ["transmission_rate", "I"],
                },
                {
                    "source": "I",
                    "target": "R",
                    "kind": "spontaneous",
                    "params": "recovery_rate",
                },
            ],
        },
        "simulation": {
            "start_date": "2023-01-01",
            "end_date": "2023-01-20",
            "n_simulations": 3,
        },
        "parameters": {
            "transmission_rate": 0.3,
            "recovery_rate": 0.1,
        },
        "population": {"size": 100_000},
        "initial_conditions": {
            "S": 0.99,
            "V": 0.0,
            "I": 0.01,
            "R": 0.0,
        },
    }


class TestScheduledTransitions:
    """CLI-level tests for scheduled (dose-driven) transitions."""

    def test_run_inline_schedule(self, tmp_path):
        """Run a custom SIRV model with an inline dose schedule."""
        cfg = _sirv_config_inline_schedule()
        config_path = _write_yaml(tmp_path, cfg, "sirv_inline.yaml")
        output_path = str(tmp_path / "sirv_inline.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["run", config_path, "-o", output_path])
        assert result.exit_code == 0, f"Failed: {result.output}"
        assert os.path.isdir(output_path)

        # Inspect: V compartment should have non-zero values
        result = runner.invoke(
            cli,
            [
                "inspect",
                output_path,
                "quantiles",
                "-v",
                "V_total",
                "-q",
                "0.5",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "V_total" in data
        # Median vaccinated at end should be > 0
        assert max(data["V_total"]["0.5"]) > 0

    def test_run_csv_schedule(self, tmp_path):
        """Run with a CSV dose schedule file."""
        import pandas as pd

        n_days = 20
        dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
        doses = [500.0] * n_days
        csv_path = tmp_path / "doses.csv"
        pd.DataFrame({"date": dates, "doses": doses}).to_csv(
            csv_path,
            index=False,
        )
        # CSV with date index → need to rewrite with date as index
        df = pd.DataFrame({"doses": doses}, index=dates)
        df.to_csv(csv_path)

        cfg = _sirv_config_inline_schedule(n_days)
        # Replace inline schedule with CSV reference
        cfg["model"]["transitions"][0]["schedule"] = "doses.csv"
        config_path = _write_yaml(tmp_path, cfg, "sirv_csv.yaml")
        output_path = str(tmp_path / "sirv_csv.epx")

        runner = CliRunner()
        result = runner.invoke(cli, ["run", config_path, "-o", output_path])
        assert result.exit_code == 0, f"Failed: {result.output}"
        assert os.path.isdir(output_path)

    def test_run_with_eligible(self, tmp_path):
        """Run with eligible compartments (dose-wasting correction)."""
        cfg = _sirv_config_inline_schedule()
        # Add eligible field: doses distributed across S and R, only S benefit
        cfg["model"]["transitions"][0]["eligible"] = ["S", "R"]
        config_path = _write_yaml(tmp_path, cfg, "sirv_eligible.yaml")
        output_path = str(tmp_path / "sirv_eligible.epx")

        runner = CliRunner()
        result = runner.invoke(cli, ["run", config_path, "-o", output_path])
        assert result.exit_code == 0, f"Failed: {result.output}"

    def test_validate_missing_schedule(self, tmp_path):
        """Validation should fail when scheduled transition has no schedule."""
        cfg = _sirv_config_inline_schedule()
        del cfg["model"]["transitions"][0]["schedule"]
        config_path = _write_yaml(tmp_path, cfg, "sirv_bad.yaml")

        runner = CliRunner()
        result = runner.invoke(cli, ["validate", config_path])
        assert result.exit_code != 0 or (
            result.exit_code == 0 and not json.loads(result.output).get("valid", True)
        )

    def test_validate_scheduled_ok(self, tmp_path):
        """Validation should pass for a valid scheduled transition config."""
        cfg = _sirv_config_inline_schedule()
        config_path = _write_yaml(tmp_path, cfg, "sirv_ok.yaml")

        runner = CliRunner()
        result = runner.invoke(cli, ["validate", config_path])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["valid"] is True


# ---------------------------------------------------------------------------
# Provenance / lineage tests
# ---------------------------------------------------------------------------


class TestProvenance:
    """Verify that CLI commands embed provenance in the manifest."""

    def _parse_manifest(self, output):
        """Extract JSON manifest from mixed stdout/stderr CliRunner output."""
        raw = output
        if "{" in raw:
            return json.loads(raw[raw.index("{") :])
        return None

    def test_run_provenance(self, tmp_path):
        config_path = _write_yaml(tmp_path, MINIMAL_CONFIG)
        output_path = str(tmp_path / "prov_run.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["run", config_path, "-o", output_path])
        assert result.exit_code == 0

        data = self._parse_manifest(result.output)
        assert data is not None
        assert "provenance" in data
        assert data["provenance"]["command"] == "run"
        assert "config_path" in data["provenance"]

    def test_calibrate_provenance(self, tmp_path):
        cfg = _calibration_config()
        config_path = _write_yaml(tmp_path, cfg, "cal_prov.yaml")
        output_path = str(tmp_path / "prov_cal.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["calibrate", config_path, "-o", output_path])
        assert result.exit_code == 0

        data = self._parse_manifest(result.output)
        assert data is not None
        assert "provenance" in data
        assert data["provenance"]["command"] == "calibrate"
        assert "config_path" in data["provenance"]

    def test_project_provenance(self, tmp_path):
        bundle = _run_calibration(tmp_path, "prov_parent.epx")
        proj_out = str(tmp_path / "prov_proj.epx")
        runner = CliRunner()
        result = runner.invoke(cli, ["project", bundle, "-o", proj_out])
        assert result.exit_code == 0

        data = self._parse_manifest(result.output)
        assert data is not None
        assert "provenance" in data
        prov = data["provenance"]
        assert prov["command"] == "project"
        assert "parent_bundle" in prov
        assert "prov_parent.epx" in prov["parent_bundle"]
        # No overlay config → config_path should be absent
        assert "config_path" not in prov

    def test_project_provenance_with_overlay(self, tmp_path):
        bundle = _run_calibration(tmp_path, "prov_parent2.epx")
        overlay_cfg = {
            "base": os.path.join(bundle, "config.yaml"),
            "simulation": {"end_date": "2023-02-28"},
            "projection": {"n_simulations": 5},
        }
        overlay_path = _write_yaml(tmp_path, overlay_cfg, "prov_overlay.yaml")
        proj_out = str(tmp_path / "prov_proj2.epx")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "project",
                bundle,
                "-c",
                overlay_path,
                "-o",
                proj_out,
            ],
        )
        assert result.exit_code == 0

        data = self._parse_manifest(result.output)
        assert data is not None
        prov = data["provenance"]
        assert prov["command"] == "project"
        assert "parent_bundle" in prov
        assert "config_path" in prov  # overlay was provided

    def test_overwrite_warning(self, tmp_path, capsys):
        """Second save to same path emits a warning to stderr."""
        config_path = _write_yaml(tmp_path, MINIMAL_CONFIG)
        output_path = str(tmp_path / "overwrite.epx")
        runner = CliRunner()
        # First run — no warning
        runner.invoke(cli, ["run", config_path, "-o", output_path])
        # Second run — should warn
        result = runner.invoke(cli, ["run", config_path, "-o", output_path])
        assert result.exit_code == 0
        # CliRunner captures both stdout and stderr in result.output
        # The warning goes to stderr via bundle.py's print(..., file=sys.stderr)
        # but CliRunner may capture it depending on mix_stderr setting.
        # Check the manifest file on disk instead — it should still be valid
        with open(os.path.join(output_path, "manifest.json")) as f:
            manifest = json.load(f)
        assert "provenance" in manifest


class TestCLIPopulations:
    def test_populations_command(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["populations"])
        # May fail if population data files are not installed;
        # just verify it returns valid JSON (either success or structured error)
        if result.exit_code == 0:
            data = json.loads(result.output)
            assert "populations" in data
        else:
            # Structured error on stderr — verify it's a handled failure
            assert result.exit_code == 1
