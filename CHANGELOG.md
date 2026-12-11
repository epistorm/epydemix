# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Changed

* **The dead no longer count in infection pressure.** Compartments can be marked as non-living, with `EpiModel(non_living=[...])` or `add_compartments(..., alive=False)`, and are left out of each group's size in `I/N`. `load_predefined_model(..., outcome="deaths")` marks `Dead` automatically, so SIRD and SEIRD results change: as deaths accumulate, transmission is no longer diluted by the dead. Compartments that are not marked behave as before, and models without non-living compartments give identical results. A group with no living members now contributes zero infection pressure instead of a division by zero.

## [1.6.0] - 2026-11-12

### Added

* **Validation of CLI interventions.** `epydemix validate` reports:
  * as errors: a missing or negative factor, a factor that is not a number, both `reduction_factor` and `reduction` set, missing or invalid dates, a start date after the end date, and a layer that is not one of the population's contact layers (with a suggestion for a near miss). Before, the last of these failed only at run time, with a bare `KeyError`;
  * as warnings: a factor of 1.0, which has no effect, and a factor above 1, which increases contacts.

### Changed

* **CLI interventions: `reduction` is renamed `reduction_factor`**, the name and meaning used by the Python API. `reduction` still works, with the same meaning and identical results, but `validate`, `run`, `calibrate` and `project` warn that it is deprecated. `epydemix schema` now states what the value means.

### Fixed

* **Initial conditions were truncated toward zero.** `apply_initial_conditions` wrote values into an integer array, so fractional values lost their decimals without any warning. In the CLI, an integer initial condition split across age groups lost people: `Infected: 5` on the Netherlands started every run with 3 infected people and none under 20, which made early extinction far more likely. The CLI now uses largest-remainder rounding, so an integer total is kept exactly, and makes each group sum to its size. In the Python API, non-integer values in `initial_conditions_dict` are rounded to the nearest integer with a `UserWarning` instead of being truncated. `epydemix validate` now rejects counts that are not whole numbers, negative values, and booleans in `initial_conditions`.
* **The meaning of CLI intervention values was documented backwards.** The value is the factor the layer's contacts are multiplied by, which is the share kept, as in `EpiModel.add_intervention(reduction_factor=...)`. `AGENT.md` described it as the share removed (`reduction: 0.8  # 80% reduction`), and the "school closure" in `AGENT_EXAMPLES.md` (`reduction: 0.9`) kept 90% of school contacts. Configs written from these docs got the complement of the intended reduction for every value except 0.5, so results of CLI studies that used other values are worth re-checking. The simulation itself is unchanged.

---

## [1.5.0] - 2026-10-21

### Added

* **Agent framework: the `epydemix` command-line tool.** Installed with `pip install "epydemix[agent]"`, it runs the whole workflow from files, so that an LLM agent or any automated pipeline can drive epydemix without reading source code or keeping Python objects in memory. It is just as usable by hand. Commands:
  * discovery: `models`, `schema` (a model's parameters as JSON Schema, or `--format describe`), `defaults` (literature-based parameter sets for COVID-19, influenza and measles), `populations`;
  * `validate`, `run`, `calibrate` and `project`, all driven by a YAML (or JSON) config. A config can inherit from another with `base:`, which makes scenario sweeps short;
  * `inspect` (`manifest`, `peak`, `summary`, `quantiles`, `posterior`, `fit`) and `compare` (attack rate, peak, peak date, deaths, days over a threshold, final value, with differences from a baseline).

  Every command prints JSON to stdout and diagnostics to stderr. The validator checks content as well as structure: parameter names (suggesting the closest one when misspelled) and ranges, parameters a model would silently ignore or leave at their defaults, compartment names in initial conditions, dates, and the transitions of custom models. `run`, `calibrate` and `project` refuse an invalid config. [`AGENT.md`](https://github.com/epistorm/epydemix/blob/main/AGENT.md) is the reference written for agents, [`AGENT_EXAMPLES.md`](https://github.com/epistorm/epydemix/blob/main/AGENT_EXAMPLES.md) adds plotting recipes and worked examples, and [`AGENT_FRAMEWORK.md`](https://github.com/epistorm/epydemix/blob/main/AGENT_FRAMEWORK.md) is an overview for people. The framework is described in a [preprint](https://arxiv.org/abs/2609.28692).
* **Result bundles** (`epydemix.io`). `run`, `calibrate` and `project` save their results as `.epx` folders: Parquet files (trajectories, or posterior, distances, weights and fitted trajectories for a calibration), a `manifest.json` with the column schema of every file and the provenance of the bundle, the config that produced it, and a `figures/` folder. Every run is seeded, and the seed is recorded in the manifest and in the stored config, so re-running a bundle's `config.yaml` reproduces it exactly. `epydemix.io` provides `save_bundle`, `load_bundle`, `load_bundle_dataframe`, `add_figure_to_manifest`, `inspect_bundle` and `compare_bundles`, and `SimulationResults.save()` / `CalibrationResults.save()` (with matching `load()`) save results from Python.
* **Parameter registry** (`epydemix.parameters`). `ParameterSpec` and `ParameterRegistry` describe a model's parameters: meaning, units, valid range, default. The predefined models and their modules register theirs, available as `EpiModel.parameter_registry`; `EpiModel.register_parameter_spec()` adds one to a custom model.
* **`scheduled` transition kind**, for flows driven by a given number of doses per day and group, such as a vaccination campaign: `rate = min(doses / source, 0.999)`, or, with a list of eligible compartments that also receive doses, `min(doses / eligible, 0.999)`.
* **Tutorial 13**, a walkthrough of the command-line interface on one question (how the timing of a reduction in transmission changes a COVID-like epidemic in Italy), including calibration and projection.
* **Documentation**: a "Command line and AI agents" page in the user guide, an API page for `epydemix.io`, and the agent framework preprint on the citing page.
* New optional dependency groups: `io` (`pyarrow`, for bundles), and `cli` / `agent` (`pyarrow`, `click`, `pyyaml`, for the command-line tool; the two are identical). The `epydemix` console script is installed with the package.

### Changed

* The `docs` extra now includes `pyarrow`, needed to document `epydemix.io`.

---

## [1.4.0] - 2026-10-12

### Added

* `SimulationResults.to_dataframe(variables=None)` returns all trajectories as one tidy (long) DataFrame with columns `sim_id`, `date`, `variable` and `value`, one row per simulation, date and variable. Compartments and transitions are both included under their usual names (e.g. `I_total`, `S_to_I_total`); `variables` selects a subset and unknown names raise a `ValueError`.
* `EpiModel.copy(name=None)` returns an independent copy of the model for scenario comparisons: compartments, parameters, overrides, transitions, interventions, registered transition kinds and the population are all copied, so changes to the copy never affect the original. An unmodified copy gives the same results as the original for the same seed.
* `EpiModel.remove_transition(source, target, kind=None, agent=None)` removes transitions between two compartments and returns them. A model can have several transitions between the same pair (e.g. `SEIAR`'s `Susceptible → Exposed`, mediated once by `Infected` and once by `Asymptomatic`): by default all are removed, and `kind` and/or `agent` (the mediating compartment) narrow the selection. Raises a `ValueError` if nothing matches.
* `EpiModel.remove_compartment(compartment)` removes a compartment together with every transition that leaves it, enters it, or is mediated by it, and returns the removed transitions. Remaining compartments and transitions are renumbered. Transitions of custom kinds that refer to the compartment only through their `params` cannot be detected and must be removed explicitly.

### Changed

* **Redesigned documentation.** The [Read the Docs site](https://epydemix.readthedocs.io/) now uses the Furo theme and is organised as a user guide (models, populations, simulations, interventions, calibration, plotting), the twelve tutorials rendered inside the site with their saved outputs, and a curated API reference in place of the raw module listing. Sources moved from reStructuredText to Markdown in `docs/source/`. Documentation dependencies are now the `docs` extra (`pip install "epydemix[docs]"`), replacing `docs/requirements.txt`; the build fails on warnings on Read the Docs and in a new CI job. Docstrings of `ABCSampler.calibrate`, `Population`, `plot_posterior_distribution` and `plot_distance_distribution` were reformatted so they render correctly (no behavior change).
* Rates written as expressions (e.g. `"beta * (1 - eff)"`) are now evaluated once per simulation instead of once per time step. Previously `compute_spontaneous_transition_rate` and `compute_mediated_transition_rate` deep-copied all parameter arrays and evaluated the expression for every time step at each step, only to keep one row, so the cost grew with the square of the run length. Results are unchanged: outputs are bit-for-bit identical for the same seed, and each `simulate()` call still evaluates expressions with its own parameters, so calibration is unaffected. The one behavioral difference: a custom transition function (registered via `register_transition_kind`) that modifies `data["parameters"]` in the middle of a run no longer affects expression rates for the rest of that run. The new helper `evaluate_rate_expression` in `epimodel.py` holds this logic; calling the rate functions directly with a `data` dictionary that has no `"expression_cache"` key behaves as before.

* `EpiModel.add_transition()` now raises a `ValueError` when `kind` is not a registered transition kind (e.g. a typo such as `"mediatd"`), listing the registered kinds. Previously the mistake only surfaced when running a simulation, often with an unrelated error message. Custom kinds must now be registered with `register_transition_kind` *before* the transitions that use them are added.

### Fixed

* `EpiModel.clear_transitions()` now also resets `transitions_idx`. Previously the old transition names and indices survived the clear, so adding a different set of transitions afterwards made `run_simulations` fail with `RuntimeError: Simulation failed: index N is out of bounds for axis 1 ...`.
* `EpiModel.clear_compartments()` now also clears the model's transitions, which referred to the removed compartments.
* `EpiModel.add_compartments()` now raises a `ValueError` when a compartment is already in the model (or repeated in the same call), instead of silently adding a duplicate that left `compartments` and `compartments_idx` out of sync.
* `EpiModel.create_default_initial_conditions()` now raises a clear `ValueError` asking for `initial_conditions_dict` when the model has no `mediated` transitions (e.g. a spontaneous-only model, or one using only custom transition kinds). Previously it failed with `max() arg is an empty sequence`.
* Default initial conditions for `load_predefined_model("SIS", vaccination=True)` no longer split the non-infected population evenly between `Susceptible` and `Vaccinated`; everyone who is not infected now starts in `Susceptible`. The fallback used when every mediated source has an inflow now also discards candidates that are fed by another candidate. Simulations of this model that relied on the default initial conditions will give different results.
* `evaluate()` in `utils.py` no longer appends `"Mult"` and `"Pow"` to evalidate's shared `base_eval_model.nodes` list on every call. It is called once per time step for every rate written as an expression (e.g. `"beta * (1 - eff)"`), so the list grew without bound within a process (about 6 MB per 1,000 one-year simulations with one expression rate) and `*` / `**` became permanently allowed for any other code using evalidate's default model. `evaluate()` now uses a private copy of the model built once at import. Accepted expressions and simulation results are unchanged.
* `mape` in `calibration/metrics.py` no longer returns `inf` or `nan` when some observed values are zero (common for early incidence data). Those points are now excluded from the average with a warning, and a `ValueError` is raised if all observed values are zero. Results are unchanged for data without zeros.

---

## [1.3.2] - 2026-07-29

### Changed

* **Reproducible ABC-SMC calibration.** `ABCSampler` now accepts an `rng` argument (an `int` seed or `np.random.Generator`) that governs *all* calibration randomness — prior sampling, perturbation kernel proposals, and posterior resampling — not just the underlying simulation. Previously, only `simulate()`/`EpiModel.run_simulations()` accepted an `rng`; the ABC-SMC layer itself (`sample_prior`, `Perturbation.propose`, particle resampling in `_run_smc_generation` and `run_projections`) drew from the unseeded global `np.random` state, so two calibration runs with an identically-seeded simulation could still diverge. `Perturbation.propose()` (and its `DefaultPerturbationContinuous`/`DefaultPerturbationDiscrete` implementations) and `sample_prior()` now take an optional `rng` parameter accordingly; this is a signature change for any custom `Perturbation` subclass.
* `ABCSampler.run_projections()` now accepts its own optional `rng` argument. Precedence for the seed source is: this call's `rng=`, then an `"rng"` key in `parameters`, then the sampler's own `rng` (so seeding the `ABCSampler` already makes its projections reproducible by default). Each of the `iterations` trajectories gets an independent child generator spawned (via `SeedSequence.spawn_key`) from that seed, so trajectories don't share a single advancing stream, and two `run_projections` calls given the same seed draw the same paired posterior samples.
* `EpiModel.run_simulations()`, `simulate()`, `stochastic_simulation()`, and `multinomial()` now accept an integer seed directly for `rng` (in addition to an `np.random.Generator`), via `np.random.default_rng(rng)`.

### Fixed

* `run_projections` no longer breaks on NumPy < 1.25, where `BitGenerator.seed_seq` is not yet a public attribute; it now falls back to the private `_seed_seq` when the public accessor is unavailable.

---

## [1.3.1] - 2026-07-02

### Fixed

* `pyproject.toml` now lists `numba` as an optional extra (`pip install epydemix[numba]`), restoring the JIT-compiled speedup for `_multinomial_probs` (the hot path in stochastic simulation) advertised in the [1.2.0] changelog entry. `requirements.txt` and `setup.py` have listed `numba>=0.57.0` since 1.2.0, but `pyproject.toml`'s `dependencies` was never updated to match — since PyPI installs are driven by `pyproject.toml`, `pip install epydemix` never actually installed `numba`, silently falling back to the un-JIT'd Python path (no crash: `utils.py` already wraps the import in a `try/except` with a no-op decorator fallback). `numba`'s own hard dependency, `llvmlite`, bundles LLVM and is 40-60MB per wheel, so it's exposed as an opt-in extra rather than a base dependency.

---

## [1.3.0] - 2026-07-01

### Changed

* **Breaking:** `add_outcome` in `predefined_models.py` now interprets `mortality_rate` / `hospitalization_rate` as the *fraction* of the Infected outflow that goes to Dead / Hospitalized, rescaling the existing Infected outflow (e.g. `Infected → Recovered`) by `(1 - rate)`. Previously these were independent day⁻¹ rates competing with `recovery_rate` for the same Infected pool, which meant `hospitalization_rate=0.02` did not mean "2% of infections are hospitalized" — it meant an extra, independent hazard on top of recovery. This matches the branching-fraction convention already used by `asymptomatic_fraction` in `create_seiar`. Existing code passing `outcome=` will see a behavior change: pass the intended fraction (e.g. `0.02` for "2% hospitalized") rather than a standalone rate.

### Fixed

* `add_vaccination` in `predefined_models.py` now routes breakthrough infections (`Vaccinated → ...`) to **Exposed** when the backbone has an Exposed compartment (`SEIR`, `SEIAR`), instead of always jumping straight to `Infected`. Previously, vaccinated individuals who got infected on `SEIR`/`SEIAR` backbones skipped the incubation stage entirely; they now correctly re-enter `Exposed` and progress through incubation like any other infection. Behavior for `SIR`/`SIS` (`Vaccinated → Infected`) is unchanged.
* `apply_initial_conditions` in `utils.py` now raises a `ValueError` (surfaced as `RuntimeError: Simulation failed: ...` from `run_simulations`) when `initial_conditions_dict` contains a compartment name not present in the model, instead of silently ignoring the mismatched key and leaving the intended compartment at 0 population for the whole simulation. Fixes [#20](https://github.com/epistorm/epydemix/issues/20).
* `stochastic_simulation` in `epimodel.py` no longer double-counts recorded transition counts when a model has two or more `Transition` objects sharing the same `(source, target)` pair (e.g. `SEIAR`'s `Susceptible → Exposed`, defined once mediated by `Infected` and once by `Asymptomatic`). The underlying rate accumulation and population updates were always correct; only the `transitions_evolution` bookkeeping loop was re-adding the same combined flow once per contributing `Transition` object. This affects `SEIAR`'s recorded `Susceptible_to_Exposed` trajectory (previously ~2x the true flow) and any user-defined model with a duplicate `(source, target)` transition pair; compartment populations (`compartments_evolution`) were never affected.
* Fixed a flaky `test_calibration` (`test_tutorial4.py`) that could occasionally fail with `ValueError: pvals < 0, pvals > 1 or pvals contains NaNs`, caused by the unseeded `mock_population` fixture being able to sample a zero-population age group and dividing by zero in the force-of-infection computation. The fixture now samples population sizes from 1 upward instead of 0.

---

## [1.2.1] - 2026-05-15

### Added

* New `SEIAR` backbone model in `load_predefined_model`: adds an **Asymptomatic** infectious compartment branching from Exposed. New parameters: `asymptomatic_fraction`, `asymptomatic_recovery_rate`, `asymptomatic_relative_infectivity`.
* Three orthogonal modular extensions that can be composed on top of any backbone via keyword arguments to `load_predefined_model`:
  * `waning_immunity=True` — adds an **R → S** spontaneous transition (`waning_rate`, default `1/365`). Not compatible with `SIS`.
  * `vaccination=True` — adds a **Vaccinated** compartment with `S → Vaccinated` (rate `vaccination_rate`) and `Vaccinated → Infected` at reduced rate `transmission_rate * (1 - vaccine_efficacy)`.
  * `outcome="deaths"` — adds a **Dead** compartment with an `Infected → Dead` spontaneous transition (`mortality_rate`).
  * `outcome="hospitalization"` — adds a **Hospitalized** compartment with `Infected → Hospitalized` (`hospitalization_rate`) and `Hospitalized → Recovered` (`hospitalization_recovery_rate`). Not compatible with `SIS`.
* `SUPPORTED_MODELS` updated to `["SIR", "SEIR", "SIS", "SEIAR"]`.
* All new rate parameters accept scalars, 1D time-varying arrays of shape `(T,)`, or 2D age-stratified arrays of shape `(T, G)`, consistent with the existing parameter system.
* Tests for all new backbones and modules in `tests/test_predefined_models.py`, bringing `predefined_models.py` to 100% coverage.

### Fixed

* `create_default_initial_conditions` in `epimodel.py` now correctly handles models with duplicate mediated-transition sources (e.g. SEIAR, where `S` appears twice) and models where module compartments like `Vaccinated` or `Exposed` are transition targets. The method now uses a three-level strategy: (1) seed residual population into sources with no inflow at all; (2) if all sources have inflow (e.g. SIRS where waning makes `S` a target), fall back to the source with the most outgoing mediated transitions, preferring non-mediated-targets. This ensures `Susceptible` always receives the bulk of the population and accumulator compartments (`Vaccinated`, `Exposed`, `Hospitalized`, `Dead`) always start at zero when no explicit initial conditions are provided.

### Tutorials

* Added Tutorial 12: Predefined Epidemic Models — demonstrates all four backbone models and the three modular extensions (waning immunity, vaccination, outcome tracking), with side-by-side comparisons and an example of time-varying parameter overrides post-construction.

---

## [1.2.0] - 2026-05-12

### Added

* [Numba](https://numba.pydata.org/) JIT compilation for the multinomial probability computation (`_multinomial_probs` in `utils.py`). The probability kernel is compiled at import time via `@njit`, eliminating interpreter overhead on the hot simulation path.
* Added `numba>=0.57.0` as a dependency in `requirements.txt`, `setup.py`, and `pyproject.toml`.
* Support for US county-level geographies (~3,000 locations) from the `epydemix-data` repository (now at `v1.2.0`). Counties are stored using folder names following the `Country__State__County_Name` convention (e.g., `United_States__Alabama__Autauga_County`).
* `locations.csv` now includes two new columns: `level` (integer: 0=country, 1=state/province/region, 2=US county) and `iso_code` (ISO 3166-1 alpha-2 for countries such as `US`; ISO 3166-2 for states such as `US-AL`; 5-digit FIPS code for US counties such as `01001`).
* Optional `level` parameter to `get_available_locations()` to filter the returned DataFrame to a specific geographic level (0, 1, or 2). Silently ignored when the loaded `locations.csv` lacks a `level` column, preserving backward compatibility with `data_version="v1.1.0"`.

### Changed

* Optimized `compute_spontaneous_transition_rate()` and `compute_mediated_transition_rate()` in `epimodel.py`: when the rate expression is a plain parameter name that already exists in the parameters dictionary, the value is looked up directly instead of triggering a full `evaluate()` call with a `deepcopy` of the parameter environment. This avoids unnecessary copying on the hot simulation path.
* Location names in `epydemix-data` now use `_` for spaces within a single geographic name and `__` as a separator between hierarchy levels (e.g., `United_States__Alabama__Autauga_County`). Country and state names present in `v1.1.0` have been renamed consistently (spaces replaced by `_`).
* Default `data_version` bumped from `"v1.1.0"` to `"v1.2.0"` across `load_epydemix_population()`, `get_available_locations()`, `EpiModel.__init__()`, `EpiModel._load_or_create_population()`, and `EpiModel.import_epydemix_population()`.
* `validate_population_name()` error message now includes a hint about the `_` / `__` naming convention and directs users to call `get_available_locations()` to browse valid names.

---

## [1.1.0] - 2026-02-24

### Changed

* Added support for two new demographic attributes: `"sex"` and `"race_ethnicity"`, with the same folder structure as `"age"`.
* Added `"litvinova_2025"` as a new contact source. For `"age"`, it uses the same mapping as `"prem"`. For `"sex"` and `"race_ethnicity"`, it is the only available contact source.
* Updated default `data_version` from `"vtest"` to `"v1.1.0"` across `load_epydemix_population()`, `get_available_locations()`, and `EpiModel`.
* Updated `supported_contacts_sources` defaults to include `"sex"` and `"race_ethnicity"` keys with `["litvinova_2025"]`, and added `"litvinova_2025"` to the `"age"` sources list.
* Updated data paths to match restructured `epydemix-data` repository: data now lives under `data/{attribute}/`, demographic file renamed from `age_distribution.csv` to `population.csv`, contact matrix files no longer use `contacts_matrix_` prefix, and `locations.csv` moved to `data/{attribute}/locations.csv`.
* Added `attribute` parameter (default `"age"`) to `load_epydemix_population()`, `get_available_locations()`, and `EpiModel` to support the new attribute layer in the data directory structure.
* Added `data_version` parameter (default `"v1.1.0"`) to `load_epydemix_population()`, `get_available_locations()`, and `EpiModel` to allow pinning the `epydemix-data` repository to a specific git tag. Replaces the old `path_to_data_github` URL parameter.
* Changed `supported_contacts_sources` from `List[str]` to `Dict[str, List[str]]` (keyed by attribute) in `load_epydemix_population()` and `EpiModel`, so each attribute can define its own set of valid contact sources.
* Demographic and contact matrix aggregation logic is now only applied when `attribute == "age"`. Non-age attributes use raw data without aggregation.
* Migrated linting and formatting tooling to [Ruff](https://docs.astral.sh/ruff/), replacing the previous linting setup.
* Simplified `get_available_locations()` to always fetch from remote GitHub URL, removing the `path_to_data` parameter. Now only accepts `attribute` and `data_version` parameters.

### Added

* Added `default_population_size` parameter (default `100000`) to `EpiModel` to allow configuring the size of the default population when `use_default_population=True`.
* Added per-simulation time/budget checks to ABC-SMC (`run_smc`): `_initialize_particles` and `_run_smc_generation` now accept `start_time`, `max_time`, `total_simulations_budget`, and `n_simulations` parameters, returning `None` when interrupted mid-generation. `run_smc` handles `None` by discarding the incomplete generation and keeping the last fully completed one, preventing indefinite overshooting when the acceptance rate drops near zero.
* Added `verbose` parameter to `_check_stopping_conditions` to suppress duplicate log messages from inner loops.
* Added tests for ABC-SMC with time limit, budget limit, generation-0 interruption, verbose output, `minimum_epsilon` stopping, and no-limits backward compatibility.
* Added `ignore_nan` parameter to quantile computation methods in `CalibrationResults` (`_compute_quantiles()`, `get_calibration_quantiles()`, `get_projection_quantiles()`) and `SimulationResults` (`get_quantiles()`, `get_quantiles_transitions()`, `get_quantiles_compartments()`) to handle NaN values from epidemic start date priors. Uses `np.nanquantile` when enabled, with warnings for variables exceeding 50% NaN values.
* Comprehensive test coverage for the new `ignore_nan` functionality.
* Added `variables` parameter to trajectory and quantile methods in `CalibrationResults` (`get_calibration_trajectories()`, `get_projection_trajectories()`, `get_calibration_quantiles()`, `get_projection_quantiles()`) and `SimulationResults` (`get_quantiles()`, `get_quantiles_transitions()`, `get_quantiles_compartments()`) to filter variables before array stacking, reducing memory usage.
* Added a `CONTRIBUTING.md` guide for new contributors.
* Added a CI workflow (`.github/workflows/ci.yml`) and pre-commit configuration (`.pre-commit-config.yaml`) for automated linting checks.
* Added `dev-requirements.txt` with development dependencies.
* Improved `plot_population()`: bar labels now use human-readable suffixes (K/M/B) for absolute numbers and append `%` for percentages by default. Changed default `xlabel` from `"Age group"` to `"Demographic group"`.

### Tutorials

* Added Tutorial 11: Using [Epistorm-Mix](https://www.epistorm.org/data/epistorm-mix) Contact Matrices, demonstrating the new `sex` and `race_ethnicity` demographic attributes based on [Litvinova et al. (2025)](https://www.medrxiv.org/content/10.1101/2025.11.20.25340662v1), with visualization of contact matrices, comparison of mean contacts across demographic groups, and SIR simulations with attack rate analysis.

### Data

* Added two new demographic attributes in **epydemix-data**: `"sex"` and `"race_ethnicity"`, with population and contact matrix data for the United States.
* Added `"litvinova_2025"` contact matrices for all three attributes (`age`, `sex`, `race_ethnicity`).

### Fixed

* Fixed `TypeError: ufunc 'isnan' not supported` when `_compute_quantiles` encounters non-numeric arrays (e.g., dates) with `ignore_nan=True`. The method now skips non-numeric arrays in NaN checks and quantile computation loops.

---

## [1.0.2] – 2025-10-30

### Added

* Custom multinomial sampling implementation: replaces `numpy.random.multinomial()` to improve the calculation of transition probabilities.

  * Transition rate functions now return *rates* instead of *risks*, as the conversion is automatically handled during multinomial sampling.
  * Users can enable linear approximation to the probabilities using the `apply_linear_approximation` argument in `simulate()` and `EpiModel.run_simulations()`.
  
* Support for reproducible random generation: both `simulate()` and `EpiModel.run_simulations()` now include an `rng` argument accepting a `numpy.random.Generator` object.

  * By default, it is set to `None`, in which case `numpy.random.default_rng()` is used.
  * Users can supply a custom generator to ensure reproducibility.
* Expanded `simulate()` arguments to optimize the execution time of `EpiModel.run_simulations()`.
* `ABCSampler.run_projections()` improvement: now incorporates ABC weights when sampling parameter sets from the approximate posterior distribution.
* Improved `epydemix.visualization.plot_quantiles()`: added the `data_date_column` argument (default: `"date"`) to allow users to specify the name of the date column in the provided data frame.
* Added a new utils function to create initial conditions dictionary (`utils.get_initial_conditions_dict`).

### Changed

* Internal handling of transition rate functions adjusted to reflect the new multinomial sampling mechanism (e.g., `compute_mediated_transition_rate()` and `compute_spontaneous_transition_rate()`). Advanced users defining custom transition types should review their rate functions accordingly.

### Tutorials

* Added three new tutorials:

  * Modeling of multiple pathogen strains using a two-virus SIR-like model.
  * Implementation of a realistic vaccination campaign rollout, including age-specific dose administration and a new transition type for vaccinations.
  * Speeding up simulations and calibration using `multiprocess`.

### Data

* Updated U.S. national and state population data in the **epydemix_data** repository using the more recent estimates from the U.S. Census Bureau.

### Compatibility

* These updates do **not** introduce breaking changes. Existing code written for previous versions remains compatible.
