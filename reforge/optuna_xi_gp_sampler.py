import json
from typing import Any

import numpy as np
import optuna
import torch
from optuna._gp import acqf as acqf_module
from optuna._gp import gp
from optuna._gp import search_space as gp_search_space
from optuna.distributions import BaseDistribution
from optuna.samplers._gp.sampler import GPSampler
from optuna.samplers._gp.sampler import _get_constraint_vals_and_feasibility
from optuna.samplers._gp.sampler import _standardize_values
from optuna.study import Study
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial
from optuna.trial import TrialState


def _run_with_cpu_default_device(fn):
    """Mirror Optuna's CPU-only intent without relying on `with torch.device(...)`.

    Newer Optuna releases use `with torch.device("cpu")`, but in this environment
    `torch.device` is not a context manager. We temporarily switch the default
    device to CPU when the API is available, then restore it.
    """
    set_default_device = getattr(torch, "set_default_device", None)
    get_default_device = getattr(torch, "get_default_device", None)
    if set_default_device is None or get_default_device is None:
        return fn()

    previous_device = get_default_device()
    if str(previous_device) == "cpu":
        return fn()

    set_default_device("cpu")
    try:
        return fn()
    finally:
        set_default_device(previous_device)


class XiGPSampler(GPSampler):
    """GPSampler variant with an additive xi on the LogEI threshold."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        independent_sampler: optuna.samplers.BaseSampler | None = None,
        n_startup_trials: int = 10,
        ei_xi: float = 0.0,
        deterministic_objective: bool = False,
        constraints_func=None,
        warn_independent_sampling: bool = True,
    ) -> None:
        super().__init__(
            seed=seed,
            independent_sampler=independent_sampler,
            n_startup_trials=n_startup_trials,
            deterministic_objective=deterministic_objective,
            constraints_func=constraints_func,
            warn_independent_sampling=warn_independent_sampling,
        )
        self._ei_xi = float(ei_xi)

    def sample_relative(
        self, study: Study, trial: FrozenTrial, search_space: dict[str, BaseDistribution]
    ) -> dict[str, Any]:
        if search_space == {}:
            return {}

        states = (TrialState.COMPLETE, TrialState.RUNNING)
        use_cache = len(study.directions) > 1 or self._constraints_func is not None
        trials = study._get_trials(deepcopy=False, states=states, use_cache=use_cache)
        completed_trials = [t for t in trials if t.state == TrialState.COMPLETE]

        if len(completed_trials) < self._n_startup_trials:
            return {}

        params = _run_with_cpu_default_device(
            lambda: self._sample_relative_impl(study, completed_trials, trials, search_space)
        )

        if params != {}:
            params_str = json.dumps(params)
            chunk_size = 2045
            for i in range(0, len(params_str), chunk_size):
                study._storage.set_trial_system_attr(
                    trial._trial_id,
                    f"gp:relative_params:{i // chunk_size}",
                    params_str[i : i + chunk_size],
                )
        return params

    def _sample_relative_impl(
        self,
        study: Study,
        completed_trials: list[FrozenTrial],
        trials: list[FrozenTrial],
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        internal_search_space = gp_search_space.SearchSpace(search_space)
        normalized_params = internal_search_space.get_normalized_params(completed_trials)

        sign = np.array([-1.0 if d == StudyDirection.MINIMIZE else 1.0 for d in study.directions])
        standardized_score_vals, _, _ = _standardize_values(
            sign * np.array([trial.values for trial in completed_trials])
        )

        if (
            self._gprs_cache_list is not None
            and len(self._gprs_cache_list[0].inverse_squared_lengthscales) != internal_search_space.dim
        ):
            self._gprs_cache_list = None

        gprs_list = []
        n_objectives = standardized_score_vals.shape[-1]
        is_categorical = internal_search_space.is_categorical
        for i in range(n_objectives):
            cache = self._gprs_cache_list[i] if self._gprs_cache_list is not None else None
            gprs_list.append(
                gp.fit_kernel_params(
                    X=normalized_params,
                    Y=standardized_score_vals[:, i],
                    is_categorical=is_categorical,
                    log_prior=self._log_prior,
                    minimum_noise=self._minimum_noise,
                    gpr_cache=cache,
                    deterministic_objective=self._deterministic,
                )
            )
        self._gprs_cache_list = gprs_list

        best_params: np.ndarray | None
        acqf: acqf_module.BaseAcquisitionFunc
        if self._constraints_func is None:
            if n_objectives == 1:
                assert len(gprs_list) == 1
                threshold = standardized_score_vals[:, 0].max() + self._ei_xi
                acqf = acqf_module.LogEI(
                    gpr=gprs_list[0],
                    search_space=internal_search_space,
                    threshold=threshold,
                    normalized_params_of_running_trials=self._get_normalized_params_of_running_trials(
                        trials, internal_search_space
                    ),
                )
                best_params = normalized_params[np.argmax(standardized_score_vals), np.newaxis]
            else:
                acqf = acqf_module.LogEHVI(
                    gpr_list=gprs_list,
                    search_space=internal_search_space,
                    Y_train=torch.from_numpy(standardized_score_vals),
                    n_qmc_samples=128,
                    qmc_seed=self._rng.rng.randint(1 << 30),
                )
                best_params = self._get_best_params_for_multi_objective(
                    normalized_params, standardized_score_vals
                )
        else:
            if n_objectives == 1:
                assert len(gprs_list) == 1
                constraint_vals, is_feasible = _get_constraint_vals_and_feasibility(
                    study, completed_trials
                )
                y_with_neginf = np.where(is_feasible, standardized_score_vals[:, 0], -np.inf)
                constr_gpr_list, constr_threshold_list = self._get_constraints_acqf_args(
                    constraint_vals, internal_search_space, normalized_params
                )
                i_opt = np.argmax(y_with_neginf)
                best_feasible_y = y_with_neginf[i_opt]
                threshold = (
                    best_feasible_y if np.isneginf(best_feasible_y) else best_feasible_y + self._ei_xi
                )
                acqf = acqf_module.ConstrainedLogEI(
                    gpr=gprs_list[0],
                    search_space=internal_search_space,
                    threshold=threshold,
                    constraints_gpr_list=constr_gpr_list,
                    constraints_threshold_list=constr_threshold_list,
                )
                best_params = (
                    None if np.isneginf(best_feasible_y) else normalized_params[i_opt, np.newaxis]
                )
            else:
                constraint_vals, is_feasible = _get_constraint_vals_and_feasibility(
                    study, completed_trials
                )
                constr_gpr_list, constr_threshold_list = self._get_constraints_acqf_args(
                    constraint_vals, internal_search_space, normalized_params
                )
                is_all_infeasible = not any(is_feasible)
                acqf = acqf_module.ConstrainedLogEHVI(
                    gpr_list=gprs_list,
                    search_space=internal_search_space,
                    Y_feasible=(
                        torch.from_numpy(standardized_score_vals[is_feasible])
                        if not is_all_infeasible
                        else None
                    ),
                    n_qmc_samples=128,
                    qmc_seed=self._rng.rng.randint(1 << 30),
                    constraints_gpr_list=constr_gpr_list,
                    constraints_threshold_list=constr_threshold_list,
                )
                best_params = (
                    self._get_best_params_for_multi_objective(
                        normalized_params[is_feasible],
                        standardized_score_vals[is_feasible],
                    )
                    if not is_all_infeasible
                    else None
                )

        normalized_param = self._optimize_acqf(acqf, best_params)
        return internal_search_space.get_unnormalized_param(normalized_param)
