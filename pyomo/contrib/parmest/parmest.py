# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________
#### Using mpi-sppy instead of PySP; May 2020
#### Adding option for "local" EF starting Sept 2020
#### Wrapping mpi-sppy functionality and local option Jan 2021, Feb 2021
#### Redesign with Experiment class Dec 2023

# Options for using mpi-sppy or local EF only used in the deprecatedEstimator class
# TODO: move use_mpisppy to a Pyomo configuration option
# False implies always use the EF that is local to parmest
use_mpisppy = True  # Use it if we can but use local if not.
if use_mpisppy:
    try:
        # MPI-SPPY has an unfortunate side effect of outputting
        # "[ 0.00] Initializing mpi-sppy" when it is imported.  This can
        # cause things like doctests to fail.  We will suppress that
        # information here.
        from pyomo.common.tee import capture_output

        with capture_output():
            import mpisppy.utils.sputils as sputils
    except ImportError:
        use_mpisppy = False  # we can't use it
if use_mpisppy:
    # These things should be outside the try block.
    sputils.disable_tictoc_output()
    import mpisppy.opt.ef as st
    import mpisppy.scenario_tree as scenario_tree
else:
    import pyomo.contrib.parmest.utils.create_ef as local_ef
    import pyomo.contrib.parmest.utils.scenario_tree as scenario_tree

from enum import Enum
import re
import importlib as im
import logging
import time
import types
import json
import numbers
from collections.abc import Callable
from itertools import combinations
from functools import singledispatchmethod
from collections import defaultdict

from pyomo.common.dependencies import (
    attempt_import,
    numpy as np,
    numpy_available,
    pandas as pd,
    pandas_available,
    scipy,
    scipy_available,
)

import pyomo.environ as pyo

from pyomo.opt import SolverFactory
from pyomo.environ import Block, ComponentUID
from pyomo.opt.results.solver import (
    assert_optimal_termination,
    check_optimal_termination,
)
from pyomo.common.flags import NOTSET
from pyomo.common.collections import ComponentSet
from pyomo.core.expr.visitor import identify_variables

from pyomo.contrib.sensitivity_toolbox.sens import get_dsdp

import pyomo.contrib.parmest.utils as utils
import pyomo.contrib.parmest.graphics as graphics
from pyomo.dae import ContinuousSet

from pyomo.common.deprecation import deprecated
from pyomo.common.deprecation import deprecation_warning

parmest_available = numpy_available & pandas_available & scipy_available

inverse_reduced_hessian, inverse_reduced_hessian_available = attempt_import(
    'pyomo.contrib.interior_point.inverse_reduced_hessian'
)

logger = logging.getLogger(__name__)


def SSE(model):
    """
    Returns an expression that is used to compute the sum of squared errors
    ('SSE') objective, assuming Gaussian i.i.d. errors

    Parameters
    ----------
    model : ConcreteModel
        Annotated Pyomo model
    """
    # check if the model has all the required suffixes
    _check_model_labels(model)

    # check that no measured value is missing
    _check_experiment_output_values(model)

    # SSE between the prediction and observation of the measured variables
    expr = (1 / 2) * sum(
        (y - y_hat) ** 2 for y_hat, y in model.experiment_outputs.items()
    )
    return expr


def SSE_weighted(model):
    """
    Returns an expression that is used to compute the 'SSE_weighted' objective,
    assuming Gaussian i.i.d. errors, with measurement error standard deviation
    defined in the annotated Pyomo model

    Parameters
    ----------
    model : ConcreteModel
        Annotated Pyomo model
    """
    # check if the model has all the required suffixes
    _check_model_labels(model)

    # check that no measured value is missing
    _check_experiment_output_values(model)

    # Check that measurement errors exist
    if not hasattr(model, "measurement_error"):
        raise AttributeError(
            'Experiment model does not have suffix "measurement_error". '
            '"measurement_error" is a required suffix for the "SSE_weighted" '
            'objective.'
        )

    # check if all the values of the measurement error standard deviation
    # have been supplied
    all_known_errors = all(
        model.measurement_error[y_hat] is not None for y_hat in model.experiment_outputs
    )

    if all_known_errors:
        # calculate the weighted SSE between the prediction
        # and observation of the measured variables
        try:
            expr = (1 / 2) * sum(
                ((y - y_hat) / model.measurement_error[y_hat]) ** 2
                for y_hat, y in model.experiment_outputs.items()
            )
            return expr
        except ZeroDivisionError:
            raise ValueError(
                'Division by zero encountered in the "SSE_weighted" objective. '
                'One or more values of the measurement error are zero.'
            )
    else:
        raise ValueError(
            'One or more values are missing from "measurement_error". All values of '
            'the measurement errors are required for the "SSE_weighted" objective.'
        )


def _validate_prior_FIM(prior_FIM, require_psd=True):
    """
    Validate user-supplied prior Fisher Information Matrix.

    Parameters
    ----------
    prior_FIM : pd.DataFrame
        Prior Fisher Information Matrix with parameter names as both row and
        column labels.
    require_psd : bool, optional
        If True, enforce positive semi-definiteness. Default is True.
    """
    if not isinstance(prior_FIM, pd.DataFrame):
        raise TypeError("prior_FIM must be a pandas DataFrame.")

    if set(prior_FIM.index) != set(prior_FIM.columns):
        raise ValueError(
            "prior_FIM row and column labels must match the same parameter names."
        )

    if not np.issubdtype(prior_FIM.values.dtype, np.number):
        raise TypeError("prior_FIM entries must be numeric.")

    if not np.all(np.isfinite(prior_FIM.values)):
        raise ValueError("prior_FIM entries must be finite.")

    if not np.allclose(prior_FIM.values, prior_FIM.values.T):
        raise ValueError("prior_FIM must be symmetric.")

    if require_psd:
        eigenvalues = np.linalg.eigvalsh(prior_FIM.values)
        if np.any(eigenvalues < -1e-10):  # tolerance for numerical noise
            raise ValueError("prior_FIM must be positive semi-definite.")


def _expanded_unknown_parameter_info(model):
    """
    Return scalar unknown parameter components, names, and ComponentUIDs.

    The unknown_parameters suffix may contain either scalar ComponentData
    objects or indexed components. Indexed components are expanded to their
    scalar data objects.
    """
    theta_components = []

    for c in model.unknown_parameters:
        if c.is_indexed():
            theta_components.extend(c.values())
        else:
            theta_components.append(c)

    theta_names = tuple(c.name for c in theta_components)
    theta_cuids = tuple(pyo.ComponentUID(c) for c in theta_components)

    return theta_components, theta_names, theta_cuids


def _calculate_L2_penalty(model, prior_FIM, theta_ref=None):
    """
    Calculates (theta - theta_ref)^T * prior_FIM * (theta - theta_ref)
    using label-based alignment for safety and subsets for efficiency.

    Parameters
    ----------
    model : ConcreteModel
        Annotated Pyomo model
    prior_FIM : pd.DataFrame
        Prior Fisher Information Matrix from previous experimental design
    theta_ref: dict, optional
        Reference parameter values used in regularization.
        If None, defaults to the current parameter values in the model.
    Returns
    -------
    expr : Pyomo expression
        Expression representing the L2-regularized objective addition
    """
    _validate_prior_FIM(prior_FIM, require_psd=True)

    # Get current model parameters
    theta_components, current_param_names, _ = _expanded_unknown_parameter_info(model)
    param_map = {p.name: p for p in theta_components}

    # Confirm all matching parameters in both prior_FIM index and columns
    common_params = [p for p in current_param_names if p in prior_FIM.columns]

    if len(common_params) == 0:

        logger.warning(
            "Warning: No matching parameters found between Model and Prior FIM. "
            "Returning standard objective."
        )

        return 0.0  # No regularization if no common parameters

    elif len(common_params) < len(set(prior_FIM.columns)):

        logger.warning(
            "Warning: Only a subset of parameters in the Prior FIM match the Model parameters. "
            "Regularization will be applied only to the matching subset."
        )
    else:

        logger.info(
            "All parameters in the Prior FIM match the Model parameters. "
            "Regularization will be applied to all parameters."
        )

    # Slice the dataframes to ONLY the common subset
    sub_FIM = prior_FIM.loc[common_params, common_params]

    # For the reference theta, we also subset to the common parameters.
    if theta_ref is not None:
        missing_ref = [p for p in common_params if p not in theta_ref]
        if missing_ref:
            raise ValueError(
                "theta_ref is missing values for parameter(s): "
                + ", ".join(missing_ref)
            )
    else:
        sub_theta = {param: pyo.value(param_map[param]) for param in common_params}
        logger.info(
            "theta_ref is None. Using initialized parameter values as reference."
        )
        theta_ref = sub_theta

    # Construct the Quadratic Form (The L2 term)
    # Create the (theta - theta_ref) vector, ensuring alignment by parameter name
    delta_params = np.array(
        [param_map[p] - theta_ref[p] for p in common_params]
    )  # (theta - theta_ref) vector

    # Compute the quadratic form: delta^T * FIM * delta
    l2_term = delta_params.T @ sub_FIM.values @ delta_params
    return l2_term


def L2_regularized_objective(
    model, prior_FIM, theta_ref=None, regularization_weight=1.0, obj_function=SSE
):
    """
    Calculates objective + regularization_weight*(theta - theta_ref)^T * prior_FIM * (theta - theta_ref)
    using label-based alignment for safety and subsets for efficiency.

    Parameters
    ----------
    model : ConcreteModel
        Annotated Pyomo model
    prior_FIM : pd.DataFrame
        Prior Fisher Information Matrix from previous experimental design
    theta_ref: dict, optional
        Reference parameter values used in regularization.
        If None, defaults to the current parameter values in the model.
    regularization_weight: float, optional
        Weighting factor for the regularization term. Default is 1.0.
    obj_function: callable, optional
        Built-in objective function selected by the user, e.g., `SSE`. Default is `SSE`.

    Returns
    -------
    expr : Pyomo expression
        Expression representing the L2-regularized objective
    """

    # Calculate the L2 penalty term
    l2_term = _calculate_L2_penalty(model, prior_FIM, theta_ref)

    # Combine with objective
    object_expr = obj_function(model)

    if obj_function is SSE or obj_function is SSE_weighted:
        # the built-in objectives include a 1/2 in front of the sum of squared
        # errors to cancel out the 2 in the gradient, so we apply the same factor
        # to the regularization term for consistency
        l2_term *= 0.5

    # Calculate the regularized objective
    l2reg_objective = object_expr + (regularization_weight * l2_term)

    return l2reg_objective


def _check_model_labels(model):
    """
    Checks if the annotated Pyomo model contains the necessary suffixes

    Parameters
    ----------
    model : ConcreteModel
        Annotated Pyomo model
    """
    required_attrs = ("experiment_outputs", "unknown_parameters")

    # check if any of the required attributes are missing
    missing_attr = [attr for attr in required_attrs if not hasattr(model, attr)]
    if missing_attr:
        missing_str = ", ".join(f'"{attr}"' for attr in missing_attr)
        raise AttributeError(
            f"Experiment model is missing required attribute(s): {missing_str}"
        )

    logger.info("Model has expected labels.")


def _check_experiment_output_values(model):
    """
    Checks that every measured value in the "experiment_outputs" suffix is
    present. A missing value (None or NaN) would otherwise reach the solver
    and fail without naming the data point.

    Parameters
    ----------
    model : ConcreteModel
        Annotated Pyomo model
    """
    missing = [
        y_hat.name
        for y_hat, y in model.experiment_outputs.items()
        if _is_missing_value(y)
    ]
    if missing:
        raise ValueError(
            f"Experiment outputs have missing measured values (None or NaN): "
            f"{missing}. Remove the missing data points from the "
            f'"experiment_outputs" suffix instead of passing missing values. '
            f"If the experiment has several outputs and removing a data point "
            f"from one output only is rejected by validate_experiment_outputs "
            f'(outputs that must share data points, e.g. with "SSE" and no '
            f"measurement errors), remove the data point for all outputs."
        )


def _validate_labeled_model(model, theta_components, experiment_number):
    """
    Check the labels of one experiment's model.

    Raises a ValueError for an unknown parameter that ParmEst cannot
    estimate: an immutable Param is a constant in every expression, so
    theta_est would silently return its value (and cov_est fail).

    Logs a warning, without changing anything, when:
    - with the unknown parameters fixed, the model has more free variables
      than equality constraints (and no inequality constraints), so ParmEst
      would also choose those extra degrees of freedom (e.g. an experiment
      input left unfixed) for each experiment, usually fitting the data
      exactly;
    - a variable labeled in "experiment_inputs" is not fixed;
    - a variable labeled in "experiment_outputs" is fixed, so its residual
      is a constant.
    """
    for theta in theta_components:
        if isinstance(theta, pyo.Param) or getattr(theta, "ctype", None) is pyo.Param:
            if not theta.parent_component().mutable:
                raise ValueError(
                    f"Unknown parameter '{theta.name}' of experiment "
                    f"{experiment_number} is an immutable Param, so it is a "
                    "constant in the model and cannot be estimated. Declare "
                    "it as a Var (recommended) or a mutable Param."
                )

    prefix = f"Experiment {experiment_number}"
    inputs = getattr(model, "experiment_inputs", None)
    if inputs is not None:
        free_inputs = [
            v.name
            for comp in inputs
            for v in (comp.values() if comp.is_indexed() else [comp])
            if getattr(v, "ctype", None) is pyo.Var and not v.fixed
        ]
        if free_inputs:
            logger.warning(
                f"{prefix}: experiment_inputs that are not fixed: "
                f"{free_inputs[:5]}. Inputs are usually fixed at their "
                "measured values."
            )
    fixed_outputs = [
        v.name
        for v in model.experiment_outputs
        if getattr(v, "ctype", None) is pyo.Var and v.fixed
    ]
    if fixed_outputs:
        logger.warning(
            f"{prefix}: experiment_outputs that are fixed: {fixed_outputs[:5]}. "
            "The residual of a fixed output does not depend on the unknown "
            "parameters."
        )

    # degrees of freedom with the unknown parameters fixed
    theta_set = ComponentSet(theta_components)
    free_vars = ComponentSet()
    n_equalities = 0
    for con in model.component_data_objects(pyo.Constraint, active=True):
        if not con.equality:
            # inequalities: the count says nothing about the degrees of freedom
            return
        n_equalities += 1
        for v in identify_variables(con.body, include_fixed=False):
            if v not in theta_set:
                free_vars.add(v)
    if len(free_vars) > n_equalities:
        logger.warning(
            f"{prefix}: with the unknown parameters fixed, the model has "
            f"{len(free_vars)} free variables and {n_equalities} equality "
            f"constraints, so {len(free_vars) - n_equalities} degree(s) of "
            "freedom besides the unknown parameters. ParmEst will choose them "
            "too, separately for each experiment, which usually fits the data "
            "exactly. Fix the experiment inputs, or label the extra quantities "
            "as unknown parameters."
        )


def _is_missing_value(value):
    """
    True if a measured value is missing: None, or any scalar that pandas
    treats as missing (float or float32 NaN, pd.NA, NaT). Checking only
    Python floats let float32 NaN reach the solver and made pd.NA raise a
    bare TypeError.
    """
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        # not a scalar (pd.isna returns an array): not a missing value
        return False


def _project_onto_bounds(var, value):
    """
    value moved onto the bounds of var if it lies outside them (None is
    returned unchanged)
    """
    if value is None:
        return value
    if var.lb is not None and value < var.lb:
        return var.lb
    if var.ub is not None and value > var.ub:
        return var.ub
    return value


def _get_labeled_model(experiment):
    """
    Returns the annotated Pyomo model from the Experiment class

    Parameters
    ----------
    experiment : Experiment class
        Experiment class object that contains the Pyomo model
        for a particular experimental condition
    """
    # check if the Experiment class has a "get_labeled_model" function
    get_model = getattr(experiment, "get_labeled_model", None)
    if not callable(get_model):
        raise AttributeError(
            'The experiment object must have a "get_labeled_model" function.'
        )

    try:
        return get_model().clone()
    except Exception as exc:
        raise RuntimeError(f"Failed to clone labeled model: {exc}")


def _format_outputs_index_as_tuple(index):
    """
    Formats the indices of indexed experiment outputs
    (e.g., `m.CA[t]`, `m.CB[t]`, `m.C[t, "A"]`, `m.C[t, "B"]`) as a
    tuple
    """
    if isinstance(index, tuple):
        return index
    return (index,)


def validate_experiment_outputs(output_vars):
    """
    Checks that:
    1. The first index of every indexed output is the data point (e.g., the
    time), so `m.C[t, "A"]` is valid and `m.C["A", t]` is not
    2. All variables in the `experiment_outputs` attribute have the same
    number of indices
    3. All variables in the `experiment_outputs` attribute share the same
    index set

    A ValueError naming the offending output is raised otherwise.

    Parameters
    ----------
    output_vars : pyomo.core.base.suffix.Suffix
        Experiment output variables
    """

    grouped_indices = defaultdict(list)

    # group indices by parent component
    for comp in output_vars:
        index = comp.index()

        # check if the output variable is a scalar (e.g., m.y1, m.y2)
        if index is None:
            pass
        else:
            # format the index of output variables
            # (e.g., m.CA[t], m.CB[t], m.C[t, "A"], m.C[t, "B"]) as a tuple
            index_tuple = _format_outputs_index_as_tuple(index)

            # check if the first indexing is the data index
            if not isinstance(index_tuple[0], (int, float)):
                raise ValueError(
                    "The first index of experiment outputs must be the data "
                    f"point (e.g., the time). Output '{comp.name}' has the "
                    f"first index {index_tuple[0]!r}; index the output with "
                    "the data point first, e.g. C[t, 'A'] instead of C['A', t]."
                )

        parent = comp.parent_component().name
        grouped_indices[parent].append(index)

    # convert to a sorted unique tuples
    grouped_indices = {
        name: tuple(sorted(indices)) for name, indices in grouped_indices.items()
    }

    # reference index set
    names = list(grouped_indices.keys())

    if len(names) <= 1:  # only one output variable exist
        pass
    else:
        ref_name = names[0]
        ref_indices = grouped_indices[ref_name]

        for name in names[1:]:
            if len(grouped_indices[name]) != len(ref_indices):
                raise ValueError(
                    "Experiment outputs must have the same number of indices "
                    f"or data points: '{name}' has {len(grouped_indices[name])} "
                    f"and '{ref_name}' has {len(ref_indices)}."
                )

            if grouped_indices[name] != ref_indices:
                differ = sorted(
                    set(grouped_indices[name]).symmetric_difference(ref_indices),
                    key=str,
                )
                raise ValueError(
                    "Experiment outputs must share the same indices or data "
                    f"points: '{name}' and '{ref_name}' differ at {differ[:5]}."
                )


def _count_total_experiments(experiment_list):
    """
    Counts the number of residuals (measured values) in the list of experiments

    This is the n in the measurement error variance estimate
    sigma^2 = sum(r**2) / (n - p). Every key of the "experiment_outputs"
    suffix contributes one squared residual to the SSE objective, so each key
    is counted, including outputs of different variables (e.g., `m.CA[t]`,
    `m.CB[t]`) measured at the same data point. Counting only the data points
    in that case would overestimate sigma^2 by (n - p) / (n_points - p).

    The count needs no structure of the output indices: outputs may be
    scalar (e.g., `m.y1`) or indexed in any order (e.g., `m.C[t, "A"]` or
    `m.C["A", t]`), and the outputs of one experiment may be measured at
    different data points (e.g., `m.CA` at every time and `m.CB` at some).
    So validate_experiment_outputs, whose shared-data-point rules were only
    needed to count data points, is not applied here, and the same outputs
    are accepted whatever the objective and whether or not the measurement
    errors are given.

    Parameters
    ----------
    experiment_list : list
        List of Experiment class objects containing the Pyomo model
        for the different experimental conditions

    Returns
    -------
    total_residuals : int
        The total number of residuals in the list of experiments
    """

    total_residuals = 0

    for experiment in experiment_list:
        model = _get_labeled_model(experiment)

        # one residual per measured output value
        total_residuals += len(model.experiment_outputs)

    return total_residuals


class CovarianceMethod(Enum):
    finite_difference = "finite_difference"
    automatic_differentiation_kaug = "automatic_differentiation_kaug"
    reduced_hessian = "reduced_hessian"


class ObjectiveType(Enum):
    SSE = "SSE"
    SSE_weighted = "SSE_weighted"


class RegularizationType(Enum):
    L2 = "L2"


class MultistartSamplingMethod(Enum):
    uniform_random = "uniform_random"
    latin_hypercube = "latin_hypercube"
    sobol_sampling = "sobol_sampling"


def _sample_initial_theta(
    multistart_sampling_method,
    n_starts,
    lower_bounds,
    upper_bounds,
    seed=None,
    lhs_optimization=None,
):
    """
    Sample theta values within the theta bounds (starting values for
    theta_est_multistart, or samples for sensitivity_prcc).

    Parameters
    ----------
    multistart_sampling_method : str or MultistartSamplingMethod
        Sampling method.
    n_starts : int
        Number of starts.
    lower_bounds, upper_bounds : np.ndarray
        Theta bounds.
    seed : int, optional
        Random seed. Default is None.
    lhs_optimization : str, optional
        Optimization of the Latin hypercube design, passed to
        scipy.stats.qmc.LatinHypercube (e.g., "random-cd", which reduces
        spurious correlation between thetas). Not used by the other methods.
        Default is None (no optimization).

    Returns
    -------
    np.ndarray
        Starting values, shape (n_starts, number of thetas).
    """
    try:
        multistart_sampling_method = MultistartSamplingMethod(
            multistart_sampling_method
        )
    except ValueError:
        raise ValueError(
            f"Invalid multistart_sampling_method: "
            f"'{multistart_sampling_method}'. Choose from: "
            f"{[e.value for e in MultistartSamplingMethod]}."
        )
    # numbers.Integral also accepts numpy integers; bool is not a count
    if not isinstance(n_starts, numbers.Integral) or isinstance(n_starts, bool):
        raise TypeError("n_starts must be an integer.")
    if n_starts <= 0:
        raise ValueError("n_starts must be greater than zero.")

    # Each method gives samples in [0, 1], shape (n_starts, n_theta)
    n_theta = len(lower_bounds)
    if multistart_sampling_method == MultistartSamplingMethod.uniform_random:
        # Local RNG, so the global random state is unchanged
        rng = np.random.default_rng(seed)
        samples = rng.random((n_starts, n_theta))
    elif multistart_sampling_method == MultistartSamplingMethod.latin_hypercube:
        sampler = scipy.stats.qmc.LatinHypercube(
            d=n_theta, seed=seed, optimization=lhs_optimization
        )
        samples = sampler.random(n=n_starts)
    else:
        # Scrambled, so the first point is not the origin
        sampler = scipy.stats.qmc.Sobol(d=n_theta, scramble=True, seed=seed)
        samples = sampler.random(n=n_starts)

    # Scale the samples to the theta bounds
    return lower_bounds + (upper_bounds - lower_bounds) * samples


def _build_multistart_table(theta_starts):
    """
    Add the result columns filled in by theta_est_multistart.

    Parameters
    ----------
    theta_starts : pd.DataFrame
        Starting values, one row per start and one column per theta.

    Returns
    -------
    pd.DataFrame
        Starting values plus ``converged_<theta>``, ``final_objective``,
        ``solver_termination``, ``initialization_termination`` and
        ``solve_time`` columns, all missing (NaN or None) until filled.
    """
    multistart_result = theta_starts.copy()
    for name in theta_starts.columns:
        multistart_result[f"converged_{name}"] = np.nan
    multistart_result["final_objective"] = np.nan
    multistart_result["solver_termination"] = None
    multistart_result["initialization_termination"] = None
    multistart_result["solve_time"] = np.nan
    return multistart_result


# Compute the Jacobian matrix of measured variables with respect to the parameters
def _compute_jacobian(experiment, theta_vals, step, solver, tee, solver_options):
    """
    Computes the Jacobian matrix of the measured variables with respect to the
    parameters using the central finite difference scheme

    Parameters
    ----------
    experiment : Experiment class
        Experiment class object that contains the Pyomo model
        for a particular experimental condition
    theta_vals : dict
        Dictionary containing the estimates of the unknown parameters
    step : float
        Float used for relative perturbation of the parameters,
        e.g., step=0.02 is a 2% perturbation
    solver : str
        Solver name specified by the user, e.g., 'ipopt'
    tee : bool
        Boolean solver option to be passed for verbose output
    solver_options: dict
        Dictionary of solver options to be passed for the finite difference calculations

    Returns
    -------
    J : numpy.ndarray
        Jacobian matrix of the measured variables
    """
    # grab the model
    model = _get_labeled_model(experiment)

    # expand indexed unknown parameters to their scalar components
    params, _, _ = _expanded_unknown_parameter_info(model)

    # fix the value of the unknown parameters to the estimated values
    for param in params:
        param.fix(theta_vals[param.name])

    # re-solve the model with the estimated parameters
    solver = pyo.SolverFactory(solver)

    if solver_options is not None:
        for key in solver_options:
            solver.options[key] = solver_options[key]

    results = solver.solve(model, tee=tee)
    assert_optimal_termination(results)

    # get the estimated parameter values
    param_values = [p.value for p in params]

    # get the number of parameters and measured variables
    n_params = len(param_values)
    n_outputs = len(model.experiment_outputs)

    # compute the sensitivity of the measured variables w.r.t the parameters
    J = np.zeros((n_outputs, n_params))

    for i, param in enumerate(params):
        # store original value of the parameter
        orig_value = param_values[i]

        # calculate the relative perturbation
        relative_perturbation = step * orig_value

        # Forward perturbation
        param.fix(orig_value + relative_perturbation)

        # solve the model
        results = solver.solve(model, tee=tee)
        assert_optimal_termination(results)

        # forward perturbation measured variables
        y_hat_plus = [pyo.value(y_hat) for y_hat, y in model.experiment_outputs.items()]

        # Backward perturbation
        param.fix(orig_value - relative_perturbation)

        # re-solve the model
        results = solver.solve(model, tee=tee)
        assert_optimal_termination(results)

        # backward perturbation measured variables
        y_hat_minus = [
            pyo.value(y_hat) for y_hat, y in model.experiment_outputs.items()
        ]

        # Restore the original parameter value
        param.fix(orig_value)

        # Central difference approximation for the Jacobian
        J[:, i] = [
            (y_hat_plus[w] - y_hat_minus[w]) / (2 * relative_perturbation)
            for w in range(len(y_hat_plus))
        ]

    return J


# Compute the covariance matrix of the estimated parameters
def compute_covariance_matrix(
    experiment_list,
    method,
    obj_function,
    theta_vals,
    step,
    solver,
    tee,
    estimated_var=None,
    prior_FIM=None,
    regularization_weight=1.0,
    solver_options=None,
):
    """
    Computes the covariance matrix of the estimated parameters using
    'finite_difference' or 'automatic_differentiation_kaug' methods

    Parameters
    ----------
    experiment_list : list
        List of Experiment class objects containing the Pyomo model
        for the different experimental conditions
    method : str
        Covariance calculation method specified by the user,
        e.g., 'finite_difference'
    obj_function: callable
        Built-in objective function selected by the user, e.g., `SSE`
    theta_vals : dict
        Dictionary containing the estimates of the unknown parameters
    step : float
        Float used for relative perturbation of the parameters,
        e.g., step=0.02 is a 2% perturbation
    solver : str
        Solver name specified by the user, e.g., 'ipopt'
    tee : bool
        Boolean solver option to be passed for verbose output
    estimated_var: float, optional
        Value of the estimated variance of the measurement error
        in cases where the user does not supply the
        measurement error standard deviation
    prior_FIM: pd.DataFrame, optional
        Prior Fisher Information Matrix from previous experimental design
        to be added to the FIM of the current experiments for covariance estimation.
        The prior_FIM should be a square matrix with parameter names as both
        row and column labels.
    regularization_weight: float, optional
        Weighting factor for the regularization term. Default is 1.0.
    solver_options: dict, optional
        Dictionary of solver options to be passed for the finite difference calculations
    Returns
    -------
    cov : pd.DataFrame
        Covariance matrix of the estimated parameters
    """
    # store the FIM of all the experiments
    FIM_all_exp = []

    if method == CovarianceMethod.finite_difference.value:
        # loop through the experiments and compute the FIM
        for experiment in experiment_list:
            FIM_all_exp.append(
                _finite_difference_FIM(
                    experiment,
                    theta_vals=theta_vals,
                    step=step,
                    solver=solver,
                    tee=tee,
                    estimated_var=estimated_var,
                    solver_options=solver_options,
                )
            )
    elif method == CovarianceMethod.automatic_differentiation_kaug.value:
        # loop through the experiments and compute the FIM
        for experiment in experiment_list:
            FIM_all_exp.append(
                _kaug_FIM(
                    experiment,
                    obj_function=obj_function,
                    theta_vals=theta_vals,
                    solver=solver,
                    tee=tee,
                    estimated_var=estimated_var,
                    solver_options=solver_options,
                )
            )

    FIM = np.sum(FIM_all_exp, axis=0)

    # Add prior_FIM if including regularization. We expand the prior FIM to match the size of the
    # FIM and align it based on parameter names to ensure correct addition.
    # Add the prior FIM to the FIM of the current experiments, weighted by the regularization weight
    if prior_FIM is not None:
        if regularization_weight < 0:
            raise ValueError("regularization_weight must be nonnegative.")

        expanded_prior_FIM = _expand_prior_FIM(
            experiment_list[0], prior_FIM  # theta_vals
        )  # sanity check and alignment

        # Check that the prior FIM shape is the same as the FIM shape
        if expanded_prior_FIM.shape != FIM.shape:
            raise ValueError(
                "The shape of the prior FIM must be the same as the shape of the FIM."
            )

        # SSE and SSE_weighted both include a 1/2 (as does the L2 penalty), so
        # the prior information is added with the same scaling for both
        FIM += expanded_prior_FIM * regularization_weight

    # Check that the FIM is nonsingular before inverting it. np.linalg.inv only
    # fails for an exactly singular matrix; a numerically singular FIM would
    # give a meaningless covariance matrix, so it is an error here too.
    #
    # The test must not depend on the units of the parameters. Rescaling
    # theta_i by s_i turns the FIM F into D F D with D = diag(s), which has the
    # same rank, but an absolute (or largest-singular-value-relative) tolerance
    # on F itself changes with s: e.g. an Arrhenius prefactor of 6e9 next to an
    # activation energy of 6e4 made a well-determined fit look singular. The
    # rank is therefore tested on the Jacobi-scaled FIM D F D with
    # D = diag(1 / sqrt(F_ii)), which has a unit diagonal (a correlation-like
    # matrix) and is the same for every choice of units; Jacobi scaling is
    # within a factor n of the best diagonal scaling for the condition number
    # (van der Sluis 1969). A parameter with no information (F_ii = 0) gives a
    # zero row and so a rank deficiency, as it should. The covariance is
    # computed from the same scaled matrix, cov = D (D F D)^-1 D, which avoids
    # inverting the badly scaled F directly.
    fim_diag = np.diag(FIM)
    scale = np.where(
        fim_diag > 0, 1.0 / np.sqrt(np.where(fim_diag > 0, fim_diag, 1.0)), 0.0
    )
    scaled_FIM = FIM * np.outer(scale, scale)
    rank = np.linalg.matrix_rank(scaled_FIM)
    if rank < FIM.shape[0]:
        eigen_values, eigen_vectors = np.linalg.eigh(scaled_FIM)
        null_direction = eigen_vectors[:, 0]
        loadings = ", ".join(
            f"{name} ({weight:.3g})"
            for name, weight in zip(theta_vals.keys(), null_direction)
            if abs(weight) > 1e-3
        )
        raise RuntimeError(
            f"The FIM is singular (rank {rank} of {FIM.shape[0]}), so the "
            f"covariance matrix is not defined: the data do not determine all "
            f"parameters. The direction with the smallest eigenvalue "
            f"({eigen_values[0]:.3g}, of the FIM scaled to a unit diagonal) "
            f"involves: {loadings}. Consider fixing or "
            f"reparameterizing these parameters, collecting more informative "
            f"data, or adding prior information (regularization='L2')."
        )

    # calculate the covariance matrix from the scaled FIM
    scaled_cov = np.linalg.inv(scaled_FIM)
    cov = scaled_cov * np.outer(scale, scale)

    # check if the covariance matrix is positive semi-definite (on the scaled
    # matrix, so the tolerance does not depend on the units either)
    eigen_values = np.linalg.eigvalsh(scaled_cov)
    if any(eig_val < -1e-10 for eig_val in eigen_values):
        logger.warning("The covariance matrix is not positive semi-definite.")

    cov = pd.DataFrame(cov, index=theta_vals.keys(), columns=theta_vals.keys())

    return cov


# compute the Fisher information matrix of the estimated parameters using
# 'finite_difference'
def _finite_difference_FIM(
    experiment, theta_vals, step, solver, tee, estimated_var=None, solver_options=None
):
    """
    Computes the Fisher information matrix from 'finite_difference' Jacobian matrix
    and measurement errors standard deviation defined in the annotated Pyomo model

    Parameters
    ----------
    experiment : Experiment class
        Experiment class object that contains the Pyomo model
        for a particular experimental condition
    theta_vals : dict
        Dictionary containing the estimates of the unknown parameters
    step : float
        Float used for relative perturbation of the parameters,
        e.g., step=0.02 is a 2% perturbation
    solver : str
        Solver name specified by the user, e.g., 'ipopt'
    tee : bool
        Boolean solver option to be passed for verbose output
    estimated_var: float or int, optional
        Value of the estimated variance of the measurement error
        in cases where the user does not supply the
        measurement error standard deviation
    solver_options: dict, optional
        Dictionary of solver options to be passed for the finite difference calculations

    Returns
    -------
    FIM : numpy.ndarray
        Fisher information matrix of the estimated parameters
    """
    # compute the Jacobian matrix using finite difference
    J = _compute_jacobian(experiment, theta_vals, step, solver, tee, solver_options)

    # computing the condition number of the Jacobian matrix
    cond_number_jac = np.linalg.cond(J)
    logger.info(f"The condition number of the Jacobian matrix is {cond_number_jac}")

    # grab the model
    model = _get_labeled_model(experiment)

    # extract the measured variables and measurement errors
    y_hat_list = [y_hat for y_hat, y in model.experiment_outputs.items()]

    # check if the model has a 'measurement_error' attribute and
    # the measurement error standard deviation has been supplied
    all_known_errors = all(
        model.measurement_error[y_hat] is not None for y_hat in model.experiment_outputs
    )

    if hasattr(model, "measurement_error") and all_known_errors:
        error_list = [
            model.measurement_error[y_hat] for y_hat in model.experiment_outputs
        ]

        # check if the dimension of error_list is the same with that of y_hat_list
        if len(error_list) != len(y_hat_list):
            raise ValueError(
                "Experiment outputs and measurement errors are not the same length."
            )

        # compute the matrix of the inverse of the measurement error variance
        # the following assumes independent and identically distributed
        # measurement errors
        W = np.diag([1 / (err**2) for err in error_list])

        # calculate the FIM using the formula in our future paper
        # Lilonfe et al. (2025)
        FIM = J.T @ W @ J
    else:
        FIM = (1 / estimated_var) * (J.T @ J)

    return FIM


# compute the Fisher information matrix of the estimated parameters using
# 'automatic_differentiation_kaug'
def _kaug_FIM(
    experiment,
    obj_function,
    theta_vals,
    solver,
    tee,
    estimated_var=None,
    solver_options=None,
):
    """
    Computes the FIM using 'automatic_differentiation_kaug', a sensitivity-based
    approach that uses the annotated Pyomo model optimality condition and
    user-defined measurement errors standard deviation

    Disclaimer - code adopted from the kaug function implemented in Pyomo.DoE

    Parameters
    ----------
    experiment : Experiment class
        Experiment class object that contains the Pyomo model
        for a particular experimental condition
    obj_function: callable
        Built-in objective function selected by the user, e.g., `SSE`
    theta_vals : dict
        Dictionary containing the estimates of the unknown parameters
    solver : str
        Solver name specified by the user, e.g., 'ipopt'
    tee : bool
        Boolean solver option to be passed for verbose output
    estimated_var: float or int, optional
        Value of the estimated variance of the measurement error
        in cases where the user does not supply the
        measurement error standard deviation
    solver_options: dict, optional
        Dictionary of solver options to be passed for the finite difference calculations

    Returns
    -------
    FIM : numpy.ndarray
        Fisher information matrix of the estimated parameters
    """
    # grab the model
    model = _get_labeled_model(experiment)

    # deactivate any existing objective functions
    for obj in model.component_objects(pyo.Objective):
        obj.deactivate()

    # add the built-in objective function selected by the user
    model.objective = pyo.Objective(expr=obj_function, sense=pyo.minimize)

    # expand indexed unknown parameters to their scalar components
    params, params_names, _ = _expanded_unknown_parameter_info(model)
    params_names = list(params_names)

    # fix the parameter values to the estimated values
    for param in params:
        param.fix(theta_vals[param.name])

    solver = pyo.SolverFactory(solver)
    if solver_options is not None:
        for key in solver_options:
            solver.options[key] = solver_options[key]
    results = solver.solve(model, tee=tee)
    assert_optimal_termination(results)

    # Probe the solved model for dsdp results (sensitivities s.t. parameters)
    params_dict = {p.name: theta_vals[p.name] for p in params}

    dsdp_re, col = get_dsdp(model, params_names, params_dict, tee=tee)

    # analyze result
    dsdp_array = dsdp_re.toarray().T

    # store dsdp returned
    dsdp_extract = []

    # get right lines from results
    measurement_index = []

    # loop over measurement variables and their time points
    for k, v in model.experiment_outputs.items():
        name = k.name
        try:
            kaug_no = col.index(name)
            measurement_index.append(kaug_no)
            # get right line of dsdp
            dsdp_extract.append(dsdp_array[kaug_no])
        except ValueError:
            # k_aug does not provide value for fixed variables
            logger.debug("The variable is fixed:  %s", name)
            # produce the sensitivity for fixed variables
            zero_sens = np.zeros(len(params_names))
            # for fixed variables, the sensitivity are a zero vector
            dsdp_extract.append(zero_sens)

    # Extract and calculate sensitivity if scaled by constants or parameters.
    jac = [[] for _ in params_names]

    for d in range(len(dsdp_extract)):
        for k in params:
            p = params_names.index(k.name)  # Index of parameter in np array
            sensi = dsdp_extract[d][p]
            jac[p].append(sensi)

    # record kaug jacobian
    kaug_jac = np.array(jac).T

    # compute FIM
    # compute the matrix of the inverse of the measurement error variance
    # the following assumes independent and identically distributed
    # measurement errors
    W = np.zeros((len(model.measurement_error), len(model.measurement_error)))
    all_known_errors = all(
        model.measurement_error[y_hat] is not None for y_hat in model.experiment_outputs
    )

    count = 0
    for k, v in model.measurement_error.items():
        if all_known_errors:
            W[count, count] = 1 / (v**2)
        else:
            W[count, count] = 1 / estimated_var
        count += 1

    FIM = kaug_jac.T @ W @ kaug_jac

    return FIM


def _expand_prior_FIM(experiment, prior_FIM):
    """
    Expands the prior FIM to match the size of the FIM of the current experiment

    Parameters
    ----------
    experiment : Experiment class
        Experiment class object that contains the Pyomo model
        for a particular experimental condition
    prior_FIM : pd.DataFrame
        Prior Fisher Information Matrix from previous experimental design

    Returns
    -------
    expanded_prior_FIM : pd.DataFrame
        Expanded prior FIM with the same size as the FIM of the current experiment
    """
    _validate_prior_FIM(prior_FIM, require_psd=True)

    model = _get_labeled_model(experiment)

    # Extract parameter names from the Pyomo model
    _, param_names, _ = _expanded_unknown_parameter_info(model)

    # 1. Expand Prior FIM
    # We reindex to match param_names. Parameters not in prior_FIM
    # will be filled with 0, which maintains the PSD property.
    expanded_prior_FIM = prior_FIM.reindex(
        index=param_names, columns=param_names, fill_value=0.0
    )

    return expanded_prior_FIM


def _partial_rank_correlation(X, y, partial=True):
    """
    Computes the partial rank correlation coefficient (PRCC) between each
    input and the output, and its p-value

    The inputs and output are rank transformed. For input i, the PRCC is the
    correlation between the residuals of rank(x_i) and rank(y) after linear
    regression on the ranks of the other inputs. If partial is False, the
    other inputs are not regressed out, which gives the Spearman rank
    correlation coefficient (SRCC).

    Parameters
    ----------
    X : numpy.ndarray
        Input samples, shape (n_samples, n_inputs)
    y : numpy.ndarray
        Output samples, shape (n_samples,)
    partial : bool, optional
        If False, compute the SRCC instead. Default is True.

    Returns
    -------
    rho : numpy.ndarray
        PRCC (or SRCC) of each input, shape (n_inputs,). NaN if y is
        constant.
    p_value : numpy.ndarray
        Two-sided p-value of each coefficient (t-test with
        n_samples - n_inputs - 1 degrees of freedom for the PRCC, and
        n_samples - 2 for the SRCC), shape (n_inputs,)
    """
    n_samples, n_inputs = X.shape
    rho = np.full(n_inputs, np.nan)
    # One degree of freedom is lost for each input regressed out
    dof = n_samples - n_inputs - 1 if partial else n_samples - 2
    if np.ptp(y) == 0 or dof < 1:
        return rho, np.full(n_inputs, np.nan)

    rank_X = np.column_stack([scipy.stats.rankdata(X[:, i]) for i in range(n_inputs)])
    rank_y = scipy.stats.rankdata(y)
    ones = np.ones((n_samples, 1))

    for i in range(n_inputs):
        # Regress out the other inputs (with an intercept)
        if partial:
            Z = np.hstack([ones, np.delete(rank_X, i, axis=1)])
        else:
            Z = ones
        res_x = rank_X[:, i] - Z @ np.linalg.lstsq(Z, rank_X[:, i], rcond=None)[0]
        res_y = rank_y - Z @ np.linalg.lstsq(Z, rank_y, rcond=None)[0]
        denom = np.sqrt(np.dot(res_x, res_x) * np.dot(res_y, res_y))
        if denom > 0:
            rho[i] = np.clip(np.dot(res_x, res_y) / denom, -1.0, 1.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = rho * np.sqrt(dof / (1.0 - rho**2))
    p_value = 2.0 * scipy.stats.t.sf(np.abs(t_stat), dof)

    return rho, p_value


def _max_input_rank_correlation(X):
    """
    Largest absolute rank correlation between two columns of X (0 if X has
    one column). PRCC assumes the sampled inputs are independent, so a large
    value means the sample is not suitable for PRCC.
    """
    if X.shape[1] < 2:
        return 0.0
    rank_X = np.column_stack([scipy.stats.rankdata(X[:, i]) for i in range(X.shape[1])])
    corr = np.corrcoef(rank_X, rowvar=False)
    return float(np.max(np.abs(corr - np.eye(X.shape[1]))))


def _sobol_sample_matrices(n_samples, n_dims, calc_second_order, seed=None):
    """
    Creates the Saltelli sample design used to estimate Sobol' indices

    Matrices A and B (n_samples x n_dims each) are the two halves of a
    scrambled Sobol' sequence in 2 * n_dims dimensions. AB_i is A with
    column i taken from B, and BA_i is B with column i taken from A.

    Parameters
    ----------
    n_samples : int
        Number of base samples, N (a power of 2 gives the most even coverage)
    n_dims : int
        Number of inputs, k
    calc_second_order : bool
        If True, also add the BA_i matrices
    seed : int, optional
        Random seed. Default is None.

    Returns
    -------
    samples : numpy.ndarray
        Points in the unit hypercube, stacked as
        [A; B; AB_1; ...; AB_k] or, if calc_second_order is True,
        [A; B; AB_1; ...; AB_k; BA_1; ...; BA_k]. Shape is
        (N * (k + 2), k) or (N * (2k + 2), k).
    """
    # Bounds of [0, 1] give unscaled samples
    base = _sample_initial_theta(
        MultistartSamplingMethod.sobol_sampling,
        n_samples,
        np.zeros(2 * n_dims),
        np.ones(2 * n_dims),
        seed=seed,
    )
    A = base[:, :n_dims]
    B = base[:, n_dims:]

    blocks = [A, B]
    for i in range(n_dims):
        AB = A.copy()
        AB[:, i] = B[:, i]
        blocks.append(AB)
    if calc_second_order:
        for i in range(n_dims):
            BA = B.copy()
            BA[:, i] = A[:, i]
            blocks.append(BA)

    return np.vstack(blocks)


def _sobol_indices(y, n_dims, calc_second_order):
    """
    Estimates Sobol' indices from outputs evaluated on the design from
    _sobol_sample_matrices

    First order indices use the Saltelli (2010) estimator, total order
    indices use the Jansen (1999) estimator and second order indices use the
    Saltelli (2002) estimator. Base samples with a non-finite output in any
    of the matrices are left out.

    Parameters
    ----------
    y : numpy.ndarray
        Outputs, in the order of the rows returned by _sobol_sample_matrices
    n_dims : int
        Number of inputs, k
    calc_second_order : bool
        If True, also estimate second order indices. Must match the design.

    Returns
    -------
    S1 : numpy.ndarray
        First order indices, shape (k,)
    ST : numpy.ndarray
        Total order indices, shape (k,)
    S2 : numpy.ndarray or None
        Second order indices, shape (k, k), with values above the diagonal
        and NaN elsewhere. None if calc_second_order is False.
    """
    n_blocks = 2 * n_dims + 2 if calc_second_order else n_dims + 2
    Y = np.asarray(y, dtype=float).reshape(n_blocks, -1)
    Y = Y[:, np.all(np.isfinite(Y), axis=0)]

    S1 = np.full(n_dims, np.nan)
    ST = np.full(n_dims, np.nan)
    S2 = np.full((n_dims, n_dims), np.nan) if calc_second_order else None

    f_AB_both = np.concatenate([Y[0], Y[1]])
    if Y.shape[1] < 2 or np.ptp(f_AB_both) == 0:
        return S1, ST, S2

    # Standardize so the output variance is 1, which improves the accuracy
    # of the estimators
    Y = (Y - f_AB_both.mean()) / f_AB_both.std()
    f_A, f_B = Y[0], Y[1]
    f_AB = Y[2 : n_dims + 2]

    S1 = np.mean(f_B * (f_AB - f_A), axis=1)
    ST = 0.5 * np.mean((f_A - f_AB) ** 2, axis=1)

    if calc_second_order:
        f_BA = Y[n_dims + 2 :]
        for i in range(n_dims):
            for j in range(i + 1, n_dims):
                V_ij = np.mean(f_BA[i] * f_AB[j] - f_A * f_B)
                S2[i, j] = V_ij - S1[i] - S1[j]

    return S1, ST, S2


def _morris_trajectories(n_trajectories, n_dims, num_levels, seed=None):
    """
    Creates the one-at-a-time trajectories used by the Morris method

    Each input is scaled to [0, 1] and divided into num_levels levels.
    Each trajectory starts at a random point on the level grid and moves
    each input once, in random order and direction, by
    :math:`\\Delta = p / (2 (p - 1))`, where p is num_levels.

    Parameters
    ----------
    n_trajectories : int
        Number of trajectories, r
    n_dims : int
        Number of inputs, k
    num_levels : int
        Number of grid levels, p (even)
    seed : int, optional
        Random seed. Default is None.

    Returns
    -------
    samples : numpy.ndarray
        Points in the unit hypercube, shape (r * (k + 1), k). Rows
        t * (k + 1) to t * (k + 1) + k are trajectory t.
    step_inputs : numpy.ndarray
        Index of the input moved at each step, shape (r, k)
    step_signs : numpy.ndarray
        Direction (+1 or -1) of each step, shape (r, k)
    """
    rng = np.random.default_rng(seed)
    delta = num_levels / (2.0 * (num_levels - 1))
    # Start levels for which a step of +delta stays within [0, 1]
    low_levels = np.arange(num_levels // 2) / (num_levels - 1)

    samples = np.empty((n_trajectories, n_dims + 1, n_dims))
    step_inputs = np.empty((n_trajectories, n_dims), dtype=int)
    step_signs = np.empty((n_trajectories, n_dims))

    for t in range(n_trajectories):
        x_low = rng.choice(low_levels, size=n_dims)
        step_up = rng.integers(0, 2, size=n_dims).astype(bool)
        # Start at the low level for steps up and the high level for steps down
        x = np.where(step_up, x_low, x_low + delta)
        order = rng.permutation(n_dims)

        samples[t, 0] = x
        for j, i in enumerate(order):
            x = x.copy()
            x[i] = x_low[i] + delta if step_up[i] else x_low[i]
            samples[t, j + 1] = x
        step_inputs[t] = order
        step_signs[t] = np.where(step_up[order], 1.0, -1.0)

    samples = np.clip(samples, 0.0, 1.0)
    return samples.reshape(-1, n_dims), step_inputs, step_signs


def _morris_statistics(y, step_inputs, step_signs, num_levels):
    """
    Computes the Morris elementary effect statistics from outputs evaluated
    along the trajectories from _morris_trajectories

    The elementary effect of input i is
    :math:`(y(x + \\Delta e_i) - y(x)) / \\Delta`, with x in the scaled
    [0, 1] space. Elementary effects with a non-finite output are left out.

    Parameters
    ----------
    y : numpy.ndarray
        Outputs, in the order of the rows returned by _morris_trajectories
    step_inputs : numpy.ndarray
        Index of the input moved at each step, shape (r, k)
    step_signs : numpy.ndarray
        Direction (+1 or -1) of each step, shape (r, k)
    num_levels : int
        Number of grid levels, p

    Returns
    -------
    mu : numpy.ndarray
        Mean of the elementary effects, shape (k,)
    mu_star : numpy.ndarray
        Mean of the absolute elementary effects, shape (k,)
    sigma : numpy.ndarray
        Standard deviation of the elementary effects, shape (k,)
    """
    n_trajectories, n_dims = step_inputs.shape
    delta = num_levels / (2.0 * (num_levels - 1))

    Y = np.asarray(y, dtype=float).reshape(n_trajectories, n_dims + 1)
    ee = np.empty((n_trajectories, n_dims))
    ee[np.arange(n_trajectories)[:, None], step_inputs] = np.diff(Y, axis=1) / (
        step_signs * delta
    )

    valid = np.isfinite(ee)
    n_valid = valid.sum(axis=0)
    ee_valid = np.where(valid, ee, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = ee_valid.sum(axis=0) / n_valid
        mu_star = np.abs(ee_valid).sum(axis=0) / n_valid
        sq_dev = np.where(valid, ee - mu, 0.0) ** 2
        sigma = np.sqrt(sq_dev.sum(axis=0) / np.maximum(n_valid - 1, 1))
    sigma[n_valid < 2] = np.nan

    return mu, mu_star, sigma


class Estimator:
    """
    Parameter estimation class

    Parameters
    ----------
    experiment_list: list of Experiments
        A list of experiment objects which creates one labeled model for
        each experiment
    obj_function: string or function (optional)
        Built-in objective ("SSE" or "SSE_weighted") or custom function
        used to formulate parameter estimation objective.
        If no function is specified, the model is used
        "as is" and should be defined with a "FirstStageCost" and
        "SecondStageCost" expression that are used to build an objective.
        Default is None.
    tee: bool, optional
        If True, print the solver output to the screen. Default is False.
    diagnostic_mode: bool, optional
        If True, print diagnostics from the solver. Default is False.
    solver_options: dict, optional
        Provides options to the solver (also the name of an attribute).
        Default is None.
    regularization: string, optional
        Built-in regularization type ("L2"). If no regularization is
        specified, no regularization term is added to the objective.
        Default is None.
    prior_FIM: pd.DataFrame, optional
        Prior Fisher Information Matrix from previous experimental design
        to be added to the FIM of the current experiments for regularization.
        The prior_FIM should be a square matrix with parameter names as both
        row and column labels.
    theta_ref: dict, optional
        Reference parameter values used in regularization.
        If None, defaults to the current parameter values in the model.
    regularization_weight: float, optional
        Weighting factor for the regularization term. Used with
        ``regularization="L2"``. Default is 1.0.
    """

    # The singledispatchmethod decorator is used here as a deprecation
    # shim to be able to support the now deprecated Estimator interface
    # which had a different number of arguments. When the deprecated API
    # is removed this decorator and the _deprecated_init method below
    # can be removed

    @singledispatchmethod
    def __init__(
        self,
        experiment_list,
        obj_function=None,
        tee=False,
        diagnostic_mode=False,
        solver_options=None,
        regularization=None,
        prior_FIM=None,
        theta_ref=None,
        regularization_weight=None,
    ):

        # check that we have a (non-empty) list of experiments
        assert isinstance(experiment_list, list)
        self.exp_list = experiment_list

        # check if the experiment has a ``get_labeled_model`` function
        model = _get_labeled_model(self.exp_list[0])

        # check if the model has all the required suffixes
        _check_model_labels(model)

        # check if the objective function is supplied correctly
        if isinstance(obj_function, str):
            try:
                self.obj_function = ObjectiveType(obj_function)
            except ValueError:
                raise ValueError(
                    f"Invalid objective function: '{obj_function}'. "
                    f"Choose from: {[e.value for e in ObjectiveType]}."
                )
        else:
            self.obj_function = obj_function

        if isinstance(regularization, str):
            try:
                self.regularization = RegularizationType(regularization)
            except ValueError:
                raise ValueError(
                    f"Invalid regularization type: '{regularization}'. "
                    f"Choose from: {[e.value for e in RegularizationType]}."
                )
        elif isinstance(regularization, RegularizationType):
            self.regularization = regularization
        elif regularization is None:
            self.regularization = None
        else:
            raise TypeError(
                "regularization must be None or one of "
                f"{[e.value for e in RegularizationType]}."
            )

        # get the number of data points
        # this is used to compute the covariance matrix for the case
        # when the measurement errors are not supplied by the user
        get_measurement_error = getattr(model, "measurement_error", None)

        all_unknown_errors = get_measurement_error is None or all(
            model.measurement_error[y_hat] is None for y_hat in model.experiment_outputs
        )

        if self.obj_function == ObjectiveType.SSE and all_unknown_errors:
            self.number_exp = _count_total_experiments(self.exp_list)

        self.tee = tee
        self.diagnostic_mode = diagnostic_mode
        self.solver_options = solver_options

        # Validate regularization options and defaults
        if self.regularization is None:
            if (
                prior_FIM is not None
                or theta_ref is not None
                or regularization_weight is not None
            ):
                raise ValueError(
                    "regularization must be set when supplying prior_FIM, theta_ref, "
                    "regularization_weight."
                )
            self.prior_FIM = None
            self.theta_ref = None
            self.regularization_weight = None
        elif self.regularization == RegularizationType.L2:
            if prior_FIM is None:
                raise ValueError("prior_FIM must be provided when regularization='L2'.")
            _validate_prior_FIM(prior_FIM, require_psd=True)
            if theta_ref is not None and not isinstance(theta_ref, dict):
                raise TypeError(
                    "theta_ref must be a dict mapping parameter names to reference values."
                )

            if regularization_weight is None:
                regularization_weight = 1.0
            if regularization_weight < 0:
                raise ValueError("regularization_weight must be nonnegative.")

            self.prior_FIM = prior_FIM
            self.theta_ref = theta_ref
            self.regularization_weight = regularization_weight

        else:
            raise ValueError(
                f"Unsupported regularization option: {self.regularization}. "
                f"Choose from {[e.value for e in RegularizationType]}."
            )

        # TODO: delete this when the deprecated interface is removed
        self.pest_deprecated = None

        # Every experiment must label the same unknown parameters: the
        # extensive form takes them from the first experiment, so a parameter
        # missing in a later experiment failed only when the model was built,
        # and an extra one was silently left as a free variable of that
        # experiment alone.
        theta_names = []
        first_theta_names = None
        for i, experiment in enumerate(self.exp_list):
            model = _get_labeled_model(experiment)
            theta_components, expanded_theta_names, _ = (
                _expanded_unknown_parameter_info(model)
            )
            _validate_labeled_model(model, theta_components, i)
            if first_theta_names is None:
                first_theta_names = expanded_theta_names
            elif set(expanded_theta_names) != set(first_theta_names):
                missing = sorted(set(first_theta_names) - set(expanded_theta_names))
                extra = sorted(set(expanded_theta_names) - set(first_theta_names))
                raise ValueError(
                    f"Every experiment must label the same unknown parameters. "
                    f"Experiment {i} differs from experiment 0: missing "
                    f"{missing}, extra {extra}."
                )
            theta_names.extend(expanded_theta_names)
        # Utilize list(dict.fromkeys(theta_names)) to preserve parameter
        # order compared with list(set(theta_names)), which had
        # nondeterministic ordering of parameters
        self.estimator_theta_names = list(dict.fromkeys(theta_names))

        # A prior that matches no unknown parameter adds no regularization at
        # all (the penalty is 0), although regularization was requested
        if self.regularization == RegularizationType.L2:
            matched = [p for p in self.prior_FIM.columns if p in theta_names]
            if not matched:
                raise ValueError(
                    "regularization='L2' was requested, but no label of "
                    f"prior_FIM ({list(self.prior_FIM.columns)}) is an unknown "
                    f"parameter ({self.estimator_theta_names}), so the prior "
                    "would have no effect. Label the prior with the unknown "
                    "parameter names (reparameterize if the prior is on a "
                    "derived quantity)."
                )

        self._second_stage_cost_exp = "SecondStageCost"
        # boolean to indicate if model is initialized using a square solve
        self.model_initialized = False

        # If self.diagnostic mode is true, then set the logging level to DEBUG to print
        # diagnostics from the solver
        if self.diagnostic_mode:
            logger.setLevel(logging.DEBUG)

    # The deprecated Estimator constructor
    # This works by checking the type of the first argument passed to
    # the class constructor. If it matches the old interface (i.e. is
    # callable) then this _deprecated_init method is called and the
    # deprecation warning is displayed.
    @__init__.register(Callable)
    def _deprecated_init(
        self,
        model_function,
        data,
        theta_names,
        obj_function=None,
        tee=False,
        diagnostic_mode=False,
        solver_options=None,
    ):

        deprecation_warning(
            "You're using the deprecated parmest interface (model_function, "
            "data, theta_names). This interface will be removed in a future release, "
            "please update to the new parmest interface using experiment lists.",
            version='6.7.2',
        )
        self.pest_deprecated = _DeprecatedEstimator(
            model_function,
            data,
            theta_names,
            obj_function,
            tee,
            diagnostic_mode,
            solver_options,
        )

    def _return_theta_names(self):
        """
        Return list of fitted model parameter names
        """
        # check for deprecated inputs
        if self.pest_deprecated:

            # if fitted model parameter names differ from theta_names
            # created when Estimator object is created
            if hasattr(self, 'theta_names_updated'):
                return self.pest_deprecated.theta_names_updated

            else:

                # default theta_names, created when Estimator object is created
                return self.pest_deprecated.theta_names

        else:

            # if fitted model parameter names differ from theta_names
            # created when Estimator object is created
            if hasattr(self, 'theta_names_updated'):
                return self.theta_names_updated

            else:

                # default theta_names, created when Estimator object is created
                return self.estimator_theta_names

    def _expanded_theta_info(self, model):
        """
        Return scalar theta names and ComponentUIDs for all unknown parameters.

        The unknown_parameters suffix may contain either scalar ComponentData
        objects or indexed components. Indexed components are expanded to their
        scalar data objects.

        Names are intended for user-facing labels and DataFrame columns.
        ComponentUIDs are intended for locating equivalent theta components on
        cloned/transferred models.
        """
        _, theta_names, theta_cuids = _expanded_unknown_parameter_info(model)
        return theta_names, theta_cuids

    def _create_parmest_model(self, experiment_number):
        """
        Modify the Pyomo model for parameter estimation
        """

        model = _get_labeled_model(self.exp_list[experiment_number])

        if len(model.unknown_parameters) == 0:
            model.parmest_dummy_var = pyo.Var(initialize=1.0)

        # Add objective function (optional)
        if self.obj_function:
            # Check for component naming conflicts
            reserved_names = [
                'Total_Cost_Objective',
                'FirstStageCost',
                'SecondStageCost',
            ]
            for n in reserved_names:
                if model.component(n) or hasattr(model, n):
                    raise RuntimeError(
                        f"Parmest will not override the existing model component named {n}"
                    )

            # Deactivate any existing objective functions
            for obj in model.component_objects(pyo.Objective):
                obj.deactivate()

            # TODO, this needs to be turned into an enum class of options that still support
            # custom functions

            if isinstance(self.obj_function, ObjectiveType):

                if self.obj_function == ObjectiveType.SSE:
                    self.covariance_objective = SSE

                elif self.obj_function == ObjectiveType.SSE_weighted:
                    self.covariance_objective = SSE_weighted

                base_objective = self.covariance_objective
            else:
                # A custom function uses model.experiment_outputs as data
                self.covariance_objective = None
                base_objective = self.obj_function

            if self.regularization is None:
                second_stage_rule = base_objective
            elif self.regularization == RegularizationType.L2:
                second_stage_rule = lambda m: L2_regularized_objective(
                    m,
                    prior_FIM=self.prior_FIM,
                    theta_ref=self.theta_ref,
                    regularization_weight=self.regularization_weight,
                    obj_function=base_objective,
                )
            else:
                raise ValueError(
                    f"Unsupported regularization option: {self.regularization}. "
                    f"Choose from {[e.value for e in RegularizationType]}."
                )

            model.FirstStageCost = pyo.Expression(expr=0)
            model.SecondStageCost = pyo.Expression(rule=second_stage_rule)

            def TotalCost_rule(model):
                return model.FirstStageCost + model.SecondStageCost

            model.Total_Cost_Objective = pyo.Objective(
                rule=TotalCost_rule, sense=pyo.minimize
            )

        # Convert theta Params to Vars, and unfix theta Vars
        theta_names = [k.name for k, v in model.unknown_parameters.items()]
        parmest_model = utils.convert_params_to_vars(model, theta_names, fix_vars=False)

        return parmest_model

    def _instance_creation_callback(self, experiment_number=None, cb_data=None):
        model = self._create_parmest_model(experiment_number)
        return model

    def _create_scenario_blocks(
        self, bootlist=None, theta_vals=None, fix_theta=False, fixed_theta_values=None
    ):
        """
        Create scenario blocks for parameter estimation.

        Parameters
        ----------
        bootlist : list, optional
            List of bootstrap experiment numbers to use. If None, use all experiments in exp_list.
            Default is None.
        theta_vals : dict, optional
            Dictionary of theta values to set in the model. If None, use default values from experiment class.
            Default is None.
        fix_theta : bool, optional
            If True, fix the theta values in the model. If False, leave them free.
            Default is False.
        fixed_theta_values : dict, optional
            Dictionary of values keyed by theta name for thetas to fix at those
            values while the other thetas stay free (used by
            profile_likelihood). These values take precedence over theta_vals.
            Fixed thetas are not linked to the parent theta variables.
            Default is None.

        Returns
        -------
        model : ConcreteModel
            Pyomo model with scenario blocks for parameter estimation. Contains indexed block for
            each experiment in exp_list or bootlist.
        """
        model = pyo.ConcreteModel()

        template_model = self._create_parmest_model(0)
        expanded_theta_names, expanded_theta_cuids = self._expanded_theta_info(
            template_model
        )

        model._parmest_theta_names = tuple(expanded_theta_names)
        model._parmest_theta_cuids = tuple(expanded_theta_cuids)

        # Parent/global EF theta variables. These are indexed by names because
        # they serve as user-facing labels and result keys.
        model.parmest_theta = pyo.Var(model._parmest_theta_names)

        if fixed_theta_values is None:
            fixed_theta_values = {}

        # Initialize parent/global theta values from the template model.
        for name, cuid in zip(expanded_theta_names, expanded_theta_cuids):
            template_theta_var = cuid.find_component_on(template_model)

            if template_theta_var is None:
                raise RuntimeError(
                    f"Could not find theta variable for CUID {cuid} "
                    "in the template model."
                )

            parent_theta_var = model.parmest_theta[name]

            if theta_vals is not None and name in theta_vals:
                parent_theta_var.set_value(theta_vals[name])
            else:
                parent_theta_var.set_value(pyo.value(template_theta_var))

            if name in fixed_theta_values:
                parent_theta_var.fix(fixed_theta_values[name])
            elif fix_theta:
                parent_theta_var.fix()
            else:
                parent_theta_var.unfix()

        scenario_numbers = (
            bootlist if bootlist is not None else list(range(len(self.exp_list)))
        )

        # get the probability constant that is applied to the objective function
        # parmest solves the estimation problem by applying equal probabilities to
        # the objective function of all the scenarios from the experiment list
        self.obj_probability_constant = len(scenario_numbers)

        # Index scenario blocks by position, not experiment number, so bootstrap
        # samples with repeated experiments are preserved.
        model.scenario_indices = pyo.RangeSet(0, self.obj_probability_constant - 1)

        model.scenario_number = pyo.Param(
            model.scenario_indices,
            initialize={
                i: experiment_number
                for i, experiment_number in enumerate(scenario_numbers)
            },
            within=pyo.NonNegativeIntegers,
            mutable=False,
        )

        model.exp_scenarios = pyo.Block(model.scenario_indices)

        for i in model.scenario_indices:
            experiment_number = pyo.value(model.scenario_number[i])
            parmest_model = self._create_parmest_model(experiment_number)
            model.exp_scenarios[i].transfer_attributes_from(parmest_model)

        model.theta_link_constraints = pyo.ConstraintList()

        # Theta values each Experiment built its model with (its states are
        # consistent with these). Used by _initialize_scenario_states.
        model._parmest_experiment_theta = {}

        # Link scenario-local theta variables to the parent/global EF theta vars.
        # CUIDs are used for component lookup. Names are only used to index the
        # parent EF theta variable.
        for name, cuid in zip(expanded_theta_names, expanded_theta_cuids):
            parent_theta_var = model.parmest_theta[name]
            theta_value = pyo.value(parent_theta_var)

            for i in model.scenario_indices:
                child_theta_var = cuid.find_component_on(model.exp_scenarios[i])

                if child_theta_var is None:
                    raise RuntimeError(
                        f"Could not find theta variable for CUID {cuid} "
                        f"in scenario block {i}."
                    )

                model._parmest_experiment_theta[i, name] = child_theta_var.value
                child_theta_var.set_value(theta_value)

                if fix_theta or name in fixed_theta_values:
                    child_theta_var.fix()
                else:
                    child_theta_var.unfix()
                    model.theta_link_constraints.add(
                        child_theta_var == parent_theta_var
                    )

        for block in model.exp_scenarios.values():
            for obj in block.component_objects(pyo.Objective):
                obj.deactivate()

        def total_obj(m):
            return (
                sum(
                    block.Total_Cost_Objective.expr
                    for block in m.exp_scenarios.values()
                )
                / self.obj_probability_constant
            )

        model.Obj = pyo.Objective(rule=total_obj, sense=pyo.minimize)

        self.ef_instance = model
        return model

    # Estimator attributes that each _Q_opt call overwrites with its solution
    _ESTIMATION_STATE_ATTRS = ("ef_instance", "estimated_theta", "obj_value")

    def _save_estimation_state(self):
        """
        Return the solved model, estimated theta and objective value that are
        set, for use with _restore_estimation_state.
        """
        state = {}
        for attr in self._ESTIMATION_STATE_ATTRS:
            if hasattr(self, attr):
                state[attr] = getattr(self, attr)
        return state

    def _restore_estimation_state(self, state):
        """
        Restore the state returned by _save_estimation_state, removing
        attributes that were not set when it was saved.
        """
        for attr in self._ESTIMATION_STATE_ATTRS:
            if attr in state:
                setattr(self, attr, state[attr])
            elif hasattr(self, attr):
                delattr(self, attr)

    def _copy_scenario_values(self, source, target):
        """
        Copy the free variable values of a solved extensive form model into a
        new one with the same scenario blocks (used to warm start a profile
        grid value from the previous one)

        Fixed variables (data, experiment inputs, fixed thetas) keep the
        target's values. The theta values of the source blocks are recorded
        as the target's ``_parmest_experiment_theta``, since the copied states
        are consistent with them.

        Parameters
        ----------
        source : ConcreteModel
            Solved extensive form model from _create_scenario_blocks.
        target : ConcreteModel
            New extensive form model built for the same experiments.
        """
        theta_names = list(target._parmest_theta_names)
        for name in theta_names:
            if not target.parmest_theta[name].fixed:
                target.parmest_theta[name].set_value(
                    pyo.value(source.parmest_theta[name])
                )
        for i in target.scenario_indices:
            source_block = source.exp_scenarios[i]
            target_block = target.exp_scenarios[i]
            for target_var in target_block.component_data_objects(
                pyo.Var, descend_into=True
            ):
                if target_var.fixed:
                    continue
                cuid = ComponentUID(target_var, context=target_block)
                source_var = cuid.find_component_on(source_block)
                if source_var is not None and source_var.value is not None:
                    target_var.set_value(source_var.value, skip_validation=True)
            for name, cuid in zip(theta_names, target._parmest_theta_cuids):
                source_theta = cuid.find_component_on(source_block)
                target._parmest_experiment_theta[i, name] = source_theta.value

    def _initialize_scenario_states(self, model):
        """
        Initialize the states of each scenario block at its current theta

        Each experiment model is built by its Experiment class, usually with
        states that are consistent with the Experiment's own theta values. When
        theta is moved to a new point (a multistart start or a profile grid
        value), those states no longer match it. Each scenario block is
        therefore solved with every theta fixed at its current value (for a
        typical model this is a square solve), so that the full estimation
        problem starts from states consistent with theta. Theta is then
        returned to its previous fixed/free status.

        A direct solve can fail when the new theta is far from the theta the
        states were built with (e.g., a stiff ODE trajectory). In that case
        theta is moved from the Experiment's values to the new values in
        ``continuation_steps`` equal steps, each solve starting from the
        previous one, for each number of steps in turn.

        If no attempt terminates optimally, the block's variable values are
        restored to what they were before and a warning is logged.

        Parameters
        ----------
        model : ConcreteModel
            Extensive form model from _create_scenario_blocks.

        Returns
        -------
        termination : pyomo.opt.TerminationCondition or str
            "optimal" if every block solved optimally, otherwise the
            termination condition (or exception message) of the first block
            that did not.
        """
        sol = SolverFactory('ipopt')
        if self.solver_options is not None:
            for key in self.solver_options:
                sol.options[key] = self.solver_options[key]

        # Number of equal theta steps tried in turn; 1 is a direct solve
        continuation_steps = (1, 4, 16)
        theta_names = list(model._parmest_theta_names)
        experiment_theta = getattr(model, "_parmest_experiment_theta", {})

        def _solve_block(block):
            try:
                results = sol.solve(block, tee=self.tee, load_solutions=False)
            except Exception as exc:
                return False, f"exception: {exc}"
            # Load values only after an optimal solve, so a failed solve never
            # overwrites the current point
            if check_optimal_termination(results):
                block.solutions.load_from(results)
                return True, results.solver.termination_condition
            return False, results.solver.termination_condition

        worst = pyo.TerminationCondition.optimal
        for i in model.scenario_indices:
            block = model.exp_scenarios[i]
            theta_vars = [
                cuid.find_component_on(block) for cuid in model._parmest_theta_cuids
            ]
            was_fixed = [v.fixed for v in theta_vars]
            target = [v.value for v in theta_vars]
            origin = [
                experiment_theta.get((i, name), value)
                for name, value in zip(theta_names, target)
            ]
            block_vars = list(block.component_data_objects(pyo.Var, descend_into=True))
            saved_values = [v.value for v in block_vars]
            objectives = list(block.component_objects(pyo.Objective))

            # Reuse the block's own objective so models with extra degrees of
            # freedom are initialized at their best fit for this theta
            for obj in objectives:
                obj.activate()
            results_ok = False
            termination = None
            try:
                for n_steps in continuation_steps:
                    if n_steps > 1 and origin == target:
                        break
                    # Each attempt starts from the Experiment's initialization
                    for v, value in zip(block_vars, saved_values):
                        v.set_value(value, skip_validation=True)
                    for step in range(1, n_steps + 1):
                        frac = step / n_steps
                        for v, a, b, fixed in zip(
                            theta_vars, origin, target, was_fixed
                        ):
                            if a is None or b is None:
                                value = b
                            else:
                                value = a + frac * (b - a)
                            if not fixed:
                                # a free theta starts from a warm start, which
                                # may come from a solver solution just past an
                                # active bound (see _profile_sweep); a fixed
                                # theta (e.g. the profiled value) is kept
                                value = _project_onto_bounds(v, value)
                            v.fix(value)
                        results_ok, termination = _solve_block(block)
                        if not results_ok:
                            break
                    if results_ok:
                        break
            finally:
                for obj in objectives:
                    obj.deactivate()
                for v, value, fixed in zip(theta_vars, target, was_fixed):
                    v.set_value(value if fixed else _project_onto_bounds(v, value))
                    if not fixed:
                        v.unfix()

            if not results_ok:
                for v, value in zip(block_vars, saved_values):
                    v.set_value(value, skip_validation=True)
                logger.info(
                    f"State initialization of scenario {i} at the current theta "
                    f"did not terminate optimally ({termination}); starting "
                    "from the Experiment's initialization instead."
                )
                if worst == pyo.TerminationCondition.optimal:
                    worst = termination

        return worst

    def _generate_initial_theta(
        self,
        seed=None,
        n_starts=None,
        multistart_sampling_method=None,
        user_supplied_vals=None,
    ):
        """
        Create the table of starting theta values for theta_est_multistart.

        Theta names and bounds come from the first experiment. Every theta
        needs finite bounds, and all starting values must be within them.

        Parameters
        ----------
        seed : int, optional
            Random seed for sampling. Default is None.
        n_starts : int, optional
            Number of starts to sample. Not used with user_supplied_vals.
            Default is None.
        multistart_sampling_method : str or MultistartSamplingMethod, optional
            See theta_est_multistart. Default is None (uniform_random).
        user_supplied_vals : dict or pd.DataFrame, optional
            See theta_est_multistart. Default is None.

        Returns
        -------
        pd.DataFrame
            Starting values, one row per start and one column per theta (in
            model order).
        """
        parmest_model = self._create_parmest_model(0)

        # Same theta names as _Q_opt uses
        theta_names = list(self._expanded_theta_info(parmest_model)[0])
        # E.g., an indexed theta and one of its elements both labeled
        if len(theta_names) != len(set(theta_names)):
            raise ValueError(f"Duplicate theta names are not allowed: {theta_names}")
        lower_bounds = []
        upper_bounds = []
        for name in theta_names:
            theta_var = parmest_model.find_component(name)
            lower_bounds.append(theta_var.lb)
            upper_bounds.append(theta_var.ub)
        # Missing bounds (None) become NaN
        lower_bounds = np.array(lower_bounds, dtype=float)
        upper_bounds = np.array(upper_bounds, dtype=float)

        if np.any(np.isnan(lower_bounds)) or np.any(np.isnan(upper_bounds)):
            raise ValueError(
                "The lower and upper bounds for the theta values must be defined."
            )
        if np.any(lower_bounds > upper_bounds):
            raise ValueError(
                "Each lower bound must be less than or equal to the corresponding "
                "upper bound."
            )
        equal_bounds = [
            name
            for name, lb, ub in zip(theta_names, lower_bounds, upper_bounds)
            if lb == ub
        ]
        if equal_bounds:
            logger.warning(
                f"Theta {equal_bounds} has equal lower and upper bounds. Fix it "
                "instead of estimating it, or widen its bounds."
            )

        if user_supplied_vals is not None:
            if multistart_sampling_method is not None:
                logger.warning(
                    "multistart_sampling_method is ignored when "
                    "user_supplied_vals is given."
                )
            if isinstance(user_supplied_vals, dict):
                # Check the names before converting or counting the values
                self._normalize_theta_dataframe(
                    pd.DataFrame(columns=list(user_supplied_vals)), model=parmest_model
                )
                # A single value per theta is one start
                starts = {}
                for name, vals in user_supplied_vals.items():
                    starts[name] = np.atleast_1d(vals)
                start_counts = {len(vals) for vals in starts.values()}
                if len(start_counts) > 1:
                    raise ValueError(
                        "Each theta in user_supplied_vals must have the same "
                        "number of starting values."
                    )
                user_supplied_vals = pd.DataFrame(starts)
            if not isinstance(user_supplied_vals, pd.DataFrame):
                raise TypeError(
                    "user_supplied_vals must be a dict or a pandas DataFrame."
                )
            # Match to the model theta names and order
            theta_starts = self._normalize_theta_dataframe(
                user_supplied_vals, model=parmest_model
            )
            # Results are filled by row position, so drop the user's index
            theta_starts = theta_starts.reset_index(drop=True)
            if len(theta_starts) == 0:
                raise ValueError(
                    "user_supplied_vals must contain at least one starting value."
                )
            # NaN fails both comparisons, so it is also rejected
            theta_arr = theta_starts.to_numpy(dtype=float)
            above_lower = theta_arr >= lower_bounds
            below_upper = theta_arr <= upper_bounds
            if not (above_lower & below_upper).all():
                raise ValueError(
                    "user_supplied_vals must be finite and within the theta bounds."
                )
        else:
            if multistart_sampling_method is None:
                multistart_sampling_method = MultistartSamplingMethod.uniform_random
            theta_starts = pd.DataFrame(
                _sample_initial_theta(
                    multistart_sampling_method,
                    n_starts,
                    lower_bounds,
                    upper_bounds,
                    seed=seed,
                ),
                columns=theta_names,
            )

        return theta_starts

    def _Q_opt(
        self,
        return_values=None,
        bootlist=None,
        solver="ef_ipopt",
        theta_vals=None,
        fix_theta=False,
        multistart=False,
        fixed_theta_values=None,
        initialize_states=False,
        warm_start_model=None,
    ):
        """
        _Q_opt method for parameter estimation using an extensive form
        optimization problem with scenario blocks for each experiment.

        Scenario blocks are created by cloning the original model for
        each experiment and linking the parameter variables across blocks.
        The objective is defined as the average of the individual scenario
        objectives, which allows for simultaneous optimization across
        all experiments.


        Steps:
        1. Load model - parmest model should be labeled
        2. Create scenario blocks - clone model to have one per experiment
        3. Define objective and constraints for the block
        4. Solve the block as a single problem
        5. Analyze results and extract parameter estimates

        Parameters
        ----------
        return_values : list, optional
            List of variable names to return values for. Default is None.
        bootlist : list, optional
            List of bootstrap experiment numbers to use. If None, use all experiments in exp_list.
            Default is None.
        theta_vals : dict, optional
            Dictionary of theta values to set in the model. If None, use default values from experiment class.
            Default is None.
        solver : str, optional
            Solver to use for optimization. Default is "ef_ipopt".
        fix_theta : bool, optional
            If True, fix the theta values in the model. If False, leave them free.
            Default is False.
        multistart : bool, optional
            If True, return the termination condition, and return None values
            instead of raising if the solve is not optimal. Default is False.
        fixed_theta_values : dict, optional
            Dictionary keyed by theta name of thetas to fix while the other
            thetas are estimated (used by profile_likelihood); see
            _create_scenario_blocks. If given, the solve is handled as with
            multistart=True. Default is None.
        initialize_states : bool, optional
            If True, initialize each scenario block's states at theta_vals
            (see _initialize_scenario_states) before the estimation solve. The
            termination of that step is stored in
            ``self._initialization_termination``. Default is False.
        warm_start_model : ConcreteModel, optional
            Solved extensive form model for the same experiments. Its free
            variable values (states and thetas) are copied into the new model
            before the initialization and solve (see _copy_scenario_values).
            Default is None.

        Returns
        -------
        obj_value : float or None
            Objective value of the solved model.

            If fix_theta is False, this is the optimal objective value.

            If fix_theta is True, this is the objective value at the fixed
            theta values. If the fixed-theta problem does not return a
            solution, obj_value is None.

            If multistart is True or fixed_theta_values is given and the
            solve is not optimal, obj_value is None.
        theta_estimates : dict or None
            Dictionary of theta values keyed by theta name.

            If fix_theta is False, this contains the estimated parameter values
            that optimize the objective.

            If fix_theta is True, this contains the fixed theta values used in
            the model.

            If multistart is True or fixed_theta_values is given and the
            solve is not optimal, theta_estimates is None.
        var_values : pd.DataFrame, optional
            DataFrame of variable values for the variables specified in
            return_values. Only returned when fix_theta and multistart are
            False, fixed_theta_values is not given, and return_values is not
            None and contains at least one valid variable name. The DataFrame
            has one row per scenario block and columns corresponding to the
            variable names in return_values.
        termination_condition : pyomo.opt.TerminationCondition, optional
            Solver termination condition. Only returned when fix_theta or
            multistart is True, or fixed_theta_values is given.

        """
        # Create extended form model with scenario blocks
        model = self._create_scenario_blocks(
            bootlist=bootlist,
            theta_vals=theta_vals,
            fix_theta=fix_theta,
            fixed_theta_values=fixed_theta_values,
        )
        expanded_theta_names = list(model._parmest_theta_names)

        # Start from a previous solution (e.g., the neighboring profile value)
        if warm_start_model is not None:
            self._copy_scenario_values(warm_start_model, model)

        # Make the states consistent with the starting theta
        self._initialization_termination = None
        if initialize_states:
            self._initialization_termination = self._initialize_scenario_states(model)

        # Check solver and set options
        if solver == "k_aug":
            raise RuntimeError("k_aug no longer supported.")
        if solver == "ef_ipopt":
            sol = SolverFactory('ipopt')
        else:
            raise RuntimeError("Unknown solver in Q_Opt=" + solver)
        # Currently, parmest is only tested with ipopt via ef_ipopt
        # No other pyomo solvers have been verified to work with parmest from current release
        # to my knowledge.

        if self.solver_options is not None:
            for key in self.solver_options:
                sol.options[key] = self.solver_options[key]

        # Solve model without loading solution values until the termination
        # condition has been checked.
        solve_result = sol.solve(model, tee=self.tee, load_solutions=False)
        termination_condition = solve_result.solver.termination_condition

        # Keep the solver results so the status of the most recent solve can
        # be inspected, including after a non-optimal termination raises below
        self.solver_results = solve_result

        if fix_theta and (
            len(solve_result.solution) == 0
            or termination_condition == pyo.TerminationCondition.infeasible
        ):
            theta_estimates = {
                name: pyo.value(model.parmest_theta[name])
                for name in expanded_theta_names
            }
            obj_value = None
            return obj_value, theta_estimates, termination_condition

        partial_fix_mode = bool(fixed_theta_values)

        # If not fixing theta, a non-optimal solve raises, or in multistart
        # and partial-fix (profile likelihood) modes returns only the
        # termination condition
        if not fix_theta and not check_optimal_termination(solve_result):
            if multistart or partial_fix_mode:
                return None, None, termination_condition
            assert_optimal_termination(solve_result)

        model.solutions.load_from(solve_result)

        # Extract objective value
        obj_value = pyo.value(model.Obj)
        theta_estimates = {}
        # Extract theta estimates from parent model
        for name in expanded_theta_names:
            theta_estimates[name] = pyo.value(model.parmest_theta[name])

        self.obj_value = obj_value
        self.estimated_theta = theta_estimates

        # If fixing theta, in multistart mode, or fixing some thetas, return
        # objective value, theta estimates, and solver status
        if fix_theta or multistart or partial_fix_mode:
            return obj_value, theta_estimates, termination_condition

        # Extract return values if requested
        # Assumes the model components are named the same in each block, and are pyo.Vars.
        if return_values is not None and len(return_values) > 0:
            var_values = []
            # In the scenario blocks structure, exp_scenarios is an IndexedBlock
            exp_blocks = model.exp_scenarios.values()
            # Loop over each experiment block and extract requested variable values
            for exp_i in exp_blocks:
                # In each block, extract requested variables
                vals = {}
                for var in return_values:
                    # Find the variable in the block
                    exp_i_var = exp_i.find_component(str(var))
                    # Check if variable exists in the block
                    if exp_i_var is None:
                        continue
                    # Extract value(s) from variable
                    if type(exp_i_var) == ContinuousSet:
                        temp = list(exp_i_var)
                    else:
                        temp = [pyo.value(_) for _ in exp_i_var.values()]
                    if len(temp) == 1:
                        vals[var] = temp[0]
                    else:
                        vals[var] = temp
                # Only append if vals is not empty
                if len(vals) > 0:
                    var_values.append(vals)
            # Convert to DataFrame
            var_values = pd.DataFrame(var_values)

        if return_values is not None and len(return_values) > 0:
            return obj_value, theta_estimates, var_values
        else:
            return obj_value, theta_estimates

    def _cov_at_theta(self, method, solver, step):
        """
        Covariance matrix calculation using all scenarios in the data

        Parameters
        ----------
        method : str
            Covariance calculation method specified by the user,
            e.g., 'finite_difference'
        solver : str
            Solver name specified by the user, e.g., 'ipopt'
        step : float
            Float used for relative perturbation of the parameters,
            e.g., step=0.02 is a 2% perturbation

        Returns
        -------
        cov : pd.DataFrame
            Covariance matrix of the estimated parameters
        """
        if hasattr(self.ef_instance, "exp_scenarios"):
            # The EF now indexes scenario blocks by scenario position.  Pull the
            # first position from the model metadata instead of hard-coding 0 so
            # future indexing changes stay localized to scenario_indices.
            scenario_index = next(iter(self.ef_instance.scenario_indices))
            ref_model = self.ef_instance.exp_scenarios[scenario_index]
        else:
            ref_model = self.ef_instance

        # A covariance (and the intervals built from it) is only defined for
        # estimates in the interior of the parameter bounds
        self._check_theta_interior(ref_model, method, step)

        # The covariance re-solves use the Estimator's solver options except
        # "output_file": IPOPT overwrites that file on every solve, so passing
        # it would replace the log of the fit (theta_est) with the log of the
        # last covariance re-solve
        cov_solver_options = None
        if self.solver_options is not None:
            cov_solver_options = {
                key: val
                for key, val in self.solver_options.items()
                if key != "output_file"
            }

        if method == CovarianceMethod.reduced_hessian.value:
            # compute the inverse reduced hessian to be used
            # in the "reduced_hessian" method

            # retrieve the independent variables (i.e., estimated parameters)
            ind_vars = list(self.ef_instance.parmest_theta.values())

            solve_result, inv_red_hes = (
                inverse_reduced_hessian.inv_reduced_hessian_barrier(
                    self.ef_instance,
                    independent_variables=ind_vars,
                    solver_options=cov_solver_options,
                    tee=self.tee,
                )
            )

            self.inv_red_hes = inv_red_hes
        else:
            # if not using the 'reduced_hessian' method, calculate the sum of squared errors
            # using 'finite_difference' method or 'automatic_differentiation_kaug'
            sse_vals = []
            for experiment in self.exp_list:
                model = _get_labeled_model(experiment)

                # fix the value of the unknown parameters to the estimated values
                for param in model.unknown_parameters:
                    if param.is_indexed():
                        for idx in param:
                            param[idx].fix(self.estimated_theta[param[idx].name])
                    else:
                        param.fix(self.estimated_theta[param.name])

                # re-solve the model with the estimated parameters
                results = pyo.SolverFactory(solver).solve(model, tee=self.tee)
                assert_optimal_termination(results)

                # choose and evaluate the sum of squared errors expression
                if self.obj_function == ObjectiveType.SSE:
                    sse_expr = SSE(model)
                elif self.obj_function == ObjectiveType.SSE_weighted:
                    sse_expr = SSE_weighted(model)
                else:
                    raise ValueError(
                        f"Invalid objective function for covariance calculation. "
                        f"The covariance matrix can only be calculated using the built-in "
                        f"objective functions: {[e.value for e in ObjectiveType]}. Supply "
                        f"the Estimator object one of these built-in objectives and "
                        f"re-run the code."
                    )

                # evaluate the numerical SSE and store it
                sse_val = pyo.value(sse_expr)
                sse_vals.append(sse_val)

            sse = sum(sse_vals)
            logger.info(
                f"The sum of squared errors at the estimated parameter(s) is: {sse}"
            )

        """Calculate covariance assuming experimental observation errors are
        independent and follow a Gaussian distribution with constant variance.

        The formula used in parmest was verified against equations (7-5-15) and
        (7-5-16) in "Nonlinear Parameter Estimation", Y. Bard, 1974.

        This formula is also applicable if the objective is scaled by a constant;
        the constant cancels out. (was scaled by 1/n because it computes an
        expected value.)
        """
        # check if the user-supplied covariance method is supported
        try:
            cov_method = CovarianceMethod(method)
        except ValueError:
            raise ValueError(
                f"Invalid method: '{method}'. Choose "
                f"from: {[e.value for e in CovarianceMethod]}."
            )

        # check if the user specified 'SSE' or 'SSE_weighted' as the objective function
        cov_prior_FIM = None
        cov_regularization_weight = None
        if self.regularization == RegularizationType.L2:
            cov_prior_FIM = self.prior_FIM
            cov_regularization_weight = self.regularization_weight

        # The covariance must be the inverse Hessian of the objective that was
        # minimized. That objective is the average over the S scenarios of
        # (SSE or SSE_weighted) + 0.5 * w * (theta - theta_ref)^T P (theta - theta_ref),
        # i.e. (1/S) * 0.5 * sum(r^2 / sigma^2) + 0.5 * w * dtheta^T P dtheta.
        # Multiplying by S, the prior enters with weight S * w relative to the
        # data: the posterior precision is J^T W J + S * w * P (SSE_weighted),
        # and (J^T J + S * w * P) / sigma^2 (SSE, whose residuals are not
        # divided by sigma). The reduced hessian is the Hessian of this
        # objective and so already has this form; the finite-difference (and
        # k_aug) FIM, J^T W J, gets the prior with this effective weight.
        n_scenarios = self.obj_probability_constant

        def _prior_weight(scale):
            if cov_regularization_weight is None:
                return None
            return cov_regularization_weight * scale

        if self.obj_function == ObjectiveType.SSE:
            # check if the user defined the 'measurement_error' attribute
            if hasattr(ref_model, "measurement_error"):
                # get the measurement errors
                meas_error = [
                    ref_model.measurement_error[y_hat]
                    for y_hat, y in ref_model.experiment_outputs.items()
                ]

                # check if the user supplied the values of the measurement errors
                if all(item is None for item in meas_error):
                    # Number of data points considered
                    n = self.number_exp

                    # Extract the number of fitted parameters
                    l = len(self.estimated_theta)

                    assert n > l, (
                        "The number of datapoints must be greater than the "
                        "number of parameters to estimate."
                    )

                    if cov_method == CovarianceMethod.reduced_hessian:
                        # in the "reduced_hessian" method, use the objective value
                        # to calculate the measurement error variance because this
                        # method scales the objective function by a probability constant
                        # when computing the inverse of the reduced hessian
                        # (the 1/2 in SSE cancels between the objective value
                        # and the inverse of the reduced hessian)
                        # The residual variance uses the data part of the
                        # objective only, not the L2 penalty
                        data_obj = self.obj_value
                        if self.regularization is not None:
                            data_obj = (
                                sum(
                                    pyo.value(SSE(block))
                                    for block in self.ef_instance.exp_scenarios.values()
                                )
                                / n_scenarios
                            )
                        measurement_var = data_obj / (
                            n - l
                        )  # estimate of the measurement error variance
                        cov = (
                            2 * measurement_var * self.inv_red_hes
                        )  # covariance matrix
                        cov = pd.DataFrame(
                            cov,
                            index=self.estimated_theta.keys(),
                            columns=self.estimated_theta.keys(),
                        )
                    else:
                        # SSE includes a 1/2, so the sum of squared residuals
                        # is 2 * sse
                        measurement_var = (2 * sse) / (
                            n - l
                        )  # estimate of the measurement error variance
                        cov = compute_covariance_matrix(
                            self.exp_list,
                            method,
                            obj_function=self.covariance_objective,
                            theta_vals=self.estimated_theta,
                            solver=solver,
                            step=step,
                            tee=self.tee,
                            prior_FIM=cov_prior_FIM,
                            regularization_weight=_prior_weight(
                                n_scenarios / measurement_var
                            ),
                            estimated_var=measurement_var,
                            solver_options=cov_solver_options,
                        )
                elif all(item is not None for item in meas_error):
                    if cov_method == CovarianceMethod.reduced_hessian:
                        # The "SSE" objective is unweighted, so its reduced
                        # hessian is (J^T J) / S. Scaling its inverse by sigma^2
                        # gives the covariance sigma^2 (J^T J)^-1 only when every
                        # measurement has the same sigma. With unequal sigmas
                        # the covariance of the unweighted estimate is the
                        # sandwich (J^T J)^-1 J^T Sigma J (J^T J)^-1, which
                        # needs J; using one sigma for all outputs (as this
                        # code did with meas_error[0]) is wrong.
                        all_sigmas = self._all_measurement_errors()
                        if any(sig != all_sigmas[0] for sig in all_sigmas):
                            raise ValueError(
                                "The 'reduced_hessian' covariance with the "
                                "'SSE' objective requires the same measurement "
                                "error for every output and experiment, but "
                                f"the supplied values range from "
                                f"{min(all_sigmas)} to {max(all_sigmas)}. The "
                                "'SSE' objective does not weight the residuals "
                                "by them. Use obj_function='SSE_weighted' to "
                                "weight each residual by its measurement error "
                                "(the covariance is then (J^T W J)^-1, "
                                "W = diag(1/sigma^2))."
                            )
                        # in the "reduced_hessian" method, the measurement error
                        # variance must be scaled by the probability constant that
                        # was applied to the objective function when computing
                        # the inverse of the reduced hessian.
                        cov = (
                            all_sigmas[0] ** 2 / self.obj_probability_constant
                        ) * self.inv_red_hes
                        cov = pd.DataFrame(
                            cov,
                            index=self.estimated_theta.keys(),
                            columns=self.estimated_theta.keys(),
                        )
                    else:
                        sse_prior_weight = None
                        if cov_regularization_weight is not None:
                            # the SSE objective weights the prior relative to
                            # unweighted residuals, so its precision is
                            # S * w * P / sigma^2, which needs one sigma
                            sigmas = [
                                block.measurement_error[y_hat]
                                for block in self.ef_instance.exp_scenarios.values()
                                for y_hat in block.experiment_outputs
                            ]
                            if any(sig != sigmas[0] for sig in sigmas):
                                raise ValueError(
                                    "The covariance of an L2-regularized 'SSE' "
                                    "estimate with known measurement errors "
                                    "requires the same measurement error for "
                                    "every output and experiment. Use "
                                    "obj_function='SSE_weighted'."
                                )
                            sse_prior_weight = _prior_weight(
                                n_scenarios / sigmas[0] ** 2
                            )
                        cov = compute_covariance_matrix(
                            self.exp_list,
                            method,
                            obj_function=self.covariance_objective,
                            theta_vals=self.estimated_theta,
                            solver=solver,
                            step=step,
                            tee=self.tee,
                            prior_FIM=cov_prior_FIM,
                            regularization_weight=sse_prior_weight,
                            solver_options=cov_solver_options,
                        )

                else:
                    raise ValueError(
                        "One or more values of the measurement errors have "
                        "not been supplied."
                    )
            else:
                raise AttributeError(
                    'Experiment model does not have suffix "measurement_error".'
                )
        elif self.obj_function == ObjectiveType.SSE_weighted:
            # check if the user defined the 'measurement_error' attribute
            if hasattr(ref_model, "measurement_error"):
                meas_error = [
                    ref_model.measurement_error[y_hat]
                    for y_hat, y in ref_model.experiment_outputs.items()
                ]

                # check if the user supplied the values for the measurement errors
                if all(item is not None for item in meas_error):
                    if cov_method == CovarianceMethod.reduced_hessian:
                        # in the "reduced_hessian" method, since the objective function
                        # was scaled by a probability constant when computing the
                        # inverse of the reduced hessian, the inverse of the reduced
                        # hessian must be divided by the probability constant to obtain
                        # the covariance matrix
                        cov = (1 / self.obj_probability_constant) * self.inv_red_hes
                        cov = pd.DataFrame(
                            cov,
                            index=self.estimated_theta.keys(),
                            columns=self.estimated_theta.keys(),
                        )
                    else:
                        cov = compute_covariance_matrix(
                            self.exp_list,
                            method,
                            obj_function=self.covariance_objective,
                            theta_vals=self.estimated_theta,
                            prior_FIM=cov_prior_FIM,
                            regularization_weight=_prior_weight(n_scenarios),
                            step=step,
                            solver=solver,
                            tee=self.tee,
                            solver_options=cov_solver_options,
                        )
                else:
                    raise ValueError(
                        'One or more values are missing from "measurement_error". All values of '
                        'the measurement errors are required for the "SSE_weighted" objective.'
                    )
            else:
                raise AttributeError(
                    'Experiment model does not have suffix "measurement_error". '
                    '"measurement_error" is a required suffix for the "SSE_weighted" '
                    'objective.'
                )
        else:
            raise ValueError(
                f"Invalid objective function for covariance calculation. "
                f"The covariance matrix can only be calculated using the built-in "
                f"objective functions: {[e.value for e in ObjectiveType]}. Supply "
                f"the Estimator object one of these built-in objectives and "
                f"re-run the code."
            )

        return cov

    def _get_sample_list(self, samplesize, num_samples, replacement=True):
        samplelist = list()

        scenario_numbers = list(range(len(self.exp_list)))

        if num_samples is None:
            # This could get very large
            for i, l in enumerate(combinations(scenario_numbers, samplesize)):
                samplelist.append((i, np.sort(l)))
        else:
            for i in range(num_samples):
                attempts = 0
                unique_samples = 0  # check for duplicates in each sample
                duplicate = False  # check for duplicates between samples
                while (unique_samples <= len(self._return_theta_names())) and (
                    not duplicate
                ):
                    sample = np.random.choice(
                        scenario_numbers, samplesize, replace=replacement
                    )
                    sample = np.sort(sample).tolist()
                    unique_samples = len(np.unique(sample))
                    if sample in samplelist:
                        duplicate = True

                    attempts += 1
                    if attempts > num_samples:  # arbitrary timeout limit
                        raise RuntimeError(
                            "Internal error: timeout constructing "
                            "a sample, the dim of theta may be too "
                            "close to the samplesize"
                        )

                samplelist.append((i, sample))

        return samplelist

    def theta_est(
        self, solver="ef_ipopt", return_values=[], calc_cov=NOTSET, cov_n=NOTSET
    ):
        """
        Parameter estimation using all scenarios in the data

        Parameters
        ----------
        solver: str, optional
            Currently only "ef_ipopt" is supported. Default is "ef_ipopt".
        return_values: list, optional
            List of Variable names, used to return values from the model
            for data reconciliation
        calc_cov: boolean, optional
            DEPRECATED.

            If True, calculate and return the covariance matrix
            (only for "ef_ipopt" solver). Default is NOTSET
        cov_n: int, optional
            DEPRECATED.

            If calc_cov=True, then the user needs to supply the number of datapoints
            that are used in the objective function. Default is NOTSET

        Returns
        -------
        obj_val: float
            The objective function value
        theta_vals: pd.Series
            Estimated values for theta
        var_values: pd.DataFrame
            Variable values for each variable name in
            return_values (only for solver='ef_ipopt')

        Raises a RuntimeError if the solver does not terminate optimally. The
        solver results of the solve (e.g., ``solver_results.solver.status``
        and ``solver_results.solver.termination_condition``) are stored in
        the ``solver_results`` attribute in either case.
        """
        assert isinstance(solver, str)
        assert isinstance(return_values, list)
        assert (calc_cov is NOTSET) or isinstance(calc_cov, bool)

        if calc_cov is not NOTSET:
            deprecation_warning(
                "theta_est(): `calc_cov` and `cov_n` are deprecated options and "
                "will be removed in the future. Please use the `cov_est()` function "
                "for covariance calculation.",
                version="6.9.5",
            )
        else:
            calc_cov = False

        # check if we are using deprecated parmest
        if self.pest_deprecated is not None and calc_cov:
            return self.pest_deprecated.theta_est(
                solver=solver,
                return_values=return_values,
                calc_cov=calc_cov,
                cov_n=cov_n,
            )
        elif self.pest_deprecated is not None and not calc_cov:
            return self.pest_deprecated.theta_est(
                solver=solver, return_values=return_values
            )

        return self._Q_opt(solver=solver, return_values=return_values, bootlist=None)

    def _all_measurement_errors(self):
        """
        The measurement error of every experiment output of every scenario
        block in the extensive form model (a list of floats or None)
        """
        sigmas = []
        for block in self.ef_instance.exp_scenarios.values():
            sigmas.extend(
                block.measurement_error[y_hat] for y_hat in block.experiment_outputs
            )
        return sigmas

    def _check_theta_interior(self, ref_model, method, step):
        """
        Raise a ValueError if an estimated theta is at one of its bounds, or
        (for 'finite_difference') if a perturbed value theta * (1 +- step)
        leaves its bounds.

        At an active bound the estimate is a constrained optimum: the
        gradient of the objective is not zero there, the usual asymptotic
        normal theory does not apply, and the inverse (reduced) Hessian is not
        the covariance of that parameter. The barrier term of the bound then
        dominates the reduced Hessian, which gave tiny or even negative
        variances (a covariance matrix is positive semidefinite, so a negative
        variance is impossible). 'finite_difference' failed instead, because
        theta was fixed outside its bounds. The tolerance is the one
        pyomo.contrib.interior_point.inverse_reduced_hessian uses for the
        same check (an absolute 1e-6).
        """
        if not hasattr(ref_model, "_parmest_theta_cuids") and not hasattr(
            self.ef_instance, "_parmest_theta_cuids"
        ):
            return
        cuids = self.ef_instance._parmest_theta_cuids
        names = self.ef_instance._parmest_theta_names
        bound_tolerance = 1e-6
        at_bound = []
        outside = []
        for name, cuid in zip(names, cuids):
            var = cuid.find_component_on(ref_model)
            if var is None:
                continue
            value = self.estimated_theta[name]
            lb, ub = var.lb, var.ub
            if (lb is not None and value - lb <= bound_tolerance) or (
                ub is not None and ub - value <= bound_tolerance
            ):
                at_bound.append(f"{name} = {value:.6g} (bounds {lb}, {ub})")
            elif method == CovarianceMethod.finite_difference.value:
                for perturbed in (value * (1 + step), value * (1 - step)):
                    if (lb is not None and perturbed < lb) or (
                        ub is not None and perturbed > ub
                    ):
                        outside.append(f"{name} = {value:.6g} (bounds {lb}, {ub})")
                        break
        if at_bound:
            raise ValueError(
                "The covariance matrix is not defined because these estimated "
                "parameters are at a bound: " + "; ".join(at_bound) + ". "
                "Report no covariance-based interval for them. To obtain the "
                "covariance of the other parameters, fix these at their bound "
                "values (remove them from unknown_parameters) and estimate "
                "again, or relax the bounds if they are not physical limits."
            )
        if outside:
            raise ValueError(
                "The 'finite_difference' covariance perturbs each parameter by "
                f"a relative step of {step}, which moves these parameters "
                "outside their bounds: " + "; ".join(outside) + ". Use a "
                "smaller step, or method='reduced_hessian'."
            )

    def cov_est(self, method="finite_difference", solver="ipopt", step=1e-3):
        """
        Covariance matrix calculation using all scenarios in the data

        Parameters
        ----------
        method : str, optional
            Covariance calculation method. Options - 'finite_difference',
            'reduced_hessian', and 'automatic_differentiation_kaug'.
            Default is 'finite_difference'
        solver : str, optional
            Solver name, e.g., 'ipopt'. Default is 'ipopt'
        step : float, optional
            Float used for relative perturbation of the parameters,
            e.g., step=0.02 is a 2% perturbation. Default is 1e-3

        Returns
        -------
        cov : pd.DataFrame
            Covariance matrix of the estimated parameters

        The solves done here use the Estimator's solver_options, except
        "output_file", so an IPOPT log written by theta_est is kept.
        """
        # check if the solver input is a string
        if not isinstance(solver, str):
            raise TypeError("Expected a string for the solver, e.g., 'ipopt'")

        # check if the method input is a string
        if not isinstance(method, str):
            raise TypeError(
                "Expected a string for the method, e.g., 'finite_difference'"
            )

        # check if the step input is a float
        if not isinstance(step, float):
            raise TypeError("Expected a float for the step, e.g., 1e-2")

        return self._cov_at_theta(method=method, solver=solver, step=step)

    def theta_est_bootstrap(
        self,
        bootstrap_samples,
        samplesize=None,
        replacement=True,
        seed=None,
        return_samples=False,
    ):
        """
        Parameter estimation using bootstrap resampling of the data

        Parameters
        ----------
        bootstrap_samples: int
            Number of bootstrap samples to draw from the data
        samplesize: int or None, optional
            Size of each bootstrap sample. If samplesize=None, samplesize will be
            set to the number of samples in the data
        replacement: bool, optional
            Sample with or without replacement. Default is True.
        seed: int or None, optional
            Random seed
        return_samples: bool, optional
            Return a list of sample numbers used in each bootstrap estimation.
            Default is False.

        Returns
        -------
        bootstrap_theta: pd.DataFrame
            Theta values for each sample and (if return_samples = True)
            the sample numbers used in each estimation
        """

        # check if we are using deprecated parmest
        if self.pest_deprecated is not None:
            return self.pest_deprecated.theta_est_bootstrap(
                bootstrap_samples,
                samplesize=samplesize,
                replacement=replacement,
                seed=seed,
                return_samples=return_samples,
            )

        assert isinstance(bootstrap_samples, int)
        assert isinstance(samplesize, (type(None), int))
        assert isinstance(replacement, bool)
        assert isinstance(seed, (type(None), int))
        assert isinstance(return_samples, bool)

        if samplesize is None:
            samplesize = len(self.exp_list)

        if seed is not None:
            np.random.seed(seed)

        global_list = self._get_sample_list(samplesize, bootstrap_samples, replacement)

        task_mgr = utils.ParallelTaskManager(bootstrap_samples)
        local_list = task_mgr.global_to_local_data(global_list)

        bootstrap_theta = list()
        for idx, sample in local_list:
            objval, thetavals = self._Q_opt(bootlist=list(sample))
            thetavals['samples'] = sample
            bootstrap_theta.append(thetavals)

        global_bootstrap_theta = task_mgr.allgather_global_data(bootstrap_theta)
        bootstrap_theta = pd.DataFrame(global_bootstrap_theta)

        if not return_samples:
            del bootstrap_theta['samples']

        return bootstrap_theta

    def theta_est_leaveNout(
        self, lNo, lNo_samples=None, seed=None, return_samples=False
    ):
        """
        Parameter estimation where N data points are left out of each sample

        Parameters
        ----------
        lNo: int
            Number of data points to leave out for parameter estimation
        lNo_samples: int
            Number of leave-N-out samples. If lNo_samples=None, the maximum
            number of combinations will be used
        seed: int or None, optional
            Random seed
        return_samples: bool, optional
            Return a list of sample numbers that were left out. Default is False.

        Returns
        -------
        lNo_theta: pd.DataFrame
            Theta values for each sample and (if return_samples = True)
            the sample numbers left out of each estimation
        """

        # check if we are using deprecated parmest
        if self.pest_deprecated is not None:
            return self.pest_deprecated.theta_est_leaveNout(
                lNo, lNo_samples=lNo_samples, seed=seed, return_samples=return_samples
            )

        assert isinstance(lNo, int)
        assert isinstance(lNo_samples, (type(None), int))
        assert isinstance(seed, (type(None), int))
        assert isinstance(return_samples, bool)

        samplesize = len(self.exp_list) - lNo

        if seed is not None:
            np.random.seed(seed)

        global_list = self._get_sample_list(samplesize, lNo_samples, replacement=False)

        task_mgr = utils.ParallelTaskManager(len(global_list))
        local_list = task_mgr.global_to_local_data(global_list)

        lNo_theta = list()
        for idx, sample in local_list:
            objval, thetavals = self._Q_opt(bootlist=list(sample))
            lNo_s = list(set(range(len(self.exp_list))) - set(sample))
            thetavals['lNo'] = np.sort(lNo_s)
            lNo_theta.append(thetavals)

        global_bootstrap_theta = task_mgr.allgather_global_data(lNo_theta)
        lNo_theta = pd.DataFrame(global_bootstrap_theta)

        if not return_samples:
            del lNo_theta['lNo']

        return lNo_theta

    def leaveNout_bootstrap_test(
        self, lNo, lNo_samples, bootstrap_samples, distribution, alphas, seed=None
    ):
        """
        Leave-N-out bootstrap test to compare theta values where N data points are
        left out to a bootstrap analysis using the remaining data,
        results indicate if theta is within a confidence region
        determined by the bootstrap analysis

        Parameters
        ----------
        lNo: int
            Number of data points to leave out for parameter estimation
        lNo_samples: int
            Leave-N-out sample size. If lNo_samples=None, the maximum number
            of combinations will be used
        bootstrap_samples: int:
            Bootstrap sample size
        distribution: string
            Statistical distribution used to define a confidence region,
            options = 'MVN' for multivariate_normal, 'KDE' for gaussian_kde,
            and 'Rect' for rectangular.
        alphas: list
            List of alpha values used to determine if theta values are inside
            or outside the region.
        seed: int or None, optional
            Random seed

        Returns
        -------
        List of tuples with one entry per lNo_sample:

        * The first item in each tuple is the list of N samples that are left
          out.
        * The second item in each tuple is a DataFrame of theta estimated using
          the N samples.
        * The third item in each tuple is a DataFrame containing results from
          the bootstrap analysis using the remaining samples.

        For each DataFrame a column is added for each value of alpha which
        indicates if the theta estimate is in (True) or out (False) of the
        alpha region for a given distribution (based on the bootstrap results)
        """

        # check if we are using deprecated parmest
        if self.pest_deprecated is not None:
            return self.pest_deprecated.leaveNout_bootstrap_test(
                lNo, lNo_samples, bootstrap_samples, distribution, alphas, seed=seed
            )

        assert isinstance(lNo, int)
        assert isinstance(lNo_samples, (type(None), int))
        assert isinstance(bootstrap_samples, int)
        assert distribution in ['Rect', 'MVN', 'KDE']
        assert isinstance(alphas, list)
        assert isinstance(seed, (type(None), int))

        if seed is not None:
            np.random.seed(seed)

        global_list = self._get_sample_list(lNo, lNo_samples, replacement=False)

        results = []
        for idx, sample in global_list:

            obj, theta = self.theta_est()

            bootstrap_theta = self.theta_est_bootstrap(bootstrap_samples, seed=seed)

            training, test = self.confidence_region_test(
                bootstrap_theta,
                distribution=distribution,
                alphas=alphas,
                test_theta_values=theta,
                seed=seed,
            )

            results.append((sample, test, training))

        return results

    def theta_est_multistart(
        self,
        n_starts=20,
        multistart_sampling_method=None,
        user_supplied_vals=None,
        seed=None,
        file_name=None,
        initialize_states=True,
    ):
        """
        Parameter estimation using all scenarios in the data, from multiple
        starting values of theta

        Each start is solved as in theta_est. Every theta needs finite bounds.
        The best start is the optimal start with the smallest objective; its
        solution is kept on the Estimator (e.g., for cov_est).

        By default, each start first solves every experiment with theta fixed
        at the start values, so the model states (e.g., a discretized ODE
        trajectory) are consistent with that start. Without this step every
        start would begin from the states the Experiment class built for its
        own theta values, and only theta would differ between starts.

        Parameters
        ----------
        n_starts: int, optional
            Number of starts to sample. Not used with user_supplied_vals.
            Default is 20.
        multistart_sampling_method: str or MultistartSamplingMethod, optional
            "uniform_random", "latin_hypercube" or "sobol_sampling". Ignored,
            with a warning, if user_supplied_vals is given. Default is None
            (uniform_random).
        user_supplied_vals: dict or pd.DataFrame, optional
            Starting values keyed by theta name, e.g.,
            ``{"asymptote": [10, 20], "rate_constant": [0.1, 0.5]}``.
            Default is None.
        seed: int, optional
            Random seed for sampling. Default is None.
        file_name: str, optional
            If given, write multistart_result to this CSV file. Default is
            None (not written).
        initialize_states: bool, optional
            If True, initialize the states of every experiment at each start's
            theta values before solving (see above). If an experiment's
            initialization does not solve optimally, that start uses the
            Experiment's initialization and a warning is logged. Default is
            True.

        Returns
        -------
        multistart_result: pd.DataFrame
            One row per start: starting and converged (``converged_<theta>``)
            theta values, ``final_objective``, ``solver_termination``,
            ``initialization_termination`` (None if initialize_states is
            False) and ``solve_time`` (seconds, including initialization).
        best_theta: dict or None
            Theta values of the best start. None if no start is optimal.
        best_obj: float
            Objective of the best start. NaN if no start is optimal.
        """
        if self.pest_deprecated is not None:
            raise RuntimeError(
                "Multistart is not supported in the deprecated parmest interface."
            )

        theta_starts = self._generate_initial_theta(
            seed=seed,
            n_starts=n_starts,
            multistart_sampling_method=multistart_sampling_method,
            user_supplied_vals=user_supplied_vals,
        )
        theta_names = list(theta_starts.columns)
        multistart_result = _build_multistart_table(theta_starts)

        # _Q_opt overwrites these; restore them if no start is optimal
        prior_state = self._save_estimation_state()

        # Best optimal start so far. Non-optimal objectives (e.g., at
        # infeasible points) are not comparable, so only optimal starts count.
        best_obj = np.nan
        best_theta = None
        best_model = None
        for i in range(len(theta_starts)):
            theta_vals = {}
            for name in theta_names:
                theta_vals[name] = float(theta_starts.at[i, name])
            t0 = time.time()
            self._initialization_termination = None
            try:
                obj, theta_hat, termination = self._Q_opt(
                    theta_vals=theta_vals,
                    multistart=True,
                    initialize_states=initialize_states,
                )
                multistart_result.at[i, "solver_termination"] = str(termination)
            except Exception as exc:
                logger.warning(f"Start {i} raised an exception: {exc}")
                theta_hat = None
                multistart_result.at[i, "solver_termination"] = f"exception: {exc}"
            if self._initialization_termination is not None:
                multistart_result.at[i, "initialization_termination"] = str(
                    self._initialization_termination
                )
            multistart_result.at[i, "solve_time"] = time.time() - t0

            # theta_hat is None unless the solve terminated optimally:
            # _Q_opt(multistart=True) applies check_optimal_termination, the
            # check assert_optimal_termination makes in theta_est
            if theta_hat is not None:
                multistart_result.at[i, "final_objective"] = obj
                for name in theta_names:
                    multistart_result.at[i, f"converged_{name}"] = theta_hat[name]
                if best_theta is None or obj < best_obj:
                    best_obj = obj
                    best_theta = theta_hat
                    best_model = self.ef_instance

        if initialize_states:
            init_status = multistart_result["initialization_termination"]
            n_init_failed = int(
                ((init_status != "") & (init_status != "optimal")).sum()
            )
            if n_init_failed > 0:
                logger.warning(
                    f"State initialization did not terminate optimally for "
                    f"{n_init_failed} of {len(theta_starts)} starts; those starts "
                    "began from the Experiment's initialization (see the "
                    "initialization_termination column)."
                )

        if best_theta is None:
            logger.warning(
                f"None of the {len(theta_starts)} starts terminated optimally."
            )
            self._restore_estimation_state(prior_state)
        else:
            # Keep the best start's solution (e.g., for cov_est)
            self.ef_instance = best_model
            self.estimated_theta = best_theta
            self.obj_value = best_obj

        if file_name is not None:
            multistart_result.to_csv(file_name, index=False)

        return multistart_result, best_theta, best_obj

    def _build_profile_grid(self, profiled_theta, grid, n_grid, model):
        """
        Validate the grid values of one profiled theta, or build n_grid evenly
        spaced values between its bounds in model if grid is None.
        """
        if grid is not None and not isinstance(
            grid, (list, tuple, np.ndarray, pd.Series)
        ):
            raise TypeError("grid must be a sequence of numeric values or None.")

        if grid is None:
            theta_var = model.find_component(profiled_theta)
            if theta_var.lb is None or theta_var.ub is None:
                raise ValueError(
                    f"Cannot auto-build grid for '{profiled_theta}' without lower "
                    f"and upper bounds."
                )
            return np.linspace(theta_var.lb, theta_var.ub, n_grid)

        values = np.asarray(grid, dtype=float)
        if values.size == 0:
            raise ValueError("Provided grid must contain at least one value.")
        return values

    def _split_grid_at_center(self, grid_values, center):
        """
        Split profile grid values at the value closest to center, for
        continuation warm starts.

        Parameters
        ----------
        grid_values: list of float
            Sorted grid values of the profiled theta.
        center: float
            Value of the profiled theta at the baseline estimate.

        Returns
        -------
        branches: list of list
            Values from the closest grid value upward, then (if any) the values
            below it in decreasing order, so each branch moves away from center.
        """
        # Grid values are rounded, so center may not be in the grid exactly
        pivot = min(grid_values, key=lambda v: abs(v - center))
        upper = [v for v in grid_values if v >= pivot]
        lower = [v for v in reversed(grid_values) if v < pivot]
        if lower:
            return [upper, lower]
        return [upper]

    def _profile_lr_stat(self, obj, obj_hat):
        """
        Likelihood ratio statistic of profile objective values (see
        profile_likelihood). Logs a warning and returns NaN where it is not
        defined.
        """
        obj = np.asarray(obj, dtype=float)
        if self.regularization is not None or not isinstance(
            self.obj_function, ObjectiveType
        ):
            logger.warning(
                "profile_likelihood: lr_stat is only defined for the 'SSE' and "
                "'SSE_weighted' objectives without regularization, so it is "
                "set to NaN."
            )
            return np.full(obj.shape, np.nan)

        # The objective is half the weighted SSE averaged over the S
        # experiments, so 2 * S * obj is the weighted SSE
        if self.obj_function == ObjectiveType.SSE_weighted:
            return 2.0 * len(self.exp_list) * (obj - obj_hat)

        # SSE: the variance is profiled out, and the likelihood is unbounded
        # at a perfect fit
        if obj_hat <= 0:
            logger.warning(
                "profile_likelihood: the baseline objective is zero (a perfect "
                "fit), so lr_stat is not defined for the 'SSE' objective and "
                "is set to NaN."
            )
            return np.full(obj.shape, np.nan)
        # One residual per experiment output
        n_residuals = 0
        for exp in self.exp_list:
            n_residuals += len(_get_labeled_model(exp).experiment_outputs)
        return n_residuals * np.log(obj / obj_hat)

    def _profile_intervals(self, profiles, profiled_theta_list, theta_hat, thresholds):
        """
        Profile confidence interval of each theta (see profile_likelihood).

        Parameters
        ----------
        profiles: pd.DataFrame
            Profiles indexed by profiled theta and value, with an lr_stat
            column (NaN where the solve failed).
        profiled_theta_list: list of str
            Names of the profiled thetas.
        theta_hat: dict
            Baseline theta values keyed by theta name.
        thresholds: dict
            Chi-square threshold of lr_stat keyed by alpha.

        Returns
        -------
        intervals: pd.DataFrame
            One row per profiled theta and alpha (see profile_likelihood).
        """
        rows = []
        for pname in profiled_theta_list:
            prof = profiles.loc[pname]
            # Failed solves (and undefined lr_stat) have no value to compare
            prof = prof[prof["lr_stat"].notna()]
            values = prof.index.to_numpy(dtype=float)
            lr = prof["lr_stat"].to_numpy(dtype=float)
            for alpha, threshold in thresholds.items():
                bounds = {"lower": np.nan, "upper": np.nan}
                if len(values) > 0:
                    # Walk outward from the grid value closest to theta_hat
                    # until lr_stat reaches the threshold
                    center = int(np.argmin(np.abs(values - theta_hat[pname])))
                    # If theta_hat is not inside the region, there is no
                    # interval around it
                    if lr[center] < threshold:
                        for side, step in (("lower", -1), ("upper", 1)):
                            inside = center
                            while 0 <= inside + step < len(values):
                                outside = inside + step
                                if lr[outside] >= threshold:
                                    # Linear interpolation of the crossing
                                    slope = (values[outside] - values[inside]) / (
                                        lr[outside] - lr[inside]
                                    )
                                    bounds[side] = (
                                        values[inside]
                                        + (threshold - lr[inside]) * slope
                                    )
                                    break
                                inside = outside
                rows.append(
                    {
                        "profiled_theta": pname,
                        "alpha": alpha,
                        "theta_hat": theta_hat[pname],
                        "lower": bounds["lower"],
                        "upper": bounds["upper"],
                        "threshold": threshold,
                        "lower_bounded": not np.isnan(bounds["lower"]),
                        "upper_bounded": not np.isnan(bounds["upper"]),
                    }
                )
        return pd.DataFrame(rows).set_index(["profiled_theta", "alpha"])

    def _theta_bounds(self):
        """
        (lb, ub) of each theta, keyed by theta name, from the first
        experiment's parmest model
        """
        model = self._create_parmest_model(0)
        names, cuids = self._expanded_theta_info(model)
        bounds = {}
        for name, cuid in zip(names, cuids):
            var = cuid.find_component_on(model)
            if var is not None:
                bounds[name] = (var.lb, var.ub)
        return bounds

    def _profile_sweep(
        self,
        profiled_theta_list,
        grids,
        theta_hat,
        warmstart,
        max_consecutive_failures,
        return_theta_paths,
        initialize_states=True,
    ):
        """
        Solve every grid value of each profiled theta (see profile_likelihood),
        with grids keyed by profiled theta name.

        Returns
        -------
        rows: list of dict
            One row of the profiles DataFrame per grid value solved.
        best_obj: float or None
            Lowest objective value of the successful solves (None if every
            solve failed).
        best_theta: dict or None
            Estimated value of every theta at best_obj.
        """
        rows = []
        best_obj = None
        best_theta = None
        # Warm starts come from solver solutions, which may lie outside a
        # theta bound by up to IPOPT's bound relaxation (bound_relax_factor,
        # 1e-8 * max(1, |bound|) by default) when that bound is active.
        # Setting such a value on the bounded theta of every scenario block
        # (and again for each state-initialization step) logged a W1002
        # "outside the bounds" warning each time. Projecting onto the bounds
        # moves the start by no more than the solver tolerance.
        theta_bounds = self._theta_bounds()

        def _project(theta):
            projected = dict(theta)
            for name, value in theta.items():
                lb, ub = theta_bounds.get(name, (None, None))
                if value is None:
                    continue
                if lb is not None and value < lb:
                    projected[name] = lb
                elif ub is not None and value > ub:
                    projected[name] = ub
            return projected

        for pname in profiled_theta_list:
            # The theta_hat value is always solved, so each profile includes
            # the baseline; np.unique also sorts
            grid_values = np.append(grids[pname], theta_hat[pname])
            grid_values = np.unique(np.round(grid_values, decimals=14)).tolist()

            # "neighbor" solves each side outward from theta_hat, so every
            # solve starts close to the previous solution
            if warmstart == "neighbor":
                branches = self._split_grid_at_center(
                    grid_values, center=theta_hat[pname]
                )
            else:
                branches = [grid_values]

            # Solution at the first value solved (closest to theta_hat),
            # used to start the second side. With "neighbor", the solved model
            # is kept too, so the next value starts from its states as well
            center_theta = _project(theta_hat)
            center_model = None
            center_value = branches[0][0]
            for branch in branches:
                previous_theta = center_theta
                previous_model = center_model
                consecutive_failures = 0

                for value in branch:
                    # Start the other thetas from the previous solution, with
                    # the profiled theta at this grid value
                    init_theta = dict(previous_theta)
                    init_theta[pname] = value

                    t0 = time.time()
                    try:
                        obj_val, theta_conv, term = self._Q_opt(
                            theta_vals=init_theta,
                            fixed_theta_values={pname: value},
                            initialize_states=initialize_states,
                            warm_start_model=previous_model,
                        )
                        status = str(term)
                    except Exception as exc:
                        theta_conv = None
                        status = f"exception: {exc}"

                    # theta_conv is None unless the solve terminated optimally
                    success = theta_conv is not None
                    if success:
                        consecutive_failures = 0
                        if warmstart == "neighbor":
                            previous_theta = _project(theta_conv)
                            previous_model = self.ef_instance
                            if value == center_value:
                                center_theta = _project(theta_conv)
                                center_model = self.ef_instance
                        # Track the lowest objective to check the baseline
                        if best_obj is None or obj_val < best_obj:
                            best_obj = obj_val
                            best_theta = dict(theta_conv)
                    else:
                        obj_val = np.nan
                        consecutive_failures += 1

                    row = {
                        "profiled_theta": pname,
                        "theta_value": value,
                        "obj": obj_val,
                        "status": status,
                        "success": success,
                        "solve_time": time.time() - t0,
                    }
                    if return_theta_paths and success:
                        for tname, tval in theta_conv.items():
                            row[tname] = tval
                    rows.append(row)

                    # Stop this side of the profile (the other side is
                    # still solved)
                    if (
                        max_consecutive_failures is not None
                        and consecutive_failures >= max_consecutive_failures
                    ):
                        break
        return rows, best_obj, best_theta

    def profile_likelihood(
        self,
        profiled_theta,
        alphas=None,
        grid=None,
        n_grid=21,
        theta_hat=None,
        obj_hat=None,
        use_multistart_for_baseline=False,
        baseline_multistart_kwargs=None,
        warmstart="neighbor",
        max_consecutive_failures=None,
        return_theta_paths=True,
        max_rebaseline=0,
        initialize_states=True,
    ):
        """
        Profile likelihood for one or more thetas, fixing each profiled theta
        at a grid of values and re-estimating the other thetas

        Each grid value is solved as in theta_est. If a solve finds a lower
        objective than obj_hat, a warning is logged and that solution becomes
        the baseline. The Estimator keeps the estimate it held before the call
        (or the baseline estimate, if it is computed here), even if a lower
        objective is found.

        Parameters
        ----------
        profiled_theta: str or list of str
            Name(s) of the theta(s) to profile, as returned by theta_est. Each
            theta is profiled separately.
        alphas: list of float, optional
            Confidence levels (between 0 and 1) of the profile confidence
            intervals. Default is None ([0.95]).
        grid: list, np.ndarray, pd.Series, dict or None, optional
            Values of the profiled theta, or a dict of values keyed by theta
            name. If None (or a theta is missing from the dict), n_grid evenly
            spaced values between the theta bounds are used. The theta_hat
            value is always added. Default is None.
        n_grid: int, optional
            Number of grid values (at least 2) for a grid built from the theta
            bounds. Default is 21.
        theta_hat: dict, optional
            Estimated theta values keyed by theta name. If theta_hat or obj_hat
            is None, both are computed with theta_est (or
            theta_est_multistart). Default is None.
        obj_hat: float, optional
            Objective value at theta_hat. Default is None.
        use_multistart_for_baseline: bool, optional
            If True, compute theta_hat and obj_hat with theta_est_multistart.
            Default is False.
        baseline_multistart_kwargs: dict, optional
            Keyword arguments for theta_est_multistart. Default is None.
        warmstart: str, optional
            "neighbor" solves the grid values outward from theta_hat, upward
            then downward, each starting from the last successful solution on
            that side (its theta values and all its other variable values,
            e.g., the states). "none" solves them in increasing order, each
            starting from theta_hat and the Experiment's initialization.
            Default is "neighbor". The profile solves use IPOPT's
            bound_push and bound_frac of 1e-10 unless solver_options sets
            them, so a warm start near a bound is kept.
        max_consecutive_failures: int, optional
            Stop a side of theta_hat ("neighbor") or a theta ("none") after
            this many consecutive failed solves. Default is None (no limit).
        return_theta_paths: bool, optional
            If True, include the estimated value of every theta at each grid
            value (one column per theta name). Default is True.
        max_rebaseline: int, optional
            Maximum number of times the profiles are solved again from a new
            baseline, when a lower objective is found. Default is 0 (the
            baseline is updated, but the profiles are not solved again).
        initialize_states: bool, optional
            If True, before each grid value is solved, every experiment is
            solved with all thetas fixed at the starting values (the profiled
            theta at the grid value), so the states are consistent with them
            (see theta_est_multistart). With "neighbor" this starts from the
            previous solution, so the step is small. Default is True.

        Returns
        -------
        profiles: pd.DataFrame
            One row per grid value solved, indexed by ``profiled_theta`` and
            ``theta_value``, with columns ``obj`` (NaN if the solve failed),
            ``status`` (termination condition or exception message),
            ``success``, ``solve_time`` (seconds), ``lr_stat``, one column per
            alpha (True if lr_stat is below the threshold) and, if
            return_theta_paths is True, one column per theta name. For S
            experiments with N residuals, lr_stat is 2 * S * (obj - obj_hat)
            for "SSE_weighted" and N * log(obj / obj_hat) for "SSE" (variance
            profiled out); it is NaN for other objectives, with
            regularization, or for "SSE" when obj_hat is 0.
        intervals: pd.DataFrame
            Profile confidence interval of each theta, indexed by
            ``profiled_theta`` and ``alpha``, with columns ``theta_hat``,
            ``lower``, ``upper``, ``threshold`` (chi-square with 1 degree of
            freedom), ``lower_bounded`` and ``upper_bounded``. The bounds are
            linearly interpolated where lr_stat crosses the threshold on each
            side of theta_hat. If it does not cross within the grid, the
            bound is NaN and the bounded column is False.
        theta_hat: dict
            Baseline theta values (updated if a lower objective is found).
        obj_hat: float
            Objective value at theta_hat.
        """
        if self.pest_deprecated is not None:
            raise RuntimeError(
                "Profile likelihood is not supported in the deprecated parmest interface."
            )
        if isinstance(profiled_theta, str):
            profiled_theta_list = [profiled_theta]
        elif isinstance(profiled_theta, (list, tuple)):
            profiled_theta_list = list(profiled_theta)
        else:
            raise TypeError(
                "profiled_theta must be a string or a list/tuple of strings."
            )
        if len(profiled_theta_list) == 0:
            raise ValueError("At least one profiled theta must be provided.")
        if not all(isinstance(p, str) for p in profiled_theta_list):
            raise TypeError("Each profiled theta name must be a string.")
        if len(profiled_theta_list) != len(set(profiled_theta_list)):
            raise ValueError(
                f"Duplicate profiled theta names are not allowed: "
                f"{profiled_theta_list}"
            )
        if not isinstance(n_grid, int):
            raise TypeError("n_grid must be an integer.")
        if n_grid < 2:
            raise ValueError("n_grid must be at least 2.")
        if warmstart not in ("neighbor", "none"):
            raise ValueError("warmstart must be either 'neighbor' or 'none'.")
        if max_consecutive_failures is not None:
            if not isinstance(max_consecutive_failures, int):
                raise TypeError("max_consecutive_failures must be an integer or None.")
            if max_consecutive_failures <= 0:
                raise ValueError("max_consecutive_failures must be greater than zero.")
        if not isinstance(return_theta_paths, bool):
            raise TypeError("return_theta_paths must be a bool.")
        if not isinstance(initialize_states, bool):
            raise TypeError("initialize_states must be a bool.")
        if alphas is None:
            alphas = [0.95]
        if not isinstance(alphas, (list, tuple)) or len(alphas) == 0:
            raise TypeError("alphas must be a non-empty list of floats.")
        for a in alphas:
            if not isinstance(a, (int, float)) or not 0 < a < 1:
                raise ValueError("Each alpha must be between 0 and 1.")
        if len(alphas) != len(set(alphas)):
            raise ValueError(f"Duplicate alphas are not allowed: {list(alphas)}")
        if not isinstance(max_rebaseline, int):
            raise TypeError("max_rebaseline must be an integer.")
        if max_rebaseline < 0:
            raise ValueError("max_rebaseline must be non-negative.")

        # Check the names against the model, before any solve
        parmest_model = self._create_parmest_model(0)
        theta_names, _ = self._expanded_theta_info(parmest_model)
        unknown_requested = set(profiled_theta_list).difference(theta_names)
        if unknown_requested:
            raise ValueError(
                f"Unknown profile theta name(s): {sorted(unknown_requested)}. "
                f"Known names: {theta_names}."
            )
        if isinstance(grid, dict):
            unknown_grid = set(grid).difference(profiled_theta_list)
            if unknown_grid:
                raise ValueError(
                    f"grid key(s) {sorted(unknown_grid)} are not profiled "
                    f"thetas: {profiled_theta_list}."
                )
        # Theta columns of profiles would overwrite these
        reserved = {
            "profiled_theta",
            "theta_value",
            "obj",
            "status",
            "success",
            "solve_time",
            "lr_stat",
        }
        if return_theta_paths and reserved.intersection(theta_names):
            raise ValueError(
                f"Theta name(s) {sorted(reserved.intersection(theta_names))} "
                f"match profiles column names; use return_theta_paths=False."
            )

        # Check the grids before the baseline, so bad input fails before any
        # solve
        grids = {}
        for pname in profiled_theta_list:
            if isinstance(grid, dict):
                grid_spec = grid.get(pname)
            else:
                grid_spec = grid
            grids[pname] = self._build_profile_grid(
                profiled_theta=pname, grid=grid_spec, n_grid=n_grid, model=parmest_model
            )

        # lr_stat and the warm starts are measured from the baseline
        if theta_hat is None or obj_hat is None:
            if use_multistart_for_baseline:
                if baseline_multistart_kwargs is None:
                    baseline_multistart_kwargs = {}
                _, theta_hat, obj_hat = self.theta_est_multistart(
                    **baseline_multistart_kwargs
                )
                if theta_hat is None:
                    raise RuntimeError(
                        "Failed to compute baseline from multistart: no feasible solution found."
                    )
            else:
                obj_hat, theta_hat = self.theta_est()

        # Every theta needs a baseline value to start the profile solves
        theta_hat_df = self._normalize_theta_dataframe(
            pd.DataFrame([theta_hat]), model=parmest_model
        )
        theta_hat = {k: float(v) for k, v in theta_hat_df.iloc[0].items()}
        obj_hat = float(obj_hat)

        n_rebaseline = 0

        # Profile solves overwrite the estimate; restore it afterwards (e.g.,
        # for cov_est)
        prior_state = self._save_estimation_state()
        # Every profile solve starts from a converged point (theta_hat or the
        # neighboring solution). IPOPT first moves each variable at least
        # bound_push * max(1, |bound|) (and bound_frac * (ub - lb)) away from
        # its bounds (Waechter & Biegler 2006, sec. 3.6), 0.01 by default. A
        # theta whose value is below that distance from its bound (e.g. a rate
        # constant of 1.5e-4 with a zero lower bound) was moved far outside
        # its basin, often onto a plateau where the solve still terminated
        # "optimal": every row of the profile, including theta_hat itself,
        # was then invalid. Unless the user set them, both are made small for
        # the profile solves so that the warm start is kept.
        prior_solver_options = self.solver_options
        profile_solver_options = dict(prior_solver_options or {})
        profile_solver_options.setdefault("bound_push", 1e-10)
        profile_solver_options.setdefault("bound_frac", 1e-10)
        self.solver_options = profile_solver_options
        try:
            # Solve the profiles; a lower objective becomes the baseline, and
            # the profiles are solved again up to max_rebaseline times
            while True:
                rows, best_obj, best_theta = self._profile_sweep(
                    profiled_theta_list=profiled_theta_list,
                    grids=grids,
                    theta_hat=theta_hat,
                    warmstart=warmstart,
                    max_consecutive_failures=max_consecutive_failures,
                    return_theta_paths=return_theta_paths,
                    initialize_states=initialize_states,
                )
                # Relative tolerance, so solver noise does not count as a
                # lower objective
                if best_obj is None or best_obj >= obj_hat - 1e-8 * max(
                    1.0, abs(obj_hat)
                ):
                    break

                solve_again = n_rebaseline < max_rebaseline
                if solve_again:
                    action = "the profiles are solved again from it"
                else:
                    action = "lr_stat is computed from it"
                logger.warning(
                    f"profile_likelihood: a profile solve found a lower "
                    f"objective ({best_obj}) than the baseline ({obj_hat}) at "
                    f"theta = {best_theta}, so it becomes the baseline and "
                    f"{action}. The Estimator estimate is not updated; re-run "
                    f"theta_est from this theta to update it."
                )
                theta_hat = best_theta
                obj_hat = best_obj
                if not solve_again:
                    break
                n_rebaseline += 1
        finally:
            self._restore_estimation_state(prior_state)
            self.solver_options = prior_solver_options

        # Every grid has at least the theta_hat value, so rows is not empty
        profiles = pd.DataFrame(rows)
        profiles = profiles.set_index(["profiled_theta", "theta_value"])
        profiles = profiles.sort_index(kind="stable")
        # lr_stat uses the final baseline; it and the alpha columns go after
        # solve_time, before the theta columns
        position = profiles.columns.get_loc("solve_time") + 1
        lr_stat = self._profile_lr_stat(profiles["obj"], obj_hat)
        profiles.insert(position, "lr_stat", lr_stat)
        thresholds = {a: scipy.stats.chi2.ppf(a, df=1) for a in alphas}
        for a in alphas:
            position += 1
            profiles.insert(position, a, profiles["lr_stat"] < thresholds[a])

        # The row at theta_hat re-solves the estimation problem from its own
        # solution, so it must reproduce obj_hat (lr_stat = 0) up to the solver
        # tolerance. If it does not, the profile solves did not stay in the
        # estimate's basin and the profile of that theta is not valid.
        for pname in profiled_theta_list:
            prof = profiles.loc[pname]
            center = prof.index[
                np.argmin(np.abs(prof.index.to_numpy(dtype=float) - theta_hat[pname]))
            ]
            center_obj = prof.loc[center, "obj"]
            if not np.isfinite(center_obj) or center_obj > obj_hat + 1e-6 * max(
                1.0, abs(obj_hat)
            ):
                logger.warning(
                    f"profile_likelihood: the solve at theta_hat for "
                    f"'{pname}' ({center}) gave the objective {center_obj}, "
                    f"not the baseline {obj_hat}, so the profile of '{pname}' "
                    f"is not valid (the solves left the estimate's basin). Try "
                    f"other solver options (e.g. bound_push, bound_frac), a "
                    f"reparameterization (e.g. log theta), or another baseline."
                )

        intervals = self._profile_intervals(
            profiles, profiled_theta_list, theta_hat, thresholds
        )

        return profiles, intervals, theta_hat, obj_hat

    def _sensitivity_theta_info(self, theta_names=None, theta_bounds=None):
        """
        Get the names and bounds of the thetas varied in a sensitivity analysis

        Parameters
        ----------
        theta_names : list of str, optional
            Names of the thetas to vary. If None, all thetas are varied.
            Default is None.
        theta_bounds : dict, optional
            Lower and upper bound, as a tuple, keyed by theta name. Varied
            thetas not in theta_bounds use the bounds of the theta variable in
            the labeled model. Bounds of thetas that are not varied are
            ignored. Default is None.

        Returns
        -------
        theta_names : list of str
            Names of the thetas to vary
        lower_bound : numpy.ndarray
            Lower bound of each theta
        upper_bound : numpy.ndarray
            Upper bound of each theta

        Raises
        ------
        RuntimeError
            If the deprecated parmest interface is used.
        ValueError
            If a theta name is not valid or is repeated, or a bound is
            missing, not finite, or the lower bound is not less than the
            upper bound.
        TypeError
            If theta_bounds is not a dict.
        """
        if self.pest_deprecated is not None:
            raise RuntimeError(
                "Sensitivity analysis is not supported in the deprecated parmest "
                "interface."
            )

        all_theta_names = list(self.estimator_theta_names)
        if theta_names is None:
            theta_names = all_theta_names
        else:
            if isinstance(theta_names, str):
                theta_names = [theta_names]
            theta_names = list(theta_names)
            if len(theta_names) == 0:
                raise ValueError("theta_names must contain at least one theta name.")
            if len(theta_names) != len(set(theta_names)):
                raise ValueError(
                    f"Duplicate theta names are not allowed: {theta_names}"
                )
            invalid = [name for name in theta_names if name not in all_theta_names]
            if invalid:
                raise ValueError(
                    f"Invalid theta names {invalid}. Choose from: {all_theta_names}."
                )

        if theta_bounds is None:
            theta_bounds = {}
        elif not isinstance(theta_bounds, dict):
            raise TypeError(
                "theta_bounds must be a dict mapping theta names to (lower, upper) "
                "bounds."
            )
        invalid = [name for name in theta_bounds if name not in all_theta_names]
        if invalid:
            raise ValueError(
                f"Invalid theta names {invalid} in theta_bounds. Choose from: "
                f"{all_theta_names}."
            )

        # Get the variable bounds of the remaining thetas from the first
        # experiment model that contains each theta
        model_bounds = {}
        for experiment in self.exp_list:
            missing = [
                n
                for n in theta_names
                if n not in theta_bounds and n not in model_bounds
            ]
            if not missing:
                break
            model = _get_labeled_model(experiment)
            theta_vars, names, _ = _expanded_unknown_parameter_info(model)
            for name, var in zip(names, theta_vars):
                if name in missing:
                    model_bounds[name] = (var.lb, var.ub)

        lower_bound = []
        upper_bound = []
        for name in theta_names:
            lb, ub = theta_bounds.get(name, model_bounds.get(name, (None, None)))
            if lb is None or ub is None:
                raise ValueError(
                    f"Theta '{name}' needs a lower and upper bound. Set the bounds "
                    "of the theta variable or supply them with theta_bounds."
                )
            if not (np.isfinite(lb) and np.isfinite(ub)):
                raise ValueError(f"The bounds of theta '{name}' must be finite.")
            if lb >= ub:
                raise ValueError(
                    f"The lower bound of theta '{name}' must be less than its "
                    "upper bound."
                )
            lower_bound.append(float(lb))
            upper_bound.append(float(ub))

        return theta_names, np.array(lower_bound), np.array(upper_bound)

    def _simulate_outputs_at_theta(
        self, theta_samples, theta_names, solver, warmstart="none"
    ):
        """
        Solve the labeled model of each experiment at each theta sample and
        get the values of the experiment outputs

        Each sample fixes the thetas in theta_names to the sampled values and
        solves the labeled model (not the extensive form model). Thetas not in
        theta_names stay at their values in the labeled model.

        Parameters
        ----------
        theta_samples : numpy.ndarray
            Theta values, shape (n_samples, len(theta_names))
        theta_names : list of str
            Names of the thetas in the columns of theta_samples
        solver : str
            Solver name, e.g., 'ipopt'
        warmstart : str, optional
            "none" starts each solve from the variable values of the labeled
            model, so each sample is solved independently of the others.
            "previous" starts each solve from the last optimal solution of the
            same experiment. Default is "none".

        Returns
        -------
        output_labels : list of tuple
            (experiment number, output name) of each column of outputs
        outputs : numpy.ndarray
            Output values, shape (n_samples, number of outputs). NaN where the
            solve did not terminate optimally.
        """
        if warmstart not in ("none", "previous"):
            raise ValueError("warmstart must be either 'none' or 'previous'.")

        sol = pyo.SolverFactory(solver)
        if self.solver_options is not None:
            for key in self.solver_options:
                sol.options[key] = self.solver_options[key]

        n_samples = theta_samples.shape[0]
        output_labels = []
        outputs = []
        n_failed = 0
        for exp_number, experiment in enumerate(self.exp_list):
            model = _get_labeled_model(experiment)
            _check_model_labels(model)
            theta_vars, names, _ = _expanded_unknown_parameter_info(model)
            theta_var_by_name = dict(zip(names, theta_vars))
            for var in theta_vars:
                var.fix()
            # Columns of theta_samples for the thetas in this experiment
            columns = [
                (j, theta_var_by_name[name])
                for j, name in enumerate(theta_names)
                if name in theta_var_by_name
            ]
            y_hat_vars = list(model.experiment_outputs.keys())
            # Values of the free variables before any solve
            initial_values = [
                (var, var.value)
                for var in model.component_data_objects(pyo.Var, descend_into=True)
                if not var.fixed
            ]

            exp_outputs = np.full((n_samples, len(y_hat_vars)), np.nan)
            for s in range(n_samples):
                if warmstart == "none":
                    for var, value in initial_values:
                        var.set_value(value, skip_validation=True)
                for j, var in columns:
                    var.fix(theta_samples[s, j])
                # A non-optimal solution is not loaded, so with "previous" the
                # next solve starts from the last optimal solution
                results = sol.solve(model, tee=self.tee, load_solutions=False)
                if check_optimal_termination(results):
                    model.solutions.load_from(results)
                    exp_outputs[s] = [pyo.value(y_hat) for y_hat in y_hat_vars]
                else:
                    n_failed += 1

            output_labels.extend((exp_number, y_hat.name) for y_hat in y_hat_vars)
            outputs.append(exp_outputs)

        if n_failed > 0:
            logger.warning(
                "%d of %d solves did not terminate optimally. Their outputs are "
                "NaN and are left out of the sensitivity analysis.",
                n_failed,
                n_samples * len(self.exp_list),
            )

        return output_labels, np.hstack(outputs)

    def sensitivity_prcc(
        self,
        n_samples=100,
        sampling_method="latin_hypercube",
        theta_names=None,
        theta_bounds=None,
        seed=None,
        solver="ipopt",
        warmstart="none",
        partial=True,
        output_decimals=None,
        lhs_optimization="random-cd",
    ):
        """
        Global sensitivity analysis of the experiment outputs to theta using
        partial rank correlation coefficients (PRCC)

        Thetas are sampled uniformly within their bounds. For each sample, the
        labeled model of each experiment is solved with theta fixed, and the
        PRCC between each theta and each experiment output is computed. The
        PRCC measures the strength and direction of a monotonic relationship
        between a theta and an output, after removing the effect of the other
        thetas.

        Parameters
        ----------
        n_samples : int, optional
            Number of theta samples. Must be greater than the number of varied
            thetas plus 1. Default is 100.
        sampling_method : str or MultistartSamplingMethod, optional
            Method used to sample theta within its bounds: "latin_hypercube",
            "uniform_random" or "sobol_sampling". Default is
            "latin_hypercube".
        theta_names : list of str, optional
            Names of the thetas to vary. Thetas not varied stay at their
            values in the labeled model. If None, all thetas are varied.
            Default is None.
        theta_bounds : dict, optional
            Lower and upper bound, as a tuple, keyed by theta name. Varied
            thetas not in theta_bounds use the bounds of the theta variable in
            the labeled model, which must be finite. Bounds of thetas that are
            not varied are ignored. Default is None.
        seed : int, optional
            Random seed for the sampling method. Default is None.
        solver : str, optional
            Solver name, e.g., 'ipopt'. Default is 'ipopt'.
        warmstart : str, optional
            "none" starts each solve from the variable values of the labeled
            model. "previous" starts each solve from the last optimal
            solution, which is faster but can make the outputs depend on the
            sample order if the model has more than one solution (e.g., a
            bistable steady state). Default is "none".
        partial : bool, optional
            If False, compute the Spearman rank correlation coefficient
            (SRCC), which does not remove the effect of the other thetas.
            Default is True.
        output_decimals : int, optional
            Round the outputs to this many decimals before ranking, so
            differences smaller than the solver tolerance are ties rather than
            arbitrary ranks. The rounding is absolute, so choose it from the
            scale of the outputs. Default is None (no rounding).
        lhs_optimization : str, optional
            Optimization of the Latin hypercube design (see
            scipy.stats.qmc.LatinHypercube). "random-cd" reduces spurious
            correlation between the sampled thetas. None gives an unoptimized
            design. Only used with "latin_hypercube". Default is "random-cd".

        Returns
        -------
        prcc : pd.DataFrame
            Indexed by ("experiment", "output", "parameter"), with columns
            "PRCC" (or "SRCC" if partial is False, between -1 and 1) and
            "p-value" (two-sided t-test of a zero coefficient). Both are NaN
            if the output does not change.

        Notes
        -----
        PRCC assumes each output changes monotonically with each theta, and
        that the sampled thetas are independent. A warning is logged if two
        sampled thetas have a rank correlation above 0.1. Solves that do not
        terminate optimally are left out.
        """
        theta_names, lower_bound, upper_bound = self._sensitivity_theta_info(
            theta_names, theta_bounds
        )
        if not isinstance(n_samples, int):
            raise TypeError("n_samples must be an integer.")
        if n_samples <= len(theta_names) + 1:
            raise ValueError(
                "n_samples must be greater than the number of varied thetas plus 1."
            )
        if output_decimals is not None and not isinstance(output_decimals, int):
            raise TypeError("output_decimals must be an integer or None.")

        theta_samples = _sample_initial_theta(
            sampling_method,
            n_samples,
            lower_bound,
            upper_bound,
            seed=seed,
            lhs_optimization=lhs_optimization,
        )
        max_corr = _max_input_rank_correlation(theta_samples)
        if max_corr > 0.1:
            logger.warning(
                "The largest rank correlation between two sampled thetas is "
                "%.3f. PRCC assumes independent thetas; increase n_samples or "
                "use 'latin_hypercube' sampling.",
                max_corr,
            )
        output_labels, outputs = self._simulate_outputs_at_theta(
            theta_samples, theta_names, solver, warmstart
        )
        if output_decimals is not None:
            outputs = np.round(outputs, output_decimals)

        rows = []
        index = []
        for col, (exp_number, output_name) in enumerate(output_labels):
            ok = np.isfinite(outputs[:, col])
            rho, p_value = _partial_rank_correlation(
                theta_samples[ok], outputs[ok, col], partial=partial
            )
            for i, name in enumerate(theta_names):
                index.append((exp_number, output_name, name))
                rows.append((rho[i], p_value[i]))

        return pd.DataFrame(
            rows,
            index=pd.MultiIndex.from_tuples(
                index, names=["experiment", "output", "parameter"]
            ),
            columns=["PRCC" if partial else "SRCC", "p-value"],
        )

    def sensitivity_sobol(
        self,
        n_samples=64,
        calc_second_order=False,
        theta_names=None,
        theta_bounds=None,
        seed=None,
        solver="ipopt",
        warmstart="none",
    ):
        """
        Global sensitivity analysis of the experiment outputs to theta using
        variance-based Sobol' indices

        Thetas are treated as independent and uniformly distributed within
        their bounds. The Saltelli sample design is built from a scrambled
        Sobol' sequence, the labeled model of each experiment is solved with
        theta fixed at each sample, and the Sobol' indices of each experiment
        output are estimated. The first order index (S1) is the fraction of the
        output variance due to a theta alone. The total order index (ST)
        also includes the interactions of that theta with the other thetas.

        Parameters
        ----------
        n_samples : int, optional
            Number of base samples, N. The model of each experiment is solved
            N * (k + 2) times, or N * (2k + 2) times if calc_second_order is
            True, where k is the number of varied thetas. A power of 2 gives
            the most even coverage. Default is 64.
        calc_second_order : bool, optional
            If True, also estimate the second order indices (S2), the fraction
            of the output variance due to the interaction of each pair of
            thetas. Default is False.
        theta_names : list of str, optional
            Names of the thetas to vary. Thetas not varied stay at their
            values in the labeled model. If None, all thetas are varied.
            Default is None.
        theta_bounds : dict, optional
            Lower and upper bound, as a tuple, keyed by theta name. Varied
            thetas not in theta_bounds use the bounds of the theta variable in
            the labeled model, which must be finite. Bounds of thetas that are
            not varied are ignored. Default is None.
        seed : int, optional
            Random seed for the Sobol' sequence. Default is None.
        solver : str, optional
            Solver name, e.g., 'ipopt'. Default is 'ipopt'.
        warmstart : str, optional
            "none" starts each solve from the variable values of the labeled
            model. "previous" starts each solve from the last optimal
            solution (see sensitivity_prcc). Default is "none".

        Returns
        -------
        sobol : pd.DataFrame
            Indexed by ("experiment", "output", "parameter"), with columns
            "S1" and "ST". Both are NaN if the output does not change.
        sobol_second_order : pd.DataFrame
            Only returned when calc_second_order is True. Indexed by
            ("experiment", "output", "parameter_1", "parameter_2"), one row
            per pair of thetas, with column "S2".

        Notes
        -----
        Estimates use the Saltelli (2010) estimator for S1, the Jansen (1999)
        estimator for ST and the Saltelli (2002) estimator for S2. Small
        negative values are sampling error and shrink as n_samples increases.
        Base samples with a solve that did not terminate optimally are left
        out.
        """
        theta_names, lower_bound, upper_bound = self._sensitivity_theta_info(
            theta_names, theta_bounds
        )
        if not isinstance(n_samples, int):
            raise TypeError("n_samples must be an integer.")
        if n_samples < 2:
            raise ValueError("n_samples must be at least 2.")

        n_theta = len(theta_names)
        unit_samples = _sobol_sample_matrices(
            n_samples, n_theta, calc_second_order, seed
        )
        theta_samples = lower_bound + (upper_bound - lower_bound) * unit_samples
        output_labels, outputs = self._simulate_outputs_at_theta(
            theta_samples, theta_names, solver, warmstart
        )

        rows = []
        index = []
        rows_s2 = []
        index_s2 = []
        for col, (exp_number, output_name) in enumerate(output_labels):
            S1, ST, S2 = _sobol_indices(outputs[:, col], n_theta, calc_second_order)
            for i, name in enumerate(theta_names):
                index.append((exp_number, output_name, name))
                rows.append((S1[i], ST[i]))
            if calc_second_order:
                for i in range(n_theta):
                    for j in range(i + 1, n_theta):
                        index_s2.append(
                            (exp_number, output_name, theta_names[i], theta_names[j])
                        )
                        rows_s2.append(S2[i, j])

        sobol = pd.DataFrame(
            rows,
            index=pd.MultiIndex.from_tuples(
                index, names=["experiment", "output", "parameter"]
            ),
            columns=["S1", "ST"],
        )
        if not calc_second_order:
            return sobol

        sobol_second_order = pd.DataFrame(
            {"S2": rows_s2},
            index=pd.MultiIndex.from_tuples(
                index_s2, names=["experiment", "output", "parameter_1", "parameter_2"]
            ),
        )
        return sobol, sobol_second_order

    def sensitivity_morris(
        self,
        n_trajectories=10,
        num_levels=4,
        screening_threshold=0.5,
        theta_names=None,
        theta_bounds=None,
        seed=None,
        solver="ipopt",
        warmstart="none",
    ):
        """
        Global sensitivity screening of the experiment outputs to theta using
        the Morris method of elementary effects

        Each theta is scaled to [0, 1] within its bounds and divided into
        num_levels levels. Each trajectory starts at a random point on this
        grid and changes one theta at a time by
        :math:`\\Delta = p / (2 (p - 1))`, where p is num_levels, solving the
        labeled model of each experiment with theta fixed at each point. The
        elementary effect of a theta is the change in an output divided by
        :math:`\\Delta`. The statistics of the elementary effects screen the
        thetas: a small mu_star means the theta has little effect on the
        output, and a large sigma means the effect is nonlinear or depends on
        the other thetas.

        Parameters
        ----------
        n_trajectories : int, optional
            Number of trajectories, r (at least 2). The model of each
            experiment is solved r * (k + 1) times, where k is the number of
            varied thetas. Default is 10.
        num_levels : int, optional
            Number of grid levels, p (even). Default is 4.
        screening_threshold : float, optional
            A theta is marked as important for an output if its mu_star is at
            least screening_threshold times the largest mu_star for that
            output. Must be between 0 and 1. Default is 0.5.
        theta_names : list of str, optional
            Names of the thetas to vary. Thetas not varied stay at their
            values in the labeled model. If None, all thetas are varied.
            Default is None.
        theta_bounds : dict, optional
            Lower and upper bound, as a tuple, keyed by theta name. Varied
            thetas not in theta_bounds use the bounds of the theta variable in
            the labeled model, which must be finite. Bounds of thetas that are
            not varied are ignored. Default is None.
        seed : int, optional
            Random seed for the trajectories. Default is None.
        solver : str, optional
            Solver name, e.g., 'ipopt'. Default is 'ipopt'.
        warmstart : str, optional
            "none" starts each solve from the variable values of the labeled
            model. "previous" starts each solve from the last optimal
            solution, i.e., the previous point of the trajectory (see
            sensitivity_prcc). Default is "none".

        Returns
        -------
        morris : pd.DataFrame
            Indexed by ("experiment", "output", "parameter"), with columns
            "mu" (mean elementary effect), "mu_star" (mean absolute
            elementary effect), "sigma" (standard deviation of the elementary
            effects) and "important" (screening result).

        Notes
        -----
        Elementary effects are computed in the scaled [0, 1] space, so they
        are comparable between thetas with different units. Elementary
        effects with a solve that did not terminate optimally are left out.
        The thetas marked as important for any output can be used as
        theta_names in sensitivity_sobol, e.g.,
        ``morris[morris["important"]].index.unique("parameter")``.
        """
        theta_names, lower_bound, upper_bound = self._sensitivity_theta_info(
            theta_names, theta_bounds
        )
        if not isinstance(n_trajectories, int):
            raise TypeError("n_trajectories must be an integer.")
        if n_trajectories < 2:
            raise ValueError("n_trajectories must be at least 2.")
        if not isinstance(num_levels, int):
            raise TypeError("num_levels must be an integer.")
        if num_levels < 2 or num_levels % 2 != 0:
            raise ValueError("num_levels must be an even integer of at least 2.")
        if not 0 <= screening_threshold <= 1:
            raise ValueError("screening_threshold must be between 0 and 1.")

        unit_samples, step_inputs, step_signs = _morris_trajectories(
            n_trajectories, len(theta_names), num_levels, seed
        )
        theta_samples = lower_bound + (upper_bound - lower_bound) * unit_samples
        output_labels, outputs = self._simulate_outputs_at_theta(
            theta_samples, theta_names, solver, warmstart
        )

        rows = []
        index = []
        for col, (exp_number, output_name) in enumerate(output_labels):
            mu, mu_star, sigma = _morris_statistics(
                outputs[:, col], step_inputs, step_signs, num_levels
            )
            max_mu_star = np.nanmax(mu_star) if np.any(np.isfinite(mu_star)) else 0.0
            important = (mu_star >= screening_threshold * max_mu_star) & (
                max_mu_star > 0
            )
            for i, name in enumerate(theta_names):
                index.append((exp_number, output_name, name))
                rows.append((mu[i], mu_star[i], sigma[i], bool(important[i])))

        return pd.DataFrame(
            rows,
            index=pd.MultiIndex.from_tuples(
                index, names=["experiment", "output", "parameter"]
            ),
            columns=["mu", "mu_star", "sigma", "important"],
        )

    def _normalize_theta_dataframe(self, theta_values, model=None):
        """
        Validate and normalize user-provided theta_values columns.

        Returns a copy whose columns are the canonical expanded theta names from
        the model.

        This allows quote-insensitive matching while preserving canonical model
        names internally. Theta names come from model if given, otherwise from
        the first experiment.
        """
        assert isinstance(theta_values, pd.DataFrame)

        if model is not None:
            template_model = model
        else:
            template_model = self._create_parmest_model(0)
        expected_theta_names, _ = self._expanded_theta_info(template_model)
        expected_theta_names = list(expected_theta_names)

        def clean(name):
            return str(name).replace("'", "")

        provided_theta_names = list(theta_values.columns)

        clean_provided = [clean(name) for name in provided_theta_names]
        clean_expected = [clean(name) for name in expected_theta_names]

        if len(clean_provided) != len(set(clean_provided)):
            raise ValueError(f"Duplicate theta names are not allowed: {clean_provided}")

        if len(clean_expected) != len(set(clean_expected)):
            raise RuntimeError(
                "Quote-insensitive theta names are ambiguous. "
                f"Expanded theta names are {expected_theta_names}."
            )

        if set(clean_provided) != set(clean_expected):
            raise ValueError(
                f"Provided theta values {clean_provided} do not match "
                f"expected theta names {clean_expected}."
            )

        canonical_name_by_clean_name = {
            clean_name: canonical_name
            for clean_name, canonical_name in zip(clean_expected, expected_theta_names)
        }

        canonical_columns = [
            canonical_name_by_clean_name[clean_name] for clean_name in clean_provided
        ]

        theta_values = theta_values.copy()
        theta_values.columns = canonical_columns

        # Put columns in model order.
        return theta_values[expected_theta_names]

    def _solve_fixed_theta_model(self, model):
        """
        Solve a model with fixed theta, loading the solution only if optimal.

        Returns
        -------
        optimal : bool
            True if the solve is optimal.
        termination_condition : pyomo.opt.TerminationCondition
            Solver termination condition.
        """
        sol = SolverFactory('ipopt')
        if self.solver_options is not None:
            for key in self.solver_options:
                sol.options[key] = self.solver_options[key]

        solve_result = sol.solve(model, tee=self.tee, load_solutions=False)
        optimal = check_optimal_termination(solve_result)
        if optimal:
            model.solutions.load_from(solve_result)
        return optimal, solve_result.solver.termination_condition

    def _experiment_rows_at_theta(self, theta, separate_experiments):
        """
        Return [experiment, obj, solver_termination] for each experiment with
        theta fixed. obj is NaN if the solve is not optimal.
        """
        experiment_rows = []

        if separate_experiments:
            for experiment_number in range(len(self.exp_list)):
                model = self._create_parmest_model(experiment_number)
                theta_names, theta_cuids = self._expanded_theta_info(model)
                for name, cuid in zip(theta_names, theta_cuids):
                    cuid.find_component_on(model).fix(theta[name])

                optimal, termination = self._solve_fixed_theta_model(model)
                if optimal:
                    obj = pyo.value(model.Total_Cost_Objective)
                else:
                    obj = np.nan
                experiment_rows.append([experiment_number, obj, str(termination)])
            return experiment_rows

        # With theta fixed the scenario blocks are decoupled, so an optimal
        # combined solve means every experiment is optimal
        model = self._create_scenario_blocks(theta_vals=theta, fix_theta=True)
        optimal, termination = self._solve_fixed_theta_model(model)
        for i in model.scenario_indices:
            if optimal:
                obj = pyo.value(model.exp_scenarios[i].Total_Cost_Objective)
            else:
                obj = np.nan
            experiment_number = pyo.value(model.scenario_number[i])
            experiment_rows.append([experiment_number, obj, str(termination)])
        return experiment_rows

    def experiment_results_at_theta(
        self, theta_values=None, separate_experiments=False
    ):
        """
        Objective value and solver termination of each experiment, solved with
        theta fixed at each row of theta_values.

        Parameters
        ----------
        theta_values: pd.DataFrame, columns=theta_names, optional
            Theta values to evaluate. If None, the initial theta values from
            the experiment models are used.
        separate_experiments: bool, optional
            If True, solve each experiment separately to get its own solver
            termination. If False, solve all experiments together, which is
            faster but reports the same termination for every experiment.
            Default is False.

        Returns
        -------
        experiment_results: pd.DataFrame
            One row per theta and experiment with columns ``theta_index``,
            theta_names, ``experiment``, ``obj`` and ``solver_termination``.
            ``obj`` is NaN if the solve is not optimal.
        """
        template_model = self._create_parmest_model(0)
        theta_names, theta_cuids = self._expanded_theta_info(template_model)
        theta_names = list(theta_names)

        if theta_values is None:
            initial_theta = {}
            for name, cuid in zip(theta_names, theta_cuids):
                initial_theta[name] = pyo.value(cuid.find_component_on(template_model))
            all_thetas = [initial_theta]
        else:
            theta_values = self._normalize_theta_dataframe(theta_values)
            all_thetas = theta_values.to_dict("records")

        task_mgr = utils.ParallelTaskManager(len(all_thetas))
        local_tasks = task_mgr.global_to_local_data(list(enumerate(all_thetas)))

        # The combined solves overwrite the estimation model used by cov_est
        prior_state = self._save_estimation_state()

        # One list of experiment rows per theta, as the task manager expects
        local_results = []
        try:
            for theta_index, theta in local_tasks:
                theta_row = [theta[name] for name in theta_names]
                experiment_rows = []
                for row in self._experiment_rows_at_theta(theta, separate_experiments):
                    experiment_rows.append([theta_index] + theta_row + row)
                local_results.append(experiment_rows)
        finally:
            self._restore_estimation_state(prior_state)

        global_results = task_mgr.allgather_global_data(local_results)
        all_experiment_rows = []
        for experiment_rows in global_results:
            all_experiment_rows.extend(experiment_rows)

        experiment_results = pd.DataFrame(
            data=all_experiment_rows,
            columns=["theta_index"]
            + theta_names
            + ["experiment", "obj", "solver_termination"],
        )
        return experiment_results

    def objective_at_theta(
        self,
        theta_values=None,
        initialize_parmest_model=False,
        separate_experiments=False,
    ):
        """
        Objective value for each theta, solved with fixed theta values.

        Parameters
        ----------
        theta_values: pd.DataFrame, columns=theta_names, optional
            Theta values to evaluate. If None, the initial theta values from
            the experiment models are used.
        initialize_parmest_model: bool, optional
            Deprecated. Default is False.
        separate_experiments: bool, optional
            If True, solve each experiment separately instead of all
            experiments together. Default is False.

        Returns
        -------
        obj_at_theta: pd.DataFrame
            One row per theta with columns theta_names and ``obj``. ``obj`` is
            NaN unless every experiment solves to optimality, see
            experiment_results_at_theta for the status of each experiment.
        """

        if self.pest_deprecated is not None:
            return self.pest_deprecated.objective_at_theta(
                theta_values=theta_values,
                initialize_parmest_model=initialize_parmest_model,
            )

        if initialize_parmest_model:
            deprecation_warning(
                "The `initialize_parmest_model` option in `objective_at_theta()` is "
                "deprecated and will be removed in future releases. Please ensure the "
                "model is initialized within the Experiment class definition.",
                version="6.10.1",
            )

        experiment_results = self.experiment_results_at_theta(
            theta_values, separate_experiments=separate_experiments
        )

        obj_table = experiment_results.pivot(
            index="theta_index", columns="experiment", values="obj"
        )
        theta_table = experiment_results.drop(
            columns=["experiment", "obj", "solver_termination"]
        )
        obj_at_theta = theta_table.groupby("theta_index").first()
        # skipna=False keeps obj NaN if any experiment is not optimal
        obj_at_theta["obj"] = obj_table.mean(axis=1, skipna=False)

        num_failed = int(obj_at_theta["obj"].isna().sum())
        if num_failed > 0:
            logger.warning(
                f"{num_failed} of {len(obj_at_theta)} theta values did not solve "
                "to optimality for every experiment, so their obj is NaN. Use "
                "experiment_results_at_theta for the solver termination of each "
                "experiment."
            )
        return obj_at_theta.reset_index(drop=True)

    def likelihood_ratio_test(
        self, obj_at_theta, obj_value, alphas, return_thresholds=False
    ):
        r"""
        Likelihood ratio test to identify theta values within a confidence
        region using the :math:`\chi^2` distribution

        Parameters
        ----------
        obj_at_theta: pd.DataFrame, columns = theta_names + 'obj'
            Objective values for each theta value (returned by
            objective_at_theta)
        obj_value: int or float
            Objective value from parameter estimation using all data
        alphas: list
            List of alpha values to use in the chi2 test
        return_thresholds: bool, optional
            Return the threshold value for each alpha. Default is False.

        Returns
        -------
        LR: pd.DataFrame
            Objective values for each theta value along with True or False for
            each alpha
        thresholds: pd.Series
            If return_threshold = True, the thresholds are also returned.
        """

        # check if we are using deprecated parmest
        if self.pest_deprecated is not None:
            return self.pest_deprecated.likelihood_ratio_test(
                obj_at_theta, obj_value, alphas, return_thresholds=return_thresholds
            )

        assert isinstance(obj_at_theta, pd.DataFrame)
        assert isinstance(obj_value, (int, float))
        assert isinstance(alphas, list)
        assert isinstance(return_thresholds, bool)

        LR = obj_at_theta.copy()
        S = len(self.exp_list)
        thresholds = {}
        for a in alphas:
            chi2_val = scipy.stats.chi2.ppf(a, 2)
            thresholds[a] = obj_value * ((chi2_val / (S - 2)) + 1)
            LR[a] = LR['obj'] < thresholds[a]

        thresholds = pd.Series(thresholds)

        if return_thresholds:
            return LR, thresholds
        else:
            return LR

    def confidence_region_test(
        self, theta_values, distribution, alphas, test_theta_values=None, seed=None
    ):
        """
        Confidence region test to determine if theta values are within a
        rectangular, multivariate normal, or Gaussian kernel density distribution
        for a range of alpha values

        Parameters
        ----------
        theta_values: pd.DataFrame, columns = theta_names
            Theta values used to generate a confidence region
            (generally returned by theta_est_bootstrap)
        distribution: string
            Statistical distribution used to define a confidence region,
            options = 'MVN' for multivariate_normal, 'KDE' for gaussian_kde,
            and 'Rect' for rectangular.
        alphas: list
            List of alpha values used to determine if theta values are inside
            or outside the region.
        test_theta_values: pd.Series or pd.DataFrame, keys/columns = theta_names, optional
            Additional theta values that are compared to the confidence region
            to determine if they are inside or outside.

        Returns
        -------
        training_results: pd.DataFrame
            Theta value used to generate the confidence region along with True
            (inside) or False (outside) for each alpha
        test_results: pd.DataFrame
            If test_theta_values is not None, returns test theta value along
            with True (inside) or False (outside) for each alpha
        """

        # check if we are using deprecated parmest
        if self.pest_deprecated is not None:
            return self.pest_deprecated.confidence_region_test(
                theta_values, distribution, alphas, test_theta_values=test_theta_values
            )

        assert isinstance(theta_values, pd.DataFrame)
        assert distribution in ['Rect', 'MVN', 'KDE']
        assert isinstance(alphas, list)
        assert isinstance(
            test_theta_values, (type(None), dict, pd.Series, pd.DataFrame)
        )

        if isinstance(test_theta_values, (dict, pd.Series)):
            test_theta_values = pd.Series(test_theta_values).to_frame().transpose()

        training_results = theta_values.copy()

        if test_theta_values is not None:
            test_result = test_theta_values.copy()

        if seed is not None:
            np.random.seed(seed)

        for a in alphas:
            if distribution == 'Rect':
                lb, ub = graphics.fit_rect_dist(theta_values, a)
                training_results[a] = (theta_values > lb).all(axis=1) & (
                    theta_values < ub
                ).all(axis=1)

                if test_theta_values is not None:
                    # use upper and lower bound from the training set
                    test_result[a] = (test_theta_values > lb).all(axis=1) & (
                        test_theta_values < ub
                    ).all(axis=1)

            elif distribution == 'MVN':
                dist = graphics.fit_mvn_dist(theta_values, seed=seed)
                Z = dist.pdf(theta_values)
                score = scipy.stats.scoreatpercentile(Z, (1 - a) * 100)
                training_results[a] = Z >= score

                if test_theta_values is not None:
                    # use score from the training set
                    Z = dist.pdf(test_theta_values)
                    test_result[a] = Z >= score

            elif distribution == 'KDE':
                dist = graphics.fit_kde_dist(theta_values, seed=seed)
                Z = dist.pdf(theta_values.transpose())
                score = scipy.stats.scoreatpercentile(Z, (1 - a) * 100)
                training_results[a] = Z >= score

                if test_theta_values is not None:
                    # use score from the training set
                    Z = dist.pdf(test_theta_values.transpose())
                    test_result[a] = Z >= score

        if test_theta_values is not None:
            return training_results, test_result
        else:
            return training_results


################################
# deprecated functions/classes #
################################


# Only used in the deprecatedEstimator class after 6.10.1dev0
def ef_nonants(ef):
    # Wrapper to call someone's ef_nonants
    # (the function being called is very short, but it might be changed)
    if use_mpisppy:
        return sputils.ef_nonants(ef)
    else:
        return local_ef.ef_nonants(ef)


# Only used in the deprecatedEstimator class
def _experiment_instance_creation_callback(
    scenario_name, node_names=None, cb_data=None
):
    """
    This is going to be called by mpi-sppy or the local EF and it will call into
    the user's model's callback.

    Parameters:
    -----------
    scenario_name: `str` Scenario name should end with a number
    node_names: `None` ( Not used here )
    cb_data : dict with ["callback"], ["BootList"],
              ["theta_names"], ["cb_data"], etc.
              "cb_data" is passed through to user's callback function
                        that is the "callback" value.
              "BootList" is None or bootstrap experiment number list.
                       (called cb_data by mpisppy)


    Returns:
    --------
    instance: `ConcreteModel`
        instantiated scenario

    Note:
    ----
    There is flexibility both in how the function is passed and its signature.
    """
    assert cb_data is not None
    outer_cb_data = cb_data
    scen_num_str = re.compile(r'(\d+)$').search(scenario_name).group(1)
    scen_num = int(scen_num_str)
    basename = scenario_name[: -len(scen_num_str)]  # to reconstruct name

    CallbackFunction = outer_cb_data["callback"]

    if callable(CallbackFunction):
        callback = CallbackFunction
    else:
        cb_name = CallbackFunction

        if "CallbackModule" not in outer_cb_data:
            raise RuntimeError(
                "Internal Error: need CallbackModule in parmest callback"
            )
        else:
            modname = outer_cb_data["CallbackModule"]

        if isinstance(modname, str):
            cb_module = im.import_module(modname, package=None)
        elif isinstance(modname, types.ModuleType):
            cb_module = modname
        else:
            print("Internal Error: bad CallbackModule")
            raise

        try:
            callback = getattr(cb_module, cb_name)
        except:
            print("Error getting function=" + cb_name + " from module=" + str(modname))
            raise

    if "BootList" in outer_cb_data:
        bootlist = outer_cb_data["BootList"]
        # print("debug in callback: using bootlist=",str(bootlist))
        # assuming bootlist itself is zero based
        exp_num = bootlist[scen_num]
    else:
        exp_num = scen_num

    scen_name = basename + str(exp_num)

    cb_data = outer_cb_data["cb_data"]  # cb_data might be None.

    # at least three signatures are supported. The first is preferred
    try:
        instance = callback(experiment_number=exp_num, cb_data=cb_data)
    except TypeError:
        raise RuntimeError(
            "Only one callback signature is supported: "
            "callback(experiment_number, cb_data) "
        )
        """
        try:
            instance = callback(scenario_tree_model, scen_name, node_names)
        except TypeError:  # deprecated signature?
            try:
                instance = callback(scen_name, node_names)
            except:
                print("Failed to create instance using callback; TypeError+")
                raise
        except:
            print("Failed to create instance using callback.")
            raise
        """
    if hasattr(instance, "_mpisppy_node_list"):
        raise RuntimeError(f"scenario for experiment {exp_num} has _mpisppy_node_list")
    nonant_list = [
        instance.find_component(vstr) for vstr in outer_cb_data["theta_names"]
    ]
    if use_mpisppy:
        instance._mpisppy_node_list = [
            scenario_tree.ScenarioNode(
                name="ROOT",
                cond_prob=1.0,
                stage=1,
                cost_expression=instance.FirstStageCost,
                nonant_list=nonant_list,
                scen_model=instance,
            )
        ]
    else:
        instance._mpisppy_node_list = [
            scenario_tree.ScenarioNode(
                name="ROOT",
                cond_prob=1.0,
                stage=1,
                cost_expression=instance.FirstStageCost,
                scen_name_list=None,
                nonant_list=nonant_list,
                scen_model=instance,
            )
        ]

    if "ThetaVals" in outer_cb_data:
        thetavals = outer_cb_data["ThetaVals"]

        # dlw august 2018: see mea code for more general theta
        for name, val in thetavals.items():
            theta_cuid = ComponentUID(name)
            theta_object = theta_cuid.find_component_on(instance)
            if val is not None:
                # print("Fixing",vstr,"at",str(thetavals[vstr]))
                theta_object.fix(val)
            else:
                # print("Freeing",vstr)
                theta_object.unfix()

    return instance


@deprecated(version='6.7.2')
def group_data(data, groupby_column_name, use_mean=None):
    """
    Group data by scenario

    Parameters
    ----------
    data: DataFrame
        Data
    groupby_column_name: strings
        Name of data column which contains scenario numbers
    use_mean: list of column names or None, optional
        Name of data columns which should be reduced to a single value per
        scenario by taking the mean

    Returns
    ----------
    grouped_data: list of dictionaries
        Grouped data
    """
    if use_mean is None:
        use_mean_list = []
    else:
        use_mean_list = use_mean

    grouped_data = []
    for exp_num, group in data.groupby(data[groupby_column_name]):
        d = {}
        for col in group.columns:
            if col in use_mean_list:
                d[col] = group[col].mean()
            else:
                d[col] = list(group[col])
        grouped_data.append(d)

    return grouped_data


class _DeprecatedSecondStageCostExpr:
    """
    Class to pass objective expression into the Pyomo model
    """

    def __init__(self, ssc_function, data):
        self._ssc_function = ssc_function
        self._data = data

    def __call__(self, model):
        return self._ssc_function(model, self._data)


class _DeprecatedEstimator:
    """
    Parameter estimation class

    Parameters
    ----------
    model_function: function
        Function that generates an instance of the Pyomo model using 'data'
        as the input argument
    data: pd.DataFrame, list of dictionaries, list of dataframes, or list of json file names
        Data that is used to build an instance of the Pyomo model and build
        the objective function
    theta_names: list of strings
        List of Var names to estimate
    obj_function: function, optional
        Function used to formulate parameter estimation objective, generally
        sum of squared error between measurements and model variables.
        If no function is specified, the model is used
        "as is" and should be defined with a "FirstStageCost" and
        "SecondStageCost" expression that are used to build an objective.
    tee: bool, optional
        Indicates that ef solver output should be teed
    diagnostic_mode: bool, optional
        If True, print diagnostics from the solver
    solver_options: dict, optional
        Provides options to the solver (also the name of an attribute)
    """

    def __init__(
        self,
        model_function,
        data,
        theta_names,
        obj_function=None,
        tee=False,
        diagnostic_mode=False,
        solver_options=None,
    ):
        self.model_function = model_function

        assert isinstance(
            data, (list, pd.DataFrame)
        ), "Data must be a list or DataFrame"
        # convert dataframe into a list of dataframes, each row = one scenario
        if isinstance(data, pd.DataFrame):
            self.callback_data = [
                data.loc[i, :].to_frame().transpose() for i in data.index
            ]
        else:
            self.callback_data = data
        assert isinstance(
            self.callback_data[0], (dict, pd.DataFrame, str)
        ), "The scenarios in data must be a dictionary, DataFrame or filename"

        if len(theta_names) == 0:
            self.theta_names = ['parmest_dummy_var']
        else:
            self.theta_names = theta_names

        self.obj_function = obj_function
        self.tee = tee
        self.diagnostic_mode = diagnostic_mode
        self.solver_options = solver_options

        self._second_stage_cost_exp = "SecondStageCost"
        # boolean to indicate if model is initialized using a square solve
        self.model_initialized = False

    def _return_theta_names(self):
        """
        Return list of fitted model parameter names
        """
        # if fitted model parameter names differ from theta_names created when Estimator object is created
        if hasattr(self, 'theta_names_updated'):
            return self.theta_names_updated

        else:
            return (
                self.theta_names
            )  # default theta_names, created when Estimator object is created

    def _create_parmest_model(self, data):
        """
        Modify the Pyomo model for parameter estimation
        """
        model = self.model_function(data)

        if (len(self.theta_names) == 1) and (
            self.theta_names[0] == 'parmest_dummy_var'
        ):
            model.parmest_dummy_var = pyo.Var(initialize=1.0)

        # Add objective function (optional)
        if self.obj_function:
            for obj in model.component_objects(pyo.Objective):
                if obj.name in ["Total_Cost_Objective"]:
                    raise RuntimeError(
                        "Parmest will not override the existing model Objective named "
                        + obj.name
                    )
                obj.deactivate()

            for expr in model.component_data_objects(pyo.Expression):
                if expr.name in ["FirstStageCost", "SecondStageCost"]:
                    raise RuntimeError(
                        "Parmest will not override the existing model Expression named "
                        + expr.name
                    )
            model.FirstStageCost = pyo.Expression(expr=0)
            model.SecondStageCost = pyo.Expression(
                rule=_DeprecatedSecondStageCostExpr(self.obj_function, data)
            )

            def TotalCost_rule(model):
                return model.FirstStageCost + model.SecondStageCost

            model.Total_Cost_Objective = pyo.Objective(
                rule=TotalCost_rule, sense=pyo.minimize
            )

        # Convert theta Params to Vars, and unfix theta Vars
        model = utils.convert_params_to_vars(model, self.theta_names)

        # Update theta names list to use CUID string representation
        for i, theta in enumerate(self.theta_names):
            var_cuid = ComponentUID(theta)
            var_validate = var_cuid.find_component_on(model)
            if var_validate is None:
                logger.warning(
                    "theta_name[%s] (%s) was not found on the model", (i, theta)
                )
            else:
                try:
                    # If the component is not a variable,
                    # this will generate an exception (and the warning
                    # in the 'except')
                    var_validate.unfix()
                    self.theta_names[i] = repr(var_cuid)
                except:
                    logger.warning(theta + ' is not a variable')

        self.parmest_model = model

        return model

    def _instance_creation_callback(self, experiment_number=None, cb_data=None):
        # cb_data is a list of dictionaries, list of dataframes, OR list of json file names
        exp_data = cb_data[experiment_number]
        if isinstance(exp_data, (dict, pd.DataFrame)):
            pass
        elif isinstance(exp_data, str):
            try:
                with open(exp_data, 'r') as infile:
                    exp_data = json.load(infile)
            except:
                raise RuntimeError(f'Could not read {exp_data} as json')
        else:
            raise RuntimeError(f'Unexpected data format for cb_data={cb_data}')
        model = self._create_parmest_model(exp_data)

        return model

    def _Q_opt(
        self,
        ThetaVals=None,
        solver="ef_ipopt",
        return_values=[],
        bootlist=None,
        calc_cov=False,
        cov_n=None,
    ):
        """
        Set up all thetas as first stage Vars, return resulting theta
        values as well as the objective function value.

        """
        if solver == "k_aug":
            raise RuntimeError("k_aug no longer supported.")

        # (Bootstrap scenarios will use indirection through the bootlist)
        if bootlist is None:
            scenario_numbers = list(range(len(self.callback_data)))
            scen_names = ["Scenario{}".format(i) for i in scenario_numbers]
        else:
            scen_names = ["Scenario{}".format(i) for i in range(len(bootlist))]

        # tree_model.CallbackModule = None
        outer_cb_data = dict()
        outer_cb_data["callback"] = self._instance_creation_callback
        if ThetaVals is not None:
            outer_cb_data["ThetaVals"] = ThetaVals
        if bootlist is not None:
            outer_cb_data["BootList"] = bootlist
        outer_cb_data["cb_data"] = self.callback_data  # None is OK
        outer_cb_data["theta_names"] = self.theta_names

        options = {"solver": "ipopt"}
        scenario_creator_options = {"cb_data": outer_cb_data}
        if use_mpisppy:
            ef = sputils.create_EF(
                scen_names,
                _experiment_instance_creation_callback,
                EF_name="_Q_opt",
                suppress_warnings=True,
                scenario_creator_kwargs=scenario_creator_options,
            )
        else:
            ef = local_ef.create_EF(
                scen_names,
                _experiment_instance_creation_callback,
                EF_name="_Q_opt",
                suppress_warnings=True,
                scenario_creator_kwargs=scenario_creator_options,
            )
        self.ef_instance = ef

        # Solve the extensive form with ipopt
        if solver == "ef_ipopt":
            if not calc_cov:
                # Do not calculate the reduced hessian

                solver = SolverFactory('ipopt')
                if self.solver_options is not None:
                    for key in self.solver_options:
                        solver.options[key] = self.solver_options[key]

                solve_result = solver.solve(self.ef_instance, tee=self.tee)

            # The import error will be raised when we attempt to use
            # inv_reduced_hessian_barrier below.
            #
            # elif not asl_available:
            #    raise ImportError("parmest requires ASL to calculate the "
            #                      "covariance matrix with solver 'ipopt'")
            else:
                # parmest makes the fitted parameters stage 1 variables
                ind_vars = []
                for ndname, Var, solval in ef_nonants(ef):
                    ind_vars.append(Var)
                # calculate the reduced hessian
                solve_result, inv_red_hes = (
                    inverse_reduced_hessian.inv_reduced_hessian_barrier(
                        self.ef_instance,
                        independent_variables=ind_vars,
                        solver_options=self.solver_options,
                        tee=self.tee,
                    )
                )

            if self.diagnostic_mode:
                print(
                    '    Solver termination condition = ',
                    str(solve_result.solver.termination_condition),
                )

            # assume all first stage are thetas...
            thetavals = {}
            for ndname, Var, solval in ef_nonants(ef):
                # process the name
                # the scenarios are blocks, so strip the scenario name
                vname = Var.name[Var.name.find(".") + 1 :]
                thetavals[vname] = solval

            objval = pyo.value(ef.EF_Obj)

            if calc_cov:
                # Calculate the covariance matrix

                # Number of data points considered
                n = cov_n

                # Extract number of fitted parameters
                l = len(thetavals)

                # Assumption: Objective value is sum of squared errors
                sse = objval

                '''Calculate covariance assuming experimental observation errors are
                independent and follow a Gaussian
                distribution with constant variance.

                The formula used in parmest was verified against equations (7-5-15) and
                (7-5-16) in "Nonlinear Parameter Estimation", Y. Bard, 1974.

                This formula is also applicable if the objective is scaled by a constant;
                the constant cancels out. (was scaled by 1/n because it computes an
                expected value.)
                '''
                cov = 2 * sse / (n - l) * inv_red_hes
                cov = pd.DataFrame(
                    cov, index=thetavals.keys(), columns=thetavals.keys()
                )

            thetavals = pd.Series(thetavals)

            if len(return_values) > 0:
                var_values = []
                if len(scen_names) > 1:  # multiple scenarios
                    block_objects = self.ef_instance.component_objects(
                        Block, descend_into=False
                    )
                else:  # single scenario
                    block_objects = [self.ef_instance]
                for exp_i in block_objects:
                    vals = {}
                    for var in return_values:
                        exp_i_var = exp_i.find_component(str(var))
                        if (
                            exp_i_var is None
                        ):  # we might have a block such as _mpisppy_data
                            continue
                        # if value to return is ContinuousSet
                        if type(exp_i_var) == ContinuousSet:
                            temp = list(exp_i_var)
                        else:
                            temp = [pyo.value(_) for _ in exp_i_var.values()]
                        if len(temp) == 1:
                            vals[var] = temp[0]
                        else:
                            vals[var] = temp
                    if len(vals) > 0:
                        var_values.append(vals)
                var_values = pd.DataFrame(var_values)
                if calc_cov:
                    return objval, thetavals, var_values, cov
                else:
                    return objval, thetavals, var_values

            if calc_cov:
                return objval, thetavals, cov
            else:
                return objval, thetavals

        else:
            raise RuntimeError("Unknown solver in Q_Opt=" + solver)

    def _Q_at_theta(self, thetavals, initialize_parmest_model=False):
        """
        Return the objective function value with fixed theta values.

        Parameters
        ----------
        thetavals: dict
            A dictionary of theta values.

        initialize_parmest_model: boolean
            If True: Solve square problem instance, build extensive form of the model for
            parameter estimation, and set flag model_initialized to True

        Returns
        -------
        objectiveval: float
            The objective function value.
        thetavals: dict
            A dictionary of all values for theta that were input.
        solvertermination: Pyomo TerminationCondition
            Tries to return the "worst" solver status across the scenarios.
            pyo.TerminationCondition.optimal is the best and
            pyo.TerminationCondition.infeasible is the worst.
        """

        optimizer = pyo.SolverFactory('ipopt')

        if len(thetavals) > 0:
            dummy_cb = {
                "callback": self._instance_creation_callback,
                "ThetaVals": thetavals,
                "theta_names": self._return_theta_names(),
                "cb_data": self.callback_data,
            }
        else:
            dummy_cb = {
                "callback": self._instance_creation_callback,
                "theta_names": self._return_theta_names(),
                "cb_data": self.callback_data,
            }

        if self.diagnostic_mode:
            if len(thetavals) > 0:
                print('    Compute objective at theta = ', str(thetavals))
            else:
                print('    Compute objective at initial theta')

        # start block of code to deal with models with no constraints
        # (ipopt will crash or complain on such problems without special care)
        instance = _experiment_instance_creation_callback("FOO0", None, dummy_cb)
        try:  # deal with special problems so Ipopt will not crash
            first = next(instance.component_objects(pyo.Constraint, active=True))
            active_constraints = True
        except:
            active_constraints = False
        # end block of code to deal with models with no constraints

        WorstStatus = pyo.TerminationCondition.optimal
        totobj = 0
        scenario_numbers = list(range(len(self.callback_data)))
        if initialize_parmest_model:
            # create dictionary to store pyomo model instances (scenarios)
            scen_dict = dict()

        for snum in scenario_numbers:
            sname = "scenario_NODE" + str(snum)
            instance = _experiment_instance_creation_callback(sname, None, dummy_cb)

            if initialize_parmest_model:
                # list to store fitted parameter names that will be unfixed
                # after initialization
                theta_init_vals = []
                # use appropriate theta_names member
                theta_ref = self._return_theta_names()

                for i, theta in enumerate(theta_ref):
                    # Use parser in ComponentUID to locate the component
                    var_cuid = ComponentUID(theta)
                    var_validate = var_cuid.find_component_on(instance)
                    if var_validate is None:
                        logger.warning(
                            "theta_name %s was not found on the model", (theta)
                        )
                    else:
                        try:
                            if len(thetavals) == 0:
                                var_validate.fix()
                            else:
                                var_validate.fix(thetavals[theta])
                            theta_init_vals.append(var_validate)
                        except:
                            logger.warning(
                                'Unable to fix model parameter value for %s (not a Pyomo model Var)',
                                (theta),
                            )

            if active_constraints:
                if self.diagnostic_mode:
                    print('      Experiment = ', snum)
                    print('     First solve with special diagnostics wrapper')
                    status_obj, solved, iters, time, regu = (
                        utils.ipopt_solve_with_stats(
                            instance, optimizer, max_iter=500, max_cpu_time=120
                        )
                    )
                    print(
                        "   status_obj, solved, iters, time, regularization_stat = ",
                        str(status_obj),
                        str(solved),
                        str(iters),
                        str(time),
                        str(regu),
                    )

                results = optimizer.solve(instance)
                if self.diagnostic_mode:
                    print(
                        'standard solve solver termination condition=',
                        str(results.solver.termination_condition),
                    )

                if (
                    results.solver.termination_condition
                    != pyo.TerminationCondition.optimal
                ):
                    # DLW: Aug2018: not distinguishing "middlish" conditions
                    if WorstStatus != pyo.TerminationCondition.infeasible:
                        WorstStatus = results.solver.termination_condition
                    if initialize_parmest_model:
                        if self.diagnostic_mode:
                            print(
                                "Scenario {:d} infeasible with initialized parameter values".format(
                                    snum
                                )
                            )
                else:
                    if initialize_parmest_model:
                        if self.diagnostic_mode:
                            print(
                                "Scenario {:d} initialization successful with initial parameter values".format(
                                    snum
                                )
                            )
                if initialize_parmest_model:
                    # unfix parameters after initialization
                    for theta in theta_init_vals:
                        theta.unfix()
                    scen_dict[sname] = instance
            else:
                if initialize_parmest_model:
                    # unfix parameters after initialization
                    for theta in theta_init_vals:
                        theta.unfix()
                    scen_dict[sname] = instance

            objobject = getattr(instance, self._second_stage_cost_exp)
            objval = pyo.value(objobject)
            totobj += objval

        retval = totobj / len(scenario_numbers)  # -1??
        if initialize_parmest_model and not hasattr(self, 'ef_instance'):
            # create extensive form of the model using scenario dictionary
            if len(scen_dict) > 0:
                for scen in scen_dict.values():
                    scen._mpisppy_probability = 1 / len(scen_dict)

            if use_mpisppy:
                EF_instance = sputils._create_EF_from_scen_dict(
                    scen_dict,
                    EF_name="_Q_at_theta",
                    # suppress_warnings=True
                )
            else:
                EF_instance = local_ef._create_EF_from_scen_dict(
                    scen_dict, EF_name="_Q_at_theta", nonant_for_fixed_vars=True
                )

            self.ef_instance = EF_instance
            # set self.model_initialized flag to True to skip extensive form model
            # creation using theta_est()
            self.model_initialized = True

            # return initialized theta values
            if len(thetavals) == 0:
                # use appropriate theta_names member
                theta_ref = self._return_theta_names()
                for i, theta in enumerate(theta_ref):
                    thetavals[theta] = theta_init_vals[i]()

        return retval, thetavals, WorstStatus

    def _get_sample_list(self, samplesize, num_samples, replacement=True):
        samplelist = list()

        scenario_numbers = list(range(len(self.callback_data)))

        if num_samples is None:
            # This could get very large
            for i, l in enumerate(combinations(scenario_numbers, samplesize)):
                samplelist.append((i, np.sort(l)))
        else:
            for i in range(num_samples):
                attempts = 0
                unique_samples = 0  # check for duplicates in each sample
                duplicate = False  # check for duplicates between samples
                while (unique_samples <= len(self._return_theta_names())) and (
                    not duplicate
                ):
                    sample = np.random.choice(
                        scenario_numbers, samplesize, replace=replacement
                    )
                    sample = np.sort(sample).tolist()
                    unique_samples = len(np.unique(sample))
                    if sample in samplelist:
                        duplicate = True

                    attempts += 1
                    if attempts > num_samples:  # arbitrary timeout limit
                        raise RuntimeError(
                            "Internal error: timeout constructing "
                            "a sample, the dim of theta may be too "
                            "close to the samplesize"
                        )

                samplelist.append((i, sample))

        return samplelist

    def theta_est(
        self, solver="ef_ipopt", return_values=[], calc_cov=False, cov_n=None
    ):
        """
        Parameter estimation using all scenarios in the data

        Parameters
        ----------
        solver: string, optional
            Currently only "ef_ipopt" is supported. Default is "ef_ipopt".
        return_values: list, optional
            List of Variable names, used to return values from the model for data reconciliation
        calc_cov: boolean, optional
            If True, calculate and return the covariance matrix (only for "ef_ipopt" solver)
        cov_n: int, optional
            If calc_cov=True, then the user needs to supply the number of datapoints
            that are used in the objective function

        Returns
        -------
        objectiveval: float
            The objective function value
        thetavals: pd.Series
            Estimated values for theta
        variable values: pd.DataFrame
            Variable values for each variable name in return_values (only for solver='ef_ipopt')
        cov: pd.DataFrame
            Covariance matrix of the fitted parameters (only for solver='ef_ipopt')
        """
        assert isinstance(solver, str)
        assert isinstance(return_values, list)
        assert (calc_cov is NOTSET) or isinstance(calc_cov, bool)
        if calc_cov:
            assert isinstance(
                cov_n, int
            ), "The number of datapoints that are used in the objective function is required to calculate the covariance matrix"
            assert cov_n > len(
                self._return_theta_names()
            ), "The number of datapoints must be greater than the number of parameters to estimate"

        return self._Q_opt(
            solver=solver,
            return_values=return_values,
            bootlist=None,
            calc_cov=calc_cov,
            cov_n=cov_n,
        )

    def theta_est_bootstrap(
        self,
        bootstrap_samples,
        samplesize=None,
        replacement=True,
        seed=None,
        return_samples=False,
    ):
        """
        Parameter estimation using bootstrap resampling of the data

        Parameters
        ----------
        bootstrap_samples: int
            Number of bootstrap samples to draw from the data
        samplesize: int or None, optional
            Size of each bootstrap sample. If samplesize=None, samplesize will be
            set to the number of samples in the data
        replacement: bool, optional
            Sample with or without replacement
        seed: int or None, optional
            Random seed
        return_samples: bool, optional
            Return a list of sample numbers used in each bootstrap estimation

        Returns
        -------
        bootstrap_theta: pd.DataFrame
            Theta values for each sample and (if return_samples = True)
            the sample numbers used in each estimation
        """
        assert isinstance(bootstrap_samples, int)
        assert isinstance(samplesize, (type(None), int))
        assert isinstance(replacement, bool)
        assert isinstance(seed, (type(None), int))
        assert isinstance(return_samples, bool)

        if samplesize is None:
            samplesize = len(self.callback_data)

        if seed is not None:
            np.random.seed(seed)

        global_list = self._get_sample_list(samplesize, bootstrap_samples, replacement)

        task_mgr = utils.ParallelTaskManager(bootstrap_samples)
        local_list = task_mgr.global_to_local_data(global_list)

        bootstrap_theta = list()
        for idx, sample in local_list:
            objval, thetavals = self._Q_opt(bootlist=list(sample))
            thetavals['samples'] = sample
            bootstrap_theta.append(thetavals)

        global_bootstrap_theta = task_mgr.allgather_global_data(bootstrap_theta)
        bootstrap_theta = pd.DataFrame(global_bootstrap_theta)

        if not return_samples:
            del bootstrap_theta['samples']

        return bootstrap_theta

    def theta_est_leaveNout(
        self, lNo, lNo_samples=None, seed=None, return_samples=False
    ):
        """
        Parameter estimation where N data points are left out of each sample

        Parameters
        ----------
        lNo: int
            Number of data points to leave out for parameter estimation
        lNo_samples: int
            Number of leave-N-out samples. If lNo_samples=None, the maximum
            number of combinations will be used
        seed: int or None, optional
            Random seed
        return_samples: bool, optional
            Return a list of sample numbers that were left out

        Returns
        -------
        lNo_theta: pd.DataFrame
            Theta values for each sample and (if return_samples = True)
            the sample numbers left out of each estimation
        """
        assert isinstance(lNo, int)
        assert isinstance(lNo_samples, (type(None), int))
        assert isinstance(seed, (type(None), int))
        assert isinstance(return_samples, bool)

        samplesize = len(self.callback_data) - lNo

        if seed is not None:
            np.random.seed(seed)

        global_list = self._get_sample_list(samplesize, lNo_samples, replacement=False)

        task_mgr = utils.ParallelTaskManager(len(global_list))
        local_list = task_mgr.global_to_local_data(global_list)

        lNo_theta = list()
        for idx, sample in local_list:
            objval, thetavals = self._Q_opt(bootlist=list(sample))
            lNo_s = list(set(range(len(self.callback_data))) - set(sample))
            thetavals['lNo'] = np.sort(lNo_s)
            lNo_theta.append(thetavals)

        global_bootstrap_theta = task_mgr.allgather_global_data(lNo_theta)
        lNo_theta = pd.DataFrame(global_bootstrap_theta)

        if not return_samples:
            del lNo_theta['lNo']

        return lNo_theta

    def leaveNout_bootstrap_test(
        self, lNo, lNo_samples, bootstrap_samples, distribution, alphas, seed=None
    ):
        """
        Leave-N-out bootstrap test to compare theta values where N data points are
        left out to a bootstrap analysis using the remaining data,
        results indicate if theta is within a confidence region
        determined by the bootstrap analysis

        Parameters
        ----------
        lNo: int
            Number of data points to leave out for parameter estimation
        lNo_samples: int
            Leave-N-out sample size. If lNo_samples=None, the maximum number
            of combinations will be used
        bootstrap_samples: int:
            Bootstrap sample size
        distribution: string
            Statistical distribution used to define a confidence region,
            options = 'MVN' for multivariate_normal, 'KDE' for gaussian_kde,
            and 'Rect' for rectangular.
        alphas: list
            List of alpha values used to determine if theta values are inside
            or outside the region.
        seed: int or None, optional
            Random seed

        Returns
        ----------
        List of tuples with one entry per lNo_sample:

        * The first item in each tuple is the list of N samples that are left
          out.
        * The second item in each tuple is a DataFrame of theta estimated using
          the N samples.
        * The third item in each tuple is a DataFrame containing results from
          the bootstrap analysis using the remaining samples.

        For each DataFrame a column is added for each value of alpha which
        indicates if the theta estimate is in (True) or out (False) of the
        alpha region for a given distribution (based on the bootstrap results)
        """
        assert isinstance(lNo, int)
        assert isinstance(lNo_samples, (type(None), int))
        assert isinstance(bootstrap_samples, int)
        assert distribution in ['Rect', 'MVN', 'KDE']
        assert isinstance(alphas, list)
        assert isinstance(seed, (type(None), int))

        if seed is not None:
            np.random.seed(seed)

        data = self.callback_data.copy()

        global_list = self._get_sample_list(lNo, lNo_samples, replacement=False)

        results = []
        for idx, sample in global_list:
            # Reset callback_data to only include the sample
            self.callback_data = [data[i] for i in sample]

            obj, theta = self.theta_est()

            # Reset callback_data to include all scenarios except the sample
            self.callback_data = [data[i] for i in range(len(data)) if i not in sample]

            bootstrap_theta = self.theta_est_bootstrap(bootstrap_samples)

            training, test = self.confidence_region_test(
                bootstrap_theta,
                distribution=distribution,
                alphas=alphas,
                test_theta_values=theta,
            )

            results.append((sample, test, training))

        # Reset callback_data (back to full data set)
        self.callback_data = data

        return results

    def objective_at_theta(self, theta_values=None, initialize_parmest_model=False):
        """
        Objective value for each theta

        Parameters
        ----------
        theta_values: pd.DataFrame, columns=theta_names
            Values of theta used to compute the objective

        initialize_parmest_model: boolean
            If True: Solve square problem instance, build extensive form of the model for
            parameter estimation, and set flag model_initialized to True


        Returns
        -------
        obj_at_theta: pd.DataFrame
            Objective value for each theta (infeasible solutions are
            omitted).
        """
        if len(self.theta_names) == 1 and self.theta_names[0] == 'parmest_dummy_var':
            pass  # skip assertion if model has no fitted parameters
        else:
            # create a local instance of the pyomo model to access model variables and parameters
            model_temp = self._create_parmest_model(self.callback_data[0])
            model_theta_list = []  # list to store indexed and non-indexed parameters
            # iterate over original theta_names
            for theta_i in self.theta_names:
                var_cuid = ComponentUID(theta_i)
                var_validate = var_cuid.find_component_on(model_temp)
                # check if theta in theta_names are indexed
                try:
                    # get component UID of Set over which theta is defined
                    set_cuid = ComponentUID(var_validate.index_set())
                    # access and iterate over the Set to generate theta names as they appear
                    # in the pyomo model
                    set_validate = set_cuid.find_component_on(model_temp)
                    for s in set_validate:
                        self_theta_temp = repr(var_cuid) + "[" + repr(s) + "]"
                        # generate list of theta names
                        model_theta_list.append(self_theta_temp)
                # if theta is not indexed, copy theta name to list as-is
                except AttributeError:
                    self_theta_temp = repr(var_cuid)
                    model_theta_list.append(self_theta_temp)
                except:
                    raise
            # if self.theta_names is not the same as temp model_theta_list,
            # create self.theta_names_updated
            if set(self.theta_names) == set(model_theta_list) and len(
                self.theta_names
            ) == set(model_theta_list):
                pass
            else:
                self.theta_names_updated = model_theta_list

        if theta_values is None:
            all_thetas = {}  # dictionary to store fitted variables
            # use appropriate theta names member
            theta_names = self._return_theta_names()
        else:
            assert isinstance(theta_values, pd.DataFrame)
            # for parallel code we need to use lists and dicts in the loop
            theta_names = theta_values.columns
            # # check if theta_names are in model
            for theta in list(theta_names):
                theta_temp = theta.replace("'", "")  # cleaning quotes from theta_names

                assert theta_temp in [
                    t.replace("'", "") for t in model_theta_list
                ], "Theta name {} in 'theta_values' not in 'theta_names' {}".format(
                    theta_temp, model_theta_list
                )
            assert len(list(theta_names)) == len(model_theta_list)

            all_thetas = theta_values.to_dict('records')

        if all_thetas:
            task_mgr = utils.ParallelTaskManager(len(all_thetas))
            local_thetas = task_mgr.global_to_local_data(all_thetas)
        else:
            if initialize_parmest_model:
                task_mgr = utils.ParallelTaskManager(
                    1
                )  # initialization performed using just 1 set of theta values
        # walk over the mesh, return objective function
        all_obj = list()
        if len(all_thetas) > 0:
            for Theta in local_thetas:
                obj, thetvals, worststatus = self._Q_at_theta(
                    Theta, initialize_parmest_model=initialize_parmest_model
                )
                if worststatus != pyo.TerminationCondition.infeasible:
                    all_obj.append(list(Theta.values()) + [obj])
                # DLW, Aug2018: should we also store the worst solver status?
        else:
            obj, thetvals, worststatus = self._Q_at_theta(
                thetavals={}, initialize_parmest_model=initialize_parmest_model
            )
            if worststatus != pyo.TerminationCondition.infeasible:
                all_obj.append(list(thetvals.values()) + [obj])

        global_all_obj = task_mgr.allgather_global_data(all_obj)
        dfcols = list(theta_names) + ['obj']
        obj_at_theta = pd.DataFrame(data=global_all_obj, columns=dfcols)
        return obj_at_theta

    def likelihood_ratio_test(
        self, obj_at_theta, obj_value, alphas, return_thresholds=False
    ):
        r"""
        Likelihood ratio test to identify theta values within a confidence
        region using the :math:`\chi^2` distribution

        Parameters
        ----------
        obj_at_theta: pd.DataFrame, columns = theta_names + 'obj'
            Objective values for each theta value (returned by
            objective_at_theta)
        obj_value: int or float
            Objective value from parameter estimation using all data
        alphas: list
            List of alpha values to use in the chi2 test
        return_thresholds: bool, optional
            Return the threshold value for each alpha

        Returns
        -------
        LR: pd.DataFrame
            Objective values for each theta value along with True or False for
            each alpha
        thresholds: pd.Series
            If return_threshold = True, the thresholds are also returned.
        """
        assert isinstance(obj_at_theta, pd.DataFrame)
        assert isinstance(obj_value, (int, float))
        assert isinstance(alphas, list)
        assert isinstance(return_thresholds, bool)

        LR = obj_at_theta.copy()
        S = len(self.callback_data)
        thresholds = {}
        for a in alphas:
            chi2_val = scipy.stats.chi2.ppf(a, 2)
            thresholds[a] = obj_value * ((chi2_val / (S - 2)) + 1)
            LR[a] = LR['obj'] < thresholds[a]

        thresholds = pd.Series(thresholds)

        if return_thresholds:
            return LR, thresholds
        else:
            return LR

    def confidence_region_test(
        self, theta_values, distribution, alphas, test_theta_values=None
    ):
        """
        Confidence region test to determine if theta values are within a
        rectangular, multivariate normal, or Gaussian kernel density distribution
        for a range of alpha values

        Parameters
        ----------
        theta_values: pd.DataFrame, columns = theta_names
            Theta values used to generate a confidence region
            (generally returned by theta_est_bootstrap)
        distribution: string
            Statistical distribution used to define a confidence region,
            options = 'MVN' for multivariate_normal, 'KDE' for gaussian_kde,
            and 'Rect' for rectangular.
        alphas: list
            List of alpha values used to determine if theta values are inside
            or outside the region.
        test_theta_values: pd.Series or pd.DataFrame, keys/columns = theta_names, optional
            Additional theta values that are compared to the confidence region
            to determine if they are inside or outside.

        Returns
        training_results: pd.DataFrame
            Theta value used to generate the confidence region along with True
            (inside) or False (outside) for each alpha
        test_results: pd.DataFrame
            If test_theta_values is not None, returns test theta value along
            with True (inside) or False (outside) for each alpha
        """
        assert isinstance(theta_values, pd.DataFrame)
        assert distribution in ['Rect', 'MVN', 'KDE']
        assert isinstance(alphas, list)
        assert isinstance(
            test_theta_values, (type(None), dict, pd.Series, pd.DataFrame)
        )

        if isinstance(test_theta_values, (dict, pd.Series)):
            test_theta_values = pd.Series(test_theta_values).to_frame().transpose()

        training_results = theta_values.copy()

        if test_theta_values is not None:
            test_result = test_theta_values.copy()

        for a in alphas:
            if distribution == 'Rect':
                lb, ub = graphics.fit_rect_dist(theta_values, a)
                training_results[a] = (theta_values > lb).all(axis=1) & (
                    theta_values < ub
                ).all(axis=1)

                if test_theta_values is not None:
                    # use upper and lower bound from the training set
                    test_result[a] = (test_theta_values > lb).all(axis=1) & (
                        test_theta_values < ub
                    ).all(axis=1)

            elif distribution == 'MVN':
                dist = graphics.fit_mvn_dist(theta_values)
                Z = dist.pdf(theta_values)
                score = scipy.stats.scoreatpercentile(Z, (1 - a) * 100)
                training_results[a] = Z >= score

                if test_theta_values is not None:
                    # use score from the training set
                    Z = dist.pdf(test_theta_values)
                    test_result[a] = Z >= score

            elif distribution == 'KDE':
                dist = graphics.fit_kde_dist(theta_values)
                Z = dist.pdf(theta_values.transpose())
                score = scipy.stats.scoreatpercentile(Z, (1 - a) * 100)
                training_results[a] = Z >= score

                if test_theta_values is not None:
                    # use score from the training set
                    Z = dist.pdf(test_theta_values.transpose())
                    test_result[a] = Z >= score

        if test_theta_values is not None:
            return training_results, test_result
        else:
            return training_results
