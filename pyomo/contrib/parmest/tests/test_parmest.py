# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import sys
import os
import subprocess
from itertools import product
from pyomo.common.unittest import pytest
from parameterized import parameterized, parameterized_class
import pyomo.common.unittest as unittest
import pyomo.contrib.parmest.parmest as parmest
import pyomo.contrib.parmest.graphics as graphics
import pyomo.contrib.parmest as parmestbase
import pyomo.environ as pyo
import pyomo.dae as dae
import io
import logging

from pyomo.common.dependencies import numpy as np, pandas as pd, scipy, matplotlib
from pyomo.common.fileutils import this_file_dir
from pyomo.common.log import LoggingIntercept
from pyomo.common.tempfiles import TempfileManager
from pyomo.contrib.parmest.experiment import Experiment
from pyomo.contrib.pynumero.asl import AmplInterface

ipopt_available = pyo.SolverFactory("ipopt").available()
pynumero_ASL_available = AmplInterface.available()
testdir = this_file_dir()

# Set the global seed for random number generation in tests
_RANDOM_SEED_FOR_TESTING = 524


# Test class for the built-in "SSE" and "SSE_weighted" objective functions
# validated the results using the Rooney-Biegler paper example linked below
# https://doi.org/10.1002/aic.690470811
# The Rooney-Biegler paper example is the case when the measurement error is None
# we considered another case when the user supplies the value of the measurement error
@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' command is not available")

# we use parameterized_class to test the two objective functions
# over the two cases of the measurement error. Included a third objective function
# to test the error message when an incorrect objective function is supplied
@parameterized_class(
    ("measurement_std", "objective_function"),
    [
        (None, "SSE"),
        (None, "SSE_weighted"),
        (None, "incorrect_obj"),
        (0.1, "SSE"),
        (0.1, "SSE_weighted"),
        (0.1, "incorrect_obj"),
    ],
)
class TestParmestCovEst(unittest.TestCase):

    def setUp(self):
        from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
            RooneyBieglerExperiment,
        )

        self.data = pd.DataFrame(
            data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
            columns=["hour", "y"],
        )

        # Create an experiment list
        exp_list = []
        for i in range(self.data.shape[0]):
            exp_list.append(
                RooneyBieglerExperiment(self.data.loc[i, :], self.measurement_std)
            )

        self.exp_list = exp_list

        if self.objective_function == "incorrect_obj":
            with pytest.raises(
                ValueError,
                match=r"Invalid objective function: 'incorrect_obj'\. "
                r"Choose from: \['SSE', 'SSE_weighted'\]\.",
            ):
                self.pest = parmest.Estimator(
                    self.exp_list, obj_function=self.objective_function, tee=True
                )
        else:
            self.pest = parmest.Estimator(
                self.exp_list, obj_function=self.objective_function, tee=True
            )

    def check_rooney_biegler_parameters(
        self, obj_val, theta_vals, obj_function, measurement_error
    ):
        """
        Checks if the objective value and parameter estimates are equal to the
        expected values and agree with the results of the Rooney-Biegler paper

        Argument:
            obj_val: float or integer value of the objective function
            theta_vals: dictionary of the estimated parameters
            obj_function: string objective function supplied by the user,
                e.g., 'SSE'
            measurement_error: float or integer value of the measurement error
                standard deviation
        """
        if obj_function == "SSE":
            # SSE includes a 1/2: half the sum of squared residuals, 4.33171
            self.assertAlmostEqual(obj_val, 2.165856, places=2)
        elif obj_function == "SSE_weighted" and measurement_error is not None:
            self.assertAlmostEqual(obj_val, 216.58556, places=2)

        self.assertAlmostEqual(
            theta_vals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            theta_vals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

    def check_rooney_biegler_covariance(
        self, cov, cov_method, obj_function, measurement_error
    ):
        """
        Checks if the covariance matrix elements are equal to the expected
        values and agree with the results of the Rooney-Biegler paper

        Argument:
            cov: pd.DataFrame, covariance matrix of the estimated parameters
            cov_method: string ``method`` object specified by the user
                Options - 'finite_difference', 'reduced_hessian',
                        and 'automatic_differentiation_kaug'
            obj_function: string objective function supplied by the user,
                e.g., 'SSE'
            measurement_error: float or integer value of the measurement error
                standard deviation
        """

        # get indices in covariance matrix
        cov_cols = cov.columns.to_list()
        asymptote_index = [idx for idx, s in enumerate(cov_cols) if "asymptote" in s][0]
        rate_constant_index = [
            idx for idx, s in enumerate(cov_cols) if "rate_constant" in s
        ][0]

        if measurement_error is None and obj_function == "SSE":
            if (
                cov_method == "finite_difference"
                or cov_method == "automatic_differentiation_kaug"
            ):
                self.assertAlmostEqual(
                    cov.iloc[asymptote_index, asymptote_index], 6.229612, places=2
                )  # 6.22864 from paper
                self.assertAlmostEqual(
                    cov.iloc[asymptote_index, rate_constant_index], -0.432265, places=2
                )  # -0.4322 from paper
                self.assertAlmostEqual(
                    cov.iloc[rate_constant_index, asymptote_index], -0.432265, places=2
                )  # -0.4322 from paper
                self.assertAlmostEqual(
                    cov.iloc[rate_constant_index, rate_constant_index],
                    0.041242,
                    places=2,
                )  # 0.04124 from paper
            else:
                self.assertAlmostEqual(
                    cov.iloc[asymptote_index, asymptote_index], 6.155892, places=2
                )  # 6.22864 from paper
                self.assertAlmostEqual(
                    cov.iloc[asymptote_index, rate_constant_index], -0.425232, places=2
                )  # -0.4322 from paper
                self.assertAlmostEqual(
                    cov.iloc[rate_constant_index, asymptote_index], -0.425232, places=2
                )  # -0.4322 from paper
                self.assertAlmostEqual(
                    cov.iloc[rate_constant_index, rate_constant_index],
                    0.040571,
                    places=2,
                )  # 0.04124 from paper
        elif measurement_error is not None and obj_function in ("SSE", "SSE_weighted"):
            if (
                cov_method == "finite_difference"
                or cov_method == "automatic_differentiation_kaug"
            ):
                self.assertAlmostEqual(
                    cov.iloc[asymptote_index, asymptote_index], 0.009588, places=4
                )
                self.assertAlmostEqual(
                    cov.iloc[asymptote_index, rate_constant_index], -0.000665, places=4
                )
                self.assertAlmostEqual(
                    cov.iloc[rate_constant_index, asymptote_index], -0.000665, places=4
                )
                self.assertAlmostEqual(
                    cov.iloc[rate_constant_index, rate_constant_index],
                    0.000063,
                    places=4,
                )
            else:
                self.assertAlmostEqual(
                    cov.iloc[asymptote_index, asymptote_index], 0.009474, places=4
                )
                self.assertAlmostEqual(
                    cov.iloc[asymptote_index, rate_constant_index], -0.000654, places=4
                )
                self.assertAlmostEqual(
                    cov.iloc[rate_constant_index, asymptote_index], -0.000654, places=4
                )
                self.assertAlmostEqual(
                    cov.iloc[rate_constant_index, rate_constant_index],
                    0.000062,
                    places=4,
                )

    # test the covariance calculation of the three supported methods
    # added a 'unsupported_method' to test the error message when the method supplied
    # is not supported
    @parameterized.expand(
        [
            ("finite_difference"),
            ("automatic_differentiation_kaug"),
            ("reduced_hessian"),
            ("unsupported_method"),
        ]
    )
    def test_parmest_covariance(self, cov_method):
        """
        Estimates the parameters and covariance matrix and compares them
        with the results of the Rooney-Biegler paper

        Argument:
            cov_method: string ``method`` specified by the user
                Options - 'finite_difference', 'reduced_hessian',
                and 'automatic_differentiation_kaug'
        """
        valid_cov_methods = (
            "finite_difference",
            "automatic_differentiation_kaug",
            "reduced_hessian",
        )

        if self.measurement_std is None and self.objective_function == "SSE_weighted":
            with pytest.raises(
                ValueError,
                match='One or more values are missing from '
                '"measurement_error". All values of the measurement errors are '
                'required for the "SSE_weighted" objective.',
            ):
                # we expect this error when estimating the parameters
                obj_val, theta_vals = self.pest.theta_est()
        elif self.objective_function != "incorrect_obj":

            # estimate the parameters
            obj_val, theta_vals = self.pest.theta_est()

            # check the parameter estimation result
            self.check_rooney_biegler_parameters(
                obj_val,
                theta_vals,
                obj_function=self.objective_function,
                measurement_error=self.measurement_std,
            )

            # calculate the covariance matrix
            if cov_method in valid_cov_methods:
                cov = self.pest.cov_est(method=cov_method)

                # check the covariance calculation results
                self.check_rooney_biegler_covariance(
                    cov,
                    cov_method,
                    obj_function=self.objective_function,
                    measurement_error=self.measurement_std,
                )
            else:
                with pytest.raises(
                    ValueError,
                    match=r"Invalid method: 'unsupported_method'\. Choose from: "
                    r"\['finite_difference', "
                    r"'automatic_differentiation_kaug', "
                    r"'reduced_hessian'\]\.",
                ):
                    cov = self.pest.cov_est(method=cov_method)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' command is not available")
class TestRooneyBiegler(unittest.TestCase):
    def setUp(self):
        from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
            RooneyBieglerExperiment,
        )

        np.random.seed(_RANDOM_SEED_FOR_TESTING)  # Set seed for reproducibility

        # Note, the data used in this test has been corrected to use
        # data.loc[5,'hour'] = 7 (instead of 6)
        data = pd.DataFrame(
            data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
            columns=["hour", "y"],
        )

        # Sum of squared error function
        def SSE(model):
            expr = (model.experiment_outputs[model.y] - model.y) ** 2
            return expr

        # Create an experiment list
        exp_list = []
        for i in range(data.shape[0]):
            exp_list.append(RooneyBieglerExperiment(data.loc[i, :]))

        # Create an instance of the parmest estimator
        pest = parmest.Estimator(exp_list, obj_function=SSE)

        solver_options = {"tol": 1e-8}

        self.data = data
        self.pest = parmest.Estimator(
            exp_list, obj_function=SSE, solver_options=solver_options, tee=True
        )

    def test_custom_covariance_exception(self):
        """
        Tests the error raised when a user attempts to calculate
        the covariance matrix using a custom objective function
        """

        # estimate the parameters
        obj_val, theta_vals = self.pest.theta_est()

        # check the error raised when the user tries to calculate the
        # covariance matrix using the custom objective function
        with pytest.raises(
            ValueError,
            match=r"Invalid objective function for covariance calculation\. The "
            r"covariance matrix can only be calculated using the built-in "
            r"objective functions: \['SSE', 'SSE_weighted'\]\. Supply "
            r"the Estimator object one of these built-in objectives and "
            r"re-run the code\.",
        ):
            cov = self.pest.cov_est()

    def test_k_aug_solver_exception(self):
        """
        Tests the error message raised when a user passes
        the solver option as "k_aug"
        """

        # estimate the parameters
        with pytest.raises(RuntimeError, match=r"k_aug no longer supported."):
            obj_val, theta_vals = self.pest.theta_est(solver="k_aug")

    def test_unknown_solver_exception(self):
        """
        Tests the error message raised when a user passes an
        unsupported solver option
        """

        # estimate the parameters
        with pytest.raises(RuntimeError, match=r"Unknown solver in Q_Opt=random"):
            obj_val, theta_vals = self.pest.theta_est(solver="random")

    def test_exp_outputs_exception(self):
        """
        Tests the exception raised by parmest when the "experiment_outputs"
        attribute is not defined in the model
        """
        from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
            RooneyBieglerExperiment,
        )

        # create an instance of the RooneyBieglerExperiment class
        # without the "experiment_outputs" attribute
        class RooneyBieglerExperimentException(RooneyBieglerExperiment):
            def label_model(self):
                m = self.model

                # add the unknown parameters
                m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.unknown_parameters.update(
                    (k, pyo.ComponentUID(k)) for k in [m.asymptote, m.rate_constant]
                )

        # create an experiment list
        exp_list = []
        for i in range(self.data.shape[0]):
            exp_list.append(RooneyBieglerExperimentException(self.data.loc[i, :]))

        # check the exception raised by parmest due to not defining
        # the "experiment_outputs"
        with self.assertRaises(AttributeError) as context:
            parmest.Estimator(exp_list, obj_function="SSE", tee=True)

        self.assertIn("experiment_outputs", str(context.exception))

    def test_theta_est(self):
        objval, thetavals = self.pest.theta_est()

        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

    @unittest.skipIf(
        not graphics.imports_available, "parmest.graphics imports are unavailable"
    )
    def test_bootstrap(self):
        objval, thetavals = self.pest.theta_est()

        num_bootstraps = 10
        theta_est = self.pest.theta_est_bootstrap(
            num_bootstraps, return_samples=True, seed=_RANDOM_SEED_FOR_TESTING
        )

        num_samples = theta_est["samples"].apply(len)
        self.assertEqual(len(theta_est.index), 10)
        self.assertTrue(num_samples.equals(pd.Series([6] * 10)))

        del theta_est["samples"]

        # apply confidence region test
        CR = self.pest.confidence_region_test(theta_est, "MVN", [0.5, 0.75, 1.0])

        self.assertTrue(set(CR.columns) >= set([0.5, 0.75, 1.0]))
        self.assertEqual(CR[0.5].sum(), 5)
        self.assertEqual(CR[0.75].sum(), 7)
        self.assertEqual(CR[1.0].sum(), 10)  # all true

        graphics.pairwise_plot(theta_est, seed=_RANDOM_SEED_FOR_TESTING)
        graphics.pairwise_plot(theta_est, thetavals, seed=_RANDOM_SEED_FOR_TESTING)
        graphics.pairwise_plot(
            theta_est,
            thetavals,
            0.8,
            ["MVN", "KDE", "Rect"],
            seed=_RANDOM_SEED_FOR_TESTING,
        )

    @unittest.skipIf(
        not graphics.imports_available, "parmest.graphics imports are unavailable"
    )
    def test_likelihood_ratio(self):
        objval, thetavals = self.pest.theta_est()

        asym = np.arange(10, 30, 2)
        rate = np.arange(0, 1.5, 0.25)
        theta_vals = pd.DataFrame(
            list(product(asym, rate)), columns=['asymptote', 'rate_constant']
        )
        obj_at_theta = self.pest.objective_at_theta(theta_vals)

        LR = self.pest.likelihood_ratio_test(obj_at_theta, objval, [0.8, 0.9, 1.0])

        self.assertTrue(set(LR.columns) >= set([0.8, 0.9, 1.0]))
        self.assertEqual(LR[0.8].sum(), 6)
        self.assertEqual(LR[0.9].sum(), 10)
        self.assertEqual(LR[1.0].sum(), 60)  # all true

        graphics.pairwise_plot(LR, thetavals, 0.8)

    def test_leaveNout(self):
        lNo_theta = self.pest.theta_est_leaveNout(1)
        self.assertTrue(lNo_theta.shape == (6, 2))

        results = self.pest.leaveNout_bootstrap_test(
            1, None, 3, "Rect", [0.5, 1.0], seed=_RANDOM_SEED_FOR_TESTING
        )
        self.assertEqual(len(results), 6)  # 6 lNo samples
        i = 1
        samples = results[i][0]  # list of N samples that are left out
        lno_theta = results[i][1]
        bootstrap_theta = results[i][2]
        self.assertTrue(samples == [1])  # sample 1 was left out
        self.assertEqual(lno_theta.shape[0], 1)  # lno estimate for sample 1
        self.assertTrue(set(lno_theta.columns) >= set([0.5, 1.0]))
        self.assertEqual(lno_theta[1.0].sum(), 1)  # all true
        self.assertEqual(bootstrap_theta.shape[0], 3)  # bootstrap for sample 1
        self.assertEqual(bootstrap_theta[1.0].sum(), 3)  # all true

    @pytest.mark.expensive
    def test_diagnostic_mode(self):
        self.pest.diagnostic_mode = True

        objval, thetavals = self.pest.theta_est()

        asym = np.arange(10, 30, 2)
        rate = np.arange(0, 1.5, 0.25)
        theta_vals = pd.DataFrame(
            list(product(asym, rate)), columns=['asymptote', 'rate_constant']
        )

        obj_at_theta = self.pest.objective_at_theta(theta_vals)

        self.pest.diagnostic_mode = False

    @unittest.pytest.mark.mpi
    def test_parallel_parmest(self):
        """use mpiexec and mpi4py"""
        p = str(parmestbase.__path__)
        l = p.find("'")
        r = p.find("'", l + 1)
        parmestpath = p[l + 1 : r]
        rbpath = (
            parmestpath
            + os.sep
            + "examples"
            + os.sep
            + "rooney_biegler"
            + os.sep
            + "rooney_biegler.py"
        )
        rbpath = os.path.abspath(rbpath)  # paranoia strikes deep...
        rlist = ["mpiexec", "--allow-run-as-root", "-n", "2", sys.executable, rbpath]
        if sys.version_info >= (3, 5):
            ret = subprocess.run(rlist)
            retcode = ret.returncode
        else:
            retcode = subprocess.call(rlist)
        self.assertEqual(retcode, 0)

    def test_cov_scipy_least_squares_comparison(self):
        """
        Scipy results differ in the 3rd decimal place from the paper. It is possible
        the paper used an alternative finite difference approximation for the Jacobian.
        """

        def model(theta, t):
            """
            Model to be fitted y = model(theta, t)
            Arguments:
                theta: vector of fitted parameters
                t: independent variable [hours]

            Returns:
                y: model predictions [need to check paper for units]
            """
            asymptote = theta[0]
            rate_constant = theta[1]

            return asymptote * (1 - np.exp(-rate_constant * t))

        def residual(theta, t, y):
            """
            Calculate residuals
            Arguments:
                theta: vector of fitted parameters
                t: independent variable [hours]
                y: dependent variable [?]
            """
            return y - model(theta, t)

        # define data
        t = self.data["hour"].to_numpy()
        y = self.data["y"].to_numpy()

        # define initial guess
        theta_guess = np.array([15, 0.5])

        ## solve with optimize.least_squares
        sol = scipy.optimize.least_squares(
            residual, theta_guess, method="trf", args=(t, y), verbose=2
        )
        theta_hat = sol.x

        self.assertAlmostEqual(
            theta_hat[0], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(theta_hat[1], 0.5311, places=2)  # 0.5311 from the paper

        # calculate residuals
        r = residual(theta_hat, t, y)

        # calculate variance of the residuals
        # -2 because there are 2 fitted parameters
        sigre = np.matmul(r.T, r / (len(y) - 2))

        # approximate covariance
        # Need to divide by 2 because optimize.least_squares scaled the objective by 1/2
        cov = sigre * np.linalg.inv(np.matmul(sol.jac.T, sol.jac))

        self.assertAlmostEqual(cov[0, 0], 6.22864, places=2)  # 6.22864 from paper
        self.assertAlmostEqual(cov[0, 1], -0.4322, places=2)  # -0.4322 from paper
        self.assertAlmostEqual(cov[1, 0], -0.4322, places=2)  # -0.4322 from paper
        self.assertAlmostEqual(cov[1, 1], 0.04124, places=2)  # 0.04124 from paper

    def test_cov_scipy_curve_fit_comparison(self):
        """
        Scipy results differ in the 3rd decimal place from the paper. It is possible
        the paper used an alternative finite difference approximation for the Jacobian.
        """

        ## solve with optimize.curve_fit
        def model(t, asymptote, rate_constant):
            return asymptote * (1 - np.exp(-rate_constant * t))

        # define data
        t = self.data["hour"].to_numpy()
        y = self.data["y"].to_numpy()

        # define initial guess
        theta_guess = np.array([15, 0.5])

        theta_hat, cov = scipy.optimize.curve_fit(model, t, y, p0=theta_guess)

        self.assertAlmostEqual(
            theta_hat[0], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(theta_hat[1], 0.5311, places=2)  # 0.5311 from the paper

        self.assertAlmostEqual(cov[0, 0], 6.22864, places=2)  # 6.22864 from paper
        self.assertAlmostEqual(cov[0, 1], -0.4322, places=2)  # -0.4322 from paper
        self.assertAlmostEqual(cov[1, 0], -0.4322, places=2)  # -0.4322 from paper
        self.assertAlmostEqual(cov[1, 1], 0.04124, places=2)  # 0.04124 from paper


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' command is not available")
class TestModelVariants(unittest.TestCase):

    def setUp(self):
        from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
            RooneyBieglerExperiment,
        )

        np.random.seed(_RANDOM_SEED_FOR_TESTING)  # Set seed for reproducibility
        self.data = pd.DataFrame(
            data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
            columns=["hour", "y"],
        )

        # Updated models to use Vars for experiment output, and Constraints
        def rooney_biegler_params(data):
            model = pyo.ConcreteModel()

            model.asymptote = pyo.Param(initialize=15, mutable=True)
            model.rate_constant = pyo.Param(initialize=0.5, mutable=True)

            # Add the experiment inputs
            model.h = pyo.Var(initialize=data["hour"].iloc[0], bounds=(0, 10))

            # Fix the experiment inputs
            model.h.fix()

            # Add experiment outputs
            model.y = pyo.Var(initialize=data['y'].iloc[0], within=pyo.PositiveReals)

            # Define the model equations
            def response_rule(m):
                return m.y == m.asymptote * (1 - pyo.exp(-m.rate_constant * m.h))

            model.response_con = pyo.Constraint(rule=response_rule)

            return model

        class RooneyBieglerExperimentParams(RooneyBieglerExperiment):

            def create_model(self):
                data_df = self.data.to_frame().transpose()
                self.model = rooney_biegler_params(data_df)

            def label_model(self):

                m = self.model

                m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.experiment_outputs.update([(m.y, self.data["y"])])

                m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.unknown_parameters.update(
                    (k, pyo.ComponentUID(k)) for k in [m.asymptote, m.rate_constant]
                )
                m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.measurement_error.update([(m.y, None)])

        rooney_biegler_params_exp_list = []
        for i in range(self.data.shape[0]):
            rooney_biegler_params_exp_list.append(
                RooneyBieglerExperimentParams(self.data.loc[i, :])
            )

        def rooney_biegler_indexed_params(data):
            model = pyo.ConcreteModel()

            # Define the indexed parameters
            model.param_names = pyo.Set(initialize=["asymptote", "rate_constant"])
            model.theta = pyo.Param(
                model.param_names,
                initialize={"asymptote": 15, "rate_constant": 0.5},
                mutable=True,
            )
            # Add the experiment inputs
            model.h = pyo.Var(initialize=data["hour"].iloc[0], bounds=(0, 10))

            # Fix the experiment inputs
            model.h.fix()

            # Add experiment outputs
            model.y = pyo.Var(initialize=data['y'].iloc[0], within=pyo.PositiveReals)

            # Define the model equations
            def response_rule(m):
                return m.y == m.theta["asymptote"] * (
                    1 - pyo.exp(-m.theta["rate_constant"] * m.h)
                )

            # Add the model equations to the model
            model.response_con = pyo.Constraint(rule=response_rule)
            return model

        class RooneyBieglerExperimentIndexedParams(RooneyBieglerExperiment):

            def create_model(self):
                data_df = self.data.to_frame().transpose()
                self.model = rooney_biegler_indexed_params(data_df)

            def label_model(self):

                m = self.model

                m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.experiment_outputs.update([(m.y, self.data["y"])])

                m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.unknown_parameters.update((k, pyo.ComponentUID(k)) for k in [m.theta])

                m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.measurement_error.update([(m.y, None)])

        rooney_biegler_indexed_params_exp_list = []
        for i in range(self.data.shape[0]):
            rooney_biegler_indexed_params_exp_list.append(
                RooneyBieglerExperimentIndexedParams(self.data.loc[i, :])
            )

        def rooney_biegler_vars(data):
            model = pyo.ConcreteModel()

            # Bounds, as in the rooney_biegler example, are needed for multistart
            model.asymptote = pyo.Var(initialize=15, bounds=(0.1, 100))
            model.rate_constant = pyo.Var(initialize=0.5, bounds=(0, 10))
            model.asymptote.fixed = True  # parmest will unfix theta variables
            model.rate_constant.fixed = True

            # Add the experiment inputs
            model.h = pyo.Var(initialize=data["hour"].iloc[0], bounds=(0, 10))

            # Fix the experiment inputs
            model.h.fix()

            # Add experiment outputs
            model.y = pyo.Var(initialize=data['y'].iloc[0], within=pyo.PositiveReals)

            # Define the model equations
            def response_rule(m):
                return m.y == m.asymptote * (1 - pyo.exp(-m.rate_constant * m.h))

            model.response_con = pyo.Constraint(rule=response_rule)

            return model

        class RooneyBieglerExperimentVars(RooneyBieglerExperiment):

            def create_model(self):
                data_df = self.data.to_frame().transpose()
                self.model = rooney_biegler_vars(data_df)

            def label_model(self):

                m = self.model

                m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.experiment_outputs.update([(m.y, self.data["y"])])

                m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.unknown_parameters.update(
                    (k, pyo.ComponentUID(k)) for k in [m.asymptote, m.rate_constant]
                )
                m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.measurement_error.update([(m.y, None)])

        rooney_biegler_vars_exp_list = []
        for i in range(self.data.shape[0]):
            rooney_biegler_vars_exp_list.append(
                RooneyBieglerExperimentVars(self.data.loc[i, :])
            )

        def rooney_biegler_indexed_vars(data):
            model = pyo.ConcreteModel()

            model.var_names = pyo.Set(initialize=["asymptote", "rate_constant"])
            model.theta = pyo.Var(
                model.var_names,
                initialize={"asymptote": 15, "rate_constant": 0.5},
                bounds={"asymptote": (0.1, 100), "rate_constant": (0, 10)},
            )
            model.theta["asymptote"].fixed = (
                True  # parmest will unfix theta variables, even when they are indexed
            )
            model.theta["rate_constant"].fixed = True

            # Add the experiment inputs
            model.h = pyo.Var(initialize=data["hour"].iloc[0], bounds=(0, 10))

            # Fix the experiment inputs
            model.h.fix()

            # Add experiment outputs
            model.y = pyo.Var(initialize=data['y'].iloc[0], within=pyo.PositiveReals)

            # Define the model equations
            def response_rule(m):
                return m.y == m.theta["asymptote"] * (
                    1 - pyo.exp(-m.theta["rate_constant"] * m.h)
                )

            model.response_con = pyo.Constraint(rule=response_rule)

            return model

        class RooneyBieglerExperimentIndexedVars(RooneyBieglerExperiment):

            def create_model(self):
                data_df = self.data.to_frame().transpose()
                self.model = rooney_biegler_indexed_vars(data_df)

            def label_model(self):

                m = self.model

                m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.experiment_outputs.update([(m.y, self.data["y"])])

                m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.unknown_parameters.update((k, pyo.ComponentUID(k)) for k in [m.theta])

                m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.measurement_error.update([(m.y, None)])

        rooney_biegler_indexed_vars_exp_list = []
        for i in range(self.data.shape[0]):
            rooney_biegler_indexed_vars_exp_list.append(
                RooneyBieglerExperimentIndexedVars(self.data.loc[i, :])
            )

        self.objective_function = 'SSE'

        theta_vals = pd.DataFrame([20, 1], index=["asymptote", "rate_constant"]).T
        theta_vals_index = pd.DataFrame(
            [20, 1], index=["theta['asymptote']", "theta['rate_constant']"]
        ).T

        self.input = {
            "param": {
                "exp_list": rooney_biegler_params_exp_list,
                "theta_names": ["asymptote", "rate_constant"],
                "theta_vals": theta_vals,
            },
            "param_index": {
                "exp_list": rooney_biegler_indexed_params_exp_list,
                "theta_names": ["theta"],
                "theta_vals": theta_vals_index,
            },
            "vars": {
                "exp_list": rooney_biegler_vars_exp_list,
                "theta_names": ["asymptote", "rate_constant"],
                "theta_vals": theta_vals,
            },
            "vars_index": {
                "exp_list": rooney_biegler_indexed_vars_exp_list,
                "theta_names": ["theta"],
                "theta_vals": theta_vals_index,
            },
            "vars_quoted_index": {
                "exp_list": rooney_biegler_indexed_vars_exp_list,
                "theta_names": ["theta['asymptote']", "theta['rate_constant']"],
                "theta_vals": theta_vals_index,
            },
            "vars_str_index": {
                "exp_list": rooney_biegler_indexed_vars_exp_list,
                "theta_names": ["theta[asymptote]", "theta[rate_constant]"],
                "theta_vals": theta_vals_index,
            },
        }

    @unittest.skipIf(not pynumero_ASL_available, "pynumero_ASL is not available")
    def check_rooney_biegler_results(self, objval, cov):

        # get indices in covariance matrix
        cov_cols = cov.columns.to_list()
        asymptote_index = [idx for idx, s in enumerate(cov_cols) if "asymptote" in s][0]
        rate_constant_index = [
            idx for idx, s in enumerate(cov_cols) if "rate_constant" in s
        ][0]

        # SSE includes a 1/2: half the sum of squared residuals, 4.3317112
        self.assertAlmostEqual(objval, 2.1658556, places=2)
        self.assertAlmostEqual(
            cov.iloc[asymptote_index, asymptote_index], 6.155892, places=2
        )  # 6.22864 from paper
        self.assertAlmostEqual(
            cov.iloc[asymptote_index, rate_constant_index], -0.425232, places=2
        )  # -0.4322 from paper
        self.assertAlmostEqual(
            cov.iloc[rate_constant_index, asymptote_index], -0.425232, places=2
        )  # -0.4322 from paper
        self.assertAlmostEqual(
            cov.iloc[rate_constant_index, rate_constant_index], 0.040571, places=2
        )  # 0.04124 from paper

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_parmest_basics(self):

        for model_type, parmest_input in self.input.items():
            pest = parmest.Estimator(
                parmest_input["exp_list"], obj_function=self.objective_function
            )
            # estimate the parameters and covariance matrix
            objval, thetavals = pest.theta_est()
            # For covariance, using reduced_hessian method since finite difference
            # and automatic differentiation may differ from paper results in the
            # 3rd decimal place, likely due to differences in finite difference
            # approximation of the Jacobian
            cov = pest.cov_est(method="reduced_hessian")
            self.check_rooney_biegler_results(objval, cov)

            obj_at_theta = pest.objective_at_theta(parmest_input["theta_vals"])
            # SSE includes a 1/2: half of 16.531953
            self.assertAlmostEqual(obj_at_theta["obj"][0], 8.2659765, places=2)

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_parmest_basics_with_initialize_parmest_model_option(self):

        for model_type, parmest_input in self.input.items():
            pest = parmest.Estimator(
                parmest_input["exp_list"], obj_function=self.objective_function
            )

            objval, thetavals = pest.theta_est()
            cov = pest.cov_est(method="reduced_hessian")
            self.check_rooney_biegler_results(objval, cov)

            obj_at_theta = pest.objective_at_theta(
                parmest_input["theta_vals"], initialize_parmest_model=True
            )

            # SSE includes a 1/2: half of 16.531953
            self.assertAlmostEqual(obj_at_theta["obj"][0], 8.2659765, places=2)

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_parmest_basics_with_square_problem_solve(self):

        for model_type, parmest_input in self.input.items():
            pest = parmest.Estimator(
                parmest_input["exp_list"], obj_function=self.objective_function
            )

            obj_at_theta = pest.objective_at_theta(
                parmest_input["theta_vals"], initialize_parmest_model=True
            )

            objval, thetavals = pest.theta_est()
            cov = pest.cov_est(method="reduced_hessian")
            self.check_rooney_biegler_results(objval, cov)

            # SSE includes a 1/2: half of 16.531953
            self.assertAlmostEqual(obj_at_theta["obj"][0], 8.2659765, places=2)

    def test_theta_est_multistart(self):
        for model_type, parmest_input in self.input.items():
            pest = parmest.Estimator(
                parmest_input["exp_list"], obj_function=self.objective_function
            )

            # Params have no bounds, which multistart needs
            if model_type.startswith("param"):
                with self.assertRaisesRegex(
                    ValueError,
                    r"The lower and upper bounds for the theta values must be "
                    r"defined\.",
                ):
                    pest.theta_est_multistart(n_starts=2, seed=0)
                continue

            # Starts keyed by this variant's theta names (plain, quoted or
            # unquoted indices), or by theta_vals for the indexed variant
            theta_names = parmest_input["theta_names"]
            if len(theta_names) == 2:
                starts = {theta_names[0]: [20.0, 10.0], theta_names[1]: [1.0, 0.2]}
            else:
                starts = parmest_input["theta_vals"]

            multistart_result, best_theta, best_obj = pest.theta_est_multistart(
                user_supplied_vals=starts
            )
            objval, thetavals = pest.theta_est()

            # Results use the same theta names as theta_est
            self.assertEqual(list(best_theta), list(thetavals))
            self.assertAlmostEqual(best_obj, objval, places=6)
            for name in thetavals:
                self.assertAlmostEqual(best_theta[name], thetavals[name], places=4)

    def test_multistart_starts_initialize_ef_model(self):
        pest = parmest.Estimator(
            self.input["vars_index"]["exp_list"], obj_function=self.objective_function
        )
        # Quoted names, in a different order from the model
        starts = {"theta['rate_constant']": 0.4, "theta['asymptote']": 21.0}
        theta_starts = pest._generate_initial_theta(user_supplied_vals=starts)
        self.assertEqual(
            list(theta_starts.columns), ["theta[asymptote]", "theta[rate_constant]"]
        )

        # theta_est_multistart passes each row as theta_vals
        model = pest._create_scenario_blocks(theta_vals=theta_starts.loc[0].to_dict())
        self.assertEqual(pyo.value(model.parmest_theta["theta[asymptote]"]), 21.0)
        child = model.exp_scenarios[0]
        self.assertEqual(pyo.value(child.theta["asymptote"]), 21.0)
        self.assertEqual(pyo.value(child.theta["rate_constant"]), 0.4)

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_parmest_basics_with_square_problem_solve_no_theta_vals(self):

        for model_type, parmest_input in self.input.items():

            pest = parmest.Estimator(
                parmest_input["exp_list"], obj_function=self.objective_function
            )

            obj_at_theta = pest.objective_at_theta(initialize_parmest_model=True)

            objval, thetavals = pest.theta_est()
            cov = pest.cov_est(method="reduced_hessian")
            self.check_rooney_biegler_results(objval, cov)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
class TestReactorDesign(unittest.TestCase):
    def setUp(self):
        from pyomo.contrib.parmest.examples.reactor_design.reactor_design import (
            ReactorDesignExperiment,
        )

        # Data from the design
        data = pd.DataFrame(
            data=[
                [1.05, 10000, 3458.4, 1060.8, 1683.9, 1898.5],
                [1.10, 10000, 3535.1, 1064.8, 1613.3, 1893.4],
                [1.15, 10000, 3609.1, 1067.8, 1547.5, 1887.8],
                [1.20, 10000, 3680.7, 1070.0, 1486.1, 1881.6],
                [1.25, 10000, 3750.0, 1071.4, 1428.6, 1875.0],
                [1.30, 10000, 3817.1, 1072.2, 1374.6, 1868.0],
                [1.35, 10000, 3882.2, 1072.4, 1324.0, 1860.7],
                [1.40, 10000, 3945.4, 1072.1, 1276.3, 1853.1],
                [1.45, 10000, 4006.7, 1071.3, 1231.4, 1845.3],
                [1.50, 10000, 4066.4, 1070.1, 1189.0, 1837.3],
                [1.55, 10000, 4124.4, 1068.5, 1148.9, 1829.1],
                [1.60, 10000, 4180.9, 1066.5, 1111.0, 1820.8],
                [1.65, 10000, 4235.9, 1064.3, 1075.0, 1812.4],
                [1.70, 10000, 4289.5, 1061.8, 1040.9, 1803.9],
                [1.75, 10000, 4341.8, 1059.0, 1008.5, 1795.3],
                [1.80, 10000, 4392.8, 1056.0, 977.7, 1786.7],
                [1.85, 10000, 4442.6, 1052.8, 948.4, 1778.1],
                [1.90, 10000, 4491.3, 1049.4, 920.5, 1769.4],
                [1.95, 10000, 4538.8, 1045.8, 893.9, 1760.8],
            ],
            columns=["sv", "caf", "ca", "cb", "cc", "cd"],
        )

        # Create an experiment list
        exp_list = []
        for i in range(data.shape[0]):
            exp_list.append(ReactorDesignExperiment(data, i))

        solver_options = {"max_iter": 6000}

        self.pest = parmest.Estimator(
            exp_list, obj_function="SSE", solver_options=solver_options
        )

    def test_theta_est(self):
        # used in data reconciliation
        objval, thetavals = self.pest.theta_est()

        self.assertAlmostEqual(thetavals["k1"], 5.0 / 6.0, places=4)
        self.assertAlmostEqual(thetavals["k2"], 5.0 / 3.0, places=4)
        self.assertAlmostEqual(thetavals["k3"], 1.0 / 6000.0, places=7)

    def test_return_values(self):
        objval, thetavals, data_rec = self.pest.theta_est(
            return_values=["ca", "cb", "cc", "cd", "caf"]
        )
        self.assertAlmostEqual(data_rec["cc"].loc[18], 893.84924, places=3)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
class TestReactorDesign_DAE(unittest.TestCase):
    # Based on a reactor example in `Chemical Reactor Analysis and Design Fundamentals`,
    # https://sites.engineering.ucsb.edu/~jbraw/chemreacfun/
    # https://sites.engineering.ucsb.edu/~jbraw/chemreacfun/fig-html/appendix/fig-A-10.html

    def setUp(self):
        def ABC_model(data):
            ca_meas = data["ca"]
            cb_meas = data["cb"]
            cc_meas = data["cc"]

            np.random.seed(_RANDOM_SEED_FOR_TESTING)  # Set seed for reproducibility

            if isinstance(data, pd.DataFrame):
                meas_t = data.index  # time index
            else:  # dictionary
                meas_t = list(ca_meas.keys())  # nested dictionary

            ca0 = 1.0
            cb0 = 0.0
            cc0 = 0.0

            m = pyo.ConcreteModel()

            m.k1 = pyo.Var(initialize=0.5, bounds=(1e-4, 10))
            m.k2 = pyo.Var(initialize=3.0, bounds=(1e-4, 10))

            m.time = dae.ContinuousSet(bounds=(0.0, 5.0), initialize=meas_t)

            # initialization and bounds
            m.ca = pyo.Var(m.time, initialize=ca0, bounds=(-1e-3, ca0 + 1e-3))
            m.cb = pyo.Var(m.time, initialize=cb0, bounds=(-1e-3, ca0 + 1e-3))
            m.cc = pyo.Var(m.time, initialize=cc0, bounds=(-1e-3, ca0 + 1e-3))

            m.dca = dae.DerivativeVar(m.ca, wrt=m.time)
            m.dcb = dae.DerivativeVar(m.cb, wrt=m.time)
            m.dcc = dae.DerivativeVar(m.cc, wrt=m.time)

            def _dcarate(m, t):
                if t == 0:
                    return pyo.Constraint.Skip
                else:
                    return m.dca[t] == -m.k1 * m.ca[t]

            m.dcarate = pyo.Constraint(m.time, rule=_dcarate)

            def _dcbrate(m, t):
                if t == 0:
                    return pyo.Constraint.Skip
                else:
                    return m.dcb[t] == m.k1 * m.ca[t] - m.k2 * m.cb[t]

            m.dcbrate = pyo.Constraint(m.time, rule=_dcbrate)

            def _dccrate(m, t):
                if t == 0:
                    return pyo.Constraint.Skip
                else:
                    return m.dcc[t] == m.k2 * m.cb[t]

            m.dccrate = pyo.Constraint(m.time, rule=_dccrate)

            def ComputeFirstStageCost_rule(m):
                return 0

            # Model objective component names adjusted to prevent reserved name error.
            m.FirstStage = pyo.Expression(rule=ComputeFirstStageCost_rule)

            # Includes the 1/2 of parmest's SSE, so test_covariance compares
            # the same optimization problem
            def ComputeSecondStageCost_rule(m):
                return (1 / 2) * sum(
                    (m.ca[t] - ca_meas[t]) ** 2
                    + (m.cb[t] - cb_meas[t]) ** 2
                    + (m.cc[t] - cc_meas[t]) ** 2
                    for t in meas_t
                )

            m.SecondStage = pyo.Expression(rule=ComputeSecondStageCost_rule)

            def total_cost_rule(model):
                return model.FirstStage + model.SecondStage

            m.Total_Cost = pyo.Objective(rule=total_cost_rule, sense=pyo.minimize)

            disc = pyo.TransformationFactory("dae.collocation")
            disc.apply_to(m, nfe=20, ncp=2)

            return m

        class ReactorDesignExperimentDAE(Experiment):

            def __init__(self, data):

                self.data = data
                self.model = None

            def create_model(self):
                self.model = ABC_model(self.data)

            def label_model(self):

                m = self.model

                if isinstance(self.data, pd.DataFrame):
                    meas_time_points = self.data.index
                else:
                    meas_time_points = list(self.data["ca"].keys())

                m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.experiment_outputs.update(
                    (m.ca[t], self.data["ca"][t]) for t in meas_time_points
                )
                m.experiment_outputs.update(
                    (m.cb[t], self.data["cb"][t]) for t in meas_time_points
                )
                m.experiment_outputs.update(
                    (m.cc[t], self.data["cc"][t]) for t in meas_time_points
                )

                m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.unknown_parameters.update(
                    (k, pyo.ComponentUID(k)) for k in [m.k1, m.k2]
                )
                m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.measurement_error.update((m.ca[t], None) for t in meas_time_points)
                m.measurement_error.update((m.cb[t], None) for t in meas_time_points)
                m.measurement_error.update((m.cc[t], None) for t in meas_time_points)

            def get_labeled_model(self):
                self.create_model()
                self.label_model()

                return self.model

        # This example tests data formatted in 3 ways
        # Each format holds 1 scenario
        # 1. dataframe with time index
        # 2. nested dictionary {ca: {t, val pairs}, ... }
        data = [
            [0.000, 0.957, -0.031, -0.015],
            [0.263, 0.557, 0.330, 0.044],
            [0.526, 0.342, 0.512, 0.156],
            [0.789, 0.224, 0.499, 0.310],
            [1.053, 0.123, 0.428, 0.454],
            [1.316, 0.079, 0.396, 0.556],
            [1.579, 0.035, 0.303, 0.651],
            [1.842, 0.029, 0.287, 0.658],
            [2.105, 0.025, 0.221, 0.750],
            [2.368, 0.017, 0.148, 0.854],
            [2.632, -0.002, 0.182, 0.845],
            [2.895, 0.009, 0.116, 0.893],
            [3.158, -0.023, 0.079, 0.942],
            [3.421, 0.006, 0.078, 0.899],
            [3.684, 0.016, 0.059, 0.942],
            [3.947, 0.014, 0.036, 0.991],
            [4.211, -0.009, 0.014, 0.988],
            [4.474, -0.030, 0.036, 0.941],
            [4.737, 0.004, 0.036, 0.971],
            [5.000, -0.024, 0.028, 0.985],
        ]
        data = pd.DataFrame(data, columns=["t", "ca", "cb", "cc"])
        data_df = data.set_index("t")
        data_dict = {
            "ca": {k: v for (k, v) in zip(data.t, data.ca)},
            "cb": {k: v for (k, v) in zip(data.t, data.cb)},
            "cc": {k: v for (k, v) in zip(data.t, data.cc)},
        }

        # Create an experiment list
        exp_list_df = [ReactorDesignExperimentDAE(data_df)]
        exp_list_dict = [ReactorDesignExperimentDAE(data_dict)]

        self.pest_df = parmest.Estimator(exp_list_df, obj_function="SSE")
        self.pest_dict = parmest.Estimator(exp_list_dict, obj_function="SSE")

        # Estimator object with multiple scenarios
        exp_list_df_multiple = [
            ReactorDesignExperimentDAE(data_df),
            ReactorDesignExperimentDAE(data_df),
        ]
        exp_list_dict_multiple = [
            ReactorDesignExperimentDAE(data_dict),
            ReactorDesignExperimentDAE(data_dict),
        ]

        self.pest_df_multiple = parmest.Estimator(
            exp_list_df_multiple, obj_function="SSE"
        )
        self.pest_dict_multiple = parmest.Estimator(
            exp_list_dict_multiple, obj_function="SSE"
        )

        # Create an instance of the model
        self.m_df = ABC_model(data_df)
        self.m_dict = ABC_model(data_dict)

        # create an instance of the ReactorDesignExperimentDAE class
        # without the "unknown_parameters" attribute
        class ReactorDesignExperimentException(ReactorDesignExperimentDAE):
            def label_model(self):

                m = self.model

                if isinstance(self.data, pd.DataFrame):
                    meas_time_points = self.data.index
                else:
                    meas_time_points = list(self.data["ca"].keys())

                m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
                m.experiment_outputs.update(
                    (m.ca[t], self.data["ca"][t]) for t in meas_time_points
                )
                m.experiment_outputs.update(
                    (m.cb[t], self.data["cb"][t]) for t in meas_time_points
                )
                m.experiment_outputs.update(
                    (m.cc[t], self.data["cc"][t]) for t in meas_time_points
                )

        # create an experiment list without the "unknown_parameters" attribute
        exp_list_df_no_params = [ReactorDesignExperimentException(data_df)]
        exp_list_dict_no_params = [ReactorDesignExperimentException(data_dict)]

        self.exp_list_df_no_params = exp_list_df_no_params
        self.exp_list_dict_no_params = exp_list_dict_no_params

    def test_unknown_parameters_exception(self):
        """
        Test the exception raised by parmest when the "unknown_parameters"
        attribute is not defined in the model
        """
        with self.assertRaises(AttributeError) as context:
            parmest.Estimator(self.exp_list_df_no_params, obj_function="SSE")

        self.assertIn("unknown_parameters", str(context.exception))

        with self.assertRaises(AttributeError) as context:
            parmest.Estimator(self.exp_list_dict_no_params, obj_function="SSE")

        self.assertIn("unknown_parameters", str(context.exception))

    def test_dataformats(self):
        obj1, theta1 = self.pest_df.theta_est()
        obj2, theta2 = self.pest_dict.theta_est()

        self.assertAlmostEqual(obj1, obj2, places=6)
        self.assertAlmostEqual(theta1["k1"], theta2["k1"], places=6)
        self.assertAlmostEqual(theta1["k2"], theta2["k2"], places=6)

    def test_return_continuous_set(self):
        """
        test if ContinuousSet elements are returned correctly from theta_est()
        """
        obj1, theta1, return_vals1 = self.pest_df.theta_est(return_values=["time"])
        obj2, theta2, return_vals2 = self.pest_dict.theta_est(return_values=["time"])
        self.assertAlmostEqual(return_vals1["time"].loc[0][18], 2.368, places=3)
        self.assertAlmostEqual(return_vals2["time"].loc[0][18], 2.368, places=3)

    def test_return_continuous_set_multiple_datasets(self):
        """
        test if ContinuousSet elements are returned correctly from theta_est()
        """
        obj1, theta1, return_vals1 = self.pest_df_multiple.theta_est(
            return_values=["time"]
        )
        obj2, theta2, return_vals2 = self.pest_dict_multiple.theta_est(
            return_values=["time"]
        )
        self.assertAlmostEqual(return_vals1["time"].loc[1][18], 2.368, places=3)
        self.assertAlmostEqual(return_vals2["time"].loc[1][18], 2.368, places=3)

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_covariance(self):
        from pyomo.contrib.interior_point.inverse_reduced_hessian import (
            inv_reduced_hessian_barrier,
        )

        # Number of residuals.
        # In this example, there are 20 time points, 3 measured outputs (ca, cb,
        # cc), and 1 experiment = 60 residuals in the SSE
        n = 60

        # Compute covariance using parmest
        obj, theta = self.pest_df.theta_est()
        cov = self.pest_df.cov_est(method="reduced_hessian")

        # Compute covariance using interior_point
        vars_list = [self.m_df.k1, self.m_df.k2]
        solve_result, inv_red_hes = inv_reduced_hessian_barrier(
            self.m_df, independent_variables=vars_list, tee=True
        )
        l = len(vars_list)
        cov_interior_point = 2 * obj / (n - l) * inv_red_hes
        cov_interior_point = pd.DataFrame(
            cov_interior_point, ["k1", "k2"], ["k1", "k2"]
        )

        cov_diff = (cov - cov_interior_point).abs().sum().sum()

        self.assertTrue(cov.loc["k1", "k1"] > 0)
        self.assertTrue(cov.loc["k2", "k2"] > 0)
        self.assertAlmostEqual(cov_diff, 0, places=6)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' command is not available")
class TestSquareInitialization_RooneyBiegler(unittest.TestCase):
    def setUp(self):
        from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
            RooneyBieglerExperiment,
        )

        # Note, the data used in this test has been corrected to use
        # data.loc[5,'hour'] = 7 (instead of 6)
        data = pd.DataFrame(
            data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
            columns=["hour", "y"],
        )

        # Sum of squared error function
        def SSE(model):
            expr = (model.experiment_outputs[model.y] - model.y) ** 2

            return expr

        exp_list = []
        for i in range(data.shape[0]):
            exp_list.append(RooneyBieglerExperiment(data.loc[i, :]))

        solver_options = {"tol": 1e-8}

        self.data = data
        self.pest = parmest.Estimator(
            exp_list, obj_function=SSE, solver_options=solver_options, tee=True
        )

    def test_theta_est_with_square_initialization(self):
        obj_init = self.pest.objective_at_theta(initialize_parmest_model=True)
        objval, thetavals = self.pest.theta_est()

        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

    def test_theta_est_with_square_initialization_and_custom_init_theta(self):
        theta_vals_init = pd.DataFrame(
            data=[[19.0, 0.5]], columns=["asymptote", "rate_constant"]
        )
        obj_init = self.pest.objective_at_theta(
            theta_values=theta_vals_init, initialize_parmest_model=True
        )
        objval, thetavals = self.pest.theta_est()
        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

    def test_theta_est_with_square_initialization_diagnostic_mode_true(self):
        self.pest.diagnostic_mode = True
        obj_init = self.pest.objective_at_theta(initialize_parmest_model=True)
        objval, thetavals = self.pest.theta_est()

        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

        self.pest.diagnostic_mode = False


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest regularization: required dependencies are missing",
)
class TestRegularizationCore(unittest.TestCase):
    # These tests intentionally use a tiny linear model so each expected
    # regularization term can be computed analytically and reviewed quickly.
    class LinearExperiment(Experiment):
        def __init__(self, x, y, theta0_init=0.0, theta1_init=0.0):
            self.x = float(x)
            self.y = float(y)
            self.theta0_init = float(theta0_init)
            self.theta1_init = float(theta1_init)
            super().__init__(model=None)
            self.create_model()
            self.label_model()

        def create_model(self):
            m = pyo.ConcreteModel()
            m.theta0 = pyo.Var(initialize=self.theta0_init)
            m.theta1 = pyo.Var(initialize=self.theta1_init)
            m.x = pyo.Param(initialize=self.x, mutable=True)
            m.pred = pyo.Var(initialize=self.y)
            m.pred_link = pyo.Constraint(expr=m.pred == m.theta0 + m.theta1 * m.x)
            self.model = m

        def label_model(self):
            m = self.model
            m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
            m.experiment_outputs.update([(m.pred, self.y)])
            m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
            m.unknown_parameters.update(
                (k, pyo.ComponentUID(k)) for k in [m.theta0, m.theta1]
            )
            m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
            m.measurement_error.update([(m.pred, None)])

    class DummyExperiment(Experiment):
        def __init__(self):
            m = pyo.ConcreteModel()
            m.theta0 = pyo.Var(initialize=0.0)
            m.theta1 = pyo.Var(initialize=0.0)
            m.pred = pyo.Var(initialize=0.0)
            m.pred_link = pyo.Constraint(expr=m.pred == m.theta0 + m.theta1)
            m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
            m.experiment_outputs.update([(m.pred, 0.0)])
            m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
            m.unknown_parameters.update(
                (k, pyo.ComponentUID(k)) for k in [m.theta0, m.theta1]
            )
            m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
            m.measurement_error.update([(m.pred, None)])
            super().__init__(model=m)

    @staticmethod
    def _make_var_labeled_model(y_obs=5.0):
        # Var-based helper used for direct objective-expression checks.
        m = pyo.ConcreteModel()
        m.theta0 = pyo.Var(initialize=0.0)
        m.theta1 = pyo.Var(initialize=0.0)
        m.pred = pyo.Expression(expr=m.theta0 + 2.0 * m.theta1)
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.pred, float(y_obs))])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update(
            (k, pyo.ComponentUID(k)) for k in [m.theta0, m.theta1]
        )
        return m

    @staticmethod
    def _obj_at_theta(pest, theta0, theta1):
        # Evaluate objective for a single theta row to keep assertions explicit.
        theta = pd.DataFrame([[theta0, theta1]], columns=["theta0", "theta1"])
        return pest.objective_at_theta(theta_values=theta).iloc[0]["obj"]

    def test_l2_objective_value_matches_manual_quadratic(self):
        m = self._make_var_labeled_model(y_obs=5.0)
        m.theta0.set_value(4.0)
        m.theta1.set_value(-1.0)

        prior_fim = pd.DataFrame(
            [[2.0, 0.0], [0.0, 4.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )
        theta_ref = {"theta0": 1.0, "theta1": 2.0}
        weight = 3.0

        expr = parmest.L2_regularized_objective(
            m,
            prior_FIM=prior_fim,
            theta_ref=theta_ref,
            regularization_weight=weight,
            obj_function=parmest.SSE,
        )

        # SSE and the L2 penalty both include a 1/2
        sse_expected = 0.5 * 9.0
        l2_expected = 0.5 * 54.0
        expected = sse_expected + weight * l2_expected

        self.assertAlmostEqual(pyo.value(expr), expected)

    @unittest.skipUnless(ipopt_available, "Test requires ipopt")
    def test_l2_penalty_not_double_counted_across_scenarios(self):
        # Confirms regularization is applied once at the estimator level,
        # not once per scenario.
        exp_list = [self.LinearExperiment(1.0, 1.0), self.LinearExperiment(2.0, 2.0)]
        prior_fim = pd.DataFrame(
            [[0.0, 0.0], [0.0, 2.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )
        theta_ref = {"theta0": 0.0, "theta1": 0.0}

        pest = parmest.Estimator(
            exp_list,
            obj_function="SSE",
            regularization="L2",
            prior_FIM=prior_fim,
            theta_ref=theta_ref,
            regularization_weight=1.0,
        )

        # zero residuals, so the objective is the penalty 0.5 * 2.0 (with the
        # 1/2 of SSE); counting it once per scenario would give 2.0
        obj_val = self._obj_at_theta(pest, 0.0, 1.0)
        self.assertAlmostEqual(obj_val, 1.0)

    def test_regularization_requires_explicit_option_when_prior_supplied(self):
        # Guardrail: passing prior/FIM arguments without selecting a
        # regularization mode should fail fast.
        exp_list = [self.LinearExperiment(1.0, 1.0)]
        prior_fim = pd.DataFrame(
            [[1.0, 0.0], [0.0, 1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        with pytest.raises(
            ValueError, match="regularization must be set when supplying prior_FIM"
        ):
            parmest.Estimator(exp_list, obj_function="SSE", prior_FIM=prior_fim)

    def test_l2_regularization_requires_prior_fim(self):
        exp_list = [self.LinearExperiment(1.0, 1.0)]

        with pytest.raises(ValueError, match="prior_FIM must be provided"):
            parmest.Estimator(exp_list, obj_function="SSE", regularization="L2")

    def test_user_specified_unsupported_regularization_raises(self):
        exp_list = [self.LinearExperiment(1.0, 1.0)]

        with pytest.raises(TypeError, match="regularization must be None or one of"):
            parmest.Estimator(
                exp_list, obj_function="SSE", regularization=lambda m: m.theta0**2
            )

    @unittest.skipUnless(ipopt_available, "Test requires ipopt")
    def test_l2_lambda_zero_matches_unregularized_objective(self):
        exp_list = [self.LinearExperiment(1.0, 1.0), self.LinearExperiment(2.0, 2.0)]
        prior_fim = pd.DataFrame(
            [[2.0, 0.0], [0.0, 1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )
        theta_ref = {"theta0": 0.0, "theta1": 0.0}

        pest_base = parmest.Estimator(exp_list, obj_function="SSE")
        pest_l2_zero = parmest.Estimator(
            exp_list,
            obj_function="SSE",
            regularization="L2",
            prior_FIM=prior_fim,
            theta_ref=theta_ref,
            regularization_weight=0.0,
        )

        for theta0, theta1 in [(0.0, 0.0), (0.5, 1.5), (-1.0, 2.0)]:
            obj_base = self._obj_at_theta(pest_base, theta0, theta1)
            obj_l2_zero = self._obj_at_theta(pest_l2_zero, theta0, theta1)
            self.assertAlmostEqual(obj_l2_zero, obj_base)

    @unittest.skipUnless(ipopt_available, "Test requires ipopt")
    def test_prior_subset_penalizes_only_selected_parameter(self):
        # Prior indexed only by theta1 should leave theta0 unpenalized.
        exp_list = [self.LinearExperiment(1.0, 1.0)]
        prior_fim = pd.DataFrame([[4.0]], index=["theta1"], columns=["theta1"])

        pest_base = parmest.Estimator(exp_list, obj_function="SSE")
        pest_l2 = parmest.Estimator(
            exp_list,
            obj_function="SSE",
            regularization="L2",
            prior_FIM=prior_fim,
            theta_ref={"theta1": 0.0},
            regularization_weight=1.0,
        )

        obj_base_theta0 = self._obj_at_theta(pest_base, theta0=1.0, theta1=0.0)
        obj_l2_theta0 = self._obj_at_theta(pest_l2, theta0=1.0, theta1=0.0)
        self.assertAlmostEqual(obj_l2_theta0, obj_base_theta0)

        obj_base_theta1 = self._obj_at_theta(pest_base, theta0=0.0, theta1=1.0)
        obj_l2_theta1 = self._obj_at_theta(pest_l2, theta0=0.0, theta1=1.0)
        # the L2 penalty includes a 1/2, as SSE does
        expected_penalty = 0.5 * 4.0 * (1.0**2)
        self.assertAlmostEqual(obj_l2_theta1 - obj_base_theta1, expected_penalty)

    def test_negative_regularization_weight_raises(self):
        exp_list = [self.LinearExperiment(1.0, 1.0)]
        prior_fim = pd.DataFrame(
            [[1.0, 0.0], [0.0, 1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        with pytest.raises(
            ValueError, match="regularization_weight must be nonnegative"
        ):
            parmest.Estimator(
                exp_list,
                obj_function="SSE",
                regularization="L2",
                prior_FIM=prior_fim,
                regularization_weight=-1.0,
            )

    def test_non_dict_theta_ref_raises_type_error(self):
        exp_list = [self.LinearExperiment(1.0, 1.0)]
        prior_fim = pd.DataFrame(
            [[1.0, 0.0], [0.0, 1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        with pytest.raises(
            TypeError,
            match="theta_ref must be a dict mapping parameter names to reference values.",
        ):
            parmest.Estimator(
                exp_list,
                obj_function="SSE",
                regularization="L2",
                prior_FIM=prior_fim,
                theta_ref=pd.Series({"theta0": 0.0, "theta1": 0.0}),
                regularization_weight=1.0,
            )

    def test_missing_theta_ref_entries_raise_clear_error(self):
        exp_list = [self.LinearExperiment(1.0, 1.0)]
        prior_fim = pd.DataFrame(
            [[1.0, 0.0], [0.0, 1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        pest = parmest.Estimator(
            exp_list,
            obj_function="SSE",
            regularization="L2",
            prior_FIM=prior_fim,
            theta_ref={"theta0": 0.0},
            regularization_weight=1.0,
        )

        with pytest.raises(
            ValueError, match=r"theta_ref is missing values for parameter\(s\): theta1"
        ):
            _ = self._obj_at_theta(pest, theta0=0.0, theta1=0.0)

    def test_non_psd_prior_fim_rejected(self):
        exp_list = [self.LinearExperiment(1.0, 1.0)]
        non_psd = pd.DataFrame(
            [[1.0, 2.0], [2.0, -1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        with pytest.raises(ValueError, match="positive semi-definite"):
            parmest.Estimator(
                exp_list, obj_function="SSE", regularization="L2", prior_FIM=non_psd
            )

    def test_prior_fim_must_be_dataframe(self):
        with pytest.raises(TypeError, match="prior_FIM must be a pandas DataFrame."):
            parmest._validate_prior_FIM([[1.0, 0.0], [0.0, 1.0]])

    def test_prior_fim_row_and_column_labels_must_match(self):
        prior_fim = pd.DataFrame(
            [[1.0, 0.0], [0.0, 1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta2"],
        )

        with pytest.raises(
            ValueError,
            match="prior_FIM row and column labels must match the same parameter names.",
        ):
            parmest._validate_prior_FIM(prior_fim)

    def test_prior_fim_entries_must_be_numeric(self):
        prior_fim = pd.DataFrame(
            [["a", 0.0], [0.0, "b"]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        with pytest.raises(TypeError, match="prior_FIM entries must be numeric."):
            parmest._validate_prior_FIM(prior_fim)

    def test_prior_fim_entries_must_be_finite(self):
        prior_fim = pd.DataFrame(
            [[1.0, np.nan], [np.nan, 1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        with pytest.raises(ValueError, match="prior_FIM entries must be finite."):
            parmest._validate_prior_FIM(prior_fim)

    def test_prior_fim_must_be_symmetric(self):
        prior_fim = pd.DataFrame(
            [[1.0, 2.0], [0.0, 1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        with pytest.raises(ValueError, match="prior_FIM must be symmetric."):
            parmest._validate_prior_FIM(prior_fim)

    def test_prior_fim_can_skip_psd_check(self):
        prior_fim = pd.DataFrame(
            [[1.0, 2.0], [2.0, -1.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        parmest._validate_prior_FIM(prior_fim, require_psd=False)

    def test_l2_penalty_with_missing_theta_ref_uses_model_reference(self):
        m = self._make_var_labeled_model(y_obs=5.0)
        m.theta0.set_value(4.0)
        m.theta1.set_value(-1.0)

        prior_fim = pd.DataFrame(
            [[2.0, 0.0], [0.0, 4.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )

        with self.assertLogs(parmest.logger.name, level="INFO") as logs:
            penalty = parmest._calculate_L2_penalty(
                m, prior_FIM=prior_fim, theta_ref=None
            )

        self.assertAlmostEqual(pyo.value(penalty), 0.0)
        self.assertTrue(
            any(
                "theta_ref is None. Using initialized parameter values as reference."
                in msg
                for msg in logs.output
            )
        )

    def test_l2_penalty_returns_zero_when_prior_has_no_matching_parameters(self):
        m = self._make_var_labeled_model(y_obs=5.0)
        prior_fim = pd.DataFrame([[1.0]], index=["alpha"], columns=["alpha"])

        with self.assertLogs(parmest.logger.name, level="WARNING") as logs:
            penalty = parmest._calculate_L2_penalty(
                m, prior_FIM=prior_fim, theta_ref=None
            )

        self.assertEqual(penalty, 0.0)
        self.assertTrue(
            any(
                "No matching parameters found between Model and Prior FIM" in msg
                for msg in logs.output
            )
        )

    def test_compute_covariance_matrix_adds_weighted_prior_fim_for_sse(self):
        exp_list = [self.DummyExperiment()]

        data_fim = np.array([[5.0, 1.0], [1.0, 4.0]])

        def fake_finite_difference_FIM(*args, **kwargs):
            return data_fim

        prior_fim = pd.DataFrame(
            [[2.0, 0.5], [0.5, 3.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )
        theta_vals = {"theta0": 0.0, "theta1": 0.0}
        regularization_weight = 0.25

        original_finite_difference_FIM = parmest._finite_difference_FIM
        try:
            parmest._finite_difference_FIM = fake_finite_difference_FIM
            cov = parmest.compute_covariance_matrix(
                experiment_list=exp_list,
                method=parmest.CovarianceMethod.finite_difference.value,
                obj_function=parmest.SSE,
                theta_vals=theta_vals,
                step=1e-3,
                solver="ipopt",
                tee=False,
                prior_FIM=prior_fim,
                regularization_weight=regularization_weight,
            )
        finally:
            parmest._finite_difference_FIM = original_finite_difference_FIM

        # SSE includes a 1/2 like SSE_weighted, so the prior is not doubled
        expected_fim = data_fim + regularization_weight * prior_fim.values
        expected_cov = np.linalg.inv(expected_fim)

        np.testing.assert_allclose(
            cov.loc[["theta0", "theta1"], ["theta0", "theta1"]].values,
            expected_cov,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_compute_covariance_matrix_singular_fim_raises(self):
        # theta0 and theta1 enter only as theta0 + theta1, so the FIM is
        # singular and the error names both parameters
        exp_list = [self.DummyExperiment()]

        def fake_finite_difference_FIM(*args, **kwargs):
            return np.array([[1.0, 1.0], [1.0, 1.0]])

        theta_vals = {"theta0": 0.0, "theta1": 0.0}

        original_finite_difference_FIM = parmest._finite_difference_FIM
        try:
            parmest._finite_difference_FIM = fake_finite_difference_FIM
            with self.assertRaisesRegex(
                RuntimeError, r"FIM is singular \(rank 1 of 2\).*theta0.*theta1"
            ):
                parmest.compute_covariance_matrix(
                    experiment_list=exp_list,
                    method=parmest.CovarianceMethod.finite_difference.value,
                    obj_function=parmest.SSE,
                    theta_vals=theta_vals,
                    step=1e-3,
                    solver="ipopt",
                    tee=False,
                )

            # prior information on theta1 makes the FIM nonsingular
            prior_fim = pd.DataFrame([[1.0]], index=["theta1"], columns=["theta1"])
            cov = parmest.compute_covariance_matrix(
                experiment_list=exp_list,
                method=parmest.CovarianceMethod.finite_difference.value,
                obj_function=parmest.SSE_weighted,
                theta_vals=theta_vals,
                step=1e-3,
                solver="ipopt",
                tee=False,
                prior_FIM=prior_fim,
            )
        finally:
            parmest._finite_difference_FIM = original_finite_difference_FIM

        np.testing.assert_allclose(
            cov.values, np.linalg.inv(np.array([[1.0, 1.0], [1.0, 2.0]]))
        )

    def test_compute_covariance_matrix_badly_scaled_fim_is_not_singular(self):
        # An uncentred Arrhenius fit: prefactor A ~ 6e9 next to a parameter of
        # order 1, with correlation r = 0.99999. In units where both are of
        # order 1, the FIM is the correlation matrix C (eigenvalues 1 +- r), so
        # the data determine both parameters. In the original units
        # F = S C S with S = diag(1/6e9, 1): an absolute rank test calls F
        # rank 1. The covariance is S^-1 C^-1 S^-1, with the closed form
        # C^-1 = [[1, -r], [-r, 1]] / (1 - r^2).
        exp_list = [self.DummyExperiment()]
        r = 0.99999
        s = np.array([1.0 / 6e9, 1.0])
        C = np.array([[1.0, r], [r, 1.0]])
        fim = np.outer(s, s) * C

        def fake_finite_difference_FIM(*args, **kwargs):
            return fim

        theta_vals = {"theta0": 6e9, "theta1": 1.0}
        expected = np.outer(1.0 / s, 1.0 / s) * (
            np.array([[1.0, -r], [-r, 1.0]]) / (1.0 - r**2)
        )

        original_finite_difference_FIM = parmest._finite_difference_FIM
        try:
            parmest._finite_difference_FIM = fake_finite_difference_FIM
            cov = parmest.compute_covariance_matrix(
                experiment_list=exp_list,
                method=parmest.CovarianceMethod.finite_difference.value,
                obj_function=parmest.SSE_weighted,
                theta_vals=theta_vals,
                step=1e-3,
                solver="ipopt",
                tee=False,
            )
            # a genuinely singular FIM is still caught in any units
            fim = np.outer(s, s) * np.array([[1.0, 1.0], [1.0, 1.0]])
            with self.assertRaisesRegex(
                RuntimeError, r"FIM is singular \(rank 1 of 2\)"
            ):
                parmest.compute_covariance_matrix(
                    experiment_list=exp_list,
                    method=parmest.CovarianceMethod.finite_difference.value,
                    obj_function=parmest.SSE_weighted,
                    theta_vals=theta_vals,
                    step=1e-3,
                    solver="ipopt",
                    tee=False,
                )
        finally:
            parmest._finite_difference_FIM = original_finite_difference_FIM

        np.testing.assert_allclose(cov.values, expected, rtol=1e-8)

    def test_compute_covariance_matrix_reorders_prior_fim_by_parameter_name(self):
        exp_list = [self.DummyExperiment()]

        data_fim = np.array([[5.0, 1.0], [1.0, 4.0]])

        def fake_finite_difference_FIM(*args, **kwargs):
            return data_fim

        prior_fim = pd.DataFrame(
            [[3.0, 0.5], [0.5, 2.0]],
            index=["theta1", "theta0"],
            columns=["theta1", "theta0"],
        )
        theta_vals = {"theta0": 0.0, "theta1": 0.0}
        regularization_weight = 0.25

        original_finite_difference_FIM = parmest._finite_difference_FIM
        try:
            parmest._finite_difference_FIM = fake_finite_difference_FIM
            cov = parmest.compute_covariance_matrix(
                experiment_list=exp_list,
                method=parmest.CovarianceMethod.finite_difference.value,
                obj_function=parmest.SSE_weighted,
                theta_vals=theta_vals,
                step=1e-3,
                solver="ipopt",
                tee=False,
                prior_FIM=prior_fim,
                regularization_weight=regularization_weight,
            )
        finally:
            parmest._finite_difference_FIM = original_finite_difference_FIM

        expected_prior_fim = np.array([[2.0, 0.5], [0.5, 3.0]])
        expected_fim = data_fim + regularization_weight * expected_prior_fim
        expected_cov = np.linalg.inv(expected_fim)

        np.testing.assert_allclose(
            cov.loc[["theta0", "theta1"], ["theta0", "theta1"]].values,
            expected_cov,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_compute_covariance_matrix_adds_once_weighted_prior_fim_for_sse_weighted(
        self,
    ):
        exp_list = [self.DummyExperiment()]

        data_fim = np.array([[5.0, 1.0], [1.0, 4.0]])

        def fake_finite_difference_FIM(*args, **kwargs):
            return data_fim

        prior_fim = pd.DataFrame(
            [[2.0, 0.5], [0.5, 3.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )
        theta_vals = {"theta0": 0.0, "theta1": 0.0}
        regularization_weight = 0.25

        original_finite_difference_FIM = parmest._finite_difference_FIM
        try:
            parmest._finite_difference_FIM = fake_finite_difference_FIM
            cov = parmest.compute_covariance_matrix(
                experiment_list=exp_list,
                method=parmest.CovarianceMethod.finite_difference.value,
                obj_function=parmest.SSE_weighted,
                theta_vals=theta_vals,
                step=1e-3,
                solver="ipopt",
                tee=False,
                prior_FIM=prior_fim,
                regularization_weight=regularization_weight,
            )
        finally:
            parmest._finite_difference_FIM = original_finite_difference_FIM

        expected_fim = data_fim + regularization_weight * prior_fim.values
        expected_cov = np.linalg.inv(expected_fim)

        np.testing.assert_allclose(
            cov.loc[["theta0", "theta1"], ["theta0", "theta1"]].values,
            expected_cov,
            rtol=1e-12,
            atol=1e-12,
        )

    def test_l2_weighted_objective_applies_half_regularization_factor(self):
        m = self._make_var_labeled_model(y_obs=5.0)
        m.theta0.set_value(4.0)
        m.theta1.set_value(-1.0)

        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.pred, 1.0)])

        prior_fim = pd.DataFrame(
            [[2.0, 0.0], [0.0, 4.0]],
            index=["theta0", "theta1"],
            columns=["theta0", "theta1"],
        )
        theta_ref = {"theta0": 1.0, "theta1": 2.0}
        weight = 3.0

        expr = parmest.L2_regularized_objective(
            m,
            prior_FIM=prior_fim,
            theta_ref=theta_ref,
            regularization_weight=weight,
            obj_function=parmest.SSE_weighted,
        )

        # pred = 4 + 2*(-1) = 2, residual = 5 - 2 = 3
        # WSSE = 0.5 * 3**2 = 4.5
        # raw L2 = [3, -3]^T diag(2, 4) [3, -3] = 54
        # weighted objective should use 0.5 * raw L2
        expected = 4.5 + weight * 0.5 * 54.0

        self.assertAlmostEqual(pyo.value(expr), expected)

    @unittest.skipUnless(ipopt_available, "Test requires ipopt")
    def test_indexed_unknown_parameters_regularization_uses_scalar_theta_names(self):
        exp_list = [IndexedThetaExperiment(2.0, 5.0)]
        prior_fim = pd.DataFrame(
            [[3.0, 0.0], [0.0, 4.0]],
            index=["theta[a]", "theta[b]"],
            columns=["theta[a]", "theta[b]"],
        )
        theta_ref = {"theta[a]": 0.0, "theta[b]": 1.0}

        pest = parmest.Estimator(
            exp_list,
            obj_function="SSE",
            regularization="L2",
            prior_FIM=prior_fim,
            theta_ref=theta_ref,
        )

        theta_values = pd.DataFrame([[1.0, 2.0]], columns=["theta[a]", "theta[b]"])
        obj_val = pest.objective_at_theta(theta_values=theta_values).iloc[0]["obj"]

        # SSE and the L2 penalty both include a 1/2 (7.0 without it)
        self.assertAlmostEqual(obj_val, 3.5)


class LinearThetaExperiment(Experiment):
    def __init__(self, x, y, include_second_output=False):
        self.x_data = x
        self.y_data = y
        self.include_second_output = include_second_output
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()

        m.theta = pyo.Var(initialize=0.0, bounds=(-10.0, 10.0))
        m.x = pyo.Param(initialize=float(self.x_data), mutable=False)
        m.y = pyo.Var(initialize=float(self.y_data))

        m.y_link = pyo.Constraint(expr=m.y == m.theta + m.x)

        if self.include_second_output:
            m.z = pyo.Var(initialize=2.0 * float(self.y_data))
            m.z_link = pyo.Constraint(expr=m.z == 2.0 * m.theta + m.x)

        self.model = m

    def label_model(self):
        m = self.model

        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, float(self.y_data))])

        if self.include_second_output:
            m.experiment_outputs.update([(m.z, float(2.0 * self.y_data))])

        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.theta, pyo.ComponentUID(m.theta))])

        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, None)])

        if self.include_second_output:
            m.measurement_error.update([(m.z, None)])

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


class IndexedThetaExperiment(Experiment):
    def __init__(self, x, y):
        self.x_data = x
        self.y_data = y
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()

        m.theta_index = pyo.Set(initialize=["a", "b"])
        m.theta = pyo.Var(
            m.theta_index, initialize={"a": 0.0, "b": 1.0}, bounds=(-10.0, 10.0)
        )

        m.x = pyo.Param(initialize=float(self.x_data), mutable=False)
        m.y = pyo.Var(initialize=float(self.y_data))

        m.y_link = pyo.Constraint(expr=m.y == m.theta["a"] + m.theta["b"] * m.x)

        self.model = m

    def label_model(self):
        m = self.model

        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, float(self.y_data))])

        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.theta, pyo.ComponentUID(m.theta))])

        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, None)])

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


class BoundedLinearThetaExperiment(Experiment):
    def __init__(self, x, y):
        self.x_data = x
        self.y_data = y
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()

        m.theta = pyo.Var(initialize=0.0, bounds=(-10.0, 10.0))
        m.x = pyo.Param(initialize=float(self.x_data), mutable=False)
        m.y = pyo.Var(initialize=float(self.y_data))

        m.y_link = pyo.Constraint(expr=m.y == m.theta + m.x)

        # This allows fixed-theta tests to create a real infeasible model.
        # For example, theta=2 and x=1 implies y=3, violating y <= 2.
        m.upper_limit = pyo.Constraint(expr=m.y <= 2.0)

        self.model = m

    def label_model(self):
        m = self.model

        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, float(self.y_data))])

        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.theta, pyo.ComponentUID(m.theta))])

        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, None)])

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


class IndexedOutputExperiment(Experiment):
    def __init__(self, y_points, z_points):
        self.y_points = list(y_points)
        self.z_points = list(z_points)
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()

        m.theta = pyo.Var(initialize=0.0, bounds=(-10.0, 10.0))

        m.y_index = pyo.Set(dimen=2, ordered=True, initialize=self.y_points)
        m.z_index = pyo.Set(dimen=2, ordered=True, initialize=self.z_points)

        m.y = pyo.Var(m.y_index, initialize=0.0)
        m.z = pyo.Var(m.z_index, initialize=0.0)

        self.model = m

    def label_model(self):
        m = self.model

        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)

        m.experiment_outputs.update(
            (m.y[idx], float(i)) for i, idx in enumerate(self.y_points, start=1)
        )

        m.experiment_outputs.update(
            (m.z[idx], float(i)) for i, idx in enumerate(self.z_points, start=1)
        )

        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.theta, pyo.ComponentUID(m.theta))])

        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)

        m.measurement_error.update((m.y[idx], None) for idx in self.y_points)
        m.measurement_error.update((m.z[idx], None) for idx in self.z_points)

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


class LabelVariantExperiment(Experiment):
    # y = a + b * x with options that produce each labeling mistake
    def __init__(
        self,
        x,
        y,
        theta_labels=("a", "b"),
        a_immutable_param=False,
        free_input=False,
        fixed_output=False,
    ):
        self.x, self.y = float(x), float(y)
        self.theta_labels = theta_labels
        self.a_immutable_param = a_immutable_param
        self.free_input = free_input
        self.fixed_output = fixed_output
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()
        if self.a_immutable_param:
            m.a = pyo.Param(initialize=0.5, mutable=False)
        else:
            m.a = pyo.Var(initialize=0.5, bounds=(-10.0, 10.0))
        m.b = pyo.Var(initialize=0.8, bounds=(-10.0, 10.0))
        m.x = pyo.Var(initialize=self.x)
        if not self.free_input:
            m.x.fix()
        m.y = pyo.Var(initialize=self.y)
        if self.fixed_output:
            m.y.fix()
        m.y_link = pyo.Constraint(expr=m.y == m.a + m.b * m.x)
        self.model = m

    def label_model(self):
        m = self.model
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, self.y)])
        m.experiment_inputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_inputs.update([(m.x, self.x)])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update(
            (getattr(m, name), pyo.ComponentUID(getattr(m, name)))
            for name in self.theta_labels
        )
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, None)])

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


class KnownSigmaLinearExperiment(Experiment):
    # y = theta + x and z = 2 * theta + x, with known measurement errors
    def __init__(self, x, y, z, sigma_y, sigma_z):
        self.x, self.y, self.z = float(x), float(y), float(z)
        self.sigma_y, self.sigma_z = sigma_y, sigma_z
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()
        m.theta = pyo.Var(initialize=0.0, bounds=(-10.0, 10.0))
        m.y = pyo.Var(initialize=self.y)
        m.z = pyo.Var(initialize=self.z)
        m.y_link = pyo.Constraint(expr=m.y == m.theta + self.x)
        m.z_link = pyo.Constraint(expr=m.z == 2.0 * m.theta + self.x)
        self.model = m

    def label_model(self):
        m = self.model
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, self.y), (m.z, self.z)])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.theta, pyo.ComponentUID(m.theta))])
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, self.sigma_y), (m.z, self.sigma_z)])

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


class StraightLineExperiment(Experiment):
    # y = a + b * x at one x per experiment; sigma known (a float) or not (None)
    def __init__(self, x, y, sigma=None):
        self.x, self.y, self.sigma = float(x), float(y), sigma
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()
        m.a = pyo.Var(initialize=0.5, bounds=(-100.0, 100.0))
        m.b = pyo.Var(initialize=0.8, bounds=(-100.0, 100.0))
        m.y = pyo.Var(initialize=self.y)
        m.y_link = pyo.Constraint(expr=m.y == m.a + m.b * self.x)
        self.model = m

    def label_model(self):
        m = self.model
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, self.y)])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update(
            [(m.a, pyo.ComponentUID(m.a)), (m.b, pyo.ComponentUID(m.b))]
        )
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, self.sigma)])

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


def _build_estimator(data, include_second_output=False):
    exp_list = [
        LinearThetaExperiment(x=x, y=y, include_second_output=include_second_output)
        for x, y in data
    ]

    return parmest.Estimator(exp_list, obj_function="SSE")


def _build_indexed_theta_estimator(data):
    exp_list = [IndexedThetaExperiment(x=x, y=y) for x, y in data]

    return parmest.Estimator(exp_list, obj_function="SSE")


class InterceptBoundExperiment(Experiment):
    # y = a + b * x, sigma known; a has a lower bound
    def __init__(self, x, y, a_lower, sigma=0.1):
        self.x, self.y, self.a_lower, self.sigma = float(x), float(y), a_lower, sigma
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()
        m.a = pyo.Var(initialize=1.0, bounds=(self.a_lower, 10.0))
        m.b = pyo.Var(initialize=1.0, bounds=(-10.0, 10.0))
        m.y = pyo.Var(initialize=self.y)
        m.y_link = pyo.Constraint(expr=m.y == m.a + m.b * self.x)
        self.model = m

    def label_model(self):
        m = self.model
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, self.y)])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update(
            [(m.a, pyo.ComponentUID(m.a)), (m.b, pyo.ComponentUID(m.b))]
        )
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, self.sigma)])

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


def _build_bounded_estimator(data):
    exp_list = [BoundedLinearThetaExperiment(x=x, y=y) for x, y in data]

    return parmest.Estimator(exp_list, obj_function="SSE")


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
class TestParmestBlockEF(unittest.TestCase):

    def test_block_ef_structure_counts(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])
        model = pest._create_scenario_blocks()

        theta_names = model._parmest_theta_names
        self.assertEqual(list(model.scenario_indices), [0, 1])
        self.assertEqual(
            [pyo.value(model.scenario_number[i]) for i in model.scenario_indices],
            [0, 1],
        )
        self.assertEqual(list(model.exp_scenarios.keys()), list(model.scenario_indices))
        self.assertEqual(len(list(model.exp_scenarios.keys())), 2)
        self.assertEqual(len(model.theta_link_constraints), 2 * len(theta_names))
        self.assertTrue(hasattr(model, "Obj"))

        for block in model.exp_scenarios.values():
            self.assertFalse(block.Total_Cost_Objective.active)
            self.assertFalse(block.theta.fixed)
            self.assertAlmostEqual(
                pyo.value(block.theta),
                pyo.value(model.parmest_theta["theta"]),
                places=10,
            )

    def test_fix_theta_sets_all_scenario_theta_values(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])
        model = pest._create_scenario_blocks(theta_vals={"theta": 1.0}, fix_theta=True)

        self.assertTrue(model.parmest_theta["theta"].fixed)
        self.assertAlmostEqual(pyo.value(model.parmest_theta["theta"]), 1.0, places=10)
        self.assertEqual(len(model.theta_link_constraints), 0)

        for block in model.exp_scenarios.values():
            self.assertTrue(block.theta.fixed)
            self.assertAlmostEqual(pyo.value(block.theta), 1.0, places=10)

    def test_duplicate_bootlist_preserves_scenario_mapping(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])
        model = pest._create_scenario_blocks(bootlist=[0, 1, 1])

        self.assertEqual(pest.obj_probability_constant, 3)
        self.assertEqual(list(model.scenario_indices), [0, 1, 2])
        self.assertEqual(list(model.exp_scenarios.keys()), [0, 1, 2])
        self.assertEqual(
            [pyo.value(model.scenario_number[i]) for i in model.scenario_indices],
            [0, 1, 1],
        )
        self.assertIsNot(model.exp_scenarios[1], model.exp_scenarios[2])
        self.assertAlmostEqual(pyo.value(model.exp_scenarios[1].x), 2.0, places=10)
        self.assertAlmostEqual(pyo.value(model.exp_scenarios[2].x), 2.0, places=10)

    def test_indexed_unknown_parameters_are_expanded_and_fixed(self):
        pest = _build_indexed_theta_estimator([(1.0, 2.0), (2.0, 4.0)])

        model = pest._create_scenario_blocks(
            theta_vals={"theta[a]": 1.0, "theta[b]": 2.0}, fix_theta=True
        )

        self.assertEqual(list(model._parmest_theta_names), ["theta[a]", "theta[b]"])
        self.assertEqual(len(model.theta_link_constraints), 0)

        for block in model.exp_scenarios.values():
            self.assertTrue(block.theta["a"].fixed)
            self.assertTrue(block.theta["b"].fixed)
            self.assertAlmostEqual(pyo.value(block.theta["a"]), 1.0, places=10)
            self.assertAlmostEqual(pyo.value(block.theta["b"]), 2.0, places=10)

    def test_indexed_unknown_parameter_names_are_expanded_consistently(self):
        pest = _build_indexed_theta_estimator([(1.0, 2.0), (2.0, 4.0)])

        self.assertEqual(pest._return_theta_names(), ["theta[a]", "theta[b]"])

    @unittest.skipUnless(ipopt_available, "Test requires ipopt")
    def test_cov_est_finite_difference_indexed_unknown_parameters(self):
        # y = theta[a] + theta[b] * x is linear in theta, so the covariance is
        # exactly s^2 * inv(X.T @ X) with s^2 = RSS / (n - p)
        data = [(1.0, 2.0), (2.0, 3.5), (3.0, 4.0), (4.0, 6.5)]
        pest = _build_indexed_theta_estimator(data)

        obj, theta = pest.theta_est()
        cov = pest.cov_est(method="finite_difference")

        X = np.array([[1.0, x] for x, y in data])
        y = np.array([y for x, y in data])
        theta_hat = np.linalg.solve(X.T @ X, X.T @ y)
        rss = np.sum((y - X @ theta_hat) ** 2)
        cov_expected = rss / (len(y) - 2) * np.linalg.inv(X.T @ X)

        self.assertEqual(list(cov.columns), ["theta[a]", "theta[b]"])
        np.testing.assert_allclose(
            cov.loc[["theta[a]", "theta[b]"], ["theta[a]", "theta[b]"]].values,
            cov_expected,
            rtol=1e-6,
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_cov_est_counts_expanded_indexed_unknown_parameters(self):
        pest = _build_indexed_theta_estimator([(1.0, 2.0), (2.0, 4.0)])

        obj, theta = pest.theta_est()

        with self.assertRaisesRegex(
            AssertionError,
            "The number of datapoints must be greater than the number of parameters to estimate.",
        ):
            pest.cov_est()

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_q_opt_solves_block_ef_and_returns_theta(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])

        obj, theta = pest._Q_opt()

        self.assertAlmostEqual(theta["theta"], 1.5, places=7)
        self.assertAlmostEqual(obj, 0.125, places=7)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_theta_est_stores_solver_results(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])

        pest.theta_est()

        self.assertEqual(
            pest.solver_results.solver.termination_condition,
            pyo.TerminationCondition.optimal,
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_theta_est_stores_solver_results_when_not_optimal(self):
        exp_list = [LinearThetaExperiment(x=x, y=y) for x, y in [(1.0, 2.0)]]
        pest = parmest.Estimator(
            exp_list, obj_function="SSE", solver_options={"max_iter": 0}
        )

        with self.assertRaises(RuntimeError):
            pest.theta_est()

        self.assertEqual(
            pest.solver_results.solver.termination_condition,
            pyo.TerminationCondition.maxIterations,
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_q_opt_returns_requested_values(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])

        obj, theta, var_values = pest._Q_opt(return_values=["y"])

        self.assertAlmostEqual(theta["theta"], 1.5, places=7)
        self.assertIsInstance(var_values, pd.DataFrame)
        self.assertEqual(list(var_values.columns), ["y"])
        self.assertEqual(len(var_values), 2)
        self.assertAlmostEqual(var_values.loc[0, "y"], 2.5, places=7)
        self.assertAlmostEqual(var_values.loc[1, "y"], 3.5, places=7)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_q_opt_fixed_theta_returns_objective_theta_and_status(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])

        obj, theta, status = pest._Q_opt(theta_vals={"theta": 1.0}, fix_theta=True)

        self.assertEqual(status, pyo.TerminationCondition.optimal)
        self.assertEqual(theta, {"theta": 1.0})
        self.assertAlmostEqual(obj, 0.25, places=8)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_q_opt_fixed_theta_infeasible_returns_none(self):
        pest = _build_bounded_estimator([(1.0, 2.0), (2.0, 3.0)])

        obj, theta, status = pest._Q_opt(theta_vals={"theta": 2.0}, fix_theta=True)

        self.assertIsNone(obj)
        self.assertEqual(theta, {"theta": 2.0})
        self.assertEqual(status, pyo.TerminationCondition.infeasible)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_objective_at_theta_fixed_value(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])

        theta_values = pd.DataFrame([[1.0]], columns=["theta"])
        obj_at_theta = pest.objective_at_theta(theta_values=theta_values)

        self.assertAlmostEqual(obj_at_theta.loc[0, "obj"], 0.25, places=8)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_objective_at_theta_none_uses_initial_theta(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 3.0)])

        obj_at_theta = pest.objective_at_theta()

        self.assertAlmostEqual(obj_at_theta.loc[0, "obj"], 0.5, places=8)
        self.assertAlmostEqual(obj_at_theta.loc[0, "theta"], 0.0, places=8)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_objective_at_theta_keeps_infeasible_rows(self):
        pest = _build_bounded_estimator([(1.0, 2.0), (2.0, 3.0)])

        theta_values = pd.DataFrame([[0.0], [2.0]], columns=["theta"])

        with self.assertLogs(parmest.logger.name, level="WARNING") as logs:
            obj_at_theta = pest.objective_at_theta(theta_values=theta_values)

        self.assertEqual(
            logs.output,
            [
                f"WARNING:{parmest.logger.name}:1 of 2 theta values did not "
                "solve to optimality for every experiment, so their obj is NaN. "
                "Use experiment_results_at_theta for the solver termination of "
                "each experiment."
            ],
        )
        self.assertEqual(list(obj_at_theta.columns), ["theta", "obj"])
        self.assertEqual(list(obj_at_theta["theta"]), [0.0, 2.0])
        self.assertAlmostEqual(obj_at_theta.loc[0, "obj"], 0.5, places=8)
        self.assertTrue(np.isnan(obj_at_theta.loc[1, "obj"]))

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_objective_at_theta_rejects_non_optimal_solve(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])
        pest.solver_options = {"max_iter": 0}

        theta_values = pd.DataFrame([[3.0]], columns=["theta"])
        obj_at_theta = pest.objective_at_theta(theta_values=theta_values)
        experiment_results = pest.experiment_results_at_theta(theta_values)

        self.assertTrue(np.isnan(obj_at_theta.loc[0, "obj"]))
        self.assertEqual(
            list(experiment_results["solver_termination"]),
            ["maxIterations", "maxIterations"],
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_objective_at_theta_partial_failure_and_duplicate_rows(self):
        pest = _build_bounded_estimator([(1.0, 2.0), (2.0, 3.0)])

        # theta=0.5 is feasible for experiment 0 (y=1.5) but not 1 (y=2.5)
        theta_values = pd.DataFrame([[0.5], [0.0], [0.0]], columns=["theta"])
        obj_at_theta = pest.objective_at_theta(theta_values=theta_values)

        self.assertEqual(list(obj_at_theta.columns), ["theta", "obj"])
        self.assertEqual(list(obj_at_theta["theta"]), [0.5, 0.0, 0.0])
        self.assertTrue(np.isnan(obj_at_theta.loc[0, "obj"]))
        self.assertAlmostEqual(obj_at_theta.loc[1, "obj"], 0.5, places=8)
        self.assertAlmostEqual(obj_at_theta.loc[2, "obj"], 0.5, places=8)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_experiment_results_at_theta_combined(self):
        pest = _build_bounded_estimator([(1.0, 2.0), (2.0, 3.0)])

        # theta=0.5 is feasible for experiment 0 (y=1.5) but not 1 (y=2.5)
        theta_values = pd.DataFrame([[0.0], [0.5]], columns=["theta"])
        experiment_results = pest.experiment_results_at_theta(theta_values)

        self.assertEqual(
            list(experiment_results.columns),
            ["theta_index", "theta", "experiment", "obj", "solver_termination"],
        )
        self.assertEqual(list(experiment_results["theta_index"]), [0, 0, 1, 1])
        self.assertEqual(list(experiment_results["theta"]), [0.0, 0.0, 0.5, 0.5])
        self.assertEqual(list(experiment_results["experiment"]), [0, 1, 0, 1])
        self.assertAlmostEqual(experiment_results.loc[0, "obj"], 0.5, places=8)
        self.assertAlmostEqual(experiment_results.loc[1, "obj"], 0.5, places=8)
        self.assertTrue(np.isnan(experiment_results.loc[2, "obj"]))
        self.assertTrue(np.isnan(experiment_results.loc[3, "obj"]))
        self.assertEqual(
            list(experiment_results["solver_termination"]),
            ["optimal", "optimal", "infeasible", "infeasible"],
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_experiment_results_at_theta_separate(self):
        pest = _build_bounded_estimator([(1.0, 2.0), (2.0, 3.0)])

        theta_values = pd.DataFrame([[0.0], [0.5]], columns=["theta"])
        experiment_results = pest.experiment_results_at_theta(
            theta_values, separate_experiments=True
        )

        self.assertEqual(list(experiment_results["experiment"]), [0, 1, 0, 1])
        self.assertAlmostEqual(experiment_results.loc[0, "obj"], 0.5, places=8)
        self.assertAlmostEqual(experiment_results.loc[1, "obj"], 0.5, places=8)
        self.assertAlmostEqual(experiment_results.loc[2, "obj"], 0.125, places=8)
        self.assertTrue(np.isnan(experiment_results.loc[3, "obj"]))
        self.assertEqual(
            list(experiment_results["solver_termination"]),
            ["optimal", "optimal", "optimal", "infeasible"],
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_objective_at_theta_separate_matches_combined(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])

        theta_values = pd.DataFrame([[0.0], [1.0], [2.5]], columns=["theta"])
        combined = pest.objective_at_theta(theta_values=theta_values)
        separate = pest.objective_at_theta(
            theta_values=theta_values, separate_experiments=True
        )

        pd.testing.assert_frame_equal(combined, separate)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_objective_at_theta_keeps_estimation_state(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])
        theta_values = pd.DataFrame([[3.0]], columns=["theta"])

        pest.objective_at_theta(theta_values=theta_values)
        self.assertFalse(hasattr(pest, "ef_instance"))

        obj, theta = pest.theta_est()
        ef_instance = pest.ef_instance
        pest.objective_at_theta(theta_values=theta_values)

        self.assertIs(pest.ef_instance, ef_instance)
        self.assertEqual(pest.estimated_theta, theta)
        self.assertEqual(pest.obj_value, obj)

    def test_missing_output_value_raises_naming_output(self):
        # A NaN measured value would otherwise reach IPOPT and fail without
        # naming the data point
        pest = _build_estimator([(1.0, 2.0), (2.0, float("nan"))])

        with self.assertRaisesRegex(
            ValueError, r"missing measured values \(None or NaN\): \['y'\]"
        ):
            pest.theta_est()

    def test_missing_output_value_check_sse_weighted(self):
        m = pyo.ConcreteModel()
        m.y = pyo.Var([0, 1], initialize=0.0)
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y[0], 1.0), (m.y[1], None)])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y[0], 1.0), (m.y[1], 1.0)])

        with self.assertRaisesRegex(ValueError, r"\['y\[1\]'\]"):
            parmest.SSE_weighted(m)

    def test_missing_output_value_check_other_missing_types(self):
        # float32 NaN (a float32 data column) and pd.NA (a nullable pandas
        # column) are missing values too; before, float32 NaN reached the
        # solver and pd.NA raised a bare TypeError
        for missing in (np.float32("nan"), pd.NA, np.nan):
            m = pyo.ConcreteModel()
            m.y = pyo.Var([0, 1], initialize=0.0)
            m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
            m.experiment_outputs.update([(m.y[0], np.float32(1.0)), (m.y[1], missing)])
            m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
            with self.assertRaisesRegex(
                ValueError,
                r"missing measured values \(None or NaN\): \['y\[1\]'\]",
                msg=repr(missing),
            ):
                parmest.SSE(m)

    def test_missing_output_value_message_names_shared_data_points(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, float("nan"))])

        with self.assertRaisesRegex(
            ValueError, "remove the data point for all outputs"
        ):
            pest.theta_est()

    def test_present_output_values_are_not_missing(self):
        for value in (np.float32(1.0), np.int64(2), 0.0, 3):
            self.assertFalse(parmest._is_missing_value(value), msg=repr(value))

    def test_invalid_solver_name_raises_runtimeerror(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])

        with self.assertRaisesRegex(
            RuntimeError, "Unknown solver in Q_Opt=not_a_solver"
        ):
            pest.theta_est(solver="not_a_solver")

    def test_theta_values_duplicate_columns_rejected(self):
        pest = _build_estimator([(1.0, 2.0), (2.0, 4.0)])

        duplicate_cols = pd.DataFrame([[1.0, 2.0]], columns=["theta", "theta"])

        with self.assertRaisesRegex(
            ValueError, "Duplicate theta names are not allowed"
        ):
            pest.objective_at_theta(theta_values=duplicate_cols)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
class TestEstimatorLabelValidation(unittest.TestCase):
    XY = [(1.0, 1.3), (2.0, 2.1), (3.0, 2.9)]

    def _exps(self, **kwargs):
        return [LabelVariantExperiment(x, y, **kwargs) for x, y in self.XY]

    def test_valid_labels_no_warning(self):
        with LoggingIntercept(level=logging.WARNING) as LOG:
            parmest.Estimator(self._exps(), obj_function="SSE")
        self.assertEqual(LOG.getvalue(), "")

    def test_immutable_param_theta_raises(self):
        with self.assertRaisesRegex(
            ValueError, "Unknown parameter 'a' of experiment 0 is an immutable Param"
        ):
            parmest.Estimator(self._exps(a_immutable_param=True), obj_function="SSE")

    def test_theta_labels_differ_between_experiments_raises(self):
        exps = self._exps()
        exps[2] = LabelVariantExperiment(*self.XY[2], theta_labels=("b",))
        with self.assertRaisesRegex(
            ValueError, r"Experiment 2 differs from experiment 0: missing \['a'\]"
        ):
            parmest.Estimator(exps, obj_function="SSE")
        exps[2] = LabelVariantExperiment(*self.XY[2])
        exps[0] = LabelVariantExperiment(*self.XY[0], theta_labels=("b",))
        with self.assertRaisesRegex(ValueError, r"extra \['a'\]"):
            parmest.Estimator(exps, obj_function="SSE")

    def test_free_input_warns(self):
        with LoggingIntercept(level=logging.WARNING) as LOG:
            parmest.Estimator(self._exps(free_input=True), obj_function="SSE")
        self.assertIn("experiment_inputs that are not fixed: ['x']", LOG.getvalue())
        self.assertIn(
            "2 free variables and 1 equality constraints, so 1 degree(s) of "
            "freedom besides the unknown parameters",
            LOG.getvalue(),
        )

    def test_fixed_output_warns(self):
        with LoggingIntercept(level=logging.WARNING) as LOG:
            parmest.Estimator(self._exps(fixed_output=True), obj_function="SSE")
        self.assertIn("experiment_outputs that are fixed: ['y']", LOG.getvalue())

    def test_prior_matching_no_theta_raises(self):
        prior = pd.DataFrame([[1.0]], index=["kr"], columns=["kr"])
        with self.assertRaisesRegex(
            ValueError, r"no label of prior_FIM \(\['kr'\]\) is an unknown parameter"
        ):
            parmest.Estimator(
                self._exps(), obj_function="SSE", regularization="L2", prior_FIM=prior
            )


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
@unittest.skipIf(not pynumero_ASL_available, "pynumero_ASL is not available")
class TestCovarianceKnownSigma(unittest.TestCase):
    # Linear in theta: residuals r_i = b_i - J_i theta with J = [1, 2] per
    # experiment and b = [y - x, z - x]. All covariances below are exact.
    DATA = [(1.0, 2.1, 3.2), (2.0, 2.9, 4.1), (3.0, 4.2, 4.9)]

    def _exp_list(self, sigma_y, sigma_z):
        return [
            KnownSigmaLinearExperiment(x, y, z, sigma_y, sigma_z)
            for x, y, z in self.DATA
        ]

    def _J_w(self, sigma_y, sigma_z):
        J = np.array([1.0, 2.0] * len(self.DATA))
        w = np.array([1 / sigma_y**2, 1 / sigma_z**2] * len(self.DATA))
        return J, w

    def test_sse_reduced_hessian_unequal_sigma_raises(self):
        pest = parmest.Estimator(self._exp_list(0.1, 0.5), obj_function="SSE")
        pest.theta_est()
        with self.assertRaisesRegex(
            ValueError, "requires the same measurement error for every output"
        ):
            pest.cov_est(method="reduced_hessian")

    def test_sse_reduced_hessian_unequal_sigma_across_experiments_raises(self):
        # every experiment has one sigma, but they differ between experiments
        exp_list = [
            KnownSigmaLinearExperiment(x, y, z, sig, sig)
            for (x, y, z), sig in zip(self.DATA, (0.1, 0.1, 0.5))
        ]
        pest = parmest.Estimator(exp_list, obj_function="SSE")
        pest.theta_est()
        with self.assertRaisesRegex(ValueError, "range from 0.1 to 0.5"):
            pest.cov_est(method="reduced_hessian")

    def test_sse_reduced_hessian_equal_sigma(self):
        # one sigma for every residual: cov = sigma^2 (J^T J)^-1
        pest = parmest.Estimator(self._exp_list(0.2, 0.2), obj_function="SSE")
        pest.theta_est()
        cov = pest.cov_est(method="reduced_hessian")
        J, _ = self._J_w(0.2, 0.2)
        self.assertAlmostEqual(
            cov.loc["theta", "theta"] / (0.2**2 / (J @ J)), 1.0, places=6
        )

    def test_sse_weighted_unequal_sigma_both_methods(self):
        # the weighted objective: cov = (J^T W J)^-1, W = diag(1/sigma^2)
        J, w = self._J_w(0.1, 0.5)
        expected = 1.0 / (J @ (w * J))
        for method in ("reduced_hessian", "finite_difference"):
            pest = parmest.Estimator(
                self._exp_list(0.1, 0.5), obj_function="SSE_weighted"
            )
            pest.theta_est()
            cov = pest.cov_est(method=method)
            self.assertAlmostEqual(
                cov.loc["theta", "theta"] / expected, 1.0, places=6, msg=method
            )


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
@unittest.skipIf(not pynumero_ASL_available, "pynumero_ASL is not available")
class TestCovarianceAtBound(unittest.TestCase):
    # The data follow y = -0.5 + x, so the least-squares intercept is -0.5,
    # and with a >= 0 the estimate sits on the bound a = 0
    XY = [(1.0, 0.5), (2.0, 1.5), (3.0, 2.5), (4.0, 3.5)]

    def _estimator(self, a_lower):
        exp_list = [InterceptBoundExperiment(x, y, a_lower) for x, y in self.XY]
        pest = parmest.Estimator(exp_list, obj_function="SSE_weighted")
        pest.theta_est()
        return pest

    def test_cov_est_theta_at_bound_raises(self):
        pest = self._estimator(a_lower=0.0)
        self.assertAlmostEqual(pest.estimated_theta["a"], 0.0, places=6)
        for method in ("reduced_hessian", "finite_difference"):
            with self.assertRaisesRegex(
                ValueError, r"parameters are at a bound: a = ", msg=method
            ):
                pest.cov_est(method=method)

    def test_cov_est_finite_difference_step_leaves_bounds(self):
        # interior estimate a = -0.5 with the bound 2e-4 below it: a relative
        # step of 1e-3 moves a to -0.5005, outside the bound
        pest = self._estimator(a_lower=-0.5 - 2e-4)
        with self.assertRaisesRegex(ValueError, "Use a smaller step"):
            pest.cov_est(method="finite_difference", step=1e-3)
        # a smaller step stays inside and gives the exact covariance
        # (J^T W J)^-1 of the linear model
        cov = pest.cov_est(method="finite_difference", step=1e-5)
        J = np.array([[1.0, x] for x, _ in self.XY])
        expected = np.linalg.inv(J.T @ J / 0.1**2)
        np.testing.assert_allclose(cov.values, expected, rtol=1e-6)

    def test_cov_est_interior_unchanged(self):
        pest = self._estimator(a_lower=-10.0)
        J = np.array([[1.0, x] for x, _ in self.XY])
        expected = np.linalg.inv(J.T @ J / 0.1**2)
        for method in ("reduced_hessian", "finite_difference"):
            cov = pest.cov_est(method=method)
            np.testing.assert_allclose(cov.values, expected, rtol=1e-6)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
@unittest.skipIf(not pynumero_ASL_available, "pynumero_ASL is not available")
class TestCovEstKeepsSolverLog(unittest.TestCase):
    def test_cov_est_does_not_overwrite_output_file(self):
        exp_list = [
            LinearThetaExperiment(x=x, y=y)
            for x, y in [(1.0, 2.1), (2.0, 2.9), (3.0, 4.2)]
        ]
        with TempfileManager.new_context() as tempfile:
            log = tempfile.create_tempfile(suffix=".log")
            pest = parmest.Estimator(
                exp_list, obj_function="SSE", solver_options={"output_file": log}
            )
            pest.theta_est()
            with open(log) as f:
                fit_log = f.read()
            self.assertIn("EXIT: Optimal Solution Found", fit_log)
            for method in ("finite_difference", "reduced_hessian"):
                pest.cov_est(method=method)
                with open(log) as f:
                    self.assertEqual(f.read(), fit_log, msg=method)
            # the solver options of the Estimator are not modified
            self.assertEqual(pest.solver_options, {"output_file": log})


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
@unittest.skipIf(not pynumero_ASL_available, "pynumero_ASL is not available")
class TestRegularizedCovarianceConsistency(unittest.TestCase):
    # S = 5 experiments of y = a + b x. The minimized objective is
    # (1/S) * 0.5 * sum(r^2 / sigma^2) + 0.5 * w * dtheta^T P dtheta, a linear
    # least-squares problem, so the estimate and the covariance (the inverse
    # Hessian) are exact: theta solves (A + S w P) theta = J^T W y + S w P
    # theta_ref with A = J^T W J, and cov = (A + S w P)^-1 (sigma known), or
    # sigma_hat^2 (J^T J + S w P)^-1 with sigma_hat^2 = RSS / (N - p) (SSE,
    # sigma unknown). Both covariance methods must give it.
    XY = [(0.0, 0.9), (1.0, 2.2), (2.0, 2.8), (3.0, 4.3), (4.0, 4.9)]
    P = np.array([[2.0, 0.5], [0.5, 1.0]])
    THETA_REF = {"a": 0.5, "b": 0.8}
    W_REG = 0.3

    def _estimator(self, sigma, obj_function):
        exp_list = [StraightLineExperiment(x, y, sigma) for x, y in self.XY]
        pest = parmest.Estimator(
            exp_list,
            obj_function=obj_function,
            regularization="L2",
            prior_FIM=pd.DataFrame(self.P, index=["a", "b"], columns=["a", "b"]),
            theta_ref=dict(self.THETA_REF),
            regularization_weight=self.W_REG,
        )
        pest.theta_est()
        return pest

    def _exact(self, sigma):
        J = np.array([[1.0, x] for x, _ in self.XY])
        y = np.array([y for _, y in self.XY])
        S = len(self.XY)
        w = 1.0 if sigma is None else 1.0 / sigma**2
        H = w * J.T @ J + S * self.W_REG * self.P
        ref = np.array([self.THETA_REF["a"], self.THETA_REF["b"]])
        theta = np.linalg.solve(H, w * J.T @ y + S * self.W_REG * self.P @ ref)
        if sigma is not None:
            return theta, np.linalg.inv(H)
        rss = np.sum((y - J @ theta) ** 2)
        return theta, rss / (len(y) - 2) * np.linalg.inv(H)

    def test_sse_weighted_prior_precision(self):
        theta, expected = self._exact(0.2)
        pest = self._estimator(0.2, "SSE_weighted")
        np.testing.assert_allclose(
            [pest.estimated_theta["a"], pest.estimated_theta["b"]], theta, rtol=1e-6
        )
        for method in ("reduced_hessian", "finite_difference"):
            cov = pest.cov_est(method=method)
            np.testing.assert_allclose(cov.values, expected, rtol=1e-5, err_msg=method)

    def test_sse_sigma_estimated_prior_precision(self):
        theta, expected = self._exact(None)
        pest = self._estimator(None, "SSE")
        np.testing.assert_allclose(
            [pest.estimated_theta["a"], pest.estimated_theta["b"]], theta, rtol=1e-6
        )
        for method in ("reduced_hessian", "finite_difference"):
            cov = pest.cov_est(method=method)
            np.testing.assert_allclose(cov.values, expected, rtol=1e-5, err_msg=method)

    def test_sse_known_sigma_prior_precision(self):
        # SSE with one known sigma: the posterior precision is
        # (J^T J + S w P) / sigma^2
        J = np.array([[1.0, x] for x, _ in self.XY])
        S = len(self.XY)
        expected = 0.2**2 * np.linalg.inv(J.T @ J + S * self.W_REG * self.P)
        pest = self._estimator(0.2, "SSE")
        for method in ("reduced_hessian", "finite_difference"):
            cov = pest.cov_est(method=method)
            np.testing.assert_allclose(cov.values, expected, rtol=1e-5, err_msg=method)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
class TestCountTotalExperiments(unittest.TestCase):
    def test_count_total_experiments_multi_output(self):
        exp_list = [
            LinearThetaExperiment(1.0, 2.0, include_second_output=True),
            LinearThetaExperiment(2.0, 4.0, include_second_output=True),
        ]

        total_points = parmest._count_total_experiments(exp_list)

        # Every measured output is a residual: 2 experiments x 2 outputs
        self.assertEqual(total_points, 4)

    def test_count_total_experiments_tuple_index_multi_output(self):
        exp_list = [
            IndexedOutputExperiment(
                y_points=[(0.0, "A"), (1.0, "A")], z_points=[(0.0, "A"), (1.0, "A")]
            ),
            IndexedOutputExperiment(
                y_points=[(0.5, "A"), (1.5, "A")], z_points=[(0.5, "A"), (1.5, "A")]
            ),
        ]

        total_points = parmest._count_total_experiments(exp_list)

        # 2 experiments x 2 outputs x 2 data points
        self.assertEqual(total_points, 8)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_cov_est_multi_output_matches_linear_regression(self):
        # y = theta + x and z = 2 * theta + x are linear in theta, so the
        # covariance is exactly s^2 / (J.T @ J) with s^2 = RSS / (N - p) and
        # N = 6 residuals (3 experiments x 2 outputs), not 3 data points
        data = [(1.0, 2.0), (2.0, 4.5), (3.0, 4.0)]
        pest = _build_estimator(data, include_second_output=True)
        obj, theta = pest.theta_est()
        cov = pest.cov_est(method="finite_difference")

        J = np.array([1.0, 2.0] * len(data))
        b = np.array([v for x, y in data for v in (y - x, 2.0 * y - x)])
        theta_hat = (J @ b) / (J @ J)
        rss = np.sum((b - J * theta_hat) ** 2)
        var_expected = rss / (len(b) - 1) / (J @ J)

        self.assertAlmostEqual(theta["theta"], theta_hat, places=6)
        self.assertAlmostEqual(cov.loc["theta", "theta"], var_expected, places=6)

    def test_validate_experiment_outputs_rejects_mismatched_output_lengths(self):
        exp_list = [
            IndexedOutputExperiment(
                y_points=[(0.0, "A"), (1.0, "A")], z_points=[(0.0, "A")]
            )
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Experiment outputs must have the same number of indices or data "
            "points: 'z' has 1 and 'y' has 2",
        ):
            parmest.validate_experiment_outputs(
                exp_list[0].get_labeled_model().experiment_outputs
            )

    def test_validate_experiment_outputs_rejects_mismatched_time_points(self):
        exp_list = [
            IndexedOutputExperiment(
                y_points=[(0.0, "A"), (1.0, "A")], z_points=[(0.0, "A"), (2.0, "A")]
            )
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Experiment outputs must share the same indices or data points: "
            "'z' and 'y' differ at",
        ):
            parmest.validate_experiment_outputs(
                exp_list[0].get_labeled_model().experiment_outputs
            )

    def test_validate_experiment_outputs_rejects_time_not_in_first_index(self):
        exp_list = [
            IndexedOutputExperiment(
                y_points=[(0.0, "A"), (1.0, "A")], z_points=[("A", 0.0), ("A", 1.0)]
            )
        ]

        with self.assertRaisesRegex(
            ValueError,
            "The first index of experiment outputs must be the data point "
            r"\(e.g., the time\). Output 'z\[A,0.0\]' has the first index 'A'",
        ):
            parmest.validate_experiment_outputs(
                exp_list[0].get_labeled_model().experiment_outputs
            )

    def test_count_total_experiments_ragged_and_reordered_outputs(self):
        # One residual per measured value, whatever the index structure:
        # y at 2 points + z at 1 point, and outputs indexed (species, t)
        ragged = [
            IndexedOutputExperiment(
                y_points=[(0.0, "A"), (1.0, "A")], z_points=[(0.0, "A")]
            )
        ]
        reordered = [
            IndexedOutputExperiment(
                y_points=[(0.0, "A"), (1.0, "A")], z_points=[("A", 0.0), ("A", 1.0)]
            )
        ]
        self.assertEqual(parmest._count_total_experiments(ragged), 3)
        self.assertEqual(parmest._count_total_experiments(reordered), 4)

    def test_estimator_accepts_time_not_in_first_index(self):
        # Demo-branch resolution of tutor-fix B-05 (upstream: the Estimator
        # raises this ValueError) with tutor-fix B-10 (residuals are counted,
        # one per measured value, so the Estimator no longer applies
        # validate_experiment_outputs): with "SSE" and no measurement errors
        # the Estimator is built and counts the 4 residuals
        exp_list = [
            IndexedOutputExperiment(
                y_points=[(0.0, "A"), (1.0, "A")], z_points=[("A", 0.0), ("A", 1.0)]
            )
        ]

        pest = parmest.Estimator(exp_list, obj_function="SSE")
        self.assertEqual(pest.number_exp, 4)


class HeterogeneousOutputExperiment(Experiment):
    # Measures either y[t] = theta * t or z[t] = 2 * theta * t, so experiments
    # can differ in the output measured and in the number of data points
    def __init__(self, output, data):
        self.output = output
        self.data = dict(data)
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()

        m.T = pyo.Set(initialize=sorted(self.data), ordered=True)
        m.theta = pyo.Var(initialize=1.0, bounds=(-10.0, 10.0))
        m.y = pyo.Var(m.T, initialize=0.0)
        slope = 1.0 if self.output == "y" else 2.0

        @m.Constraint(m.T)
        def y_link(m, t):
            return m.y[t] == slope * m.theta * t

        self.model = m

    def label_model(self):
        m = self.model

        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update((m.y[t], v) for t, v in self.data.items())

        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.theta, pyo.ComponentUID(m.theta))])

        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update((m.y[t], None) for t in self.data)

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


class SineExperiment(Experiment):
    """
    One point of y = sin(k x); the SSE has several local minima in k.
    """

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def get_labeled_model(self):
        m = pyo.ConcreteModel()
        m.k = pyo.Var(initialize=1.0, bounds=(0.1, 10.0))
        m.k.fix()
        m.y_hat = pyo.Var(initialize=0.0)
        m.y_hat_link = pyo.Constraint(expr=m.y_hat == pyo.sin(m.k * self.x))
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y_hat, self.y)])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.k, pyo.ComponentUID(m.k))])
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y_hat, None)])
        return m


def _build_sine_estimator(solver_options=None, noise=0.0):
    # Data from k = 2. A start at k = 6 converges to a worse local minimum
    # near k = 6.2. Noise gives a nonzero covariance at the best start.
    xs = np.linspace(0.2, 3.0, 8)
    ys = np.sin(2.0 * xs) + noise * np.random.default_rng(0).standard_normal(8)
    exp_list = [SineExperiment(x, float(y)) for x, y in zip(xs, ys)]
    return parmest.Estimator(
        exp_list, obj_function="SSE", solver_options=solver_options
    )


_LINEAR_DATA = [(1.0, 2.0), (2.0, 3.0)]


class _FailingStartsEstimator(parmest.Estimator):
    """
    Estimator whose solve fails for chosen starts: a non-optimal termination
    for starts in nonoptimal_starts and an exception for starts in
    exception_starts (keyed by the "theta" start value).
    """

    nonoptimal_starts = ()
    exception_starts = ()

    def _Q_opt(self, theta_vals=None, **kwargs):
        if theta_vals["theta"] in self.nonoptimal_starts:
            return None, None, pyo.TerminationCondition.maxIterations
        if theta_vals["theta"] in self.exception_starts:
            raise RuntimeError("solver failed")
        return super()._Q_opt(theta_vals=theta_vals, **kwargs)


class RaggedOutputExperiment(Experiment):
    # Measures y[t] = theta * t at the times of data_y and z[t] = 2 * theta * t
    # at the times of data_z, which may be a subset (ragged outputs)
    def __init__(self, data_y, data_z, sigma=None):
        self.data_y = dict(data_y)
        self.data_z = dict(data_z)
        self.sigma = sigma
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()

        m.T = pyo.Set(initialize=sorted(set(self.data_y) | set(self.data_z)))
        m.theta = pyo.Var(initialize=1.0, bounds=(-10.0, 10.0))
        m.y = pyo.Var(m.T, initialize=0.0)
        m.z = pyo.Var(m.T, initialize=0.0)

        @m.Constraint(m.T)
        def y_link(m, t):
            return m.y[t] == m.theta * t

        @m.Constraint(m.T)
        def z_link(m, t):
            return m.z[t] == 2.0 * m.theta * t

        self.model = m

    def label_model(self):
        m = self.model

        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update((m.y[t], v) for t, v in self.data_y.items())
        m.experiment_outputs.update((m.z[t], v) for t, v in self.data_z.items())

        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.theta, pyo.ComponentUID(m.theta))])

        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update((y, self.sigma) for y in m.experiment_outputs)

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
class TestHeterogeneousExperiments(unittest.TestCase):
    def test_different_outputs_and_data_points_across_experiments(self):
        # Experiment 0 measures y at 3 times; experiment 1 measures z at 2
        # times. The model is linear in theta, so theta and its covariance
        # equal the exact linear-regression results over the 5 residuals.
        data_y = {1.0: 1.1, 2.0: 1.9, 3.0: 3.2}
        data_z = {1.0: 2.1, 2.0: 3.8}
        exp_list = [
            HeterogeneousOutputExperiment("y", data_y),
            HeterogeneousOutputExperiment("z", data_z),
        ]

        pest = parmest.Estimator(exp_list, obj_function="SSE")
        obj, theta = pest.theta_est()
        cov = pest.cov_est(method="finite_difference")

        J = np.array([t for t in data_y] + [2.0 * t for t in data_z])
        b = np.array(list(data_y.values()) + list(data_z.values()))
        theta_hat = (J @ b) / (J @ J)
        rss = np.sum((b - J * theta_hat) ** 2)
        var_expected = rss / (len(b) - 1) / (J @ J)

        self.assertEqual(parmest._count_total_experiments(exp_list), 5)
        self.assertAlmostEqual(theta["theta"], theta_hat, places=6)
        self.assertAlmostEqual(cov.loc["theta", "theta"], var_expected, places=6)

    def test_ragged_outputs_within_an_experiment(self):
        # One experiment measures y = theta * t at 3 times and
        # z = 2 * theta * t at 2 of them (a missing z value removed). With
        # "SSE" and no measurement errors, sigma^2 = RSS / (N - p) over the
        # N = 5 residuals, and the result equals exact linear regression.
        # The same data must be accepted with and without measurement errors.
        data_y = {1.0: 1.1, 2.0: 1.9, 3.0: 3.2}
        data_z = {1.0: 2.1, 3.0: 6.2}
        exp_list = [RaggedOutputExperiment(data_y, data_z)]

        pest = parmest.Estimator(exp_list, obj_function="SSE")
        obj, theta = pest.theta_est()
        cov = pest.cov_est(method="finite_difference")

        J = np.array([t for t in data_y] + [2.0 * t for t in data_z])
        b = np.array(list(data_y.values()) + list(data_z.values()))
        theta_hat = (J @ b) / (J @ J)
        rss = np.sum((b - J * theta_hat) ** 2)
        var_expected = rss / (len(b) - 1) / (J @ J)

        self.assertEqual(pest.number_exp, 5)
        self.assertAlmostEqual(theta["theta"], theta_hat, places=6)
        self.assertAlmostEqual(cov.loc["theta", "theta"], var_expected, places=6)

        # known sigma = 0.1 for every output: cov = (J^T W J)^-1
        exp_known = [RaggedOutputExperiment(data_y, data_z, sigma=0.1)]
        pest_w = parmest.Estimator(exp_known, obj_function="SSE_weighted")
        obj_w, theta_w = pest_w.theta_est()
        cov_w = pest_w.cov_est(method="finite_difference")
        self.assertAlmostEqual(theta_w["theta"], theta_hat, places=6)
        self.assertAlmostEqual(cov_w.loc["theta", "theta"], 0.1**2 / (J @ J), places=8)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
class TestParmestMultistart(unittest.TestCase):
    def test_sampling_changes_with_different_seed(self):
        pest = _build_estimator(_LINEAR_DATA)
        theta_starts_1 = pest._generate_initial_theta(seed=4, n_starts=5)
        theta_starts_2 = pest._generate_initial_theta(seed=5, n_starts=5)
        self.assertFalse(theta_starts_1.equals(theta_starts_2))

    def test_invalid_bounds_raises(self):
        class InvalidBoundsExperiment(LinearThetaExperiment):
            def create_model(self):
                super().create_model()
                self.model.theta.setlb(2.0)
                self.model.theta.setub(1.0)

        pest = parmest.Estimator(
            [InvalidBoundsExperiment(1.0, 2.0)], obj_function="SSE"
        )
        with self.assertRaisesRegex(
            ValueError,
            r"Each lower bound must be less than or equal to the corresponding "
            r"upper bound\.",
        ):
            pest._generate_initial_theta(seed=1, n_starts=2)

    def test_duplicate_model_theta_names_raises(self):
        class DuplicateThetaExperiment(IndexedThetaExperiment):
            def label_model(self):
                super().label_model()
                # Label one element again, alongside its indexed parent
                m = self.model
                m.unknown_parameters[m.theta["a"]] = pyo.ComponentUID(m.theta["a"])

        pest = parmest.Estimator(
            [DuplicateThetaExperiment(1.0, 2.0)], obj_function="SSE"
        )
        with self.assertRaisesRegex(
            ValueError,
            r"Duplicate theta names are not allowed: "
            r"\['theta\[a\]', 'theta\[b\]', 'theta\[a\]'\]",
        ):
            pest._generate_initial_theta(seed=1, n_starts=2)

    def test_user_supplied_names_mismatch_raises(self):
        pest = _build_estimator(_LINEAR_DATA)
        starts = pd.DataFrame([[1.0, 2.0]], columns=["theta", "extra"])
        with self.assertRaisesRegex(
            ValueError,
            r"Provided theta values \['theta', 'extra'\] do not match "
            r"expected theta names \['theta'\]\.",
        ):
            pest.theta_est_multistart(user_supplied_vals=starts)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_state_isolation_between_starts(self):
        pest = _build_estimator(_LINEAR_DATA)
        starts = pd.DataFrame({"theta": [-9.0, 9.0]})
        multistart_result, _, _ = pest.theta_est_multistart(user_supplied_vals=starts)
        # Initial starts should remain exactly as supplied.
        self.assertAlmostEqual(multistart_result.loc[0, "theta"], -9.0, places=12)
        self.assertAlmostEqual(multistart_result.loc[1, "theta"], 9.0, places=12)
        # Both starts reach the same optimum (no state leaks between starts)
        self.assertAlmostEqual(
            multistart_result.loc[0, "converged_theta"],
            multistart_result.loc[1, "converged_theta"],
            places=8,
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_initialize_states_at_start_theta(self):
        # Each Experiment builds y at its own theta (y = y_data); after the
        # initialization y must be consistent with the start theta instead
        pest = _build_estimator(_LINEAR_DATA)
        model = pest._create_scenario_blocks(theta_vals={"theta": 5.0})
        for i, (x, y) in enumerate(_LINEAR_DATA):
            self.assertAlmostEqual(pyo.value(model.exp_scenarios[i].y), y)

        termination = pest._initialize_scenario_states(model)

        self.assertEqual(termination, pyo.TerminationCondition.optimal)
        for i, (x, y) in enumerate(_LINEAR_DATA):
            block = model.exp_scenarios[i]
            self.assertAlmostEqual(pyo.value(block.y), 5.0 + x, places=6)
            # theta keeps its value and is free again for the estimation
            self.assertAlmostEqual(pyo.value(block.theta), 5.0)
            self.assertFalse(block.theta.fixed)
            self.assertFalse(block.Total_Cost_Objective.active)
        self.assertTrue(model.Obj.active)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_initialize_states_failure_restores_values(self):
        class BoundedOutputExperiment(LinearThetaExperiment):
            def create_model(self):
                super().create_model()
                # y = theta + x cannot exceed 4, so theta = 9 is infeasible
                self.model.y.setub(4.0)

        pest = parmest.Estimator(
            [BoundedOutputExperiment(x, y) for x, y in _LINEAR_DATA], obj_function="SSE"
        )
        model = pest._create_scenario_blocks(theta_vals={"theta": 9.0})

        termination = pest._initialize_scenario_states(model)

        self.assertNotEqual(termination, pyo.TerminationCondition.optimal)
        for i, (x, y) in enumerate(_LINEAR_DATA):
            block = model.exp_scenarios[i]
            self.assertAlmostEqual(pyo.value(block.y), y)
            self.assertAlmostEqual(pyo.value(block.theta), 9.0)
            self.assertFalse(block.theta.fixed)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_multistart_records_initialization(self):
        pest = _build_estimator(_LINEAR_DATA)
        starts = pd.DataFrame({"theta": [-9.0, 9.0]})

        result, _, _ = pest.theta_est_multistart(user_supplied_vals=starts)
        self.assertEqual(list(result["initialization_termination"]), ["optimal"] * 2)

        result_off, _, _ = pest.theta_est_multistart(
            user_supplied_vals=starts, initialize_states=False
        )
        self.assertEqual(list(result_off["initialization_termination"]), [None] * 2)
        # Both settings reach the same optimum on this convex problem
        self.assertAlmostEqual(
            result.loc[0, "converged_theta"],
            result_off.loc[0, "converged_theta"],
            places=6,
        )

    def test_indexed_unknown_parameters_supported_in_sampling(self):
        pest = _build_indexed_theta_estimator(_LINEAR_DATA)
        theta_starts = pest._generate_initial_theta(seed=10, n_starts=3)
        self.assertEqual(list(theta_starts.columns), ["theta[a]", "theta[b]"])

    def test_user_supplied_duplicate_names_raises(self):
        pest = _build_indexed_theta_estimator(_LINEAR_DATA)
        starts = pd.DataFrame([[0.3, 4.2]], columns=["theta[a]", "theta[a]"])
        with self.assertRaisesRegex(
            ValueError,
            r"Duplicate theta names are not allowed: "
            r"\['theta\[a\]', 'theta\[a\]'\]",
        ):
            pest._generate_initial_theta(user_supplied_vals=starts)

    def test_user_supplied_dict_matches_dataframe(self):
        pest = _build_indexed_theta_estimator(_LINEAR_DATA)
        from_dict = pest._generate_initial_theta(
            user_supplied_vals={"theta[b]": [0.3, 0.4], "theta[a]": [4.2, 4.1]}
        )
        from_df = pest._generate_initial_theta(
            user_supplied_vals=pd.DataFrame(
                {"theta[a]": [4.2, 4.1], "theta[b]": [0.3, 0.4]}
            )
        )
        pd.testing.assert_frame_equal(from_dict, from_df)

    def test_user_supplied_dict_of_scalars_is_one_start(self):
        pest = _build_indexed_theta_estimator(_LINEAR_DATA)
        theta_starts = pest._generate_initial_theta(
            user_supplied_vals={"theta[a]": 4.2, "theta[b]": 0.3}
        )
        self.assertEqual(len(theta_starts), 1)
        self.assertEqual(theta_starts.loc[0, "theta[a]"], 4.2)
        self.assertEqual(theta_starts.loc[0, "theta[b]"], 0.3)

    def test_user_supplied_dict_unequal_lengths_raises(self):
        pest = _build_indexed_theta_estimator(_LINEAR_DATA)
        with self.assertRaisesRegex(
            ValueError,
            r"Each theta in user_supplied_vals must have the same number of "
            r"starting values\.",
        ):
            pest._generate_initial_theta(
                user_supplied_vals={"theta[a]": [4.2, 4.1], "theta[b]": [0.3]}
            )

    def test_user_supplied_dict_names_checked_before_lengths(self):
        pest = _build_indexed_theta_estimator(_LINEAR_DATA)
        with self.assertRaisesRegex(ValueError, r"do not match expected theta names"):
            pest._generate_initial_theta(
                user_supplied_vals={"theta[a]": [4.2, 4.1], "theta[c]": [0.3]}
            )

    def test_user_supplied_invalid_type_raises(self):
        pest = _build_estimator(_LINEAR_DATA)
        with self.assertRaisesRegex(
            TypeError, r"user_supplied_vals must be a dict or a pandas DataFrame\."
        ):
            pest._generate_initial_theta(user_supplied_vals=[[1.0], [2.0]])

    def test_user_supplied_outside_bounds_raises(self):
        pest = _build_estimator(_LINEAR_DATA)
        for vals in ([11.0], [np.nan], [np.inf]):
            with self.assertRaisesRegex(
                ValueError,
                r"user_supplied_vals must be finite and within the theta bounds\.",
            ):
                pest._generate_initial_theta(user_supplied_vals={"theta": vals})

    def test_user_supplied_dataframe_index_is_reset(self):
        # Results are filled by row position, so the user's index is dropped
        pest = _build_estimator(_LINEAR_DATA)
        starts = pd.DataFrame({"theta": [-9.0, 9.0]}, index=["first", "second"])
        theta_starts = pest._generate_initial_theta(user_supplied_vals=starts)
        self.assertEqual(list(theta_starts.index), [0, 1])
        self.assertEqual(theta_starts["theta"].tolist(), [-9.0, 9.0])

    def test_sample_initial_theta_without_estimator(self):
        lower_bound = np.array([0.0, -1.0])
        upper_bound = np.array([1.0, 1.0])
        for method in parmest.MultistartSamplingMethod:
            samples = parmest._sample_initial_theta(
                method, 8, lower_bound, upper_bound, seed=0
            )
            self.assertEqual(samples.shape, (8, 2))
            self.assertTrue((samples >= lower_bound).all())
            self.assertTrue((samples <= upper_bound).all())

    def test_sampling_is_deterministic_for_enum_or_string(self):
        # Same seed, so an Enum and its string value give the same starts
        pest = _build_estimator(_LINEAR_DATA)
        for method in parmest.MultistartSamplingMethod:
            from_enum = pest._generate_initial_theta(
                seed=3, n_starts=4, multistart_sampling_method=method
            )
            from_str = pest._generate_initial_theta(
                seed=3, n_starts=4, multistart_sampling_method=method.value
            )
            pd.testing.assert_frame_equal(from_enum, from_str)

    def test_default_sampling_method_is_uniform_random(self):
        pest = _build_estimator(_LINEAR_DATA)
        from_default = pest._generate_initial_theta(seed=3, n_starts=4)
        from_uniform = pest._generate_initial_theta(
            seed=3, n_starts=4, multistart_sampling_method="uniform_random"
        )
        pd.testing.assert_frame_equal(from_default, from_uniform)

    def test_n_starts_not_integer_raises(self):
        pest = _build_estimator(_LINEAR_DATA)
        with self.assertRaisesRegex(TypeError, r"n_starts must be an integer\."):
            pest._generate_initial_theta(seed=1, n_starts=2.0)

    def test_n_starts_numpy_integer_and_bool(self):
        pest = _build_estimator(_LINEAR_DATA)
        theta_starts = pest._generate_initial_theta(seed=1, n_starts=np.int64(3))
        self.assertEqual(len(theta_starts), 3)
        with self.assertRaisesRegex(TypeError, r"n_starts must be an integer\."):
            pest._generate_initial_theta(seed=1, n_starts=True)

    def test_multistart_table_placeholders_are_missing(self):
        table = parmest._build_multistart_table(pd.DataFrame({"theta": [1.0, 2.0]}))
        result_columns = [
            "converged_theta",
            "final_objective",
            "solver_termination",
            "initialization_termination",
            "solve_time",
        ]
        self.assertEqual(list(table.columns), ["theta"] + result_columns)
        self.assertTrue(table[result_columns].isna().all().all())

    def test_n_starts_not_positive_raises(self):
        pest = _build_estimator(_LINEAR_DATA)
        with self.assertRaisesRegex(
            ValueError, r"n_starts must be greater than zero\."
        ):
            pest._generate_initial_theta(seed=1, n_starts=0)

    def test_equal_bounds_warns(self):
        class EqualBoundsExperiment(LinearThetaExperiment):
            def create_model(self):
                super().create_model()
                self.model.theta.setlb(2.0)
                self.model.theta.setub(2.0)

        pest = parmest.Estimator(
            [EqualBoundsExperiment(x=x, y=y) for x, y in _LINEAR_DATA],
            obj_function="SSE",
        )
        with self.assertLogs(parmest.logger.name, level="WARNING") as logs:
            theta_starts = pest._generate_initial_theta(seed=1, n_starts=2)
        self.assertEqual(
            logs.output,
            [
                f"WARNING:{parmest.logger.name}:Theta ['theta'] has equal lower and "
                "upper bounds. Fix it instead of estimating it, or widen its bounds."
            ],
        )
        self.assertEqual(theta_starts["theta"].tolist(), [2.0, 2.0])

    def test_user_supplied_empty_raises(self):
        pest = _build_estimator(_LINEAR_DATA)
        with self.assertRaisesRegex(
            ValueError, r"user_supplied_vals must contain at least one starting value\."
        ):
            pest._generate_initial_theta(user_supplied_vals={"theta": []})

    def test_invalid_sampling_method_raises(self):
        pest = _build_estimator(_LINEAR_DATA)
        with self.assertRaisesRegex(
            ValueError,
            r"Invalid multistart_sampling_method: 'bad_method'\. Choose from: "
            r"\['uniform_random', 'latin_hypercube', 'sobol_sampling'\]\.",
        ):
            pest._generate_initial_theta(
                seed=1, n_starts=2, multistart_sampling_method="bad_method"
            )

    def test_sampling_method_with_user_supplied_vals_warns(self):
        pest = _build_estimator(_LINEAR_DATA)
        starts = pd.DataFrame({"theta": [-9.0, 9.0]})
        log = io.StringIO()
        with LoggingIntercept(log, "pyomo.contrib.parmest", logging.WARNING):
            theta_starts = pest._generate_initial_theta(
                multistart_sampling_method="latin_hypercube", user_supplied_vals=starts
            )
        self.assertIn(
            "multistart_sampling_method is ignored when user_supplied_vals "
            "is given.",
            log.getvalue(),
        )
        # The user-supplied starts are used, not sampled ones
        self.assertEqual(theta_starts["theta"].tolist(), [-9.0, 9.0])

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_estimator_state_after_multistart_is_best_start(self):
        pest = _build_sine_estimator(noise=0.02)
        # Best start first, so leftover state from the last solve is detected
        starts = pd.DataFrame({"k": [2.3, 6.0]})
        multistart_result, best_theta, best_obj = pest.theta_est_multistart(
            user_supplied_vals=starts
        )
        self.assertAlmostEqual(multistart_result.loc[1, "converged_k"], 6.18, places=1)
        self.assertAlmostEqual(best_theta["k"], 2.0, delta=0.01)
        self.assertLess(best_obj, multistart_result.loc[1, "final_objective"])
        # The best start's solution is restored as-is, not solved again.
        self.assertEqual(pest.estimated_theta, best_theta)
        self.assertEqual(pest.obj_value, best_obj)
        self.assertEqual(
            pyo.value(pest.ef_instance.parmest_theta["k"]), best_theta["k"]
        )
        # cov_est must match a run whose only start is the best one.
        # reduced_hessian uses ef_instance; finite_difference uses
        # estimated_theta.
        ref = _build_sine_estimator(noise=0.02)
        ref.theta_est_multistart(user_supplied_vals=pd.DataFrame({"k": [2.3]}))
        methods = ["finite_difference"]
        if parmest.inverse_reduced_hessian_available:
            methods.append("reduced_hessian")
        for method in methods:
            np.testing.assert_allclose(
                pest.cov_est(method=method).to_numpy(),
                ref.cov_est(method=method).to_numpy(),
                rtol=1e-6,
                err_msg=method,
            )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_file_name_writes_results(self):
        pest = _build_estimator(_LINEAR_DATA)
        with TempfileManager.new_context() as tempfiles:
            file_name = os.path.join(tempfiles.mkdtemp(), "multistart.csv")
            multistart_result, _, _ = pest.theta_est_multistart(
                user_supplied_vals={"theta": [-1.0, 1.0]}, file_name=file_name
            )
            saved = pd.read_csv(file_name)
        self.assertEqual(list(saved.columns), list(multistart_result.columns))
        np.testing.assert_allclose(
            saved["final_objective"], multistart_result["final_objective"]
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_some_starts_fail(self):
        # Start -9 is not optimal and start 0 raises, so the best start is the
        # only optimal one (9), and the failed starts are recorded, not raised
        exp_list = [LinearThetaExperiment(x, y) for x, y in _LINEAR_DATA]
        pest = _FailingStartsEstimator(exp_list, obj_function="SSE")
        pest.nonoptimal_starts = (-9.0,)
        pest.exception_starts = (0.0,)
        log = io.StringIO()
        with LoggingIntercept(log, "pyomo.contrib.parmest", logging.WARNING):
            multistart_result, best_theta, best_obj = pest.theta_est_multistart(
                user_supplied_vals={"theta": [-9.0, 0.0, 9.0]}
            )
        self.assertEqual(
            multistart_result["solver_termination"].tolist(),
            [
                str(pyo.TerminationCondition.maxIterations),
                "exception: solver failed",
                str(pyo.TerminationCondition.optimal),
            ],
        )
        self.assertTrue(multistart_result["final_objective"][:2].isna().all())
        self.assertTrue(multistart_result["converged_theta"][:2].isna().all())
        self.assertIn("Start 1 raised an exception: solver failed", log.getvalue())
        self.assertAlmostEqual(best_theta["theta"], 1.0, places=6)
        self.assertAlmostEqual(
            best_obj, multistart_result.loc[2, "final_objective"], places=12
        )
        self.assertEqual(pest.estimated_theta, best_theta)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_all_starts_fail_returns_none_and_keeps_state(self):
        # best_theta is None only when every start fails
        pest = _build_sine_estimator(solver_options={"max_iter": 1})
        # Earlier state is kept when no start converges
        pest.estimated_theta = {"k": 1.23}
        pest.obj_value = 4.56
        log = io.StringIO()
        with LoggingIntercept(log, "pyomo.contrib.parmest", logging.WARNING):
            multistart_result, best_theta, best_obj = pest.theta_est_multistart(
                n_starts=3, seed=3
            )
        self.assertTrue(
            (
                multistart_result["solver_termination"]
                == str(pyo.TerminationCondition.maxIterations)
            ).all()
        )
        self.assertTrue(multistart_result["final_objective"].isna().all())
        self.assertIsNone(best_theta)
        self.assertTrue(np.isnan(best_obj))
        self.assertIn("None of the 3 starts terminated optimally.", log.getvalue())
        self.assertEqual(pest.estimated_theta, {"k": 1.23})
        self.assertEqual(pest.obj_value, 4.56)


class AffineTwoThetaExperiment(Experiment):
    def __init__(self, x, y):
        self.x_data = x
        self.y_data = y
        self.model = None

    def create_model(self):
        m = pyo.ConcreteModel()
        m.theta_a = pyo.Var(initialize=1.0, bounds=(0.0, 4.0))
        m.theta_b = pyo.Var(initialize=0.0, bounds=(-3.0, 3.0))
        m.x = pyo.Param(initialize=float(self.x_data), mutable=False)
        m.y = pyo.Var(initialize=float(self.y_data))
        m.eq = pyo.Constraint(expr=m.y == m.theta_a * m.x + m.theta_b)
        self.model = m

    def label_model(self):
        m = self.model
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, float(self.y_data))])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update(
            [
                (m.theta_a, pyo.ComponentUID(m.theta_a)),
                (m.theta_b, pyo.ComponentUID(m.theta_b)),
            ]
        )
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, None)])

    def get_labeled_model(self):
        self.create_model()
        self.label_model()
        return self.model


class _InitRecordingEstimator(parmest.Estimator):
    """
    Estimator that records the initial theta values of each profile solve and
    the number of theta_est_multistart calls.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.profile_theta_inits = []
        self.n_multistart_calls = 0

    def theta_est_multistart(self, *args, **kwargs):
        self.n_multistart_calls += 1
        return super().theta_est_multistart(*args, **kwargs)

    def _Q_opt(self, *args, **kwargs):
        if kwargs.get("fixed_theta_values"):
            self.profile_theta_inits.append(dict(kwargs["theta_vals"]))
        return super()._Q_opt(*args, **kwargs)


class SlowDecayExperiment(Experiment):
    # y_i = A exp(-k t_i) with k ~ 1.5e-6 and t up to 1e5: k is much smaller
    # than IPOPT's default bound_push (0.01) from its zero lower bound, and
    # for k >= 0.01 every y is ~0, a plateau of the objective
    T = np.linspace(1e4, 1e5, 10)
    Y = 1.0 * np.exp(-1.5e-6 * T) + np.random.default_rng(3).normal(0, 0.005, 10)
    SIGMA = 0.005

    def __init__(self, k_init):
        self.k_init = k_init

    def get_labeled_model(self):
        m = pyo.ConcreteModel()
        m.A = pyo.Var(initialize=1.0, bounds=(0.1, 10.0))
        m.k = pyo.Var(initialize=self.k_init, bounds=(0.0, 5.0))
        m.I = pyo.RangeSet(0, len(self.T) - 1)
        m.y = pyo.Var(m.I, initialize=0.9)
        m.c = pyo.Constraint(
            m.I, rule=lambda m, i: m.y[i] == m.A * pyo.exp(-m.k * self.T[i])
        )
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update((m.y[i], float(self.Y[i])) for i in m.I)
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update((v, pyo.ComponentUID(v)) for v in (m.A, m.k))
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update((m.y[i], self.SIGMA) for i in m.I)
        return m

    @classmethod
    def profile_obj(cls, A):
        # independent profile: 0.5 * chi^2 minimized over k by scipy
        def obj(log_k):
            r = (cls.Y - A * np.exp(-np.exp(log_k) * cls.T)) / cls.SIGMA
            return 0.5 * np.sum(r**2)

        res = scipy.optimize.minimize_scalar(
            obj,
            bounds=(np.log(1e-9), np.log(1e-4)),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return res.fun


def _build_two_theta_estimator(
    estimator_class=parmest.Estimator, obj_function="SSE", **kwargs
):
    # Data lie exactly on y = 2x + 1, so theta_hat = (2, 1) and, with
    # theta_a fixed at a, the profiled optimum is theta_b = 5 - 2a.
    exp_list = [
        AffineTwoThetaExperiment(1.0, 3.0),
        AffineTwoThetaExperiment(2.0, 5.0),
        AffineTwoThetaExperiment(3.0, 7.0),
    ]
    return estimator_class(exp_list, obj_function=obj_function, **kwargs)


def _build_rooney_biegler_estimator(estimator_class=parmest.Estimator):
    from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
        RooneyBieglerExperiment,
    )

    data = pd.DataFrame(
        data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
        columns=["hour", "y"],
    )
    return estimator_class(
        [RooneyBieglerExperiment(data.loc[i, :]) for i in range(data.shape[0])],
        obj_function="SSE",
    )


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
class TestParmestProfileLikelihood(unittest.TestCase):
    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_likelihood_results(self):
        pest = _build_two_theta_estimator()
        prof, intervals, _, obj_hat = pest.profile_likelihood(
            "theta_a",
            alphas=[0.9, 0.95],
            grid=[1.2, 2.4, 2.0],
            theta_hat={"theta_a": 2.0, "theta_b": 1.0},
            obj_hat=0.0,
        )
        self.assertEqual(prof.index.names, ["profiled_theta", "theta_value"])
        self.assertEqual(
            list(prof.columns),
            [
                "obj",
                "status",
                "success",
                "solve_time",
                "lr_stat",
                0.9,
                0.95,
                "theta_a",
                "theta_b",
            ],
        )
        self.assertEqual(intervals.index.names, ["profiled_theta", "alpha"])
        self.assertEqual(
            list(intervals.columns),
            [
                "theta_hat",
                "lower",
                "upper",
                "threshold",
                "lower_bounded",
                "upper_bounded",
            ],
        )
        self.assertEqual(list(intervals.index), [("theta_a", 0.9), ("theta_a", 0.95)])
        # The user grid is sorted
        prof = prof.loc["theta_a"]
        self.assertEqual(prof.index.tolist(), [1.2, 2.0, 2.4])
        self.assertTrue(prof["success"].all())
        # theta_a is fixed at each grid value, and theta_b is re-estimated
        np.testing.assert_allclose(prof["theta_a"], prof.index)
        np.testing.assert_allclose(prof["theta_b"], 5.0 - 2.0 * prof.index, atol=1e-6)
        # The baseline is the profile minimum
        self.assertAlmostEqual(prof["obj"].min(), obj_hat, places=8)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_warmstart_neighbor_values_used(self):
        # theta_hat["theta_b"] is deliberately off (0.0 instead of 1.0) so that
        # warm-started initial values are distinguishable from theta_hat.
        theta_hat = {"theta_a": 2.0, "theta_b": 0.0}
        grid = [2.0, 2.1, 2.2]

        pest = _build_two_theta_estimator(_InitRecordingEstimator)
        pest.profile_likelihood(
            "theta_a", grid=grid, theta_hat=theta_hat, obj_hat=0.0, warmstart="neighbor"
        )
        inits = pest.profile_theta_inits
        self.assertEqual([init["theta_a"] for init in inits], grid)
        # First solve starts from theta_hat; each later solve starts from the
        # previous converged point (theta_b = 5 - 2 * theta_a).
        self.assertEqual(inits[0]["theta_b"], 0.0)
        self.assertAlmostEqual(inits[1]["theta_b"], 1.0, places=6)
        self.assertAlmostEqual(inits[2]["theta_b"], 0.8, places=6)

        pest = _build_two_theta_estimator(_InitRecordingEstimator)
        pest.profile_likelihood(
            "theta_a", grid=grid, theta_hat=theta_hat, obj_hat=0.0, warmstart="none"
        )
        self.assertEqual(
            [init["theta_b"] for init in pest.profile_theta_inits], [0.0, 0.0, 0.0]
        )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_copy_scenario_values_warm_starts_states(self):
        pest = _build_two_theta_estimator()
        # Solved model with theta_a fixed at 2.4 (theta_b = 5 - 2 * 2.4 = 0.2)
        pest._Q_opt(
            theta_vals={"theta_a": 2.4, "theta_b": 0.0},
            fixed_theta_values={"theta_a": 2.4},
        )
        source = pest.ef_instance
        # New model for the next grid value; its states are the Experiment's
        target = pest._create_scenario_blocks(
            theta_vals={"theta_a": 2.6, "theta_b": 0.2},
            fixed_theta_values={"theta_a": 2.6},
        )

        pest._copy_scenario_values(source, target)

        for i, x in enumerate([1.0, 2.0, 3.0]):
            block = target.exp_scenarios[i]
            # free states and thetas come from the previous solution
            self.assertAlmostEqual(pyo.value(block.y), 2.4 * x + 0.2, places=6)
            self.assertAlmostEqual(pyo.value(block.theta_b), 0.2, places=6)
            # the fixed (profiled) theta keeps the new grid value
            self.assertEqual(pyo.value(block.theta_a), 2.6)
            self.assertTrue(block.theta_a.fixed)
            self.assertAlmostEqual(target._parmest_experiment_theta[i, "theta_a"], 2.4)

        # The initialization then makes the states consistent with 2.6
        pest._initialize_scenario_states(target)
        for i, x in enumerate([1.0, 2.0, 3.0]):
            block = target.exp_scenarios[i]
            self.assertAlmostEqual(pyo.value(block.y), 2.6 * x + 0.2, places=6)
            self.assertFalse(block.theta_b.fixed)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_initialize_states_same_profile(self):
        kwargs = dict(
            grid=[1.6, 2.0, 2.4],
            theta_hat={"theta_a": 2.0, "theta_b": 1.0},
            obj_hat=0.0,
        )
        for warmstart in ("neighbor", "none"):
            prof_on, _, _, _ = _build_two_theta_estimator().profile_likelihood(
                "theta_a", warmstart=warmstart, **kwargs
            )
            prof_off, _, _, _ = _build_two_theta_estimator().profile_likelihood(
                "theta_a", warmstart=warmstart, initialize_states=False, **kwargs
            )
            np.testing.assert_allclose(
                prof_on["obj"].to_numpy(), prof_off["obj"].to_numpy(), atol=1e-8
            )
            np.testing.assert_allclose(
                prof_on["theta_b"].to_numpy(), prof_off["theta_b"].to_numpy(), atol=1e-6
            )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_failure_recorded_continue(self):
        pest = _build_two_theta_estimator()
        # theta_a = 5.0 is outside the model bounds (0, 4), so that solve
        # fails while the neighboring grid points still succeed.
        with LoggingIntercept(level=logging.WARNING) as LOG:
            prof, _, _, _ = pest.profile_likelihood(
                "theta_a",
                grid=[1.9, 5.0, 2.1],
                theta_hat={"theta_a": 2.0, "theta_b": 1.0},
                obj_hat=0.0,
            )
        self.assertIn("outside the bounds", LOG.getvalue())

        prof = prof.loc["theta_a"]
        self.assertEqual(len(prof), 4)
        self.assertIn("exception", str(prof.loc[5.0, "status"]))
        self.assertFalse(bool(prof.loc[5.0, "success"]))
        self.assertTrue(np.isnan(prof.loc[5.0, "obj"]))
        self.assertTrue(prof.drop(index=5.0)["success"].all())

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_nonoptimal_point_records_termination(self):
        pest = _build_two_theta_estimator(solver_options={"max_iter": 1})
        # Solves that stop at the iteration limit are recorded with their
        # termination condition, not as exceptions.
        prof, intervals, _, _ = pest.profile_likelihood(
            "theta_a",
            grid=[1.9, 2.1],
            theta_hat={"theta_a": 2.0, "theta_b": 1.0},
            obj_hat=0.0,
        )
        self.assertEqual(len(prof), 3)
        self.assertTrue(
            (prof["status"] == str(pyo.TerminationCondition.maxIterations)).all()
        )
        self.assertFalse(prof["success"].any())
        self.assertTrue(prof["obj"].isna().all())
        # With every solve failed, no point is in the region and no interval
        # is bounded
        self.assertFalse(prof[0.95].any())
        self.assertTrue(intervals[["lower", "upper"]].isna().all().all())
        self.assertFalse(intervals["lower_bounded"].any())
        self.assertFalse(intervals["upper_bounded"].any())

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_keeps_small_theta_warm_start(self):
        # theta_hat from a fit that keeps k's start (small bound_push)
        fit = parmest.Estimator(
            [SlowDecayExperiment(1.5e-6)],
            obj_function="SSE_weighted",
            solver_options={"bound_push": 1e-10, "bound_frac": 1e-10},
        )
        obj_hat, theta_hat = fit.theta_est()
        self.assertLess(theta_hat["k"], 1e-5)

        # the profile with default solver options must stay in that basin
        pest = parmest.Estimator(
            [SlowDecayExperiment(1.5e-6)], obj_function="SSE_weighted"
        )
        grid = [0.98, 0.99, 1.01, 1.02]
        with LoggingIntercept(
            module="pyomo.contrib.parmest", level=logging.WARNING
        ) as LOG:
            prof, intervals, _, _ = pest.profile_likelihood(
                "A", grid=grid, theta_hat=dict(theta_hat), obj_hat=obj_hat
            )
        self.assertNotIn("is not valid", LOG.getvalue())
        self.assertIsNone(pest.solver_options)
        # lr_stat at theta_hat is 0 (S = 1: lr_stat = 2 (obj - obj_hat))
        center = prof.loc["A"].index[
            np.argmin(np.abs(prof.loc["A"].index - theta_hat["A"]))
        ]
        self.assertAlmostEqual(prof.loc[("A", center), "lr_stat"], 0.0, places=4)
        # each row equals the independently minimized profile objective
        for a in grid:
            self.assertAlmostEqual(
                prof.loc[("A", a), "obj"] / SlowDecayExperiment.profile_obj(a),
                1.0,
                places=5,
            )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_invalid_center_row_warns(self):
        # A user who forces IPOPT's default bound_push gets the plateau
        # again; the row at theta_hat then shows the profile is not valid
        fit = parmest.Estimator(
            [SlowDecayExperiment(1.5e-6)],
            obj_function="SSE_weighted",
            solver_options={"bound_push": 1e-10, "bound_frac": 1e-10},
        )
        obj_hat, theta_hat = fit.theta_est()
        pest = parmest.Estimator(
            [SlowDecayExperiment(1.5e-6)],
            obj_function="SSE_weighted",
            solver_options={"bound_push": 0.01, "bound_frac": 0.01},
        )
        with LoggingIntercept(
            module="pyomo.contrib.parmest", level=logging.WARNING
        ) as LOG:
            pest.profile_likelihood(
                "A", grid=[0.99, 1.01], theta_hat=dict(theta_hat), obj_hat=obj_hat
            )
        self.assertIn("so the profile of 'A' is not valid", LOG.getvalue())

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_warm_start_with_active_bound_logs_no_bound_warning(self):
        # With theta_a fixed at a, the profiled optimum is theta_b = 5 - 2a,
        # so for a <= 1 theta_b sits on its upper bound 3. IPOPT returns it
        # up to 1e-8 * 3 past the bound (bound relaxation); that solution is
        # the warm start of the next grid value, and setting it on the bounded
        # theta logged "outside the bounds" (W1002) warnings.
        pest = _build_two_theta_estimator()
        with LoggingIntercept(module="pyomo.core", level=logging.WARNING) as LOG:
            prof, _, _, _ = pest.profile_likelihood(
                "theta_a", grid=[0.0, 0.5, 1.0, 1.5, 2.5]
            )
        self.assertNotIn("outside the bounds", LOG.getvalue())
        self.assertTrue(prof["success"].all())
        # the profile is the exact one: theta_b = min(5 - 2a, 3) and
        # obj = (1/3) * 0.5 * sum(((2 - a) x + 1 - theta_b)^2), x = 1, 2, 3
        for a in (0.0, 0.5, 1.0, 1.5, 2.5):
            b = min(5 - 2 * a, 3.0)
            obj = sum(((2 - a) * x + 1 - b) ** 2 for x in (1, 2, 3)) / 6
            self.assertAlmostEqual(prof.loc[("theta_a", a), "obj"], obj, places=6)

    def test_profile_auto_grid_from_bounds(self):
        pest = _build_two_theta_estimator()
        # theta_a bounds are (0, 4)
        grid = pest._build_profile_grid(
            profiled_theta="theta_a",
            grid=None,
            n_grid=5,
            model=pest._create_parmest_model(0),
        )
        self.assertEqual(grid.tolist(), [0.0, 1.0, 2.0, 3.0, 4.0])

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_baseline_from_multistart(self):
        pest = _build_two_theta_estimator(_InitRecordingEstimator)
        prof, _, _, obj_hat = pest.profile_likelihood(
            profiled_theta="theta_a",
            n_grid=5,
            use_multistart_for_baseline=True,
            baseline_multistart_kwargs={
                "n_starts": 3,
                "multistart_sampling_method": "uniform_random",
                "seed": 7,
            },
        )
        self.assertEqual(pest.n_multistart_calls, 1)
        self.assertTrue(np.isfinite(obj_hat))
        self.assertGreaterEqual(prof.shape[0], 1)

    @parameterized.expand([("SSE", None), ("SSE_weighted", 0.5)])
    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_lr_stat_is_likelihood_ratio(self, obj_function, sigma):
        from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
            RooneyBieglerExperiment,
        )

        data = pd.DataFrame(
            data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
            columns=["hour", "y"],
        )
        pest = parmest.Estimator(
            [
                RooneyBieglerExperiment(data.loc[i, :], measure_error=sigma)
                for i in range(data.shape[0])
            ],
            obj_function=obj_function,
        )
        prof, _, theta_hat, _ = pest.profile_likelihood(
            "asymptote", grid=[16.0, 18.0, 22.0]
        )
        self.assertTrue(prof["success"].all())

        # Independent calculation from the model y = a * (1 - exp(-b * t))
        t, y = data["hour"].to_numpy(float), data["y"].to_numpy(float)

        def ssr(a, b):
            return np.sum((y - a * (1 - np.exp(-b * t))) ** 2)

        ssr_hat = ssr(theta_hat["asymptote"], theta_hat["rate_constant"])
        ssr_prof = np.array(
            [ssr(a, b) for a, b in zip(prof["asymptote"], prof["rate_constant"])]
        )
        if obj_function == "SSE":
            # unknown variance profiled out: N * log(SSR / SSR_hat)
            expected = len(y) * np.log(ssr_prof / ssr_hat)
        else:
            # known variance: (SSR - SSR_hat) / sigma^2
            expected = (ssr_prof - ssr_hat) / sigma**2
        np.testing.assert_allclose(prof["lr_stat"], expected, rtol=1e-6, atol=1e-8)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_lr_stat_undefined_for_custom_objective(self):
        pest = _build_two_theta_estimator(obj_function=parmest.SSE)
        with LoggingIntercept(level=logging.WARNING) as LOG:
            prof, _, _, _ = pest.profile_likelihood(
                "theta_a",
                grid=[1.9, 2.1],
                theta_hat={"theta_a": 2.0, "theta_b": 1.0},
                obj_hat=0.0,
            )
        self.assertIn(
            "profile_likelihood: lr_stat is only defined for the 'SSE' and "
            "'SSE_weighted' objectives without regularization, so it is set to "
            "NaN.",
            LOG.getvalue(),
        )
        self.assertTrue(prof["success"].all())
        self.assertTrue(prof["lr_stat"].isna().all())

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_lr_stat_perfect_fit(self):
        # The data lie exactly on the model, so SSE_hat = 0 and the likelihood
        # ratio is not defined for the SSE objective.
        pest = _build_two_theta_estimator()
        with LoggingIntercept(level=logging.WARNING) as LOG:
            prof, _, _, _ = pest.profile_likelihood(
                "theta_a",
                grid=[1.9, 2.1],
                theta_hat={"theta_a": 2.0, "theta_b": 1.0},
                obj_hat=0.0,
            )
        self.assertIn(
            "profile_likelihood: the baseline objective is zero (a perfect "
            "fit), so lr_stat is not defined for the 'SSE' objective and is "
            "set to NaN.",
            LOG.getvalue(),
        )
        self.assertTrue(prof["success"].all())
        self.assertTrue(prof["lr_stat"].isna().all())

    def test_split_grid_at_center(self):
        pest = _build_two_theta_estimator()
        branches = pest._split_grid_at_center([1.0, 1.5, 2.0, 2.5, 3.0], center=2.0)
        self.assertEqual(branches, [[2.0, 2.5, 3.0], [1.5, 1.0]])
        # Grid values are rounded, so center may differ slightly from the grid
        # value; the closest grid value still starts the upper side.
        branches = pest._split_grid_at_center([1.0, 2.0, 3.0], center=2.0 + 1e-15)
        self.assertEqual(branches, [[2.0, 3.0], [1.0]])
        # A side with no values is left out.
        branches = pest._split_grid_at_center([2.0, 2.5], center=2.0)
        self.assertEqual(branches, [[2.0, 2.5]])

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_failures_stop_only_one_side(self):
        pest = _build_two_theta_estimator()
        # theta_hat is near the upper bound of theta_a (4.0): the solve at
        # 4.2 fails, which stops the upper side, while every value below
        # theta_hat is still solved.
        with LoggingIntercept(level=logging.WARNING):
            prof, _, _, _ = pest.profile_likelihood(
                "theta_a",
                grid=[3.0, 3.4, 3.8, 4.2, 4.4],
                theta_hat={"theta_a": 3.9, "theta_b": 5.0 - 2.0 * 3.9},
                obj_hat=0.0,
                max_consecutive_failures=1,
            )
        prof = prof.loc["theta_a"]
        self.assertEqual(sorted(prof.index), [3.0, 3.4, 3.8, 3.9, 4.2])
        self.assertFalse(bool(prof.loc[4.2, "success"]))
        self.assertTrue(prof.loc[[3.0, 3.4, 3.8, 3.9], "success"].all())
        for a in (3.0, 3.4, 3.8):
            self.assertAlmostEqual(prof.loc[a, "theta_b"], 5.0 - 2.0 * a, 6)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_given_baseline_does_not_use_multistart(self):
        pest = _build_two_theta_estimator(_InitRecordingEstimator)
        pest.profile_likelihood(
            "theta_a",
            grid=[1.9, 2.1],
            theta_hat={"theta_a": 2.0, "theta_b": 1.0},
            obj_hat=0.0,
            use_multistart_for_baseline=True,
        )
        self.assertEqual(pest.n_multistart_calls, 0)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_restores_estimator_state(self):
        pest = _build_two_theta_estimator()
        obj_hat, theta_hat = pest.theta_est()
        state = (pest.ef_instance, dict(pest.estimated_theta), pest.obj_value)
        # The last grid value solved (theta_a = 3.5) is far from theta_hat.
        pest.profile_likelihood(
            "theta_a", grid=[1.0, 3.5], theta_hat=dict(theta_hat), obj_hat=obj_hat
        )
        self.assertIs(pest.ef_instance, state[0])
        self.assertEqual(pest.estimated_theta, state[1])
        # cov_est reads only these, so it is unchanged by profiling.
        self.assertEqual(pest.obj_value, state[2])

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_lower_objective_updates_baseline(self):
        pest = _build_rooney_biegler_estimator()
        obj_hat, theta_hat = pest.theta_est()
        theta_hat = dict(theta_hat)
        # The given obj_hat is too high, so the solve at theta_hat finds a
        # lower objective.
        with LoggingIntercept(level=logging.WARNING) as LOG:
            prof, _, new_theta_hat, new_obj_hat = pest.profile_likelihood(
                "asymptote",
                grid=[16.0, 22.0],
                theta_hat=theta_hat,
                obj_hat=obj_hat + 1.0,
            )
        self.assertIn(
            f"profile_likelihood: a profile solve found a lower objective "
            f"({new_obj_hat}) than the baseline ({obj_hat + 1.0}) "
            f"at theta = {new_theta_hat}, so it becomes the "
            f"baseline and lr_stat is computed from it. The Estimator estimate "
            f"is not updated; re-run theta_est from this theta to update it.",
            LOG.getvalue(),
        )

        self.assertAlmostEqual(new_obj_hat, obj_hat, places=6)
        for name, val in theta_hat.items():
            self.assertAlmostEqual(new_theta_hat[name], val, places=4)
        # lr_stat is measured from the lowest objective, so it is not negative
        self.assertAlmostEqual(prof["lr_stat"].min(), 0.0, places=8)
        # The Estimator keeps its estimate
        self.assertEqual(pest.obj_value, obj_hat)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_max_rebaseline_solves_again(self):
        pest = _build_rooney_biegler_estimator(_InitRecordingEstimator)
        obj_hat, theta_hat = pest.theta_est()
        # theta_hat["rate_constant"] is off, so the first side starts away
        # from the baseline solution, and obj_hat is too high.
        bad_theta_hat = dict(theta_hat)
        bad_theta_hat["rate_constant"] = 1.0
        with LoggingIntercept(level=logging.WARNING) as LOG:
            prof, _, _, new_obj_hat = pest.profile_likelihood(
                "asymptote",
                grid=[16.0, 22.0],
                theta_hat=bad_theta_hat,
                obj_hat=obj_hat + 1.0,
                max_rebaseline=1,
            )
        self.assertIn(
            "so it becomes the baseline and the profiles are solved " "again from it.",
            LOG.getvalue(),
        )
        self.assertNotIn("lr_stat is computed from it", LOG.getvalue())
        self.assertAlmostEqual(new_obj_hat, obj_hat, places=6)

        # Each of the 2 sweeps solves the 3 grid values; the second starts
        # from the new baseline.
        inits = pest.profile_theta_inits
        self.assertEqual(len(inits), 6)
        self.assertEqual(inits[0]["rate_constant"], 1.0)
        self.assertAlmostEqual(
            inits[3]["rate_constant"], theta_hat["rate_constant"], places=4
        )
        # Only the rows of the second sweep are returned
        self.assertEqual(len(prof), 3)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_profile_no_lower_objective_keeps_baseline(self):
        pest = _build_rooney_biegler_estimator()
        obj_hat, theta_hat = pest.theta_est()
        with LoggingIntercept(level=logging.WARNING) as LOG:
            _, _, new_theta_hat, new_obj_hat = pest.profile_likelihood(
                "asymptote",
                grid=[16.0, 22.0],
                theta_hat=dict(theta_hat),
                obj_hat=obj_hat,
                max_rebaseline=1,
            )
        self.assertNotIn("found a lower objective", LOG.getvalue())
        self.assertEqual(new_obj_hat, obj_hat)
        self.assertEqual(new_theta_hat, dict(theta_hat))

    def test_profile_intervals_interpolated(self):
        pest = _build_two_theta_estimator()
        profiles = pd.DataFrame(
            {
                "profiled_theta": ["theta_a"] * 6,
                "theta_value": [0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
                "lr_stat": [5.0, np.nan, 2.0, 0.0, 1.0, 2.0],
                "success": [True, False, True, True, True, True],
            }
        ).set_index(["profiled_theta", "theta_value"])
        intervals = pest._profile_intervals(
            profiles, ["theta_a"], {"theta_a": 2.0, "theta_b": 1.0}, {0.9: 3.0}
        )
        row = intervals.loc[("theta_a", 0.9)]
        self.assertEqual(row["theta_hat"], 2.0)
        self.assertEqual(row["threshold"], 3.0)
        # The failed solve at 0.5 is skipped: lr_stat crosses 3.0 between 0.0
        # (5.0) and 1.0 (2.0)
        self.assertAlmostEqual(row["lower"], 1.0 - 1.0 / 3.0)
        self.assertTrue(row["lower_bounded"])
        # lr_stat stays below 3.0 above theta_hat
        self.assertTrue(np.isnan(row["upper"]))
        self.assertFalse(row["upper_bounded"])

    def test_profile_theta_name_matches_column_raises(self):
        class ObjThetaEstimator(parmest.Estimator):
            def _expanded_theta_info(self, model):
                return ["theta_a", "obj"], None

        pest = _build_two_theta_estimator(ObjThetaEstimator)
        with self.assertRaisesRegex(
            ValueError,
            r"Theta name\(s\) \['obj'\] match profiles column names; use "
            r"return_theta_paths=False\.",
        ):
            pest.profile_likelihood("theta_a")

    def test_profile_invalid_arguments_raises(self):
        pest = _build_two_theta_estimator()
        with self.assertRaisesRegex(
            TypeError, r"profiled_theta must be a string or a list/tuple of strings\."
        ):
            pest.profile_likelihood(1)
        with self.assertRaisesRegex(
            ValueError, r"At least one profiled theta must be provided\."
        ):
            pest.profile_likelihood([])
        with self.assertRaisesRegex(
            TypeError, r"Each profiled theta name must be a string\."
        ):
            pest.profile_likelihood(["theta_a", 1])
        with self.assertRaisesRegex(
            ValueError,
            r"Duplicate profiled theta names are not allowed: "
            r"\['theta_a', 'theta_a'\]",
        ):
            pest.profile_likelihood(["theta_a", "theta_a"])
        with self.assertRaisesRegex(TypeError, r"n_grid must be an integer\."):
            pest.profile_likelihood("theta_a", n_grid=2.0)
        with self.assertRaisesRegex(ValueError, r"n_grid must be at least 2\."):
            pest.profile_likelihood("theta_a", n_grid=1)
        with self.assertRaisesRegex(
            ValueError, r"warmstart must be either 'neighbor' or 'none'\."
        ):
            pest.profile_likelihood("theta_a", warmstart="previous")
        with self.assertRaisesRegex(
            TypeError, r"max_consecutive_failures must be an integer or None\."
        ):
            pest.profile_likelihood("theta_a", max_consecutive_failures=1.0)
        with self.assertRaisesRegex(
            ValueError, r"max_consecutive_failures must be greater than zero\."
        ):
            pest.profile_likelihood("theta_a", max_consecutive_failures=0)
        with self.assertRaisesRegex(TypeError, r"return_theta_paths must be a bool\."):
            pest.profile_likelihood("theta_a", return_theta_paths="yes")
        with self.assertRaisesRegex(
            TypeError, r"alphas must be a non-empty list of floats\."
        ):
            pest.profile_likelihood("theta_a", alphas=0.95)
        with self.assertRaisesRegex(
            ValueError, r"Each alpha must be between 0 and 1\."
        ):
            pest.profile_likelihood("theta_a", alphas=[95])
        with self.assertRaisesRegex(
            ValueError, r"Duplicate alphas are not allowed: \[0\.95, 0\.95\]"
        ):
            pest.profile_likelihood("theta_a", alphas=[0.95, 0.95])
        with self.assertRaisesRegex(TypeError, r"max_rebaseline must be an integer\."):
            pest.profile_likelihood("theta_a", max_rebaseline=1.0)
        with self.assertRaisesRegex(
            ValueError, r"max_rebaseline must be non-negative\."
        ):
            pest.profile_likelihood("theta_a", max_rebaseline=-1)
        with self.assertRaisesRegex(
            ValueError,
            r"Unknown profile theta name\(s\): \['theta_c'\]\. Known names: "
            r"\('theta_a', 'theta_b'\)\.",
        ):
            pest.profile_likelihood("theta_c")

        with self.assertRaisesRegex(
            ValueError,
            r"grid key\(s\) \['theta_c'\] are not profiled thetas: " r"\['theta_a'\]\.",
        ):
            pest.profile_likelihood("theta_a", grid={"theta_c": [1.0]})

        # theta_est fails with one iteration, so the grid checks run before
        # the baseline is computed
        pest = _build_two_theta_estimator(solver_options={"max_iter": 1})
        with self.assertRaisesRegex(
            TypeError, r"grid must be a sequence of numeric values or None\."
        ):
            pest.profile_likelihood("theta_a", grid="2.0")
        with self.assertRaisesRegex(
            ValueError, r"Provided grid must contain at least one value\."
        ):
            pest.profile_likelihood("theta_a", grid=[])
        with self.assertRaisesRegex(
            ValueError,
            r"Provided theta values \['theta_b'\] do not match expected theta "
            r"names \['theta_a', 'theta_b'\]\.",
        ):
            pest.profile_likelihood(
                "theta_a", grid=[1.9], theta_hat={"theta_b": 1.0}, obj_hat=0.0
            )

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_fixed_theta_values_fix_at_given_values(self):
        pest = _build_two_theta_estimator()
        # No theta_vals: theta_a must be fixed at 3.0 from fixed_theta_values,
        # and the profiled optimum is theta_b = 5 - 2 * 3.0 = -1.
        obj, theta, term = pest._Q_opt(fixed_theta_values={"theta_a": 3.0})
        self.assertEqual(str(term), str(pyo.TerminationCondition.optimal))
        self.assertEqual(theta["theta_a"], 3.0)
        self.assertAlmostEqual(theta["theta_b"], -1.0, places=6)
        # fixed_theta_values takes precedence over theta_vals.
        model = pest._create_scenario_blocks(
            theta_vals={"theta_a": 1.5, "theta_b": 0.0},
            fixed_theta_values={"theta_a": 3.0},
        )
        self.assertTrue(model.parmest_theta["theta_a"].fixed)
        self.assertEqual(pyo.value(model.parmest_theta["theta_a"]), 3.0)
        self.assertFalse(model.parmest_theta["theta_b"].fixed)
        for block in model.exp_scenarios.values():
            self.assertEqual(pyo.value(block.theta_a), 3.0)
            self.assertTrue(block.theta_a.fixed)


###########################
# tests for deprecated UI #
###########################


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' command is not available")
class TestRooneyBieglerDeprecated(unittest.TestCase):
    def setUp(self):

        def rooney_biegler_model(data):
            model = pyo.ConcreteModel()

            model.asymptote = pyo.Var(initialize=15)
            model.rate_constant = pyo.Var(initialize=0.5)

            def response_rule(m, h):
                expr = m.asymptote * (1 - pyo.exp(-m.rate_constant * h))
                return expr

            model.response_function = pyo.Expression(data.hour, rule=response_rule)

            def SSE_rule(m):
                return sum(
                    (data.y[i] - m.response_function[data.hour[i]]) ** 2
                    for i in data.index
                )

            model.SSE = pyo.Objective(rule=SSE_rule, sense=pyo.minimize)

            return model

        # Note, the data used in this test has been corrected to use data.loc[5,'hour'] = 7 (instead of 6)
        data = pd.DataFrame(
            data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
            columns=["hour", "y"],
        )

        theta_names = ["asymptote", "rate_constant"]

        def SSE(model, data):
            expr = sum(
                (data.y[i] - model.response_function[data.hour[i]]) ** 2
                for i in data.index
            )
            return expr

        solver_options = {"tol": 1e-8}

        self.data = data
        self.pest = parmest.Estimator(
            rooney_biegler_model,
            data,
            theta_names,
            SSE,
            solver_options=solver_options,
            tee=True,
        )

    def test_theta_est(self):
        objval, thetavals = self.pest.theta_est()

        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

    @unittest.skipIf(
        not graphics.imports_available, "parmest.graphics imports are unavailable"
    )
    def test_bootstrap(self):
        objval, thetavals = self.pest.theta_est()

        num_bootstraps = 10
        theta_est = self.pest.theta_est_bootstrap(num_bootstraps, return_samples=True)

        num_samples = theta_est["samples"].apply(len)
        self.assertTrue(len(theta_est.index), 10)
        self.assertTrue(num_samples.equals(pd.Series([6] * 10)))

        del theta_est["samples"]

        # apply confidence region test
        CR = self.pest.confidence_region_test(theta_est, "MVN", [0.5, 0.75, 1.0])

        self.assertTrue(set(CR.columns) >= set([0.5, 0.75, 1.0]))
        self.assertTrue(CR[0.5].sum() == 5)
        self.assertTrue(CR[0.75].sum() == 7)
        self.assertTrue(CR[1.0].sum() == 10)  # all true

        graphics.pairwise_plot(theta_est)
        graphics.pairwise_plot(theta_est, thetavals)
        graphics.pairwise_plot(theta_est, thetavals, 0.8, ["MVN", "KDE", "Rect"])

    @unittest.skipIf(
        not graphics.imports_available, "parmest.graphics imports are unavailable"
    )
    def test_likelihood_ratio(self):
        objval, thetavals = self.pest.theta_est()

        asym = np.arange(10, 30, 2)
        rate = np.arange(0, 1.5, 0.25)
        theta_vals = pd.DataFrame(
            list(product(asym, rate)), columns=self.pest._return_theta_names()
        )

        obj_at_theta = self.pest.objective_at_theta(theta_vals)

        LR = self.pest.likelihood_ratio_test(obj_at_theta, objval, [0.8, 0.9, 1.0])

        self.assertTrue(set(LR.columns) >= set([0.8, 0.9, 1.0]))
        self.assertTrue(LR[0.8].sum() == 6)
        self.assertTrue(LR[0.9].sum() == 10)
        self.assertTrue(LR[1.0].sum() == 60)  # all true

        graphics.pairwise_plot(LR, thetavals, 0.8)

    def test_leaveNout(self):
        lNo_theta = self.pest.theta_est_leaveNout(1)
        self.assertTrue(lNo_theta.shape == (6, 2))

        results = self.pest.leaveNout_bootstrap_test(
            1, None, 3, "Rect", [0.5, 1.0], seed=_RANDOM_SEED_FOR_TESTING
        )
        self.assertTrue(len(results) == 6)  # 6 lNo samples
        i = 1
        samples = results[i][0]  # list of N samples that are left out
        lno_theta = results[i][1]
        bootstrap_theta = results[i][2]
        self.assertTrue(samples == [1])  # sample 1 was left out
        self.assertTrue(lno_theta.shape[0] == 1)  # lno estimate for sample 1
        self.assertTrue(set(lno_theta.columns) >= set([0.5, 1.0]))
        self.assertTrue(lno_theta[1.0].sum() == 1)  # all true
        self.assertTrue(bootstrap_theta.shape[0] == 3)  # bootstrap for sample 1
        self.assertTrue(bootstrap_theta[1.0].sum() == 3)  # all true

    def test_diagnostic_mode(self):
        self.pest.diagnostic_mode = True

        objval, thetavals = self.pest.theta_est()

        asym = np.arange(10, 30, 2)
        rate = np.arange(0, 1.5, 0.25)
        theta_vals = pd.DataFrame(
            list(product(asym, rate)), columns=self.pest._return_theta_names()
        )

        obj_at_theta = self.pest.objective_at_theta(theta_vals)

        self.pest.diagnostic_mode = False

    @unittest.pytest.mark.mpi
    def test_parallel_parmest(self):
        """use mpiexec and mpi4py"""
        p = str(parmestbase.__path__)
        l = p.find("'")
        r = p.find("'", l + 1)
        parmestpath = p[l + 1 : r]
        rbpath = (
            parmestpath
            + os.sep
            + "examples"
            + os.sep
            + "rooney_biegler"
            + os.sep
            + "rooney_biegler.py"
        )
        rbpath = os.path.abspath(rbpath)  # paranoia strikes deep...
        rlist = ["mpiexec", "--allow-run-as-root", "-n", "2", sys.executable, rbpath]
        if sys.version_info >= (3, 5):
            ret = subprocess.run(rlist)
            retcode = ret.returncode
        else:
            retcode = subprocess.call(rlist)
        assert retcode == 0

    @unittest.skipIf(not pynumero_ASL_available, "pynumero_ASL is not available")
    def test_theta_est_cov(self):
        objval, thetavals, cov = self.pest.theta_est(calc_cov=True, cov_n=6)

        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

        # Covariance matrix
        self.assertAlmostEqual(
            cov.iloc[0, 0], 6.30579403, places=2
        )  # 6.22864 from paper
        self.assertAlmostEqual(
            cov.iloc[0, 1], -0.4395341, places=2
        )  # -0.4322 from paper
        self.assertAlmostEqual(
            cov.iloc[1, 0], -0.4395341, places=2
        )  # -0.4322 from paper
        self.assertAlmostEqual(cov.iloc[1, 1], 0.04124, places=2)  # 0.04124 from paper

        """ Why does the covariance matrix from parmest not match the paper? Parmest is
        calculating the exact reduced Hessian. The paper (Rooney and Bielger, 2001) likely
        employed the first order approximation common for nonlinear regression. The paper
        values were verified with Scipy, which uses the same first order approximation.
        The formula used in parmest was verified against equations (7-5-15) and (7-5-16) in
        "Nonlinear Parameter Estimation", Y. Bard, 1974.
        """

    def test_cov_scipy_least_squares_comparison(self):
        """
        Scipy results differ in the 3rd decimal place from the paper. It is possible
        the paper used an alternative finite difference approximation for the Jacobian.
        """

        def model(theta, t):
            """
            Model to be fitted y = model(theta, t)
            Arguments:
                theta: vector of fitted parameters
                t: independent variable [hours]

            Returns:
                y: model predictions [need to check paper for units]
            """
            asymptote = theta[0]
            rate_constant = theta[1]

            return asymptote * (1 - np.exp(-rate_constant * t))

        def residual(theta, t, y):
            """
            Calculate residuals
            Arguments:
                theta: vector of fitted parameters
                t: independent variable [hours]
                y: dependent variable [?]
            """
            return y - model(theta, t)

        # define data
        t = self.data["hour"].to_numpy()
        y = self.data["y"].to_numpy()

        # define initial guess
        theta_guess = np.array([15, 0.5])

        ## solve with optimize.least_squares
        sol = scipy.optimize.least_squares(
            residual, theta_guess, method="trf", args=(t, y), verbose=2
        )
        theta_hat = sol.x

        self.assertAlmostEqual(
            theta_hat[0], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(theta_hat[1], 0.5311, places=2)  # 0.5311 from the paper

        # calculate residuals
        r = residual(theta_hat, t, y)

        # calculate variance of the residuals
        # -2 because there are 2 fitted parameters
        sigre = np.matmul(r.T, r / (len(y) - 2))

        # approximate covariance
        # Need to divide by 2 because optimize.least_squares scaled the objective by 1/2
        cov = sigre * np.linalg.inv(np.matmul(sol.jac.T, sol.jac))

        self.assertAlmostEqual(cov[0, 0], 6.22864, places=2)  # 6.22864 from paper
        self.assertAlmostEqual(cov[0, 1], -0.4322, places=2)  # -0.4322 from paper
        self.assertAlmostEqual(cov[1, 0], -0.4322, places=2)  # -0.4322 from paper
        self.assertAlmostEqual(cov[1, 1], 0.04124, places=2)  # 0.04124 from paper

    def test_cov_scipy_curve_fit_comparison(self):
        """
        Scipy results differ in the 3rd decimal place from the paper. It is possible
        the paper used an alternative finite difference approximation for the Jacobian.
        """

        ## solve with optimize.curve_fit
        def model(t, asymptote, rate_constant):
            return asymptote * (1 - np.exp(-rate_constant * t))

        # define data
        t = self.data["hour"].to_numpy()
        y = self.data["y"].to_numpy()

        # define initial guess
        theta_guess = np.array([15, 0.5])

        theta_hat, cov = scipy.optimize.curve_fit(model, t, y, p0=theta_guess)

        self.assertAlmostEqual(
            theta_hat[0], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(theta_hat[1], 0.5311, places=2)  # 0.5311 from the paper

        self.assertAlmostEqual(cov[0, 0], 6.22864, places=2)  # 6.22864 from paper
        self.assertAlmostEqual(cov[0, 1], -0.4322, places=2)  # -0.4322 from paper
        self.assertAlmostEqual(cov[1, 0], -0.4322, places=2)  # -0.4322 from paper
        self.assertAlmostEqual(cov[1, 1], 0.04124, places=2)  # 0.04124 from paper


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' command is not available")
class TestModelVariantsDeprecated(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
            columns=["hour", "y"],
        )

        def rooney_biegler_params(data):
            model = pyo.ConcreteModel()

            model.asymptote = pyo.Param(initialize=15, mutable=True)
            model.rate_constant = pyo.Param(initialize=0.5, mutable=True)

            def response_rule(m, h):
                expr = m.asymptote * (1 - pyo.exp(-m.rate_constant * h))
                return expr

            model.response_function = pyo.Expression(data.hour, rule=response_rule)

            return model

        def rooney_biegler_indexed_params(data):
            model = pyo.ConcreteModel()

            model.param_names = pyo.Set(initialize=["asymptote", "rate_constant"])
            model.theta = pyo.Param(
                model.param_names,
                initialize={"asymptote": 15, "rate_constant": 0.5},
                mutable=True,
            )

            def response_rule(m, h):
                expr = m.theta["asymptote"] * (
                    1 - pyo.exp(-m.theta["rate_constant"] * h)
                )
                return expr

            model.response_function = pyo.Expression(data.hour, rule=response_rule)

            return model

        def rooney_biegler_vars(data):
            model = pyo.ConcreteModel()

            model.asymptote = pyo.Var(initialize=15)
            model.rate_constant = pyo.Var(initialize=0.5)
            model.asymptote.fixed = True  # parmest will unfix theta variables
            model.rate_constant.fixed = True

            def response_rule(m, h):
                expr = m.asymptote * (1 - pyo.exp(-m.rate_constant * h))
                return expr

            model.response_function = pyo.Expression(data.hour, rule=response_rule)

            return model

        def rooney_biegler_indexed_vars(data):
            model = pyo.ConcreteModel()

            model.var_names = pyo.Set(initialize=["asymptote", "rate_constant"])
            model.theta = pyo.Var(
                model.var_names, initialize={"asymptote": 15, "rate_constant": 0.5}
            )
            model.theta["asymptote"].fixed = (
                True  # parmest will unfix theta variables, even when they are indexed
            )
            model.theta["rate_constant"].fixed = True

            def response_rule(m, h):
                expr = m.theta["asymptote"] * (
                    1 - pyo.exp(-m.theta["rate_constant"] * h)
                )
                return expr

            model.response_function = pyo.Expression(data.hour, rule=response_rule)

            return model

        def SSE(model, data):
            expr = sum(
                (data.y[i] - model.response_function[data.hour[i]]) ** 2
                for i in data.index
            )
            return expr

        self.objective_function = SSE

        theta_vals = pd.DataFrame([20, 1], index=["asymptote", "rate_constant"]).T
        theta_vals_index = pd.DataFrame(
            [20, 1], index=["theta['asymptote']", "theta['rate_constant']"]
        ).T

        self.input = {
            "param": {
                "model": rooney_biegler_params,
                "theta_names": ["asymptote", "rate_constant"],
                "theta_vals": theta_vals,
            },
            "param_index": {
                "model": rooney_biegler_indexed_params,
                "theta_names": ["theta"],
                "theta_vals": theta_vals_index,
            },
            "vars": {
                "model": rooney_biegler_vars,
                "theta_names": ["asymptote", "rate_constant"],
                "theta_vals": theta_vals,
            },
            "vars_index": {
                "model": rooney_biegler_indexed_vars,
                "theta_names": ["theta"],
                "theta_vals": theta_vals_index,
            },
            "vars_quoted_index": {
                "model": rooney_biegler_indexed_vars,
                "theta_names": ["theta['asymptote']", "theta['rate_constant']"],
                "theta_vals": theta_vals_index,
            },
            "vars_str_index": {
                "model": rooney_biegler_indexed_vars,
                "theta_names": ["theta[asymptote]", "theta[rate_constant]"],
                "theta_vals": theta_vals_index,
            },
        }

    @unittest.skipIf(not pynumero_ASL_available, "pynumero_ASL is not available")
    def test_parmest_basics(self):
        for model_type, parmest_input in self.input.items():
            pest = parmest.Estimator(
                parmest_input["model"],
                self.data,
                parmest_input["theta_names"],
                self.objective_function,
            )

            objval, thetavals, cov = pest.theta_est(calc_cov=True, cov_n=6)

            self.assertAlmostEqual(objval, 4.3317112, places=2)
            self.assertAlmostEqual(
                cov.iloc[0, 0], 6.30579403, places=2
            )  # 6.22864 from paper
            self.assertAlmostEqual(
                cov.iloc[0, 1], -0.4395341, places=2
            )  # -0.4322 from paper
            self.assertAlmostEqual(
                cov.iloc[1, 0], -0.4395341, places=2
            )  # -0.4322 from paper
            self.assertAlmostEqual(
                cov.iloc[1, 1], 0.04193591, places=2
            )  # 0.04124 from paper

            obj_at_theta = pest.objective_at_theta(parmest_input["theta_vals"])
            self.assertAlmostEqual(obj_at_theta["obj"][0], 16.531953, places=2)

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_parmest_basics_with_initialize_parmest_model_option(self):
        for model_type, parmest_input in self.input.items():
            pest = parmest.Estimator(
                parmest_input["model"],
                self.data,
                parmest_input["theta_names"],
                self.objective_function,
            )

            objval, thetavals, cov = pest.theta_est(calc_cov=True, cov_n=6)

            self.assertAlmostEqual(objval, 4.3317112, places=2)
            self.assertAlmostEqual(
                cov.iloc[0, 0], 6.30579403, places=2
            )  # 6.22864 from paper
            self.assertAlmostEqual(
                cov.iloc[0, 1], -0.4395341, places=2
            )  # -0.4322 from paper
            self.assertAlmostEqual(
                cov.iloc[1, 0], -0.4395341, places=2
            )  # -0.4322 from paper
            self.assertAlmostEqual(
                cov.iloc[1, 1], 0.04193591, places=2
            )  # 0.04124 from paper

            obj_at_theta = pest.objective_at_theta(
                parmest_input["theta_vals"], initialize_parmest_model=True
            )

            self.assertAlmostEqual(obj_at_theta["obj"][0], 16.531953, places=2)

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_parmest_basics_with_square_problem_solve(self):
        for model_type, parmest_input in self.input.items():
            pest = parmest.Estimator(
                parmest_input["model"],
                self.data,
                parmest_input["theta_names"],
                self.objective_function,
            )

            obj_at_theta = pest.objective_at_theta(
                parmest_input["theta_vals"], initialize_parmest_model=True
            )

            objval, thetavals, cov = pest.theta_est(calc_cov=True, cov_n=6)

            self.assertAlmostEqual(objval, 4.3317112, places=2)
            self.assertAlmostEqual(
                cov.iloc[0, 0], 6.30579403, places=2
            )  # 6.22864 from paper
            self.assertAlmostEqual(
                cov.iloc[0, 1], -0.4395341, places=2
            )  # -0.4322 from paper
            self.assertAlmostEqual(
                cov.iloc[1, 0], -0.4395341, places=2
            )  # -0.4322 from paper
            self.assertAlmostEqual(
                cov.iloc[1, 1], 0.04193591, places=2
            )  # 0.04124 from paper

            self.assertAlmostEqual(obj_at_theta["obj"][0], 16.531953, places=2)

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_parmest_basics_with_square_problem_solve_no_theta_vals(self):
        for model_type, parmest_input in self.input.items():
            pest = parmest.Estimator(
                parmest_input["model"],
                self.data,
                parmest_input["theta_names"],
                self.objective_function,
            )

            obj_at_theta = pest.objective_at_theta(initialize_parmest_model=True)

            objval, thetavals, cov = pest.theta_est(calc_cov=True, cov_n=6)

            self.assertAlmostEqual(objval, 4.3317112, places=2)
            self.assertAlmostEqual(
                cov.iloc[0, 0], 6.30579403, places=2
            )  # 6.22864 from paper
            self.assertAlmostEqual(
                cov.iloc[0, 1], -0.4395341, places=2
            )  # -0.4322 from paper
            self.assertAlmostEqual(
                cov.iloc[1, 0], -0.4395341, places=2
            )  # -0.4322 from paper
            self.assertAlmostEqual(
                cov.iloc[1, 1], 0.04193591, places=2
            )  # 0.04124 from paper


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
class TestReactorDesignDeprecated(unittest.TestCase):
    def setUp(self):

        def reactor_design_model(data):
            # Create the concrete model
            model = pyo.ConcreteModel()

            # Rate constants
            model.k1 = pyo.Param(
                initialize=5.0 / 6.0, within=pyo.PositiveReals, mutable=True
            )  # min^-1
            model.k2 = pyo.Param(
                initialize=5.0 / 3.0, within=pyo.PositiveReals, mutable=True
            )  # min^-1
            model.k3 = pyo.Param(
                initialize=1.0 / 6000.0, within=pyo.PositiveReals, mutable=True
            )  # m^3/(gmol min)

            # Inlet concentration of A, gmol/m^3
            if isinstance(data, dict) or isinstance(data, pd.Series):
                model.caf = pyo.Param(
                    initialize=float(data["caf"]), within=pyo.PositiveReals
                )
            elif isinstance(data, pd.DataFrame):
                model.caf = pyo.Param(
                    initialize=float(data.iloc[0]["caf"]), within=pyo.PositiveReals
                )
            else:
                raise ValueError("Unrecognized data type.")

            # Space velocity (flowrate/volume)
            if isinstance(data, dict) or isinstance(data, pd.Series):
                model.sv = pyo.Param(
                    initialize=float(data["sv"]), within=pyo.PositiveReals
                )
            elif isinstance(data, pd.DataFrame):
                model.sv = pyo.Param(
                    initialize=float(data.iloc[0]["sv"]), within=pyo.PositiveReals
                )
            else:
                raise ValueError("Unrecognized data type.")

            # Outlet concentration of each component
            model.ca = pyo.Var(initialize=5000.0, within=pyo.PositiveReals)
            model.cb = pyo.Var(initialize=2000.0, within=pyo.PositiveReals)
            model.cc = pyo.Var(initialize=2000.0, within=pyo.PositiveReals)
            model.cd = pyo.Var(initialize=1000.0, within=pyo.PositiveReals)

            # Objective
            model.obj = pyo.Objective(expr=model.cb, sense=pyo.maximize)

            # Constraints
            model.ca_bal = pyo.Constraint(
                expr=(
                    0
                    == model.sv * model.caf
                    - model.sv * model.ca
                    - model.k1 * model.ca
                    - 2.0 * model.k3 * model.ca**2.0
                )
            )

            model.cb_bal = pyo.Constraint(
                expr=(
                    0
                    == -model.sv * model.cb + model.k1 * model.ca - model.k2 * model.cb
                )
            )

            model.cc_bal = pyo.Constraint(
                expr=(0 == -model.sv * model.cc + model.k2 * model.cb)
            )

            model.cd_bal = pyo.Constraint(
                expr=(0 == -model.sv * model.cd + model.k3 * model.ca**2.0)
            )

            return model

        # Data from the design
        data = pd.DataFrame(
            data=[
                [1.05, 10000, 3458.4, 1060.8, 1683.9, 1898.5],
                [1.10, 10000, 3535.1, 1064.8, 1613.3, 1893.4],
                [1.15, 10000, 3609.1, 1067.8, 1547.5, 1887.8],
                [1.20, 10000, 3680.7, 1070.0, 1486.1, 1881.6],
                [1.25, 10000, 3750.0, 1071.4, 1428.6, 1875.0],
                [1.30, 10000, 3817.1, 1072.2, 1374.6, 1868.0],
                [1.35, 10000, 3882.2, 1072.4, 1324.0, 1860.7],
                [1.40, 10000, 3945.4, 1072.1, 1276.3, 1853.1],
                [1.45, 10000, 4006.7, 1071.3, 1231.4, 1845.3],
                [1.50, 10000, 4066.4, 1070.1, 1189.0, 1837.3],
                [1.55, 10000, 4124.4, 1068.5, 1148.9, 1829.1],
                [1.60, 10000, 4180.9, 1066.5, 1111.0, 1820.8],
                [1.65, 10000, 4235.9, 1064.3, 1075.0, 1812.4],
                [1.70, 10000, 4289.5, 1061.8, 1040.9, 1803.9],
                [1.75, 10000, 4341.8, 1059.0, 1008.5, 1795.3],
                [1.80, 10000, 4392.8, 1056.0, 977.7, 1786.7],
                [1.85, 10000, 4442.6, 1052.8, 948.4, 1778.1],
                [1.90, 10000, 4491.3, 1049.4, 920.5, 1769.4],
                [1.95, 10000, 4538.8, 1045.8, 893.9, 1760.8],
            ],
            columns=["sv", "caf", "ca", "cb", "cc", "cd"],
        )

        theta_names = ["k1", "k2", "k3"]

        def SSE(model, data):
            expr = (
                (float(data.iloc[0]["ca"]) - model.ca) ** 2
                + (float(data.iloc[0]["cb"]) - model.cb) ** 2
                + (float(data.iloc[0]["cc"]) - model.cc) ** 2
                + (float(data.iloc[0]["cd"]) - model.cd) ** 2
            )
            return expr

        solver_options = {"max_iter": 6000}

        self.pest = parmest.Estimator(
            reactor_design_model, data, theta_names, SSE, solver_options=solver_options
        )

    def test_theta_est(self):
        # used in data reconciliation
        objval, thetavals = self.pest.theta_est()

        self.assertAlmostEqual(thetavals["k1"], 5.0 / 6.0, places=4)
        self.assertAlmostEqual(thetavals["k2"], 5.0 / 3.0, places=4)
        self.assertAlmostEqual(thetavals["k3"], 1.0 / 6000.0, places=7)

    def test_return_values(self):
        objval, thetavals, data_rec = self.pest.theta_est(
            return_values=["ca", "cb", "cc", "cd", "caf"]
        )
        self.assertAlmostEqual(data_rec["cc"].loc[18], 893.84924, places=3)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
class TestReactorDesign_DAE_Deprecated(unittest.TestCase):
    # Based on a reactor example in `Chemical Reactor Analysis and Design Fundamentals`,
    # https://sites.engineering.ucsb.edu/~jbraw/chemreacfun/
    # https://sites.engineering.ucsb.edu/~jbraw/chemreacfun/fig-html/appendix/fig-A-10.html

    def setUp(self):
        def ABC_model(data):
            ca_meas = data["ca"]
            cb_meas = data["cb"]
            cc_meas = data["cc"]

            if isinstance(data, pd.DataFrame):
                meas_t = data.index  # time index
            else:  # dictionary
                meas_t = list(ca_meas.keys())  # nested dictionary

            ca0 = 1.0
            cb0 = 0.0
            cc0 = 0.0

            m = pyo.ConcreteModel()

            m.k1 = pyo.Var(initialize=0.5, bounds=(1e-4, 10))
            m.k2 = pyo.Var(initialize=3.0, bounds=(1e-4, 10))

            m.time = dae.ContinuousSet(bounds=(0.0, 5.0), initialize=meas_t)

            # initialization and bounds
            m.ca = pyo.Var(m.time, initialize=ca0, bounds=(-1e-3, ca0 + 1e-3))
            m.cb = pyo.Var(m.time, initialize=cb0, bounds=(-1e-3, ca0 + 1e-3))
            m.cc = pyo.Var(m.time, initialize=cc0, bounds=(-1e-3, ca0 + 1e-3))

            m.dca = dae.DerivativeVar(m.ca, wrt=m.time)
            m.dcb = dae.DerivativeVar(m.cb, wrt=m.time)
            m.dcc = dae.DerivativeVar(m.cc, wrt=m.time)

            def _dcarate(m, t):
                if t == 0:
                    return pyo.Constraint.Skip
                else:
                    return m.dca[t] == -m.k1 * m.ca[t]

            m.dcarate = pyo.Constraint(m.time, rule=_dcarate)

            def _dcbrate(m, t):
                if t == 0:
                    return pyo.Constraint.Skip
                else:
                    return m.dcb[t] == m.k1 * m.ca[t] - m.k2 * m.cb[t]

            m.dcbrate = pyo.Constraint(m.time, rule=_dcbrate)

            def _dccrate(m, t):
                if t == 0:
                    return pyo.Constraint.Skip
                else:
                    return m.dcc[t] == m.k2 * m.cb[t]

            m.dccrate = pyo.Constraint(m.time, rule=_dccrate)

            def ComputeFirstStageCost_rule(m):
                return 0

            m.FirstStageCost = pyo.Expression(rule=ComputeFirstStageCost_rule)

            def ComputeSecondStageCost_rule(m):
                return sum(
                    (m.ca[t] - ca_meas[t]) ** 2
                    + (m.cb[t] - cb_meas[t]) ** 2
                    + (m.cc[t] - cc_meas[t]) ** 2
                    for t in meas_t
                )

            m.SecondStageCost = pyo.Expression(rule=ComputeSecondStageCost_rule)

            def total_cost_rule(model):
                return model.FirstStageCost + model.SecondStageCost

            m.Total_Cost_Objective = pyo.Objective(
                rule=total_cost_rule, sense=pyo.minimize
            )

            disc = pyo.TransformationFactory("dae.collocation")
            disc.apply_to(m, nfe=20, ncp=2)

            return m

        # This example tests data formatted in 3 ways
        # Each format holds 1 scenario
        # 1. dataframe with time index
        # 2. nested dictionary {ca: {t, val pairs}, ... }
        data = [
            [0.000, 0.957, -0.031, -0.015],
            [0.263, 0.557, 0.330, 0.044],
            [0.526, 0.342, 0.512, 0.156],
            [0.789, 0.224, 0.499, 0.310],
            [1.053, 0.123, 0.428, 0.454],
            [1.316, 0.079, 0.396, 0.556],
            [1.579, 0.035, 0.303, 0.651],
            [1.842, 0.029, 0.287, 0.658],
            [2.105, 0.025, 0.221, 0.750],
            [2.368, 0.017, 0.148, 0.854],
            [2.632, -0.002, 0.182, 0.845],
            [2.895, 0.009, 0.116, 0.893],
            [3.158, -0.023, 0.079, 0.942],
            [3.421, 0.006, 0.078, 0.899],
            [3.684, 0.016, 0.059, 0.942],
            [3.947, 0.014, 0.036, 0.991],
            [4.211, -0.009, 0.014, 0.988],
            [4.474, -0.030, 0.036, 0.941],
            [4.737, 0.004, 0.036, 0.971],
            [5.000, -0.024, 0.028, 0.985],
        ]
        data = pd.DataFrame(data, columns=["t", "ca", "cb", "cc"])
        data_df = data.set_index("t")
        data_dict = {
            "ca": {k: v for (k, v) in zip(data.t, data.ca)},
            "cb": {k: v for (k, v) in zip(data.t, data.cb)},
            "cc": {k: v for (k, v) in zip(data.t, data.cc)},
        }

        theta_names = ["k1", "k2"]

        self.pest_df = parmest.Estimator(ABC_model, [data_df], theta_names)
        self.pest_dict = parmest.Estimator(ABC_model, [data_dict], theta_names)

        # Estimator object with multiple scenarios
        self.pest_df_multiple = parmest.Estimator(
            ABC_model, [data_df, data_df], theta_names
        )
        self.pest_dict_multiple = parmest.Estimator(
            ABC_model, [data_dict, data_dict], theta_names
        )

        # Create an instance of the model
        self.m_df = ABC_model(data_df)
        self.m_dict = ABC_model(data_dict)

    def test_dataformats(self):
        obj1, theta1 = self.pest_df.theta_est()
        obj2, theta2 = self.pest_dict.theta_est()

        self.assertAlmostEqual(obj1, obj2, places=6)
        self.assertAlmostEqual(theta1["k1"], theta2["k1"], places=6)
        self.assertAlmostEqual(theta1["k2"], theta2["k2"], places=6)

    def test_return_continuous_set(self):
        """
        test if ContinuousSet elements are returned correctly from theta_est()
        """
        obj1, theta1, return_vals1 = self.pest_df.theta_est(return_values=["time"])
        obj2, theta2, return_vals2 = self.pest_dict.theta_est(return_values=["time"])
        self.assertAlmostEqual(return_vals1["time"].loc[0][18], 2.368, places=3)
        self.assertAlmostEqual(return_vals2["time"].loc[0][18], 2.368, places=3)

    def test_return_continuous_set_multiple_datasets(self):
        """
        test if ContinuousSet elements are returned correctly from theta_est()
        """
        obj1, theta1, return_vals1 = self.pest_df_multiple.theta_est(
            return_values=["time"]
        )
        obj2, theta2, return_vals2 = self.pest_dict_multiple.theta_est(
            return_values=["time"]
        )
        self.assertAlmostEqual(return_vals1["time"].loc[1][18], 2.368, places=3)
        self.assertAlmostEqual(return_vals2["time"].loc[1][18], 2.368, places=3)

    @unittest.skipUnless(pynumero_ASL_available, 'pynumero_ASL is not available')
    def test_covariance(self):
        from pyomo.contrib.interior_point.inverse_reduced_hessian import (
            inv_reduced_hessian_barrier,
        )

        # Number of datapoints.
        # 3 data components (ca, cb, cc), 20 timesteps, 1 scenario = 60
        # In this example, this is the number of data points in data_df, but that's
        # only because the data is indexed by time and contains no additional information.
        n = 60

        # Compute covariance using parmest
        obj, theta, cov = self.pest_df.theta_est(calc_cov=True, cov_n=n)

        # Compute covariance using interior_point
        vars_list = [self.m_df.k1, self.m_df.k2]
        solve_result, inv_red_hes = inv_reduced_hessian_barrier(
            self.m_df, independent_variables=vars_list, tee=True
        )
        l = len(vars_list)
        cov_interior_point = 2 * obj / (n - l) * inv_red_hes
        cov_interior_point = pd.DataFrame(
            cov_interior_point, ["k1", "k2"], ["k1", "k2"]
        )

        cov_diff = (cov - cov_interior_point).abs().sum().sum()

        self.assertTrue(cov.loc["k1", "k1"] > 0)
        self.assertTrue(cov.loc["k2", "k2"] > 0)
        self.assertAlmostEqual(cov_diff, 0, places=6)


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
@unittest.skipIf(not ipopt_available, "The 'ipopt' command is not available")
class TestSquareInitialization_RooneyBiegler_Deprecated(unittest.TestCase):
    def setUp(self):

        def rooney_biegler_model_with_constraint(data):
            model = pyo.ConcreteModel()

            model.asymptote = pyo.Var(initialize=15)
            model.rate_constant = pyo.Var(initialize=0.5)
            model.response_function = pyo.Var(data.hour, initialize=0.0)

            # changed from expression to constraint
            def response_rule(m, h):
                return m.response_function[h] == m.asymptote * (
                    1 - pyo.exp(-m.rate_constant * h)
                )

            model.response_function_constraint = pyo.Constraint(
                data.hour, rule=response_rule
            )

            def SSE_rule(m):
                return sum(
                    (data.y[i] - m.response_function[data.hour[i]]) ** 2
                    for i in data.index
                )

            model.SSE = pyo.Objective(rule=SSE_rule, sense=pyo.minimize)

            return model

        # Note, the data used in this test has been corrected to use data.loc[5,'hour'] = 7 (instead of 6)
        data = pd.DataFrame(
            data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
            columns=["hour", "y"],
        )

        theta_names = ["asymptote", "rate_constant"]

        def SSE(model, data):
            expr = sum(
                (data.y[i] - model.response_function[data.hour[i]]) ** 2
                for i in data.index
            )
            return expr

        solver_options = {"tol": 1e-8}

        self.data = data
        self.pest = parmest.Estimator(
            rooney_biegler_model_with_constraint,
            data,
            theta_names,
            SSE,
            solver_options=solver_options,
            tee=True,
        )

    def test_theta_est_with_square_initialization(self):
        obj_init = self.pest.objective_at_theta(initialize_parmest_model=True)
        objval, thetavals = self.pest.theta_est()

        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

    def test_theta_est_with_square_initialization_and_custom_init_theta(self):
        theta_vals_init = pd.DataFrame(
            data=[[19.0, 0.5]], columns=["asymptote", "rate_constant"]
        )
        obj_init = self.pest.objective_at_theta(
            theta_values=theta_vals_init, initialize_parmest_model=True
        )
        objval, thetavals = self.pest.theta_est()
        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

    def test_theta_est_with_square_initialization_diagnostic_mode_true(self):
        self.pest.diagnostic_mode = True
        obj_init = self.pest.objective_at_theta(initialize_parmest_model=True)
        objval, thetavals = self.pest.theta_est()

        self.assertAlmostEqual(objval, 4.3317112, places=2)
        self.assertAlmostEqual(
            thetavals["asymptote"], 19.1426, places=2
        )  # 19.1426 from the paper
        self.assertAlmostEqual(
            thetavals["rate_constant"], 0.5311, places=2
        )  # 0.5311 from the paper

        self.pest.diagnostic_mode = False


def _ishigami(unit_samples):
    # Ishigami function with inputs uniform on [-pi, pi]
    x = -np.pi + 2 * np.pi * unit_samples
    return (
        np.sin(x[:, 0])
        + 7 * np.sin(x[:, 1]) ** 2
        + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0])
    )


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
class TestSensitivityKernels(unittest.TestCase):
    def test_optimized_latin_hypercube(self):
        lb, ub = np.zeros(11), np.ones(11)
        plain = parmest._sample_initial_theta("latin_hypercube", 100, lb, ub, seed=1)
        optimized = parmest._sample_initial_theta(
            "latin_hypercube", 100, lb, ub, seed=1, lhs_optimization="random-cd"
        )
        np.testing.assert_array_equal(
            optimized,
            parmest._sample_initial_theta(
                "latin_hypercube", 100, lb, ub, seed=1, lhs_optimization="random-cd"
            ),
        )
        # Still a Latin hypercube: one point in each of the 100 strata
        for j in range(11):
            self.assertEqual(len(np.unique(np.floor(optimized[:, j] * 100))), 100)
        # Less correlation between the sampled thetas
        self.assertLess(
            parmest._max_input_rank_correlation(optimized),
            parmest._max_input_rank_correlation(plain),
        )
        self.assertLess(parmest._max_input_rank_correlation(optimized), 0.1)

    def test_max_input_rank_correlation(self):
        X = np.random.default_rng(0).uniform(size=(20, 2))
        expected = abs(scipy.stats.spearmanr(X[:, 0], X[:, 1])[0])
        self.assertAlmostEqual(parmest._max_input_rank_correlation(X), expected)
        self.assertEqual(parmest._max_input_rank_correlation(X[:, :1]), 0.0)

    def test_prcc_monotonic_outputs(self):
        X = np.random.default_rng(0).uniform(size=(50, 3))
        # Output is a monotonic function of x0 only
        rho, p_value = parmest._partial_rank_correlation(X, np.exp(X[:, 0]))
        self.assertAlmostEqual(rho[0], 1.0, places=10)
        self.assertAlmostEqual(p_value[0], 0.0, places=10)
        self.assertLess(abs(rho[1]), 0.5)
        self.assertGreater(p_value[1], 0.05)
        # Decreasing in x1
        rho, _ = parmest._partial_rank_correlation(X, -X[:, 1] ** 3)
        self.assertAlmostEqual(rho[1], -1.0, places=10)

    def test_prcc_constant_output(self):
        X = np.random.default_rng(0).uniform(size=(10, 2))
        rho, p_value = parmest._partial_rank_correlation(X, np.ones(10))
        self.assertTrue(np.all(np.isnan(rho)))
        self.assertTrue(np.all(np.isnan(p_value)))

    def test_srcc_and_prcc_definitions(self):
        n, k = 200, 4
        X = np.random.default_rng(1).uniform(size=(n, k))
        y = X @ np.array([4.0, 3.0, 1.0, 0.0])
        # partial=False is the Spearman rank correlation (n - 2 dof)
        rho, p_value = parmest._partial_rank_correlation(X, y, partial=False)
        for i in range(k):
            expected = scipy.stats.spearmanr(X[:, i], y)
            self.assertAlmostEqual(rho[i], expected[0], places=10)
            self.assertAlmostEqual(p_value[i], expected[1], places=8)
        # The PRCC is the partial correlation of the ranks, from the inverse of
        # their correlation matrix (n - k - 1 dof)
        ranks = np.column_stack(
            [scipy.stats.rankdata(c) for c in np.column_stack([X, y]).T]
        )
        P = np.linalg.inv(np.corrcoef(ranks, rowvar=False))
        expected = -P[:k, k] / np.sqrt(np.diag(P)[:k] * P[k, k])
        rho_partial, p_partial = parmest._partial_rank_correlation(X, y)
        np.testing.assert_allclose(rho_partial, expected, atol=1e-10)
        t_stat = expected * np.sqrt((n - k - 1) / (1 - expected**2))
        np.testing.assert_allclose(
            p_partial, 2 * scipy.stats.t.sf(np.abs(t_stat), n - k - 1), atol=1e-10
        )
        # The other thetas dilute the Spearman coefficient
        self.assertTrue(np.all(np.abs(rho_partial[:3]) > np.abs(rho[:3])))

    def test_sobol_sample_matrices(self):
        N, k = 8, 3
        samples = parmest._sobol_sample_matrices(N, k, True, seed=1)
        self.assertEqual(samples.shape, (N * (2 * k + 2), k))
        blocks = samples.reshape(2 * k + 2, N, k)
        A, B = blocks[0], blocks[1]
        for i in range(k):
            AB, BA = blocks[2 + i], blocks[2 + k + i]
            np.testing.assert_array_equal(AB[:, i], B[:, i])
            np.testing.assert_array_equal(np.delete(AB, i, 1), np.delete(A, i, 1))
            np.testing.assert_array_equal(BA[:, i], A[:, i])
            np.testing.assert_array_equal(np.delete(BA, i, 1), np.delete(B, i, 1))

    def test_sobol_indices_ishigami(self):
        # Analytical indices of the Ishigami function (a=7, b=0.1)
        samples = parmest._sobol_sample_matrices(2048, 3, True, seed=1)
        S1, ST, S2 = parmest._sobol_indices(_ishigami(samples), 3, True)
        np.testing.assert_allclose(S1, [0.3139, 0.4424, 0.0], atol=0.02)
        np.testing.assert_allclose(ST, [0.5576, 0.4424, 0.2437], atol=0.02)
        self.assertAlmostEqual(S2[0, 2], 0.2437, delta=0.02)
        self.assertAlmostEqual(S2[0, 1], 0.0, delta=0.02)
        self.assertAlmostEqual(S2[1, 2], 0.0, delta=0.02)
        self.assertTrue(np.all(np.isnan(S2[np.tril_indices(3)])))

        # First order design (no BA matrices)
        samples = parmest._sobol_sample_matrices(2048, 3, False, seed=1)
        S1, ST, S2 = parmest._sobol_indices(_ishigami(samples), 3, False)
        np.testing.assert_allclose(S1, [0.3139, 0.4424, 0.0], atol=0.02)
        np.testing.assert_allclose(ST, [0.5576, 0.4424, 0.2437], atol=0.02)
        self.assertIsNone(S2)

    def test_sobol_indices_leave_out_nonfinite(self):
        N, k = 64, 3
        y = _ishigami(parmest._sobol_sample_matrices(N, k, False, seed=1))
        # A failed solve in AB_2 for base sample 5 leaves out base sample 5
        y_failed = y.copy()
        y_failed[3 * N + 5] = np.nan
        y_dropped = np.delete(y.reshape(k + 2, N), 5, axis=1).ravel()
        for a, b in zip(
            parmest._sobol_indices(y_failed, k, False)[:2],
            parmest._sobol_indices(y_dropped, k, False)[:2],
        ):
            np.testing.assert_allclose(a, b)

    def test_sobol_indices_constant_output(self):
        S1, ST, S2 = parmest._sobol_indices(np.ones(8 * 6), 2, True)
        self.assertTrue(np.all(np.isnan(S1)))
        self.assertTrue(np.all(np.isnan(ST)))
        self.assertTrue(np.all(np.isnan(S2)))

    def test_morris_trajectories(self):
        r, k, p = 5, 3, 4
        delta = p / (2 * (p - 1))
        samples, step_inputs, step_signs = parmest._morris_trajectories(r, k, p, seed=3)
        self.assertEqual(samples.shape, (r * (k + 1), k))
        # Every point is on the level grid
        levels = samples * (p - 1)
        np.testing.assert_allclose(levels, np.round(levels), atol=1e-12)
        self.assertTrue(np.all((samples >= 0) & (samples <= 1)))
        # Each step moves only the recorded input, by +/- delta
        steps = np.diff(samples.reshape(r, k + 1, k), axis=1)
        for t in range(r):
            np.testing.assert_array_equal(np.sort(step_inputs[t]), np.arange(k))
            for j in range(k):
                expected = np.zeros(k)
                expected[step_inputs[t, j]] = step_signs[t, j] * delta
                np.testing.assert_allclose(steps[t, j], expected, atol=1e-12)

    def test_morris_statistics_linear(self):
        samples, step_inputs, step_signs = parmest._morris_trajectories(6, 3, 4, seed=3)
        y = samples @ np.array([2.0, 0.0, -5.0])
        mu, mu_star, sigma = parmest._morris_statistics(y, step_inputs, step_signs, 4)
        np.testing.assert_allclose(mu, [2.0, 0.0, -5.0], atol=1e-12)
        np.testing.assert_allclose(mu_star, [2.0, 0.0, 5.0], atol=1e-12)
        np.testing.assert_allclose(sigma, [0.0, 0.0, 0.0], atol=1e-12)

    def test_morris_statistics_nonlinear_and_nonfinite(self):
        r, k = 8, 2
        samples, step_inputs, step_signs = parmest._morris_trajectories(r, k, 4, seed=4)
        # The effect of x0 depends on x1, so its elementary effects vary
        y = samples[:, 0] * samples[:, 1]
        _, mu_star, sigma = parmest._morris_statistics(y, step_inputs, step_signs, 4)
        self.assertTrue(np.all(sigma > 0))

        # A failed solve at the start of trajectory 0 removes one elementary
        # effect of the first input moved
        y[0] = np.nan
        i = step_inputs[0, 0]
        _, mu_star_nan, _ = parmest._morris_statistics(y, step_inputs, step_signs, 4)
        self.assertTrue(np.all(np.isfinite(mu_star_nan)))
        self.assertAlmostEqual(mu_star_nan[1 - i], mu_star[1 - i])

        # Fewer than 2 elementary effects gives a NaN sigma
        mu, _, sigma = parmest._morris_statistics(
            np.full(r * (k + 1), np.nan), step_inputs, step_signs, 4
        )
        self.assertTrue(np.all(np.isnan(mu)))
        self.assertTrue(np.all(np.isnan(sigma)))


class TwoSolutionExperiment(Experiment):
    def get_labeled_model(self):
        m = pyo.ConcreteModel()
        m.theta = pyo.Var(initialize=2.0, bounds=(0.0, 5.0))
        m.theta.fix()
        m.y = pyo.Var(initialize=0.5)
        m.eq = pyo.Constraint(expr=(m.y - m.theta) ** 2 == 1.0)
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_outputs.update([(m.y, 0.0)])
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update([(m.theta, pyo.ComponentUID(m.theta))])
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error.update([(m.y, None)])
        return m


class _UnboundedThetaExperiment(LinearThetaExperiment):
    def create_model(self):
        super().create_model()
        self.model.theta.setlb(None)
        self.model.theta.setub(None)


def _rooney_biegler_estimator(n_experiments=6):
    from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import (
        RooneyBieglerExperiment,
    )

    data = pd.DataFrame(
        data=[[1, 8.3], [2, 10.3], [3, 19.0], [4, 16.0], [5, 15.6], [7, 19.8]],
        columns=["hour", "y"],
    )
    exp_list = [RooneyBieglerExperiment(data.loc[i, :]) for i in range(n_experiments)]
    hours = data["hour"].to_numpy()[:n_experiments]
    return parmest.Estimator(exp_list, obj_function="SSE"), hours


def _rooney_biegler_y(hours, theta_samples):
    # Outputs of the Rooney-Biegler model, shape (n_samples, n_experiments)
    asymptote = theta_samples[:, [0]]
    rate_constant = theta_samples[:, [1]]
    return asymptote * (1 - np.exp(-rate_constant * hours[None, :]))


@unittest.skipIf(
    not parmest.parmest_available,
    "Cannot test parmest: required dependencies are missing",
)
class TestParmestSensitivity(unittest.TestCase):
    # Bounds tighter than the model bounds, so every solve is well-posed
    rb_bounds = {"asymptote": (10.0, 30.0), "rate_constant": (0.2, 1.0)}
    rb_lb = np.array([10.0, 0.2])
    rb_ub = np.array([30.0, 1.0])

    def _check_index(self, df, n_experiments, outputs, theta_names):
        self.assertEqual(list(df.index.names), ["experiment", "output", "parameter"])
        expected = [
            (e, o, p)
            for e in range(n_experiments)
            for o in outputs
            for p in theta_names
        ]
        self.assertEqual(list(df.index), expected)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_prcc_rooney_biegler(self):
        pest, hours = _rooney_biegler_estimator()
        prcc = pest.sensitivity_prcc(n_samples=20, theta_bounds=self.rb_bounds, seed=1)
        self._check_index(prcc, 6, ["y"], ["asymptote", "rate_constant"])
        self.assertEqual(list(prcc.columns), ["PRCC", "p-value"])

        # Same samples evaluated with the analytical model
        theta = parmest._sample_initial_theta(
            "latin_hypercube",
            20,
            self.rb_lb,
            self.rb_ub,
            seed=1,
            lhs_optimization="random-cd",
        )
        y = _rooney_biegler_y(hours, theta)
        for e in range(6):
            rho, p_value = parmest._partial_rank_correlation(theta, y[:, e])
            np.testing.assert_allclose(prcc.loc[(e, "y"), "PRCC"], rho, atol=1e-6)
            np.testing.assert_allclose(
                prcc.loc[(e, "y"), "p-value"], p_value, atol=1e-6
            )
        # The output increases with both parameters
        self.assertTrue(np.all(prcc["PRCC"] > 0))

        # Spearman coefficients of outputs rounded to whole numbers
        srcc = pest.sensitivity_prcc(
            n_samples=20,
            theta_bounds=self.rb_bounds,
            seed=1,
            partial=False,
            output_decimals=0,
        )
        self.assertEqual(list(srcc.columns), ["SRCC", "p-value"])
        for e in range(6):
            rho, _ = parmest._partial_rank_correlation(
                theta, np.round(y[:, e]), partial=False
            )
            np.testing.assert_allclose(srcc.loc[(e, "y"), "SRCC"], rho, atol=1e-6)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_prcc_warns_on_correlated_samples(self):
        pest, _ = _rooney_biegler_estimator(n_experiments=1)
        theta = parmest._sample_initial_theta(
            "uniform_random", 8, self.rb_lb, self.rb_ub, seed=3
        )
        max_corr = parmest._max_input_rank_correlation(theta)
        self.assertGreater(max_corr, 0.1)
        log = io.StringIO()
        with LoggingIntercept(log, "pyomo.contrib.parmest", logging.WARNING):
            pest.sensitivity_prcc(
                n_samples=8,
                sampling_method="uniform_random",
                theta_bounds=self.rb_bounds,
                seed=3,
            )
        self.assertIn(f"{max_corr:.3f}", log.getvalue())

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_warmstart_with_multiple_solutions(self):
        # (y - theta)^2 = 1 has the solutions theta - 1 and theta + 1. Every
        # solve with "none" starts from y = 0.5, below both solutions, so it
        # finds theta - 1.
        pest = parmest.Estimator([TwoSolutionExperiment()])
        theta_samples = np.array([[2.0], [4.0], [2.0]])
        _, none = pest._simulate_outputs_at_theta(
            theta_samples, ["theta"], "ipopt", warmstart="none"
        )
        _, previous = pest._simulate_outputs_at_theta(
            theta_samples, ["theta"], "ipopt", warmstart="previous"
        )
        np.testing.assert_allclose(none[:, 0], [1.0, 3.0, 1.0], rtol=1e-6)
        # The second solve at theta = 2 starts from y = 3 (a solution), so the
        # same theta gives a different output
        np.testing.assert_allclose(previous[:, 0], [1.0, 3.0, 3.0], rtol=1e-6)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_sobol_rooney_biegler(self):
        pest, hours = _rooney_biegler_estimator(n_experiments=2)
        N = 8
        sobol, sobol_s2 = pest.sensitivity_sobol(
            n_samples=N, calc_second_order=True, theta_bounds=self.rb_bounds, seed=1
        )
        self._check_index(sobol, 2, ["y"], ["asymptote", "rate_constant"])
        self.assertEqual(list(sobol.columns), ["S1", "ST"])
        self.assertEqual(
            list(sobol_s2.index.names),
            ["experiment", "output", "parameter_1", "parameter_2"],
        )
        self.assertEqual(
            list(sobol_s2.index),
            [(e, "y", "asymptote", "rate_constant") for e in range(2)],
        )

        # Same design evaluated with the analytical model
        unit = parmest._sobol_sample_matrices(N, 2, True, seed=1)
        y = _rooney_biegler_y(hours, self.rb_lb + (self.rb_ub - self.rb_lb) * unit)
        for e in range(2):
            S1, ST, S2 = parmest._sobol_indices(y[:, e], 2, True)
            np.testing.assert_allclose(sobol.loc[(e, "y"), "S1"], S1, atol=1e-6)
            np.testing.assert_allclose(sobol.loc[(e, "y"), "ST"], ST, atol=1e-6)
            self.assertAlmostEqual(
                sobol_s2.loc[(e, "y", "asymptote", "rate_constant"), "S2"],
                S2[0, 1],
                places=6,
            )

        # Without second order indices only one DataFrame is returned
        sobol = pest.sensitivity_sobol(n_samples=4, theta_bounds=self.rb_bounds, seed=1)
        self.assertIsInstance(sobol, pd.DataFrame)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_morris_rooney_biegler(self):
        pest, hours = _rooney_biegler_estimator()
        morris = pest.sensitivity_morris(
            n_trajectories=5, theta_bounds=self.rb_bounds, seed=1
        )
        self._check_index(morris, 6, ["y"], ["asymptote", "rate_constant"])
        self.assertEqual(list(morris.columns), ["mu", "mu_star", "sigma", "important"])

        # Same trajectories evaluated with the analytical model
        unit, step_inputs, step_signs = parmest._morris_trajectories(5, 2, 4, seed=1)
        y = _rooney_biegler_y(hours, self.rb_lb + (self.rb_ub - self.rb_lb) * unit)
        for e in range(6):
            mu, mu_star, sigma = parmest._morris_statistics(
                y[:, e], step_inputs, step_signs, 4
            )
            np.testing.assert_allclose(morris.loc[(e, "y"), "mu"], mu, atol=1e-6)
            np.testing.assert_allclose(
                morris.loc[(e, "y"), "mu_star"], mu_star, atol=1e-6
            )
            np.testing.assert_allclose(morris.loc[(e, "y"), "sigma"], sigma, atol=1e-6)
            important = mu_star >= 0.5 * mu_star.max()
            np.testing.assert_array_equal(morris.loc[(e, "y"), "important"], important)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_morris_subset_of_thetas(self):
        # rate_constant stays at its value in the labeled model (0.5), so the
        # output is linear in asymptote
        pest, hours = _rooney_biegler_estimator()
        morris = pest.sensitivity_morris(
            n_trajectories=3,
            theta_names="asymptote",
            theta_bounds=self.rb_bounds,
            seed=1,
        )
        self._check_index(morris, 6, ["y"], ["asymptote"])
        np.testing.assert_allclose(
            morris["mu"], 20.0 * (1 - np.exp(-0.5 * hours)), rtol=1e-6
        )
        np.testing.assert_allclose(morris["sigma"], 0.0, atol=1e-5)
        self.assertTrue(morris["important"].all())

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_morris_indexed_theta_and_model_bounds(self):
        # y = theta[a] + 2 theta[b], with model bounds [-10, 10] on both
        pest = parmest.Estimator(
            [IndexedThetaExperiment(2.0, 3.0)], solver_options={"max_iter": 100}
        )
        morris = pest.sensitivity_morris(n_trajectories=3, seed=0)
        self._check_index(morris, 1, ["y"], ["theta[a]", "theta[b]"])
        np.testing.assert_allclose(morris["mu"], [20.0, 40.0], rtol=1e-6)
        self.assertTrue(morris["important"].all())

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_morris_multiple_outputs(self):
        # y = theta + x and z = 2 theta + x, with theta in [-10, 10]
        exp_list = [
            LinearThetaExperiment(1.0, 2.0, include_second_output=True),
            LinearThetaExperiment(2.0, 3.0, include_second_output=True),
        ]
        pest = parmest.Estimator(exp_list, obj_function="SSE")
        morris = pest.sensitivity_morris(n_trajectories=3, seed=0)
        self._check_index(morris, 2, ["y", "z"], ["theta"])
        np.testing.assert_allclose(morris["mu"], [20.0, 40.0, 20.0, 40.0], rtol=1e-6)

    @unittest.skipIf(not ipopt_available, "The 'ipopt' solver is not available")
    def test_failed_solves_are_left_out(self):
        # y = theta + 1 with y <= 2, so solves with theta > 1 are infeasible
        pest = parmest.Estimator(
            [BoundedLinearThetaExperiment(1.0, 2.0)], obj_function="SSE"
        )
        log = io.StringIO()
        with LoggingIntercept(log, "pyomo.contrib.parmest", logging.WARNING):
            prcc = pest.sensitivity_prcc(n_samples=20, seed=0)
        self.assertRegex(log.getvalue(), r"\d+ of 20 solves did not terminate")
        self.assertAlmostEqual(prcc.loc[(0, "y", "theta"), "PRCC"], 1.0)

        # The levels in [-10, 4] are -10, -5.33, -0.67 and 4, so steps between
        # -10 and -0.67 are feasible and steps between -5.33 and 4 are not
        with LoggingIntercept(log, "pyomo.contrib.parmest", logging.WARNING):
            morris = pest.sensitivity_morris(
                n_trajectories=8, theta_bounds={"theta": (-10.0, 4.0)}, seed=0
            )
        self.assertAlmostEqual(morris.loc[(0, "y", "theta"), "mu"], 14.0, places=5)

    def test_sensitivity_input_errors(self):
        pest, _ = _rooney_biegler_estimator()
        with self.assertRaisesRegex(ValueError, "Invalid theta names"):
            pest.sensitivity_prcc(theta_names=["k1"])
        with self.assertRaisesRegex(ValueError, "Duplicate theta names"):
            pest.sensitivity_prcc(theta_names=["asymptote", "asymptote"])
        with self.assertRaisesRegex(ValueError, "at least one theta name"):
            pest.sensitivity_prcc(theta_names=[])
        with self.assertRaisesRegex(TypeError, "theta_bounds must be a dict"):
            pest.sensitivity_prcc(theta_bounds=[(10.0, 30.0), (0.2, 1.0)])
        with self.assertRaisesRegex(ValueError, "Invalid theta names.*theta_bounds"):
            pest.sensitivity_prcc(theta_bounds={"k1": (0.0, 1.0)})
        with self.assertRaisesRegex(ValueError, "must be less than its upper"):
            pest.sensitivity_prcc(theta_bounds={"asymptote": (30.0, 10.0)})
        with self.assertRaisesRegex(ValueError, "must be finite"):
            pest.sensitivity_prcc(theta_bounds={"asymptote": (10.0, np.inf)})
        with self.assertRaisesRegex(ValueError, "needs a lower and upper bound"):
            parmest.Estimator(
                [_UnboundedThetaExperiment(1.0, 2.0)]
            ).sensitivity_morris()

        with self.assertRaisesRegex(TypeError, "n_samples must be an integer"):
            pest.sensitivity_prcc(n_samples=10.0, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(ValueError, "number of varied thetas plus 1"):
            pest.sensitivity_prcc(n_samples=3, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(ValueError, "Invalid multistart_sampling_method"):
            pest.sensitivity_prcc(sampling_method="grid", theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(TypeError, "output_decimals must be an integer"):
            pest.sensitivity_prcc(output_decimals=1.5, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(ValueError, "warmstart must be either"):
            pest.sensitivity_morris(warmstart="neighbor", theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(TypeError, "n_samples must be an integer"):
            pest.sensitivity_sobol(n_samples=8.0, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(ValueError, "n_samples must be at least 2"):
            pest.sensitivity_sobol(n_samples=1, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(TypeError, "n_trajectories must be an integer"):
            pest.sensitivity_morris(n_trajectories=4.0, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(ValueError, "n_trajectories must be at least 2"):
            pest.sensitivity_morris(n_trajectories=1, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(TypeError, "num_levels must be an integer"):
            pest.sensitivity_morris(num_levels=4.0, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(ValueError, "num_levels must be an even"):
            pest.sensitivity_morris(num_levels=5, theta_bounds=self.rb_bounds)
        with self.assertRaisesRegex(ValueError, "screening_threshold must be"):
            pest.sensitivity_morris(
                screening_threshold=1.5, theta_bounds=self.rb_bounds
            )

    def test_sensitivity_deprecated_interface(self):
        with LoggingIntercept(io.StringIO(), "pyomo"):
            pest = parmest.Estimator(
                lambda data: pyo.ConcreteModel(), pd.DataFrame({"x": [1.0]}), ["theta"]
            )
        for method in (
            pest.sensitivity_prcc,
            pest.sensitivity_sobol,
            pest.sensitivity_morris,
        ):
            with self.assertRaisesRegex(RuntimeError, "deprecated parmest interface"):
                method()


if __name__ == "__main__":
    unittest.main()
