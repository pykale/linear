import warnings

import numpy as np
import osqp
import scipy.sparse as sparse
from cvxopt import matrix, solvers
from scipy.linalg import lu_factor, lu_solve
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.preprocessing import LabelBinarizer

from kalelinear._domain import split_source_target
from kalelinear.utils import kernel_fit_matrices, to_numpy


class BaseKaleEstimator(BaseEstimator, ClassifierMixin):
    """Base class for Kale-Linear classifiers."""

    def __init__(
        self,
        kernel="linear",
        k_neighbors=5,
        manifold_metric="cosine",
        knn_mode="distance",
        pos_label=1,
        neg_label=-1,
        **kwargs,
    ):
        super().__init__()
        self.kernel = kernel
        self.k_neighbors = k_neighbors
        self.manifold_metric = manifold_metric
        self.knn_mode = knn_mode
        self.coef_ = None
        self.support_ = None
        self._lb = LabelBinarizer(pos_label=pos_label, neg_label=neg_label)
        self.kwargs = kwargs
        self.X = None
        self.y = None

    @classmethod
    def _solve_semi_dual(cls, x_kernel_matrix, y, obj_core, C, solver="osqp"):
        """Solve the SVM dual of each column of ``y``, with labels in {-1, 1}.

        The matrix factorizations do not depend on the labels, so they are computed once and shared by all classes.
        """
        x_kernel_matrix = to_numpy(x_kernel_matrix)
        y = to_numpy(y)
        obj_core = to_numpy(obj_core)
        y_columns = y.reshape(y.shape[0], -1)
        n_labeled = y.shape[0]

        lu_piv = lu_factor(obj_core)
        # Labeled block of ``x_kernel_matrix @ inv(obj_core)``
        hessian = lu_solve(lu_piv, x_kernel_matrix[:n_labeled].T, trans=1)[:n_labeled].T
        factor = cls._psd_factor(hessian)

        dual_coef = np.zeros((x_kernel_matrix.shape[0], y_columns.shape[1]))
        support_ = []
        for i, y_i in enumerate(y_columns.T):
            alpha = cls._quadprog(factor * y_i[:, None], y_i, C, solver)
            dual_coef[:n_labeled, i] = y_i * alpha
            support_.append(np.flatnonzero(alpha > 1e-8))

        coef_ = lu_solve(lu_piv, dual_coef)
        scores = x_kernel_matrix[:n_labeled] @ coef_
        intercept_ = np.array([cls._svm_intercept(f_i, y_i) for f_i, y_i in zip(scores.T, y_columns.T)])
        if y.ndim == 1:
            return coef_.reshape(-1), support_, intercept_[0]
        return coef_, support_, intercept_

    @staticmethod
    def _svm_intercept(scores, y):
        """Return the ``b`` that minimizes the hinge loss ``sum(max(0, 1 - y * (scores + b)))``.

        The loss is piecewise linear in ``b``, with a kink at ``y_i - scores_i`` for each sample. Its slope starts at
        minus the number of positive samples and increases by one at each kink, so it is zero after ``n_positive`` kinks.
        """
        kinks = np.sort(y - scores)
        n_positive = np.count_nonzero(y > 0)
        return kinks[max(n_positive - 1, 0) : n_positive + 1].mean()

    @staticmethod
    def _psd_factor(matrix_):
        """Return ``F`` such that ``F @ F.T`` is the projection of ``matrix_`` onto the PSD cone.

        The semi-dual Hessian is only positive-semidefinite up to rounding (manifold/MMD terms such as ``L @ K`` are
        not PSD in general), which makes convex QP solvers such as osqp fail on some datasets. ``F`` has one column per
        positive eigenvalue, so it is thin for a linear kernel with fewer features than samples.
        """
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (matrix_ + matrix_.T))
        keep = eigenvalues > 1e-12 * max(eigenvalues[-1], 0)
        return eigenvectors[:, keep] * np.sqrt(eigenvalues[keep])

    @classmethod
    def _quadprog(cls, factor, y, C, solver="osqp"):
        """Minimize ``0.5 * ||factor.T @ a||^2 - sum(a)`` subject to ``0 <= a <= C / n_labeled`` and ``y @ a = 0``."""
        n_labeled, rank = factor.shape
        upper_bound = C / n_labeled

        if solver == "cvxopt":
            G = np.vstack((-np.eye(n_labeled), np.eye(n_labeled)))
            h = np.zeros((2 * n_labeled, 1))
            h[n_labeled:, :] = upper_bound
            solvers.options["show_progress"] = False
            sol = solvers.qp(
                matrix((factor @ factor.T).astype(np.float64)),
                matrix(-np.ones((n_labeled, 1))),
                matrix(G),
                matrix(h),
                matrix(y.reshape(1, -1).astype(np.float64)),
                matrix(np.zeros(1)),
            )
            return np.array(sol["x"]).reshape(n_labeled)

        if solver == "osqp":
            # Solve for ``b = a / upper_bound``, which is in [0, 1], so that the solver tolerance does not depend on the
            # number of samples.
            constraints = sparse.vstack([sparse.eye(n_labeled), y.reshape(1, -1).astype(np.float64)], format="csc")
            if rank <= n_labeled // 2:
                # Low rank, e.g. a linear kernel with few features: the extra variable
                # ``z = sqrt(upper_bound) * factor.T @ b`` avoids the dense n_labeled x n_labeled Hessian.
                n_extra = rank
                P = sparse.block_diag([sparse.csc_matrix((n_labeled, n_labeled)), sparse.eye(rank)], format="csc")
                link = sparse.csc_matrix(np.sqrt(upper_bound) * factor.T)
                constraints = sparse.bmat([[constraints, None], [link, -sparse.eye(rank)]], format="csc")
            else:
                n_extra = 0
                P = sparse.csc_matrix(upper_bound * factor @ factor.T)
            q = np.concatenate((-np.ones(n_labeled), np.zeros(n_extra)))
            lower = np.zeros(n_labeled + 1 + n_extra)
            upper = np.concatenate((np.ones(n_labeled), np.zeros(1 + n_extra)))

            prob = osqp.OSQP()
            prob.setup(P, q, constraints, lower, upper, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=20000)
            result = prob.solve()
            if result.info.status != "solved":
                warnings.warn(f"The osqp solver did not converge: {result.info.status}.", ConvergenceWarning)
            return upper_bound * np.clip(result.x[:n_labeled], 0, 1)

        raise ValueError("Invalid QP solver")

    @classmethod
    def _solve_semi_ls(cls, Q, y):
        """Solve ``Q @ coef = y``, with zeros in place of the labels of unlabeled samples."""
        Q = to_numpy(Q)
        y = to_numpy(y)
        y_ = np.zeros((Q.shape[0], *y.shape[1:]))
        y_[: y.shape[0]] = y
        return np.linalg.solve(Q, y_)

    @staticmethod
    def _labeled_loss_matrix(n_samples, n_labeled, fit_intercept=False):
        """Return ``J`` such that the squared loss on the labeled samples is ``(y - f).T @ J @ (y - f)``.

        With an intercept, ``J`` also subtracts the mean over the labeled samples, which eliminates the intercept.
        """
        J = np.zeros((n_samples, n_samples))
        J[:n_labeled, :n_labeled] = np.eye(n_labeled)
        if fit_intercept:
            J[:n_labeled, :n_labeled] -= 1 / n_labeled
        return J

    @classmethod
    def _fit_semi_ls(cls, Q, x_kernel_matrix, y, fit_intercept=False):
        """Return the coefficients and the intercept, where ``Q`` is built with ``_labeled_loss_matrix``."""
        if not fit_intercept:
            return cls._solve_semi_ls(Q, y), 0.0
        coef_ = cls._solve_semi_ls(Q, y - y.mean(axis=0))
        # The intercept is not penalized, so the residuals of the labeled samples have zero mean
        intercept_ = (y - x_kernel_matrix[: y.shape[0]] @ coef_).mean(axis=0)
        return coef_, intercept_

    def _get_fit_data(self):
        if getattr(self, "X", None) is not None:
            return to_numpy(self.X)
        raise NotFittedError("This estimator is not fitted yet. Call 'fit' before using this estimator.")

    def decision_function(self, X):
        x_np = to_numpy(X)
        x_kernel_matrix = pairwise_kernels(
            x_np, self._get_fit_data(), metric=self.kernel, filter_params=True, **self.kwargs
        )
        scores = np.dot(x_kernel_matrix, to_numpy(self.coef_))
        return scores

    def predict(self, X):
        scores = to_numpy(self.decision_function(X))
        y_pred = self._lb.inverse_transform(scores)
        return y_pred


class BaseDomainAdaptationEstimator(BaseKaleEstimator):
    """Base class for domain adaptation estimators."""

    @staticmethod
    def _prepare_kernel_fit_data(X, y=None, covariates=None, kernel="linear", **kwargs):
        """Prepare numpy fit arrays and common kernel matrices."""
        metric = kwargs.pop("metric", kernel)
        filter_params = kwargs.pop("filter_params", True)
        X = to_numpy(X)
        y = to_numpy(y)
        covariates = to_numpy(covariates)
        x_kernel_matrix, unit_matrix, centering_matrix, n = kernel_fit_matrices(
            X,
            metric=metric,
            filter_params=filter_params,
            **kwargs,
        )

        return X, y, covariates, x_kernel_matrix, unit_matrix, centering_matrix, n

    def _split_source_target_by_covariate(
        self,
        X,
        y,
        covariates,
        target_covariate=None,
        unlabeled_value=None,
    ):
        """Split combined domain data into source and target blocks."""
        if covariates is None:
            raise ValueError("`covariates` must be provided to identify source and target domains.")

        X = to_numpy(X)
        y = to_numpy(y)
        covariates = to_numpy(covariates)

        if y is None:
            raise ValueError("`y` must contain source labels.")
        split = split_source_target(X, covariates, target_covariate=target_covariate)
        source_idx = split.source_idx
        target_idx = split.target_idx
        ns = source_idx.shape[0]
        n_samples = X.shape[0]

        y = np.asarray(y)
        if y.shape[0] == ns:
            ys = y
            target_labeled_idx = np.array([], dtype=int)
        elif y.shape[0] == n_samples:
            ys = y[source_idx]
            target_labels = y[target_idx]
            if unlabeled_value is None:
                target_labeled_mask = np.ones(target_idx.shape[0], dtype=bool)
            else:
                target_labeled_mask = target_labels != unlabeled_value
            target_labeled_idx = target_idx[target_labeled_mask]
        else:
            raise ValueError("`y` must contain either source labels only or one label per sample in `X`.")

        target_unlabeled_idx = np.setdiff1d(target_idx, target_labeled_idx, assume_unique=True)
        target_fit_idx = np.concatenate([target_labeled_idx, target_unlabeled_idx])
        y_target = y[target_labeled_idx] if target_labeled_idx.size > 0 else None

        return {
            "Xs": X[source_idx],
            "ys": ys,
            "X_target": X[target_fit_idx],
            "y_target": y_target,
            "source_idx": source_idx,
            "target_idx": target_idx,
            "target_fit_idx": target_fit_idx,
            "target_covariate": split.target_covariate,
        }


__all__ = ["BaseKaleEstimator", "BaseDomainAdaptationEstimator"]
