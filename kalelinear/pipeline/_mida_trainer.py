"""Transformer -> Maximum Independence Domain Adaptation -> Estimator training pipelines.

Both trainers are built on scikit-learn's public ``Pipeline`` and ``GridSearchCV`` /
``RandomizedSearchCV``. The pipeline steps are named ``"transformer"`` (optional), ``"mida"`` and
``"estimator"``, so search grids use the usual ``step__parameter`` syntax, e.g. ``mida__mu`` or
``estimator__C``.

References:
    [1] Yan, K., Kou, L. and Zhang, D., 2018. Learning domain-invariant subspace using domain features and
        independence maximization. IEEE transactions on cybernetics, 48(1), pp.288-299.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone, MetaEstimatorMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.utils import get_tags
from sklearn.utils._param_validation import HasMethods, Integral, Interval, Real, StrOptions
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from kalelinear._covariates import check_tabular_covariates
from kalelinear.transformer import MIDA

INV_REG_COEF = np.logspace(start=-15, stop=15, num=10 + 1, base=2)

CLASSIFIERS = {
    "lda": LinearDiscriminantAnalysis(),
    "lr": LogisticRegression(),
    "linear_svm": LinearSVC(),
    "svm": SVC(kernel="linear"),
    "ridge": RidgeClassifier(),
}

CLASSIFIER_PARAMS = {
    "lda": {"tol": np.array([0.00001, 0.0001, 0.001])},
    "lr": {"C": INV_REG_COEF},
    "linear_svm": {"C": INV_REG_COEF},
    "svm": {"C": INV_REG_COEF},
    "ridge": {"alpha": 1 / (2 * INV_REG_COEF)},
}

MIDA_PARAMS = {
    "mu": 1 / (2 * INV_REG_COEF),
    "eta": 1 / (2 * INV_REG_COEF),
    "ignore_y": [True, False],
    "augment": ["pre", "post", None],
}

_SEARCH_PARAMS = ["scoring", "n_jobs", "pre_dispatch", "refit", "cv", "verbose", "error_score", "return_train_score"]


def _stack_columns(X, covariates):
    """Append ``covariates`` to ``X`` as extra columns of an object array."""
    X = np.asarray(X)
    out = np.empty((X.shape[0], X.shape[1] + covariates.shape[1]), dtype=object)
    out[:, : X.shape[1]] = X
    out[:, X.shape[1] :] = covariates
    return out


def _inner_has(attr):
    return lambda self: hasattr(self.inner, attr)


class _CovariateStep(TransformerMixin, BaseEstimator):
    """Pipeline step that carries covariates as trailing columns of ``X``.

    ``Pipeline`` and the scikit-learn searches only pass ``X`` to ``predict`` and to scorers, so covariates are
    appended to ``X`` and split off again inside the step. The parameters of ``inner`` are exposed without a prefix,
    so ``mida__mu`` reaches ``MIDA.mu``.

    Parameters
    ----------
    inner : estimator
        The wrapped transformer (e.g. ``MIDA``).
    n_covariates : int
        Number of trailing covariate columns in the input.
    consume_covariates : bool
        If True, ``inner`` receives the covariates (``inner.fit(X, y, covariates=...)``) and the output is a plain
        feature matrix. If False, ``inner`` only sees ``X`` and the covariates are passed through to the next step.
    """

    def __init__(self, inner, n_covariates=0, consume_covariates=False):
        self.inner = inner
        self.n_covariates = n_covariates
        self.consume_covariates = consume_covariates

    def get_params(self, deep=True):
        params = super().get_params(deep=False)
        if deep:
            params.update(self.inner.get_params(deep=True))
        return params

    def set_params(self, **params):
        own = {k: params.pop(k) for k in ("inner", "n_covariates", "consume_covariates") if k in params}
        if own:
            super().set_params(**own)
        if params:
            self.inner.set_params(**params)
        return self

    def _split(self, Xc):
        Xc = np.asarray(Xc, dtype=object)
        n_features = Xc.shape[1] - self.n_covariates
        X = Xc[:, :n_features].astype(float)
        covariates = Xc[:, n_features:]
        if covariates.shape[1] == 0 or all(v is None for v in covariates.ravel()):
            covariates = None
        elif self.consume_covariates and getattr(self.inner, "covariate_encoder", None) is None:
            covariates = covariates.astype(float)
        return X, covariates

    def _output(self, Z, Xc):
        Xc = np.asarray(Xc, dtype=object)
        return _stack_columns(Z, Xc[:, Xc.shape[1] - self.n_covariates :])

    def fit(self, Xc, y=None, **fit_params):
        X, covariates = self._split(Xc)
        if self.consume_covariates:
            self.inner.fit(X, y, covariates=covariates, **fit_params)
        else:
            self.inner.fit(X, y, **fit_params)
        self.n_features_in_ = np.shape(Xc)[1]
        return self

    def transform(self, Xc):
        X, covariates = self._split(Xc)
        if self.consume_covariates:
            return self.inner.transform(X, covariates=covariates)
        return self._output(self.inner.transform(X), Xc)

    def fit_transform(self, Xc, y=None, **fit_params):
        # Use the inner fit_transform when there is one: it can differ from fit().transform(), e.g. TargetEncoder
        # cross-fits its training encodings to avoid target leakage.
        if not hasattr(self.inner, "fit_transform"):
            return self.fit(Xc, y, **fit_params).transform(Xc)
        X, covariates = self._split(Xc)
        if self.consume_covariates:
            Z = self.inner.fit_transform(X, y, covariates=covariates, **fit_params)
        else:
            Z = self.inner.fit_transform(X, y, **fit_params)
        self.n_features_in_ = np.shape(Xc)[1]
        return Z if self.consume_covariates else self._output(Z, Xc)

    @available_if(_inner_has("inverse_transform"))
    def inverse_transform(self, X):
        """Inverse transform plain features (without covariate columns)."""
        return self.inner.inverse_transform(X)


def _unwrap(step):
    return step.inner if isinstance(step, _CovariateStep) else step


def _coef_to_input_space(coef, transformer):
    """Map linear coefficients on ``transformer`` outputs back to its input features.

    Supports the linear transformers ``StandardScaler``, ``RobustScaler``, ``MaxAbsScaler``, ``MinMaxScaler`` (with
    ``clip=False``) and ``PCA`` (also when whitened), and ``Pipeline`` objects made of them. Raises ``ValueError`` for
    anything else.
    """
    if transformer is None or transformer == "passthrough":
        return coef
    if isinstance(transformer, Pipeline):
        for _, step in reversed(transformer.steps):
            coef = _coef_to_input_space(coef, step)
        return coef
    if isinstance(transformer, (StandardScaler, RobustScaler, MaxAbsScaler)):
        # x' = (x - center) / scale_
        return coef if transformer.scale_ is None else coef / transformer.scale_
    if isinstance(transformer, MinMaxScaler):
        if transformer.clip:
            # Clipping makes the scaler nonlinear outside the fitted range
            raise ValueError(
                "coef_ cannot be mapped back to the original features through MinMaxScaler with clip=True. "
                "Use clip=False or another supported transformer."
            )
        # x' = x * scale_ + min_
        return coef * transformer.scale_
    if isinstance(transformer, PCA):
        # x' = (x - mean_) @ components_.T, divided by sqrt(explained_variance_) when whitened
        components = transformer.components_
        if transformer.whiten:
            scale = np.sqrt(transformer.explained_variance_)
            scale[scale < np.finfo(scale.dtype).eps] = np.finfo(scale.dtype).eps
            components = components / scale[:, None]
        return coef @ components
    raise ValueError(
        f"coef_ cannot be mapped back to the original features through {type(transformer).__name__}. Supported "
        "transformers: StandardScaler, RobustScaler, MaxAbsScaler, MinMaxScaler (clip=False), PCA, or a Pipeline of them."
    )


def _search_has(attr):
    def check(self):
        if hasattr(self, "search_"):
            return hasattr(self.search_, attr)
        return hasattr(self.estimator, attr)

    return check


def _preprocessing_has_inverse(self):
    """Whether the steps before the estimator (if any) can be inverted. Unknown before fit, so True then."""
    if "search_" not in self.__dict__:
        return True
    steps = self.search_.best_estimator_.steps[:-1]
    return all(hasattr(step, "inverse_transform") for _, step in steps)


class MIDATrainer(MetaEstimatorMixin, BaseEstimator):
    """Hyper-parameter search over a ``[transformer] -> MIDA -> estimator`` pipeline.

    Parameters
    ----------
    estimator : estimator
        The final estimator, e.g. a classifier. It is the pipeline step ``"estimator"``.
    param_grid : dict or list of dict
        Parameters to search, using pipeline syntax: ``estimator__*``, ``mida__*`` and ``transformer__*``. Setting
        ``"estimator"`` itself switches between estimators.
    use_mida : bool, default=True
        Whether to include the MIDA step. If False, ``covariates`` are ignored.
    mida : MIDA, default=None
        MIDA instance to start from. ``None`` uses ``MIDA(covariate_encoder="onehot")``, which one-hot encodes raw
        categorical covariates such as domain labels. Pass ``MIDA()`` for already numeric covariates.
    transformer : transformer, default=None
        Optional preprocessing step applied before MIDA (e.g. ``StandardScaler``).
    search_strategy : {"grid", "random"}, default="grid"
        Use ``GridSearchCV`` or ``RandomizedSearchCV``.
    n_iter : int, default=10
        Number of sampled settings for the random search.
    scoring, n_jobs, pre_dispatch, refit, cv, verbose, error_score, return_train_score
        Passed to the underlying search; see :class:`sklearn.model_selection.GridSearchCV`.
    random_state : int, RandomState or None, default=None
        Seed of the random search.

    Attributes
    ----------
    search_ : GridSearchCV or RandomizedSearchCV
        The fitted search over the pipeline.
    best_pipeline_ : Pipeline
        The refitted best pipeline.
    best_estimator_, best_mida_, best_transformer_
        The fitted final estimator, MIDA step and transformer of the best pipeline.
    cv_results_, best_params_, best_score_, best_index_, scorer_, n_splits_, refit_time_, multimetric_, classes_
        Forwarded from ``search_``.

    Notes
    -----
    ``X`` must be dense. Extra fit parameters such as ``groups`` are forwarded to the search; to use ``groups`` with a
    group-aware ``cv`` pass ``groups=...`` to :meth:`fit`.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.linear_model import LogisticRegression
    >>> from sklearn.preprocessing import StandardScaler
    >>> from kalelinear.pipeline import MIDATrainer
    >>> X, y = make_classification(n_samples=100, n_features=20, random_state=0)
    >>> domains = np.random.RandomState(0).randint(0, 2, size=100)
    >>> param_grid = {"estimator__C": [0.1, 1], "mida__mu": [0.1, 1], "mida__n_components": [2, 5]}
    >>> trainer = MIDATrainer(LogisticRegression(), param_grid, transformer=StandardScaler(), cv=3)
    >>> predictions = trainer.fit(X, y, covariates=domains).predict(X, covariates=domains)
    """

    _parameter_constraints = {
        "estimator": [HasMethods(["fit"])],
        "param_grid": [dict, list],
        "use_mida": ["boolean"],
        "mida": [HasMethods(["fit", "transform"]), None],
        "transformer": [HasMethods(["fit", "transform"]), None],
        "search_strategy": [StrOptions({"grid", "random"})],
        "n_iter": [Interval(Integral, 1, None, closed="left")],
        "scoring": [str, callable, list, tuple, dict, None],
        "n_jobs": [Integral, None],
        "pre_dispatch": [Integral, str],
        "refit": ["boolean", str, callable],
        "cv": ["cv_object"],
        "verbose": ["verbose"],
        "random_state": ["random_state"],
        "error_score": [StrOptions({"raise"}), Real],
        "return_train_score": ["boolean"],
    }

    def __init__(
        self,
        estimator,
        param_grid,
        use_mida=True,
        mida=None,
        transformer=None,
        search_strategy="grid",
        n_iter=10,
        scoring=None,
        n_jobs=None,
        pre_dispatch="2*n_jobs",
        refit=True,
        cv=None,
        verbose=0,
        random_state=None,
        error_score=np.nan,
        return_train_score=False,
    ):
        self.estimator = estimator
        self.param_grid = param_grid
        self.use_mida = use_mida
        self.mida = mida
        self.transformer = transformer
        self.search_strategy = search_strategy
        self.n_iter = n_iter
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.pre_dispatch = pre_dispatch
        self.refit = refit
        self.cv = cv
        self.verbose = verbose
        self.random_state = random_state
        self.error_score = error_score
        self.return_train_score = return_train_score

    def __sklearn_tags__(self):
        # Take the estimator type (classifier/regressor) from the wrapped estimator, as GridSearchCV does, so that
        # is_classifier, stratified outer CV and classification scorers treat the trainer like its estimator.
        tags = super().__sklearn_tags__()
        estimator = self.estimator
        if "search_" in self.__dict__ and hasattr(self.search_, "best_estimator_"):
            estimator = self.search_.best_estimator_.named_steps["estimator"]
        estimator_tags = get_tags(estimator)
        tags.estimator_type = estimator_tags.estimator_type
        tags.classifier_tags = estimator_tags.classifier_tags
        tags.regressor_tags = estimator_tags.regressor_tags
        tags.target_tags.required = estimator_tags.target_tags.required
        return tags

    # ------------------------------------------------------------------ fitted attributes
    @property
    def best_pipeline_(self):
        check_is_fitted(self)
        return self.search_.best_estimator_

    @property
    def best_estimator_(self):
        """Fitted final estimator of the best pipeline."""
        return self.best_pipeline_.named_steps["estimator"]

    @property
    def best_transformer_(self):
        """Fitted preprocessing transformer of the best pipeline."""
        steps = self.best_pipeline_.named_steps
        if "transformer" not in steps:
            raise AttributeError("No transformer was used.")
        return _unwrap(steps["transformer"])

    @property
    def best_mida_(self):
        """Fitted MIDA step of the best pipeline."""
        steps = self.best_pipeline_.named_steps
        if "mida" not in steps:
            raise AttributeError("MIDA was not used (`use_mida=False`).")
        return _unwrap(steps["mida"])

    def __getattr__(self, name):
        # Forward the remaining fitted search attributes (cv_results_, best_params_, ...).
        if name in _FORWARDED and "search_" in self.__dict__:
            return getattr(self.__dict__["search_"], name)
        # Python falls back to __getattr__ when a property raises AttributeError. Call the property again so that
        # its own message (e.g. "No transformer was used.") reaches the caller instead of the generic one below.
        prop = getattr(type(self), name, None)
        if isinstance(prop, property):
            return prop.fget(self)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    # ------------------------------------------------------------------ fitting
    def _build_pipeline(self):
        k = self.n_covariates_
        steps = []
        if self.use_mida:
            if self.transformer is not None:
                steps.append(("transformer", _CovariateStep(clone(self.transformer), k, False)))
            mida = MIDA(covariate_encoder="onehot") if self.mida is None else clone(self.mida)
            steps.append(("mida", _CovariateStep(mida, k, True)))
        elif self.transformer is not None:
            steps.append(("transformer", clone(self.transformer)))
        steps.append(("estimator", clone(self.estimator)))
        return Pipeline(steps)

    def _stack(self, X, covariates):
        """Append covariates to ``X`` so that they survive cross-validation and scoring."""
        if not self.use_mida:
            return X
        X = np.asarray(X)
        if covariates is None:
            covariates = np.full((X.shape[0], self.n_covariates_), None, dtype=object)
        else:
            covariates = check_tabular_covariates(covariates, X.shape[0], error_prefix="`covariates`")
            if covariates.shape[1] != self.n_covariates_:
                raise ValueError(
                    f"`covariates` has {covariates.shape[1]} column(s), but {self.n_covariates_} were seen in fit."
                )
        return _stack_columns(X, covariates)

    def fit(self, X, y=None, covariates=None, **params):
        """Search the parameter grid and refit the best pipeline.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Dense input features.
        y : array-like of shape (n_samples,), default=None
            Target values.
        covariates : array-like of shape (n_samples,) or (n_samples, n_covariates), default=None
            Domain or grouping covariates, e.g. site, gender or age group. Required when ``use_mida=True``. They
            are encoded by the MIDA ``covariate_encoder``.
        **params
            Fit parameters forwarded to the search (e.g. ``groups``, or ``estimator__sample_weight``).

        Returns
        -------
        self
        """
        self._validate_params()
        X = np.asarray(X)
        if self.use_mida:
            if covariates is None:
                raise ValueError("`covariates` must be provided when `use_mida=True`.")
            covariates = check_tabular_covariates(covariates, X.shape[0], error_prefix="`covariates`")
            self.n_covariates_ = covariates.shape[1]
        else:
            self.n_covariates_ = 0

        common = {name: getattr(self, name) for name in _SEARCH_PARAMS}
        pipeline = self._build_pipeline()
        if self.search_strategy == "grid":
            search = GridSearchCV(pipeline, self.param_grid, **common)
        else:
            search = RandomizedSearchCV(
                pipeline, self.param_grid, n_iter=self.n_iter, random_state=self.random_state, **common
            )
        search.fit(self._stack(X, covariates), y, **params)

        self.search_ = search
        self.n_features_in_ = X.shape[1]
        return self

    # ------------------------------------------------------------------ inference
    def adapt(self, X, covariates=None):
        """Apply the fitted transformer and MIDA (everything before the final estimator)."""
        check_is_fitted(self)
        pipeline = self.best_pipeline_
        Xc = self._stack(X, covariates)
        if len(pipeline.steps) == 1:
            return Xc
        return pipeline[:-1].transform(Xc)

    @available_if(_search_has("predict"))
    def predict(self, X, covariates=None):
        """Predict with the best pipeline."""
        check_is_fitted(self)
        return self.search_.predict(self._stack(X, covariates))

    @available_if(_search_has("predict_proba"))
    def predict_proba(self, X, covariates=None):
        """Predict class probabilities with the best pipeline."""
        check_is_fitted(self)
        return self.search_.predict_proba(self._stack(X, covariates))

    @available_if(_search_has("predict_log_proba"))
    def predict_log_proba(self, X, covariates=None):
        """Predict log class probabilities with the best pipeline."""
        check_is_fitted(self)
        return self.search_.predict_log_proba(self._stack(X, covariates))

    @available_if(_search_has("decision_function"))
    def decision_function(self, X, covariates=None):
        """Decision function of the best pipeline."""
        check_is_fitted(self)
        return self.search_.decision_function(self._stack(X, covariates))

    @available_if(_search_has("score_samples"))
    def score_samples(self, X, covariates=None):
        """Sample scores of the best pipeline."""
        check_is_fitted(self)
        return self.search_.score_samples(self._stack(X, covariates))

    @available_if(_search_has("transform"))
    def transform(self, X, covariates=None):
        """Transform with the best pipeline (including the final estimator's ``transform``)."""
        check_is_fitted(self)
        return self.search_.transform(self._stack(X, covariates))

    @available_if(_preprocessing_has_inverse)
    def inverse_transform(self, X):
        """Invert the transformer and MIDA steps (not the estimator).

        Requires ``MIDA(fit_inverse_transform=True)`` and a transformer with ``inverse_transform``. Returns ``X``
        unchanged when the pipeline has neither step.
        """
        check_is_fitted(self)
        pipeline = self.best_pipeline_
        if len(pipeline.steps) == 1:
            return X
        return pipeline[:-1].inverse_transform(X)

    def score(self, X, y=None, covariates=None, **params):
        """Score the best pipeline on ``X`` and ``y``."""
        check_is_fitted(self)
        return self.search_.score(self._stack(X, covariates), y, **params)


_FORWARDED = frozenset(
    {
        "cv_results_",
        "best_params_",
        "best_score_",
        "best_index_",
        "scorer_",
        "n_splits_",
        "refit_time_",
        "multimetric_",
        "classes_",
    }
)


class AutoMIDAClassificationTrainer(MetaEstimatorMixin, ClassifierMixin, BaseEstimator):
    """Classification with MIDA and automatic classifier / hyper-parameter selection.

    A convenience wrapper that builds the search grid for :class:`MIDATrainer`.

    Parameters
    ----------
    classifier : {"auto", "lda", "lr", "linear_svm", "svm", "ridge"}, default="auto"
        Classifier to use. ``"auto"`` searches across all of them.
    param_grid : dict or None, default=None
        Custom grid in :class:`MIDATrainer` syntax (``estimator__*``, ``mida__*``, ``transformer__*``). Not supported
        with ``classifier="auto"``. If None, default grids are used.
    use_mida : bool, default=True
        Whether to use MIDA.
    nonlinear : bool, default=False
        Also search non-linear kernels. Ignored when ``param_grid`` is given.
    covariate_encoder : {"onehot"}, estimator or None, default="onehot"
        Encoder for raw covariates, passed to ``MIDA``. Use None for already numeric covariates.
    transformer : transformer, default=None
        Optional preprocessing step applied before MIDA.
    search_strategy : {"grid", "random"}, default="random"
        Search strategy.
    n_iter : int, default=10
        Number of sampled settings for the random search.
    max_iter : int, default=100
        Maximum solver iterations of the classifiers.
    scoring, n_jobs, pre_dispatch, refit, cv, verbose, random_state, error_score, return_train_score
        See :class:`MIDATrainer`.
    """

    _parameter_constraints = {
        "classifier": [StrOptions({"auto"} | set(CLASSIFIERS))],
        "param_grid": [None, dict],
        "use_mida": ["boolean"],
        "nonlinear": ["boolean"],
        "covariate_encoder": [StrOptions({"onehot"}), HasMethods(["fit", "transform"]), None],
        "transformer": [HasMethods(["fit", "transform"]), None],
        "search_strategy": [StrOptions({"grid", "random"})],
        "n_iter": [Interval(Integral, 1, None, closed="left")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        **{k: MIDATrainer._parameter_constraints[k] for k in _SEARCH_PARAMS + ["random_state"]},
    }

    def __init__(
        self,
        classifier="auto",
        param_grid=None,
        use_mida=True,
        nonlinear=False,
        covariate_encoder="onehot",
        transformer=None,
        search_strategy="random",
        n_iter=10,
        max_iter=100,
        scoring=None,
        n_jobs=None,
        pre_dispatch="2*n_jobs",
        refit=True,
        cv=None,
        verbose=0,
        random_state=None,
        error_score=np.nan,
        return_train_score=False,
    ):
        self.classifier = classifier
        self.param_grid = param_grid
        self.use_mida = use_mida
        self.nonlinear = nonlinear
        self.covariate_encoder = covariate_encoder
        self.transformer = transformer
        self.search_strategy = search_strategy
        self.n_iter = n_iter
        self.max_iter = max_iter
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.pre_dispatch = pre_dispatch
        self.refit = refit
        self.cv = cv
        self.verbose = verbose
        self.random_state = random_state
        self.error_score = error_score
        self.return_train_score = return_train_score

    # ------------------------------------------------------------------ fitted attributes
    @property
    def coef_(self):
        """Coefficients in the original feature space, shape (n_classes, n_features [+ n_covariate_features]).

        The classifier coefficients are mapped back through MIDA's ``orig_coef_`` and then through the
        ``transformer``, which must be linear (see the supported list below). When MIDA's ``augment`` is ``"pre"`` or
        ``"post"``, the coefficients of the (encoded) covariates are appended as trailing columns, unchanged.

        Only available for linear models (``nonlinear=False`` and no non-linear ``kernel`` in ``best_params_``) and
        for the transformers ``StandardScaler``, ``RobustScaler``, ``MaxAbsScaler``, ``MinMaxScaler`` (with
        ``clip=False``), ``PCA`` or a ``Pipeline`` of them; other transformers raise ``ValueError``.
        """
        check_is_fitted(self)

        best_params = self.best_params_
        has_nonlinear_kernel = any(v != "linear" for k, v in best_params.items() if k.endswith("__kernel"))
        if self.nonlinear or has_nonlinear_kernel:
            raise ValueError(
                "coef_ is not available when `nonlinear=True` or found `kernel != 'linear'` in `best_params`."
            )

        transformer = self.best_transformer_ if self.transformer is not None else None
        # Binary RidgeClassifier (recent scikit-learn) stores 1D coef_; use (1, n_features) like the other classifiers
        coef = np.atleast_2d(self.best_classifier_.coef_)
        if not self.use_mida:
            return _coef_to_input_space(coef, transformer)

        mida = self.best_mida_
        if mida.augment == "post":
            # Split the coefficients for MIDA features and covariate factors
            orig_coef = mida.orig_coef_
            mida_clf_coef, factor_coef = np.split(coef, [orig_coef.shape[0]], axis=1)
            coef = np.concatenate((mida_clf_coef @ orig_coef, factor_coef), axis=1)
        else:
            # With augment="pre", MIDA's input (and so orig_coef_) also ends with the covariate factors
            coef = coef @ mida.orig_coef_

        # The first mida.n_features_in_ columns refer to the transformer outputs; the rest are covariate factors
        feature_coef, factor_coef = np.split(coef, [mida.n_features_in_], axis=1)
        return np.concatenate((_coef_to_input_space(feature_coef, transformer), factor_coef), axis=1)

    @property
    def cv_results_(self):
        check_is_fitted(self)
        return self.trainer_.cv_results_

    @property
    def best_classifier_(self):
        """Fitted best classifier."""
        check_is_fitted(self)
        return self.trainer_.best_estimator_

    @property
    def best_transformer_(self):
        check_is_fitted(self)
        return self.trainer_.best_transformer_

    @property
    def best_mida_(self):
        check_is_fitted(self)
        return self.trainer_.best_mida_

    @property
    def best_score_(self):
        check_is_fitted(self)
        return self.trainer_.best_score_

    @property
    def best_params_(self):
        check_is_fitted(self)
        return self.trainer_.best_params_

    @property
    def best_index_(self):
        check_is_fitted(self)
        return self.trainer_.best_index_

    @property
    def scorer_(self):
        check_is_fitted(self)
        return self.trainer_.scorer_

    @property
    def n_splits_(self):
        check_is_fitted(self)
        return self.trainer_.n_splits_

    @property
    def refit_time_(self):
        check_is_fitted(self)
        return self.trainer_.refit_time_

    @property
    def multimetric_(self):
        check_is_fitted(self)
        return self.trainer_.multimetric_

    @property
    def classes_(self):
        check_is_fitted(self)
        return self.trainer_.classes_

    # ------------------------------------------------------------------ fitting
    def _get_estimator_and_grid(self):
        """Return the base classifier and the (``estimator__``-prefixed) classifier grid."""
        base = clone(CLASSIFIERS.get(self.classifier, LogisticRegression()))
        if hasattr(base, "max_iter"):
            base.set_params(max_iter=self.max_iter, random_state=self.random_state)

        if self.param_grid is not None:
            if self.classifier == "auto":
                raise ValueError("`classifier='auto'` does not support custom param_grid.")
            return base, clone(self.param_grid, safe=False)

        if self.classifier != "auto":
            return base, self._classifier_grid(self.classifier)

        grids = []
        for name, classifier in CLASSIFIERS.items():
            classifier = clone(classifier)
            if hasattr(classifier, "max_iter"):
                classifier.set_params(max_iter=self.max_iter)
            grids.append({"estimator": [classifier], **self._classifier_grid(name)})
        return base, grids

    def _classifier_grid(self, name):
        """Return the default ``estimator__``-prefixed grid for the classifier ``name``."""
        grid = {f"estimator__{k}": v for k, v in CLASSIFIER_PARAMS[name].items()}
        if self.nonlinear and name == "svm":
            grid["estimator__kernel"] = ["linear", "rbf"]
        return grid

    def _get_mida_grid(self):
        # A custom param_grid is assumed to contain its own MIDA parameters.
        if not self.use_mida or self.param_grid is not None:
            return {}
        grid = {f"mida__{k}": v for k, v in MIDA_PARAMS.items()}
        if self.nonlinear:
            grid["mida__kernel"] = ["linear", "rbf"]
        return grid

    def fit(self, X, y=None, covariates=None, **params):
        """Fit the search. See :meth:`MIDATrainer.fit` for the arguments."""
        self._validate_params()
        estimator, estimator_grid = self._get_estimator_and_grid()
        mida_grid = self._get_mida_grid()
        if isinstance(estimator_grid, list):
            param_grid = [{**grid, **mida_grid} for grid in estimator_grid]
        else:
            param_grid = {**estimator_grid, **mida_grid}

        trainer = MIDATrainer(
            estimator=estimator,
            param_grid=param_grid,
            use_mida=self.use_mida,
            mida=MIDA(covariate_encoder=self.covariate_encoder),
            transformer=self.transformer,
            search_strategy=self.search_strategy,
            n_iter=self.n_iter,
            random_state=self.random_state,
            **{k: getattr(self, k) for k in _SEARCH_PARAMS},
        )
        self.trainer_ = trainer.fit(X, y, covariates=covariates, **params)
        self.n_features_in_ = self.trainer_.n_features_in_
        return self

    # ------------------------------------------------------------------ inference
    def adapt(self, X, covariates=None):
        """Apply the fitted transformer and MIDA to ``X``."""
        check_is_fitted(self)
        return self.trainer_.adapt(X, covariates=covariates)

    def predict(self, X, covariates=None):
        """Predict class labels."""
        check_is_fitted(self)
        return self.trainer_.predict(X, covariates=covariates)

    @available_if(lambda self: not hasattr(self, "trainer_") or hasattr(self.trainer_, "predict_proba"))
    def predict_proba(self, X, covariates=None):
        """Predict class probabilities."""
        check_is_fitted(self)
        return self.trainer_.predict_proba(X, covariates=covariates)

    @available_if(lambda self: not hasattr(self, "trainer_") or hasattr(self.trainer_, "predict_log_proba"))
    def predict_log_proba(self, X, covariates=None):
        """Predict log class probabilities."""
        check_is_fitted(self)
        return self.trainer_.predict_log_proba(X, covariates=covariates)

    @available_if(lambda self: not hasattr(self, "trainer_") or hasattr(self.trainer_, "decision_function"))
    def decision_function(self, X, covariates=None):
        """Decision function of the best classifier."""
        check_is_fitted(self)
        return self.trainer_.decision_function(X, covariates=covariates)

    def score(self, X, y=None, covariates=None, **params):
        """Score the best pipeline."""
        check_is_fitted(self)
        return self.trainer_.score(X, y, covariates=covariates, **params)

    def transform(self, X, covariates=None):
        """Adapt ``X`` (transformer and MIDA); the classifier has no ``transform``."""
        return self.adapt(X, covariates=covariates)

    def inverse_transform(self, X):
        """Invert the transformer and MIDA steps. Requires ``MIDA(fit_inverse_transform=True)``."""
        check_is_fitted(self)
        return self.trainer_.inverse_transform(X)
