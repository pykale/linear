import numpy as np
import pytest
from sklearn.base import BaseEstimator, clone, is_classifier, is_regressor
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import check_cv, GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler, TargetEncoder

from kalelinear.pipeline import AutoMIDAClassificationTrainer, MIDATrainer
from kalelinear.pipeline._mida_trainer import _CovariateStep, _stack_columns
from kalelinear.transformer import MIDA


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    n = 80
    domains = np.array(["a", "b"] * (n // 2))
    y = rng.randint(0, 2, n)
    X = rng.randn(n, 10) + y[:, None] * 0.8 + (domains == "b")[:, None] * 1.5
    return X, y, domains


GRID = {"estimator__C": [0.1, 1.0], "mida__mu": [0.1, 1.0], "mida__n_components": [2, 4]}


@pytest.mark.parametrize("transformer", [None, StandardScaler()])
@pytest.mark.parametrize("strategy", ["grid", "random"])
def test_trainer_fit_predict(data, transformer, strategy):
    X, y, d = data
    trainer = MIDATrainer(
        LogisticRegression(), GRID, transformer=transformer, search_strategy=strategy, n_iter=3, cv=3, random_state=0
    )
    trainer.fit(X, y, covariates=d)
    assert trainer.predict(X, covariates=d).shape == (80,)
    assert trainer.predict_proba(X, covariates=d).shape == (80, 2)
    assert trainer.adapt(X, d).shape[1] in (2, 4)
    assert isinstance(trainer.best_mida_, MIDA)
    assert hasattr(trainer.best_estimator_, "coef_")
    assert trainer.n_features_in_ == 10
    assert 0 <= trainer.score(X, y, covariates=d) <= 1
    assert set(trainer.best_params_) == set(GRID)


def test_trainer_requires_covariates(data):
    X, y, _ = data
    with pytest.raises(ValueError, match="covariates"):
        MIDATrainer(LogisticRegression(), {"estimator__C": [1]}, cv=3).fit(X, y)


def test_trainer_without_mida(data):
    X, y, _ = data
    trainer = MIDATrainer(LogisticRegression(), {"estimator__C": [0.1, 1]}, use_mida=False, cv=3).fit(X, y)
    assert trainer.predict(X).shape == (80,)
    with pytest.raises(AttributeError):
        trainer.best_mida_


def test_trainer_numeric_covariates_and_augment(data):
    X, y, d = data
    cov = (d == "b").astype(float)
    grid = {"estimator__C": [1.0], "mida__augment": ["pre", "post"], "mida__n_components": [3]}
    trainer = MIDATrainer(LogisticRegression(), grid, mida=MIDA(), cv=3).fit(X, y, covariates=cov)
    assert trainer.predict(X, covariates=cov).shape == (80,)
    with pytest.raises(ValueError, match="columns|column"):
        trainer.predict(X, covariates=np.c_[cov, cov])


def test_trainer_groups_and_clone(data):
    X, y, d = data
    trainer = MIDATrainer(LogisticRegression(), GRID, cv=GroupKFold(2))
    trainer.fit(X, y, covariates=d, groups=d)
    assert trainer.n_splits_ == 2
    clone(trainer)


def test_trainer_refit_does_not_keep_state(data):
    X, y, d = data
    trainer = MIDATrainer(LogisticRegression(), GRID, cv=3).fit(X, y, covariates=d)
    trainer.set_params(use_mida=False, param_grid={"estimator__C": [1]}).fit(X, y)
    assert trainer.n_covariates_ == 0


def test_inverse_transform(data):
    X, y, d = data
    trainer = MIDATrainer(
        LogisticRegression(),
        {"estimator__C": [1.0]},
        mida=MIDA(covariate_encoder="onehot", fit_inverse_transform=True, kernel="rbf", n_components=3),
        cv=3,
    ).fit(X, y, covariates=d)
    assert trainer.adapt(X, d).shape == (80, 3)
    assert trainer.inverse_transform(trainer.adapt(X, d)).shape == X.shape


@pytest.mark.parametrize("classifier", ["auto", "lr", "ridge"])
def test_auto_trainer(data, classifier):
    X, y, d = data
    auto = AutoMIDAClassificationTrainer(classifier=classifier, n_iter=4, cv=3, random_state=0)
    auto.fit(X, y, covariates=d)
    assert auto.predict(X, covariates=d).shape == (80,)
    assert auto.score(X, y, covariates=d) > 0.5
    assert len(auto.cv_results_["params"]) == 4
    assert list(auto.classes_) == [0, 1]
    if classifier == "lr":
        assert auto.coef_.shape[1] >= 10  # augmented covariate factors are appended
        assert auto.predict_proba(X, covariates=d).shape == (80, 2)
    if classifier == "ridge":
        assert not hasattr(auto, "predict_proba")


def test_auto_trainer_custom_grid_and_nonlinear_coef(data):
    X, y, d = data
    auto = AutoMIDAClassificationTrainer(
        classifier="svm", param_grid={"estimator__C": [1], "mida__n_components": [2]}, nonlinear=True, cv=3
    ).fit(X, y, covariates=d)
    with pytest.raises(ValueError, match="coef_"):
        auto.coef_
    with pytest.raises(ValueError, match="auto"):
        AutoMIDAClassificationTrainer(param_grid={"estimator__C": [1]}).fit(X, y, covariates=d)


@pytest.mark.parametrize("classifier", ["svm", "auto"])
def test_auto_trainer_svm_kernel_grid(classifier):
    linear = AutoMIDAClassificationTrainer(classifier=classifier)._get_estimator_and_grid()
    nonlinear = AutoMIDAClassificationTrainer(classifier=classifier, nonlinear=True)._get_estimator_and_grid()
    if classifier == "svm":
        assert linear[0].kernel == "linear"
        assert "estimator__kernel" not in linear[1]
        assert nonlinear[1]["estimator__kernel"] == ["linear", "rbf"]
    else:
        (svm_grid,) = [g for g in linear[1] if type(g["estimator"][0]).__name__ == "SVC"]
        assert svm_grid["estimator"][0].kernel == "linear"
        assert "estimator__kernel" not in svm_grid
        (svm_grid,) = [g for g in nonlinear[1] if type(g["estimator"][0]).__name__ == "SVC"]
        assert svm_grid["estimator__kernel"] == ["linear", "rbf"]


def test_auto_trainer_linear_svm_coef(data):
    X, y, d = data
    auto = AutoMIDAClassificationTrainer(
        classifier="svm", param_grid={"estimator__C": [1], "mida__n_components": [2]}, cv=3
    ).fit(X, y, covariates=d)
    assert auto.coef_.shape[1] >= 10


def test_trainer_forwards_transformer_fit_params(data):
    X, y, d = data
    weights = np.where(np.arange(len(y)) < len(y) // 2, 100.0, 1e-3)
    trainer = MIDATrainer(LogisticRegression(), {"estimator__C": [1.0]}, transformer=StandardScaler(), cv=3)
    trainer.fit(X, y, covariates=d, transformer__sample_weight=weights)
    np.testing.assert_allclose(trainer.best_transformer_.mean_, np.average(X, axis=0, weights=weights))


@pytest.mark.parametrize("classifier", ["lr", "ridge"])
@pytest.mark.parametrize("mode", ["mida", "mida_pre", "mida_post", "no_mida"])
@pytest.mark.parametrize(
    "transformer",
    [None, StandardScaler(), MinMaxScaler(), PCA(4), PCA(4, whiten=True), make_pipeline(StandardScaler(), PCA(4))],
)
def test_auto_trainer_coef_in_original_space(data, transformer, mode, classifier):
    use_mida = mode != "no_mida"
    augment = {"mida_pre": "pre", "mida_post": "post"}.get(mode)
    X, y, d = data
    # Binary RidgeClassifier stores a 1D coef_, unlike LogisticRegression
    grid = {"estimator__alpha" if classifier == "ridge" else "estimator__C": [1.0]}
    if use_mida:
        grid.update({"mida__n_components": [3], "mida__augment": [augment]})
    auto = AutoMIDAClassificationTrainer(
        classifier=classifier, param_grid=grid, transformer=transformer, use_mida=use_mida, cv=3
    ).fit(X, y, covariates=d)

    coef = auto.coef_
    n_factors = 2 if augment else 0  # one-hot encoded domains a/b
    assert coef.shape == (1, X.shape[1] + n_factors)
    # decision_function is linear in X with these coefficients; covariates only add a per-domain offset
    residual = auto.decision_function(X, covariates=d) - X @ coef[0, : X.shape[1]]
    for domain in np.unique(d):
        np.testing.assert_allclose(residual[d == domain], residual[d == domain][0], atol=1e-6)


@pytest.mark.parametrize(
    "transformer, match",
    [
        (PolynomialFeatures(2), "PolynomialFeatures"),
        (MinMaxScaler(clip=True), "MinMaxScaler with clip=True"),
        (make_pipeline(StandardScaler(), MinMaxScaler(clip=True)), "MinMaxScaler with clip=True"),
    ],
)
def test_auto_trainer_coef_rejects_unsupported_transformer(data, transformer, match):
    X, y, d = data
    auto = AutoMIDAClassificationTrainer(
        classifier="lr",
        param_grid={"estimator__C": [1.0], "mida__n_components": [2]},
        transformer=transformer,
        cv=3,
    ).fit(X, y, covariates=d)
    with pytest.raises(ValueError, match=match):
        auto.coef_


@pytest.mark.parametrize("transformer", [None, StandardScaler()])
@pytest.mark.parametrize("augment", [None, "post"])
def test_auto_trainer_inverse_transform(data, transformer, augment):
    X, y, d = data
    grid = {
        "estimator__C": [1.0],
        "mida__n_components": [3],
        "mida__augment": [augment],
        "mida__fit_inverse_transform": [True],
    }
    auto = AutoMIDAClassificationTrainer(classifier="lr", param_grid=grid, transformer=transformer, cv=3)
    auto.fit(X, y, covariates=d)
    # MIDA's inverse is a learned approximation, so only the shape is checked
    assert auto.inverse_transform(auto.transform(X, covariates=d)).shape == X.shape


def test_inverse_transform_without_mida(data):
    X, y, d = data
    trainer = MIDATrainer(LogisticRegression(), {"estimator__C": [1.0]}, use_mida=False, cv=3).fit(X, y)
    assert trainer.inverse_transform(X) is X
    scaled = MIDATrainer(
        LogisticRegression(), {"estimator__C": [1.0]}, use_mida=False, transformer=StandardScaler(), cv=3
    ).fit(X, y)
    np.testing.assert_allclose(scaled.inverse_transform(scaled.adapt(X)), X)


def test_trainer_adapt_without_steps(data):
    X, y, _ = data
    trainer = MIDATrainer(LogisticRegression(), {"estimator__C": [1.0]}, use_mida=False, cv=3).fit(X, y)
    assert trainer.adapt(X) is X


def test_trainer_forwards_estimator_methods(data):
    X, y, d = data
    trainer = MIDATrainer(
        LinearDiscriminantAnalysis(), {"estimator__tol": [1e-4], "mida__n_components": [3]}, cv=3
    ).fit(X, y, covariates=d)
    log_proba = trainer.predict_log_proba(X, covariates=d)
    assert log_proba.shape == (80, 2)
    np.testing.assert_allclose(np.exp(log_proba), trainer.predict_proba(X, covariates=d))
    assert trainer.decision_function(X, covariates=d).shape == (80,)
    # LDA's transform projects onto n_classes - 1 discriminant directions
    assert trainer.transform(X, covariates=d).shape == (80, 1)


def test_trainer_score_samples(data):
    X, _, d = data
    trainer = MIDATrainer(
        GaussianMixture(random_state=0), {"estimator__n_components": [1, 2], "mida__n_components": [3]}, cv=3
    ).fit(X, covariates=d)
    assert trainer.score_samples(X, covariates=d).shape == (80,)


def test_auto_trainer_forwards_search_attributes(data):
    X, y, d = data
    auto = AutoMIDAClassificationTrainer(
        classifier="lr", param_grid={"estimator__C": [0.1, 1.0], "mida__n_components": [2]}, cv=3
    ).fit(X, y, covariates=d)
    search = auto.trainer_.search_
    assert auto.best_score_ == search.best_score_
    assert auto.best_index_ == search.best_index_
    assert auto.scorer_ is search.scorer_
    assert auto.n_splits_ == 3
    assert auto.refit_time_ == search.refit_time_
    assert auto.multimetric_ is False
    np.testing.assert_allclose(auto.predict_log_proba(X, covariates=d), np.log(auto.predict_proba(X, covariates=d)))


def test_trainer_predict_without_covariates(data):
    X, y, d = data
    trainer = MIDATrainer(LogisticRegression(), {"estimator__C": [1.0], "mida__n_components": [3]}, cv=3)
    trainer.fit(X, y, covariates=d)
    # Covariates are only needed at predict time when MIDA augments with them
    assert trainer.predict(X).shape == (80,)
    with pytest.raises(AttributeError, match="No transformer was used"):
        trainer.best_transformer_
    auto = AutoMIDAClassificationTrainer(classifier="lr", param_grid={"estimator__C": [1.0]}, use_mida=False, cv=3)
    auto.fit(X, y)
    with pytest.raises(AttributeError, match="No transformer was used"):
        auto.best_transformer_
    with pytest.raises(AttributeError, match="MIDA was not used"):
        auto.best_mida_
    assert not hasattr(auto, "best_mida_")


def test_auto_trainer_mida_grid_nonlinear():
    assert AutoMIDAClassificationTrainer(nonlinear=True)._get_mida_grid()["mida__kernel"] == ["linear", "rbf"]
    assert "mida__kernel" not in AutoMIDAClassificationTrainer()._get_mida_grid()


def _target_encoder():
    """Deterministic TargetEncoder; scikit-learn 1.9 replaced ``random_state`` with a CV splitter in ``cv``."""
    if TargetEncoder().get_params()["random_state"] == "deprecated":
        return TargetEncoder(cv=KFold(5, shuffle=True, random_state=0))
    return TargetEncoder(random_state=0)


@pytest.fixture
def categorical_data(data):
    _, y, d = data
    X = np.random.RandomState(1).randint(0, 5, (len(y), 2)).astype(float)
    return X, y, d


def test_covariate_step_uses_inner_fit_transform(categorical_data):
    X, y, d = categorical_data
    Xc = _stack_columns(X, d[:, None])
    Z = _CovariateStep(_target_encoder(), n_covariates=1).fit_transform(Xc, y)
    # TargetEncoder cross-fits in fit_transform, so the encodings differ from fit().transform()
    cross_fit = _target_encoder().fit_transform(X, y)
    assert not np.allclose(cross_fit, _target_encoder().fit(X, y).transform(X))
    np.testing.assert_allclose(Z[:, :2].astype(float), cross_fit)
    assert (Z[:, 2] == d).all()


class _FitTransformOnly(BaseEstimator):
    """Transformer with fit and transform but no fit_transform (no TransformerMixin)."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return 2 * X


def test_covariate_step_fit_transform_fallback(categorical_data):
    X, y, d = categorical_data
    Xc = _stack_columns(X, d[:, None])
    step = _CovariateStep(_FitTransformOnly(), n_covariates=1)
    Z = step.fit_transform(Xc, y)
    np.testing.assert_allclose(Z[:, :2].astype(float), 2 * X)
    assert (Z[:, 2] == d).all()
    assert step.n_features_in_ == 3


def test_trainer_with_target_encoder(categorical_data):
    X, y, d = categorical_data
    trainer = MIDATrainer(
        LogisticRegression(),
        {"estimator__C": [1.0], "mida__n_components": [2]},
        transformer=_target_encoder(),
        cv=3,
    ).fit(X, y, covariates=d)
    assert trainer.predict(X, covariates=d).shape == (80,)
    assert isinstance(trainer.best_transformer_, TargetEncoder)


@pytest.mark.parametrize("use_mida", [True, False])
def test_trainer_forwards_estimator_type(data, use_mida):
    X, y, d = data
    classifier = MIDATrainer(LogisticRegression(), {"estimator__C": [1.0]}, use_mida=use_mida, cv=3)
    regressor = MIDATrainer(Ridge(), {"estimator__alpha": [1.0]}, use_mida=use_mida, cv=3)
    assert is_classifier(classifier) and not is_regressor(classifier)
    assert is_regressor(regressor) and not is_classifier(regressor)
    # Outer cross-validation is stratified for classifiers
    assert isinstance(check_cv(5, y, classifier=is_classifier(classifier)), StratifiedKFold)

    classifier.fit(X, y, covariates=d if use_mida else None)
    assert is_classifier(classifier)
    # Scorers cannot pass covariates; MIDA without augment predicts without them
    assert 0 <= get_scorer("roc_auc")(classifier, X, y) <= 1
