import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.svm import SVC

import kalelinear.estimator as estimator


@pytest.fixture
def office_test_data():
    X = np.array(
        [
            [-2.2, -1.9],
            [-1.9, -2.1],
            [-1.7, -1.8],
            [1.8, 2.1],
            [2.0, 1.9],
            [2.2, 2.0],
            [-1.4, -1.2],
            [-1.1, -1.3],
            [1.3, 1.1],
            [1.5, 1.2],
        ]
    )
    y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1])
    z = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
    covariate_mat = np.eye(2)[z]
    return X, y, z, covariate_mat


def _split_source_target(office_test_data, target_domain=0):
    X, y, z, covariate_mat = office_test_data
    tgt_idx = np.where(z == target_domain)
    src_idx = np.where(z != target_domain)
    X_train = np.concatenate((X[src_idx], X[tgt_idx]))
    c_train = np.concatenate((covariate_mat[src_idx], covariate_mat[tgt_idx]))
    y_train = y[src_idx]
    return X, y, tgt_idx, src_idx, X_train, c_train, y_train


def test_coir_svm_solvers_fit_consistently(office_test_data):
    X, y, tgt_idx, src_idx, X_train, c_train, y_train = _split_source_target(office_test_data)

    clf1 = estimator.CoIRSVM()
    clf2 = estimator.CoIRSVM(solver="cvxopt")

    clf1.fit(X_train, y_train, c_train)
    clf2.fit(X_train, y_train, c_train)

    for clf in (clf1, clf2):
        y_pred = clf.predict(X[tgt_idx])
        assert clf.coef_.shape[0] == X_train.shape[0]
        assert np.isfinite(clf.coef_).all()
        assert set(np.unique(y_pred)).issubset(set(np.unique(y)))


def test_coir_svm_none_covariates_matches_zero_covariates(office_test_data):
    X, _, tgt_idx, _, X_train, _, y_train = _split_source_target(office_test_data)
    zero_covariates = np.zeros((X_train.shape[0], 1))

    clf_none = estimator.CoIRSVM().fit(X_train, y_train, covariates=None)
    clf_zero = estimator.CoIRSVM().fit(X_train, y_train, covariates=zero_covariates)

    dec_none = clf_none.decision_function(X[tgt_idx])
    dec_zero = clf_zero.decision_function(X[tgt_idx])
    pred_none = clf_none.predict(X[tgt_idx])
    pred_zero = clf_zero.predict(X[tgt_idx])

    assert np.allclose(dec_none, dec_zero)
    assert np.array_equal(pred_none, pred_zero)


def test_coir_ls_none_covariates_matches_zero_covariates(office_test_data):
    X, _, tgt_idx, _, X_train, _, y_train = _split_source_target(office_test_data)
    zero_covariates = np.zeros((X_train.shape[0], 1))

    clf_none = estimator.CoIRLS().fit(X_train, y_train, covariates=None)
    clf_zero = estimator.CoIRLS().fit(X_train, y_train, covariates=zero_covariates)

    dec_none = clf_none.decision_function(X[tgt_idx])
    dec_zero = clf_zero.decision_function(X[tgt_idx])
    pred_none = clf_none.predict(X[tgt_idx])
    pred_zero = clf_zero.predict(X[tgt_idx])

    assert np.allclose(dec_none, dec_zero)
    assert np.array_equal(pred_none, pred_zero)


@pytest.mark.parametrize("estimator_cls", [estimator.CoIRSVM, estimator.CoIRLS])
def test_coir_estimators_predict_labels(estimator_cls, office_test_data):
    X, y, tgt_idx, src_idx, X_train, c_train, y_train = _split_source_target(office_test_data)

    clf = estimator_cls()
    clf.fit(X_train, y_train, c_train)

    decision = clf.decision_function(X[tgt_idx])
    y_pred = clf.predict(X[tgt_idx])
    acc = accuracy_score(y[tgt_idx], y_pred)

    assert decision.shape[0] == len(tgt_idx[0])
    assert y_pred.shape == y[tgt_idx].shape
    assert 0 <= acc <= 1


@pytest.mark.parametrize("estimator_cls", [estimator.CoIRSVM, estimator.CoIRLS])
def test_coir_covariate_encoder_accepts_string_covariates(estimator_cls, office_test_data):
    X, y, z, _ = office_test_data
    tgt_idx = np.where(z == 0)
    src_idx = np.where(z != 0)
    X_train = np.concatenate((X[src_idx], X[tgt_idx]))
    z_train = np.concatenate((z[src_idx], z[tgt_idx]))
    y_train = y[src_idx]
    string_covariates = np.where(z_train == 0, "target", "source")
    numeric_covariates = np.eye(2)[z_train]

    string_clf = estimator_cls(covariate_encoder="onehot").fit(X_train, y_train, string_covariates)
    numeric_clf = estimator_cls().fit(X_train, y_train, numeric_covariates)

    assert string_clf.covariate_encoder_ is not None
    assert np.allclose(string_clf.decision_function(X[tgt_idx]), numeric_clf.decision_function(X[tgt_idx]))


@pytest.mark.parametrize("estimator_cls", [estimator.ARSVM, estimator.ARRLS])
def test_artl_estimators_predict_labels(estimator_cls, office_test_data):
    X, y, z, _ = office_test_data
    tgt_idx = np.where(z == 0)
    src_idx = np.where(z != 0)

    clf = estimator_cls()
    clf.fit(X, y[src_idx], covariates=z, target_covariate=0)

    decision = clf.decision_function(X[tgt_idx])
    y_pred = clf.predict(X[tgt_idx])
    acc = accuracy_score(y[tgt_idx], y_pred)

    assert decision.shape[0] == len(tgt_idx[0])
    assert y_pred.shape == y[tgt_idx].shape
    assert 0 <= acc <= 1


@pytest.mark.parametrize("estimator_cls", [estimator.ARSVM, estimator.ARRLS])
def test_artl_covariate_api_accepts_source_only_or_full_labels(estimator_cls, office_test_data):
    X, y, z, _ = office_test_data
    tgt_idx = np.where(z == 0)
    src_idx = np.where(z != 0)

    covariate = estimator_cls().fit(X, y[src_idx], covariates=z, target_covariate=0)
    full_y = y.copy()
    full_y[tgt_idx] = -1
    covariate_full_y = estimator_cls().fit(X, full_y, covariates=z, target_covariate=0, unlabeled_value=-1)

    assert np.allclose(covariate.decision_function(X[tgt_idx]), covariate_full_y.decision_function(X[tgt_idx]))
    assert np.array_equal(covariate.predict(X[tgt_idx]), covariate_full_y.predict(X[tgt_idx]))


@pytest.mark.parametrize("estimator_cls", [estimator.ARSVM, estimator.ARRLS])
def test_artl_rejects_legacy_target_keyword(estimator_cls, office_test_data):
    X, y, z, _ = office_test_data
    tgt_idx = np.where(z == 0)
    src_idx = np.where(z != 0)

    with pytest.raises(TypeError, match="unexpected keyword argument 'Xt'"):
        estimator_cls().fit(X[src_idx], y[src_idx], Xt=X[tgt_idx])


@pytest.mark.parametrize("estimator_cls", [estimator.ARSVM, estimator.ARRLS])
def test_artl_covariate_fit_predict_returns_target_labels(estimator_cls, office_test_data):
    X, y, z, _ = office_test_data
    tgt_idx = np.where(z == 0)
    src_idx = np.where(z != 0)

    y_pred = estimator_cls().fit_predict(X, y[src_idx], covariates=z, target_covariate=0)

    assert y_pred.shape == y[tgt_idx].shape
    assert set(np.unique(y_pred)).issubset(set(np.unique(y)))


@pytest.mark.parametrize("estimator_cls", [estimator.LapSVM, estimator.LapRLS])
def test_manifold_estimators_predict_labels(estimator_cls, office_test_data):
    X, y, tgt_idx, src_idx, X_train, _, y_train = _split_source_target(office_test_data)

    clf = estimator_cls()
    clf.fit(X_train, y_train)

    decision = clf.decision_function(X[tgt_idx])
    y_pred = clf.predict(X[tgt_idx])
    acc = accuracy_score(y[tgt_idx], y_pred)

    assert decision.shape[0] == len(tgt_idx[0])
    assert y_pred.shape == y[tgt_idx].shape
    assert 0 <= acc <= 1


def test_gsda_fit_predicts_target_labels(office_test_data):
    X, y, z, covariate_mat = office_test_data
    target_idx = np.where(z == 0)[0]

    clf = estimator.GSDA(max_iter=25, random_state=0)
    clf.fit(X, y[target_idx], covariate_mat, target_idx=target_idx)

    y_proba = clf.predict_proba(X[target_idx])
    y_pred = clf.predict(X[target_idx])
    params = clf.get_fitted_params()

    assert clf.coef_.shape == (X.shape[1],)
    assert params["coef"].shape == (X.shape[1],)
    assert np.isfinite(clf.coef_).all()
    assert np.isfinite(clf.intercept_)
    assert y_proba.shape == y[target_idx].shape
    assert y_pred.shape == y[target_idx].shape
    assert np.all((0 <= y_proba) & (y_proba <= 1))
    assert set(np.unique(y_pred)).issubset({0.0, 1.0})
    assert len(clf.losses["time"]) == 1
    assert len(clf.losses["ovr"]) > 0


def test_gsda_covariate_encoder_accepts_string_groups(office_test_data):
    X, y, z, _ = office_test_data
    target_idx = np.where(z == 0)[0]
    string_groups = np.where(z == 0, "target", "source")

    clf = estimator.GSDA(max_iter=25, random_state=0, covariate_encoder="onehot")
    clf.fit(X, y[target_idx], string_groups, target_idx=target_idx)

    y_pred = clf.predict(X[target_idx])

    assert clf.covariate_encoder_ is not None
    assert y_pred.shape == y[target_idx].shape


def test_coir_ls_aligns_decision_scores_across_domains():
    # Same class structure in both domains, with the target shifted along both features
    rng = np.random.RandomState(0)
    n = 100
    ys = np.repeat([0, 1], n // 2)
    Xs = np.column_stack((np.zeros(n), 2 * ys)) + 0.3 * rng.randn(n, 2)
    Xt = np.column_stack((np.full(n, 2), 2.2 * ys - 2)) + 0.3 * rng.randn(n, 2)
    X = np.vstack((Xs, Xt))
    X -= X.mean(axis=0)  # there is no bias term
    covariates = np.eye(2)[np.repeat([0, 1], n)]

    clf = estimator.CoIRLS(lambda_=1).fit(X, ys, covariates)

    # Reference solution of the primal problem, with an unscaled HSIC penalty
    y = np.concatenate((2 * ys - 1, np.zeros(n)))
    dependence = X.T @ covariates
    labeled = X[:n]
    w = np.linalg.solve(labeled.T @ labeled + np.eye(2) + dependence @ dependence.T, X.T @ y)
    scores = clf.decision_function(X).reshape(-1)
    np.testing.assert_allclose(scores, X @ w, atol=1e-8)

    assert abs(scores[:n].mean() - scores[n:].mean()) < 0.01 * scores.std()
    assert accuracy_score(ys, clf.predict(X[n:])) > 0.9


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
@pytest.mark.parametrize("estimator_cls", [estimator.ARSVM, estimator.CoIRSVM])
def test_svm_solvers_agree_on_multiclass_data(estimator_cls, kernel):
    rng = np.random.RandomState(0)
    y = np.tile(np.arange(3), 40)
    domains = np.repeat([0, 1], 60)
    X = rng.randn(120, 5) + 2 * np.eye(5)[y] + 0.5 * domains[:, None]

    osqp_clf = estimator_cls(kernel=kernel, solver="osqp").fit(X, y[:60], covariates=domains)
    cvxopt_clf = estimator_cls(kernel=kernel, solver="cvxopt").fit(X, y[:60], covariates=domains)

    assert osqp_clf.coef_.shape == (120, 3)
    assert len(osqp_clf.support_) == 3
    np.testing.assert_allclose(osqp_clf.decision_function(X), cvxopt_clf.decision_function(X), atol=1e-3)


def _make_shifted_domains(n_per_domain, seed=0):
    rng = np.random.RandomState(seed)
    y = np.tile([0, 1], n_per_domain)
    domains = np.repeat([0, 1], n_per_domain)
    X = 0.5 * rng.randn(2 * n_per_domain, 3)
    X[:, 0] += 2 * y + domains
    X[:, 1] += 2 * domains
    return X, y, domains


def _domain_score_gap(clf, X, domains):
    scores = clf.decision_function(X).reshape(-1)
    return abs(scores[domains == 0].mean() - scores[domains == 1].mean()) / scores.std()


@pytest.mark.parametrize("n_per_domain", [40, 400])
@pytest.mark.parametrize("estimator_cls", [estimator.ARSVM, estimator.ARRLS, estimator.CoIRSVM, estimator.CoIRLS])
def test_default_lambda_reduces_domain_gap_for_any_sample_size(estimator_cls, n_per_domain):
    X, y, domains = _make_shifted_domains(n_per_domain)

    no_adaptation = estimator_cls(lambda_=0).fit(X, y[:n_per_domain], covariates=domains)
    adapted = estimator_cls().fit(X, y[:n_per_domain], covariates=domains)

    assert _domain_score_gap(adapted, X, domains) < 0.5 * _domain_score_gap(no_adaptation, X, domains)


@pytest.mark.parametrize("estimator_cls", [estimator.ARSVM, estimator.ARRLS])
def test_artl_strong_alignment_keeps_classes_apart_without_target_labels(estimator_cls):
    X, y, domains = _make_shifted_domains(100)

    clf = estimator_cls(lambda_=1e4).fit(X, y[:100], covariates=domains)
    scores = clf.decision_function(X[:100]).reshape(-1)

    assert _domain_score_gap(clf, X, domains) < 0.05
    assert scores[y[:100] == 1].mean() - scores[y[:100] == 0].mean() > 2 * scores[y[:100] == 0].std()


def test_lap_estimators_without_manifold_term_match_plain_kernel_models():
    X, y, _ = _make_shifted_domains(40)
    y_labeled = y[:40]

    lap_svm = estimator.LapSVM(gamma_=0).fit(X, y_labeled)
    plain_svm = estimator.CoIRSVM().fit(X, y_labeled)
    np.testing.assert_allclose(lap_svm.decision_function(X), plain_svm.decision_function(X), atol=1e-6)

    lap_rls = estimator.LapRLS(gamma_=0).fit(X, y_labeled)
    w = np.linalg.solve(X[:40].T @ X[:40] + np.eye(3), X[:40].T @ (2 * y_labeled - 1))
    np.testing.assert_allclose(lap_rls.decision_function(X).reshape(-1), X @ w, atol=1e-8)


@pytest.mark.parametrize("solver", ["osqp", "cvxopt"])
@pytest.mark.parametrize("kernel", ["linear", "rbf"])
@pytest.mark.parametrize(
    "clf_factory",
    [
        lambda **kwargs: estimator.LapSVM(gamma_=0, **kwargs),
        lambda **kwargs: estimator.ARSVM(lambda_=0, **kwargs),
        lambda **kwargs: estimator.CoIRSVM(lambda_=0, **kwargs),
    ],
    ids=["LapSVM", "ARSVM", "CoIRSVM"],
)
def test_svm_without_regularisation_terms_matches_sklearn_svc(clf_factory, kernel, solver):
    # Unbalanced classes far from the origin, so a model without an intercept fails
    rng = np.random.RandomState(0)
    y = np.repeat([0, 1], [70, 30])
    X = rng.randn(100, 3) + 1.5 * y[:, None] + 5
    Xt = rng.randn(20, 3) + 5
    X_all = np.vstack((X, Xt))
    domains = np.repeat([0, 1], [100, 20])

    clf = clf_factory(C=10.0, kernel=kernel, solver=solver, gamma=0.1)
    if isinstance(clf, estimator.LapSVM):
        clf.fit(X_all, y)
    else:
        clf.fit(X_all, y, covariates=domains)
    svc = SVC(C=10.0 / 100, kernel=kernel, gamma=0.1, tol=1e-6).fit(X, y)

    np.testing.assert_allclose(clf.decision_function(X_all).reshape(-1), svc.decision_function(X_all), atol=5e-3)
    assert np.array_equal(clf.predict(X_all).reshape(-1), svc.predict(X_all))


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly"])
@pytest.mark.parametrize("estimator_cls", [estimator.CoIRLS, estimator.CoIRSVM])
def test_coir_precomputed_kernel_matches_built_in_kernel(estimator_cls, kernel):
    X, y, domains = _make_shifted_domains(30)
    X_new = X[::7] + 0.1
    params = {} if kernel == "linear" else {"gamma": 0.1}

    built_in = estimator_cls(kernel=kernel, **params).fit(X, y[:30], covariates=domains)
    precomputed = estimator_cls(kernel="precomputed").fit(
        pairwise_kernels(X, metric=kernel, **params), y[:30], covariates=domains
    )
    gram_new = pairwise_kernels(X_new, X, metric=kernel, **params)

    np.testing.assert_allclose(precomputed.decision_function(gram_new), built_in.decision_function(X_new), atol=1e-8)
    assert np.array_equal(precomputed.predict(gram_new), built_in.predict(X_new))


def test_least_squares_estimators_share_the_same_solution_without_extra_terms():
    # All of them reduce to ridge regression without a bias term
    X, y, domains = _make_shifted_domains(30)
    y_labeled = y[:30]
    w = np.linalg.solve(X[:30].T @ X[:30] + np.eye(3), X[:30].T @ (2 * y_labeled - 1))

    fitted = [
        estimator.LapRLS(gamma_=0).fit(X, y_labeled),
        estimator.ARRLS(lambda_=0).fit(X, y_labeled, covariates=domains),
        estimator.CoIRLS(lambda_=0).fit(X, y_labeled, covariates=domains),
    ]
    for clf in fitted:
        np.testing.assert_allclose(clf.decision_function(X).reshape(-1), X @ w, atol=1e-8)


LS_ESTIMATORS = [
    lambda **kwargs: estimator.LapRLS(gamma_=0, **kwargs),
    lambda **kwargs: estimator.ARRLS(lambda_=0, **kwargs),
    lambda **kwargs: estimator.CoIRLS(lambda_=0, **kwargs),
]


def _fit_ls(clf, X, y, domains):
    if isinstance(clf, estimator.LapRLS):
        return clf.fit(X, y)
    return clf.fit(X, y, covariates=domains)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("kernel", ["linear", "rbf"])
@pytest.mark.parametrize("clf_factory", LS_ESTIMATORS, ids=["LapRLS", "ARRLS", "CoIRLS"])
def test_ls_fit_intercept_matches_sklearn_ridge(clf_factory, kernel, n_classes):
    # Unbalanced classes far from the origin
    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(n_classes), [40, 15, 5][:n_classes])
    n = len(y)
    X = np.vstack((rng.randn(n, 3) + y[:, None] + 5, rng.randn(20, 3) + 5))
    domains = np.repeat([0, 1], [n, 20])
    params = {} if kernel == "linear" else {"gamma": 0.1}

    clf = _fit_ls(clf_factory(kernel=kernel, fit_intercept=True, **params), X, y, domains)

    # Ridge on explicit features of the kernel, with labels in {-1, 1}
    eigenvalues, eigenvectors = np.linalg.eigh(pairwise_kernels(X, metric=kernel, **params))
    features = eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))
    labels = 2 * (y[:, None] == (np.arange(3) if n_classes == 3 else 1)) - 1
    ridge = Ridge(alpha=1.0).fit(features[:n], labels)

    np.testing.assert_allclose(clf.decision_function(X), ridge.predict(features).reshape(len(X), -1), atol=1e-6)
    np.testing.assert_allclose(clf.intercept_, ridge.intercept_, atol=1e-6)


@pytest.mark.parametrize("estimator_cls", [estimator.ARRLS, estimator.CoIRLS])
def test_ls_fit_intercept_makes_centering_unnecessary(estimator_cls):
    # With the domain alignment term
    X, y, domains = _make_shifted_domains(40)

    centered = estimator_cls(fit_intercept=True).fit(X - X.mean(axis=0), y[:40], covariates=domains)
    shifted = estimator_cls(fit_intercept=True).fit(X + 10, y[:40], covariates=domains)

    np.testing.assert_allclose(
        shifted.decision_function(X + 10), centered.decision_function(X - X.mean(axis=0)), atol=1e-6
    )


def test_lap_rls_fit_intercept_leaves_zero_mean_residuals():
    # With the manifold term
    X, y, _ = _make_shifted_domains(40)

    clf = estimator.LapRLS(gamma_=0.5, fit_intercept=True).fit(X + 3, y[:40])

    residuals = (2 * y[:40] - 1) - clf.decision_function(X[:40] + 3).reshape(-1)
    assert abs(residuals.mean()) < 1e-8
