import numpy as np
import pytest
from numpy import testing
from sklearn.preprocessing import OneHotEncoder

from kalelinear.transformer import MIDA
from tests.utils.test_utils import make_domain_shifted_dataset

N_COMP_CONSTANT = 8


@pytest.fixture(scope="module")
def sample_data():
    # Test an extreme case of domain shift
    # yet the data's manifold is linearly separable
    X, y, domains = make_domain_shifted_dataset(
        num_domains=10,
        num_samples_per_class=2,
        num_features=20,
        centroid_shift_scale=32768,
        random_state=0,
    )

    covariates = OneHotEncoder(handle_unknown="ignore").fit_transform(domains.reshape(-1, 1)).toarray()

    return X, y, domains, covariates


@pytest.mark.parametrize("num_components", [2, None])
def test_mida_shape_consistency(sample_data, num_components):
    X, y, domains, covariates = sample_data

    mida = MIDA(n_components=num_components)
    mida.set_params(**mida.get_params())
    mida.fit(X, covariates=covariates)

    # Transform the whole data
    z = mida.transform(X, covariates=covariates)

    # If num_components is not None, check the shape of the transformed data
    if num_components is not None:
        testing.assert_equal(z.shape, (len(X), num_components))

    # Transform the source and target domain data separately
    source_mask = domains != 0  # return True/false mask instead of indices
    z_src = mida.transform(X[source_mask], covariates=covariates[source_mask])
    z_tgt = mida.transform(X[~source_mask], covariates=covariates[~source_mask])
    # Check if transformations are consistent with separate domains
    testing.assert_allclose(z_src, z[source_mask])
    testing.assert_allclose(z_tgt, z[~source_mask])

    orig_coef_dim = mida.orig_coef_.shape[1]
    feature_dim = X.shape[1]
    assert mida.orig_coef_ is not None, "MIDA must have `orig_coef_` after fitting when kernel='linear'"
    assert orig_coef_dim == feature_dim, f"orig_coef_ shape mismatch: {orig_coef_dim} != {feature_dim}"


def test_mida_inverse_transform(sample_data):
    X, y, domains, covariates = sample_data

    mida = MIDA(fit_inverse_transform=True)
    mida.fit(X, covariates=covariates)

    # Transform the whole data
    z = mida.transform(X, covariates=covariates)
    # Inverse transform the data
    X_rec = mida.inverse_transform(z)

    # We don't check whether the inverse transform is exactly equal to the original data
    # in terms of value since it is expected to be different due to the domain adaptation effect.
    # We only check the shape and dimensionality.
    assert len(X_rec) == len(X), f"Inverse transform failed: {len(X_rec)} != {len(X)}"
    assert X_rec.ndim == X.ndim, f"Inverse transform failed: {X_rec.ndim} != {X.ndim}"
    testing.assert_equal(X_rec.shape, X.shape)


@pytest.mark.parametrize("kernel", ["linear", "rbf", "cosine"])
def test_mida_support_kernel(sample_data, kernel):
    X, y, domains, covariates = sample_data

    mida = MIDA(n_components=N_COMP_CONSTANT, kernel=kernel)
    mida.fit(X, covariates=covariates)

    is_linear = kernel == "linear"
    try:
        # mida.orig_coef_ is expected to be an ndarray
        assert isinstance(mida.orig_coef_, np.ndarray), "MIDA's `orig_coef_` must be a numpy array when kernel='linear'"
    except NotImplementedError:
        assert not is_linear, "MIDA must not have `orig_coef_` after fitting when kernel!='linear'"

    # Transform the whole data
    z = mida.transform(X, covariates=covariates)

    # expect to allow multiple kernels supported
    assert mida._n_features_out == N_COMP_CONSTANT, f"Expected {N_COMP_CONSTANT} components, got {mida._n_features_out}"
    assert z.shape[1] == mida._n_features_out, f"Expected {z.shape[1]} features, got {mida._n_features_out}"


@pytest.mark.parametrize("augment", ["pre", "post", None])
def test_mida_augment(sample_data, augment):
    X, y, domains, covariates = sample_data

    mida = MIDA(n_components=N_COMP_CONSTANT, kernel="linear", augment=augment, fit_inverse_transform=True)
    mida.fit(X, covariates=covariates)

    # expect validator for domain covariates if augment=True
    has_validator = hasattr(mida, "_factor_validator")
    if augment:
        assert has_validator, "MIDA must have `_factor_validator` after fitting when augment=True"
    else:
        assert not has_validator, "MIDA must not have `_factor_validator` after fitting when augment=False"

    if augment == "post":
        z = mida.transform(X, covariates=covariates)
        assert (
            z.shape[1] == N_COMP_CONSTANT + covariates.shape[-1]
        ), f"Expected {X.shape[1]} features, got {N_COMP_CONSTANT + covariates.shape[-1]}"


@pytest.mark.parametrize("ignore_y", [True, False])
def test_mida_ignore_y(sample_data, ignore_y):
    X, y, domains, covariates = sample_data

    mida = MIDA(n_components=N_COMP_CONSTANT, kernel="linear", ignore_y=ignore_y)
    mida.fit(X, y, covariates=covariates)

    # expect classes_ to be set if ignore_y=False
    has_classes = hasattr(mida, "classes_")
    if ignore_y:
        assert not has_classes, "MIDA must not have `classes_` after fitting when ignore_y=True"
        return

    assert has_classes, "MIDA must have `classes_` after fitting when ignore_y=False"


def test_mida_covariate_encoder_onehot(sample_data):
    X, y, domains, _ = sample_data

    mida = MIDA(n_components=2, covariate_encoder="onehot")
    z = mida.fit_transform(X, y=y, covariates=domains)

    assert z.shape == (len(X), 2)
    assert hasattr(mida, "covariate_encoder_")
    assert mida.covariate_encoder_ is not None
    testing.assert_equal(mida.covariates_fit_.shape[0], len(X))


def test_mida_covariate_encoder_onehot_accepts_strings(sample_data):
    X, y, domains, _ = sample_data
    string_domains = np.asarray([f"domain-{domain}" for domain in domains])

    mida = MIDA(n_components=2, covariate_encoder="onehot")
    z = mida.fit_transform(X, y=y, covariates=string_domains)

    assert z.shape == (len(X), 2)
    assert np.issubdtype(mida.covariates_fit_.dtype, np.number)


def test_mida_requires_numeric_covariates_without_encoder(sample_data):
    X, y, domains, _ = sample_data

    with pytest.raises(ValueError, match="covariate_encoder"):
        MIDA(n_components=2).fit(X, y=y, covariates=domains.astype(str))


def test_mida_transform_rejects_mismatched_covariate_dimension(sample_data):
    X, _, _, covariates = sample_data

    mida = MIDA(n_components=2, augment="pre").fit(X, covariates=covariates)

    mismatched_covariates = np.hstack((covariates, np.zeros((len(X), 1))))
    with pytest.raises(ValueError, match="feature dimension"):
        mida.transform(X, covariates=mismatched_covariates)


@pytest.mark.parametrize("eigen_solver", ["auto", "dense", "arpack", "randomized"])
def test_mida_eigen_solver(sample_data, eigen_solver):
    X, y, domains, covariates = sample_data

    mida = MIDA(
        n_components=N_COMP_CONSTANT,
        kernel="rbf",
        eigen_solver=eigen_solver,
        max_iter=200 if eigen_solver == "arpack" else None,
    )
    mida.fit(X, covariates=covariates)

    # Transform the whole data
    z = mida.transform(X, covariates=covariates)

    # expect the solver to have a consistent number of components
    assert mida._n_features_out == N_COMP_CONSTANT, f"Expected {N_COMP_CONSTANT} components, got {mida._n_features_out}"
    assert z.shape[1] == mida._n_features_out, f"Expected {X.shape[1]} features, got {mida._n_features_out}"


@pytest.mark.parametrize("scale_components", [True, False])
def test_mida_scale_components(sample_data, scale_components):
    X, y, domains, covariates = sample_data

    mida = MIDA(n_components=N_COMP_CONSTANT, kernel="linear", scale_components=scale_components)
    mida.fit(X, covariates=covariates)

    # Transform the whole data
    z = mida.transform(X, covariates=covariates)

    # Expect the scale_components to have a consistent number of components
    # the behavior expected is the zero eigenvalues component is masked, not indexed
    assert mida._n_features_out == N_COMP_CONSTANT, f"Expected {N_COMP_CONSTANT} components, got {mida._n_features_out}"
    assert z.shape[1] == mida._n_features_out, f"Expected {X.shape[1]} features, got {mida._n_features_out}"


@pytest.fixture(scope="module")
def two_domain_data():
    # Domain shift along feature 0, class separation along feature 1
    rng = np.random.RandomState(0)
    n_per_domain = 60
    y = np.tile(np.arange(3), 2 * n_per_domain // 3)
    domains = np.repeat([0, 1], n_per_domain)
    X = rng.randn(2 * n_per_domain, 12)
    X[:, 0] += 6 * domains
    X[:, 1] += 2 * y

    return X, y, domains, np.eye(2)[domains]


def _reference_eigenvalues(X, covariates, y_encoded, n_components, eta=1.0):
    """Solve the MIDA eigenproblem (mu=1, linear kernels) directly."""
    h = np.eye(len(X)) - 1 / len(X)
    k_x = h @ X @ X.T @ h
    inner = h + eta * h @ y_encoded @ y_encoded.T @ h - h @ covariates @ covariates.T @ h
    return np.linalg.eigvalsh(k_x @ inner @ k_x)[::-1][:n_components]


def _max_domain_correlation(z, domains):
    return max(abs(np.corrcoef(component, domains)[0, 1]) for component in z.T)


@pytest.mark.parametrize("eigen_solver", ["dense", "arpack", "randomized"])
def test_mida_removes_domain_direction(two_domain_data, eigen_solver):
    X, _, domains, covariates = two_domain_data

    mida = MIDA(n_components=4, eigen_solver=eigen_solver, random_state=0)
    z = mida.fit_transform(X, covariates=covariates)

    assert _max_domain_correlation(X, domains) > 0.9
    assert _max_domain_correlation(z, domains) < 0.05
    expected = _reference_eigenvalues(X, covariates, np.zeros((len(X), 1)), 4)
    testing.assert_allclose(mida.eigenvalues_, expected, rtol=1e-4)


@pytest.mark.parametrize("as_string", [False, True])
def test_mida_unlabeled_value(two_domain_data, as_string):
    X, y, domains, covariates = two_domain_data
    y_encoded = np.eye(3)[y]
    y_encoded[domains == 1] = 0

    labels, unlabeled_value = (y.astype(str), "unknown") if as_string else (y, -1)
    y_partial = np.where(domains == 1, unlabeled_value, labels)

    mida = MIDA(n_components=4, eta=3, eigen_solver="dense")
    z = mida.fit_transform(X, y_partial, covariates=covariates, unlabeled_value=unlabeled_value)

    testing.assert_array_equal(mida.classes_, np.unique(labels))
    testing.assert_allclose(mida.eigenvalues_, _reference_eigenvalues(X, covariates, y_encoded, 4, eta=3))
    assert _max_domain_correlation(z, domains) < 0.1


def test_mida_all_unlabeled_matches_no_labels(two_domain_data):
    X, _, _, covariates = two_domain_data

    unlabeled = MIDA(n_components=4).fit(X, np.full(len(X), -1), covariates=covariates, unlabeled_value=-1)
    no_labels = MIDA(n_components=4).fit(X, covariates=covariates)

    assert not hasattr(unlabeled, "classes_")
    testing.assert_allclose(unlabeled.eigenvalues_, no_labels.eigenvalues_)


@pytest.mark.parametrize("augment", ["pre", "post", None])
def test_mida_feature_names_match_output(two_domain_data, augment):
    X, _, _, covariates = two_domain_data

    mida = MIDA(n_components=4, augment=augment).fit(X, covariates=covariates)
    z = mida.transform(X, covariates=covariates)

    assert len(mida.get_feature_names_out()) == z.shape[1]
