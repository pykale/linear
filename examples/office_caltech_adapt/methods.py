"""Methods compared on Office-Caltech10.

Each method is a function of ``(task, cfg)`` that returns the predicted labels of the target samples. A ``Task`` holds
no target labels, so they cannot be used by mistake.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from kalelinear.estimator import ARRLS, ARSVM, CoIRLS, CoIRSVM, LapRLS, LapSVM
from kalelinear.transformer import BDA, CORAL, GFK, JDA, MIDA, TCA

UNLABELED = -1


@dataclass
class Task:
    """Several labeled source domains and one unlabeled target domain. Source samples come first in ``x``."""

    x: np.ndarray  # features of all samples
    ys: np.ndarray  # labels of the source samples
    domains: np.ndarray  # domain name of each sample

    @property
    def xs(self):
        return self.x[: len(self.ys)]

    @property
    def xt(self):
        return self.x[len(self.ys) :]

    @property
    def is_target(self):
        """Binary domain labels, which treat all source domains as one: 0 for source and 1 for target."""
        return (np.arange(len(self.x)) >= len(self.ys)).astype(int)


def make_task(sources, target, cfg):
    """Create a task from ``{domain: (features, labels)}`` of the sources and ``(domain, features)`` of the target.

    Each sample is scaled to unit length, then PCA fitted on all domains without labels reduces the dimension.
    """
    target_name, xt = target
    x = normalize(np.concatenate([x for x, _ in sources.values()] + [xt]))
    x = PCA(n_components=min(cfg.FEATURES.PCA_DIM, *x.shape), random_state=cfg.SOLVER.SEED).fit_transform(x)
    ys = np.concatenate([y for _, y in sources.values()])
    domains = np.repeat([*sources, target_name], [len(y) for _, y in sources.values()] + [len(xt)])
    return Task(x=x, ys=ys, domains=domains)


# ---- Classifier shared by the source-only baseline and all transformers ----
def _fit_classifier(z, ys, cfg):
    """Return a classifier trained on the source rows of ``z``, and the scaled target rows.

    The transformers return features on very different scales, which would change the effect of the regularization.
    All features are divided by one number, since scaling each feature separately would amplify the noisy ones.
    """
    zs, zt = z[: len(ys)], z[len(ys) :]
    scale = np.sqrt(zs.var(axis=0).mean())
    clf = LogisticRegression(C=cfg.MODEL.LR_C, max_iter=cfg.MODEL.LR_MAX_ITER, random_state=cfg.SOLVER.SEED).fit(
        zs / scale, ys
    )
    return clf, zt / scale


def _classify(z, ys, cfg):
    clf, zt = _fit_classifier(z, ys, cfg)
    return clf.predict(zt)


def _pseudo_label(z, ys, cfg):
    """Predict target labels, making sure that every class occurs, as required by JDA and BDA."""
    clf, zt = _fit_classifier(z, ys, cfg)
    y_pred, proba = clf.predict(zt), clf.predict_proba(zt)
    y_pseudo, taken = y_pred.copy(), []
    for i, label in enumerate(clf.classes_):
        if label not in y_pred:
            # Use the most likely sample from a class that keeps at least one other sample
            free = [j for j in np.argsort(-proba[:, i]) if j not in taken and np.sum(y_pseudo == y_pseudo[j]) > 1]
            y_pseudo[free[0]] = label
            taken.append(free[0])
    return y_pseudo


# ---- Transformers: functions of (task, cfg) that return the adapted features of all samples ----
def _coral(task, cfg):
    return CORAL(lambda_=cfg.MODEL.CORAL_REG).fit_transform(task.x, covariates=task.is_target, target_covariate=1)


def _gfk(task, cfg):
    # GFK limits the subspace dimension by the number of features and the number of samples in each domain
    n_components = min(cfg.MODEL.N_COMPONENTS, task.x.shape[1], len(task.xs) - 1, len(task.xt) - 1)
    return GFK(n_components=n_components).fit_transform(task.x, covariates=task.is_target, target_covariate=1)


def _tca(task, cfg):
    tca = TCA(n_components=cfg.MODEL.N_COMPONENTS, lambda_=cfg.MODEL.TCA_REG)
    return tca.fit_transform(task.x, covariates=task.is_target, target_covariate=1)


def _with_pseudo_labels(transformer, task, cfg):
    """Fit JDA or BDA with target pseudo-labels, refined over several rounds.

    Without target labels these methods only align the marginal distributions, not the class-conditional ones.
    """
    if cfg.MODEL.PSEUDO_LABEL_ROUNDS < 1:
        raise ValueError(
            "JDA and BDA need at least one round of target pseudo-labeling, "
            f"but `MODEL.PSEUDO_LABEL_ROUNDS` is {cfg.MODEL.PSEUDO_LABEL_ROUNDS}."
        )

    yt_pseudo = _pseudo_label(task.x, task.ys, cfg)
    for _ in range(cfg.MODEL.PSEUDO_LABEL_ROUNDS):
        y = np.concatenate((task.ys, yt_pseudo))
        z = transformer.fit_transform(task.x, y, covariates=task.is_target, target_covariate=1)
        yt_new = _pseudo_label(z, task.ys, cfg)
        if np.array_equal(yt_new, yt_pseudo):
            break
        yt_pseudo = yt_new
    return z


def _jda(task, cfg):
    return _with_pseudo_labels(JDA(n_components=cfg.MODEL.N_COMPONENTS, lambda_=cfg.MODEL.TCA_REG), task, cfg)


def _bda(task, cfg):
    bda = BDA(n_components=cfg.MODEL.N_COMPONENTS, lambda_=cfg.MODEL.TCA_REG, mu=cfg.MODEL.BDA_MU)
    return _with_pseudo_labels(bda, task, cfg)


def _mida(task, cfg):
    # MIDA accepts any number of domains, so the source domains are kept apart
    y = np.concatenate((task.ys, np.full(len(task.xt), UNLABELED)))
    mida = MIDA(n_components=cfg.MODEL.N_COMPONENTS, mu=cfg.MODEL.MIDA_MU, covariate_encoder="onehot")
    return mida.fit_transform(task.x, y, covariates=task.domains, unlabeled_value=UNLABELED)


TRANSFORMERS = {"TCA": _tca, "JDA": _jda, "BDA": _bda, "CORAL": _coral, "GFK": _gfk, "MIDA": _mida}


# ---- Classifiers: functions of (task, cfg) that return the fitted classifier ----
def _build(estimator_cls, cfg, **kwargs):
    if estimator_cls in (LapSVM, ARSVM, CoIRSVM):
        kwargs["C"] = cfg.MODEL.SVM_C
    return estimator_cls(**kwargs)


def _lap(estimator_cls):
    # Semi-supervised: uses the target features, but no domain labels
    return lambda task, cfg: _build(estimator_cls, cfg, gamma_=cfg.MODEL.MANIFOLD_REG).fit(task.x, task.ys)


def _artl(estimator_cls):
    return lambda task, cfg: _build(estimator_cls, cfg, lambda_=cfg.MODEL.ARTL_REG).fit(
        task.x, task.ys, covariates=task.is_target, target_covariate=1
    )


def _coir(estimator_cls):
    # CoIR accepts any number of domains, so the source domains are kept apart
    return lambda task, cfg: _build(estimator_cls, cfg, lambda_=cfg.MODEL.COIR_REG, covariate_encoder="onehot").fit(
        task.x, task.ys, covariates=task.domains
    )


CLASSIFIERS = {
    "LapSVM": _lap(LapSVM),
    "LapRLS": _lap(LapRLS),
    "ARSVM": _artl(ARSVM),
    "ARRLS": _artl(ARRLS),
    "CoIRSVM": _coir(CoIRSVM),
    "CoIRLS": _coir(CoIRLS),
}

METHODS = ["Source LR", *TRANSFORMERS, *CLASSIFIERS]


def predict_target(name, task, cfg):
    """Return the target labels predicted by the method called ``name``."""
    if name == "Source LR":
        return _classify(task.x, task.ys, cfg)
    if name in TRANSFORMERS:
        return _classify(TRANSFORMERS[name](task, cfg), task.ys, cfg)
    return CLASSIFIERS[name](task, cfg).predict(task.xt)
