"""Choose hyper-parameters by leave-one-source-domain-out cross-validation.

Each source domain is held out in turn as a stand-in for the target: the methods adapt the other sources to it, and its
labels score the predictions. The values with the best mean accuracy are selected. The real target domain is not used.
"""

from itertools import product
from time import perf_counter

import numpy as np
from joblib import delayed, Parallel
from methods import make_task, predict_target
from sklearn.metrics import accuracy_score

# The hyper-parameters selected for each method, as named in `cfg.MODEL`. Their candidate values are in `cfg.CV.GRID`.
# If there are several, all combinations are compared.
PARAMETERS = {
    "Source LR": ["LR_C"],
    "TCA": ["TCA_REG"],
    "JDA": ["TCA_REG"],
    "BDA": ["TCA_REG"],
    "CORAL": ["CORAL_REG"],
    "GFK": ["N_COMPONENTS"],
    "MIDA": ["MIDA_MU"],
    "LapSVM": ["SVM_C", "MANIFOLD_REG"],
    "LapRLS": ["MANIFOLD_REG"],
    "ARSVM": ["SVM_C", "ARTL_REG"],
    "ARRLS": ["ARTL_REG"],
    "CoIRSVM": ["SVM_C", "COIR_REG"],
    "CoIRLS": ["COIR_REG"],
}


def _with_values(cfg, values):
    cfg = cfg.clone()
    cfg.defrost()
    for parameter, value in values.items():
        cfg.MODEL[parameter] = value
    cfg.freeze()
    return cfg


def _fit_and_score(name, values, task, y_true, cfg):
    start = perf_counter()
    y_pred = predict_target(name, task, _with_values(cfg, values))
    return accuracy_score(y_true, y_pred), perf_counter() - start


def fit_and_score_all(jobs, cfg):
    """Return the accuracy and runtime of each ``(method, values, task, y_true)`` job, run in parallel."""
    return Parallel(n_jobs=cfg.CV.N_JOBS)(delayed(_fit_and_score)(*job, cfg) for job in jobs)


def select_values(names, sources, cfg):
    """Return ``{method: (selected values, cross-validated accuracy)}`` using only the labeled source domains."""
    folds = []
    for held_out, (x_held_out, y_held_out) in sources.items():
        others = {domain: data for domain, data in sources.items() if domain != held_out}
        folds.append((make_task(others, (held_out, x_held_out), cfg), y_held_out))

    candidates = []
    for name in names:
        grid = [cfg.CV.GRID[parameter] for parameter in PARAMETERS[name]]
        candidates += [(name, dict(zip(PARAMETERS[name], values))) for values in product(*grid)]

    scores = fit_and_score_all([(*candidate, *fold) for candidate in candidates for fold in folds], cfg)
    accuracy = np.array([score for score, _ in scores]).reshape(len(candidates), len(folds)).mean(axis=1)

    selected = {}
    for (name, values), mean_accuracy in zip(candidates, accuracy):
        # The first candidate wins ties
        if name not in selected or mean_accuracy > selected[name][1]:
            selected[name] = (values, mean_accuracy)
    return selected
