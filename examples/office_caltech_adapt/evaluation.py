"""Evaluate the methods on three-sources-to-one-target adaptation tasks."""

from features import DOMAINS, load_domain
from methods import make_task, METHODS
from selection import fit_and_score_all, PARAMETERS, select_values


def load_domains(target, cfg):
    """Return ``{domain: (features, labels)}`` of the three source domains, and the target features and labels."""
    if target not in DOMAINS:
        raise ValueError(f"Unknown target '{target}'. Options: {DOMAINS}.")
    return {domain: load_domain(domain, cfg) for domain in DOMAINS if domain != target}, load_domain(target, cfg)


def evaluate(target, cfg):
    """Select the hyper-parameters of each method on the source domains, then score it on the target domain."""
    names = list(cfg.MODEL.METHODS or METHODS)
    unknown = set(names) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown methods {sorted(unknown)}. Options: {METHODS}.")

    sources, (xt, yt) = load_domains(target, cfg)
    if cfg.CV.ENABLED:
        selected = select_values(names, sources, cfg)
    else:
        selected = {name: ({parameter: cfg.MODEL[parameter] for parameter in PARAMETERS[name]}, None) for name in names}

    # Fit on all three sources with the selected values. Target labels are only used here, for scoring.
    task = make_task(sources, (target, xt), cfg)
    scores = fit_and_score_all([(name, selected[name][0], task, yt) for name in names], cfg)
    results = []
    for name, (accuracy, seconds) in zip(names, scores):
        values, cv_accuracy = selected[name]
        parameters = ", ".join(f"{parameter}={value:g}" for parameter, value in values.items())
        print(f"-> {target} | {name} ({parameters}): accuracy {accuracy:.3f}", flush=True)
        results.append(
            {
                "target": target,
                "method": name,
                "parameters": parameters,
                "cv_accuracy": cv_accuracy,
                "accuracy": accuracy,
                "seconds": seconds,
            }
        )
    return results


def summarize(results):
    """Return a table of accuracy per method and target domain, with the mean over targets."""
    table = results.pivot(index="method", columns="target", values="accuracy")
    table = table.loc[results["method"].unique()]
    table["mean"] = table.mean(axis=1)
    return table
