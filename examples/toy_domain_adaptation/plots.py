"""Decision boundary figure for the toy data."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

COLORS = {"Source": "c", "Target": "m"}
MARKERS = {1: ("o", "positive"), 0: ("x", "negative")}
REGIONS = {1: ("#fff3d6", "positive"), 0: ("#e4e7ec", "negative")}


def plot_decision_boundaries(scores, xs, ys, xt, yt, n_cols=5):
    """Plot the decision boundary of every method for target samples.

    ``scores`` maps the name of each method to its decision function, which is positive for class 1. The title of each
    panel gives the accuracy on the target domain.
    """
    x_all = np.concatenate((xs, xt))
    low, high = x_all.min(axis=0) - 0.5, x_all.max(axis=0) + 0.5
    grid_x, grid_y = np.meshgrid(np.linspace(low[0], high[0], 100), np.linspace(low[1], high[1], 100))
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))

    n_rows = -(-(len(scores) + 1) // n_cols)  # one more panel for the legend
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3.2 * n_rows), sharex=True, sharey=True)
    for ax, (name, score) in zip(axes.flat, scores.items()):
        z = score(grid).reshape(grid_x.shape)
        ax.contourf(grid_x, grid_y, z > 0, levels=[-0.5, 0.5, 1.5], colors=[REGIONS[0][0], REGIONS[1][0]])
        ax.contour(grid_x, grid_y, z, levels=[0], colors="k", linewidths=1.5)
        for (_, color), x, y in zip(COLORS.items(), (xs, xt), (ys, yt)):
            for label, (marker, _) in MARKERS.items():
                ax.scatter(*x[y == label].T, c=color, marker=marker, s=12, alpha=0.5)
        ax.set_title(f"{name}: {np.mean((np.ravel(score(xt)) > 0) == yt):.0%}", fontsize=11)

    for ax in axes.flat[len(scores) :]:
        ax.axis("off")
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="", label=f"{domain} {label}")
        for domain, color in COLORS.items()
        for marker, label in MARKERS.values()
    ]
    handles += [
        Patch(facecolor=color, edgecolor="grey", label=f"Predicted {label}") for color, label in REGIONS.values()
    ]
    handles.append(Line2D([], [], color="k", label="Decision boundary"))
    axes.flat[len(scores)].legend(handles=handles, loc="center left", frameon=False)
    fig.suptitle("Decision boundaries and accuracy on the target domain", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig
