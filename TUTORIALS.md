# Tutorials

Worked examples for the `kalelinear` transformers and estimators. For
installation instructions and an API overview, see the
[README](README.md).
For short snippets of single methods, see the
[tutorial in the documentation](docs/source/tutorial.rst).

## Compare Domain Adaptation Methods on Toy Data

The [toy example](examples/toy_domain_adaptation/tutorial.ipynb) applies every domain adaptation method in `kalelinear`
to two shifted domains with two classes, and plots the decision boundaries. You can also
[open it in Colab](https://colab.research.google.com/github/pykale/linear/blob/main/examples/toy_domain_adaptation/tutorial.ipynb).

![Decision boundaries of a ridge classifier and 12 domain adaptation methods on toy data](docs/images/toy_decision_boundaries.png)

The percentages are accuracies on the target domain. They show how the methods behave on one simple shift, not which one
is best.

## Compare Domain Adaptation Methods on Real Images

The [Office-Caltech10 example](examples/office_caltech_adapt/tutorial.ipynb) classifies images from a new domain, given
labeled images from three other domains. Hyper-parameters are selected by cross-validation on the labeled domains. You
can also
[open it in Colab](https://colab.research.google.com/github/pykale/linear/blob/main/examples/office_caltech_adapt/tutorial.ipynb).

| Group | Mean target accuracy (%) |
|---|---|
| Baseline, no adaptation | Source LR 89.3 |
| Transformers with logistic regression | TCA 87.3, JDA 91.2, BDA 91.0, CORAL 87.1, GFK 88.6, MIDA 89.8 |
| Semi-supervised classifiers | LapSVM 87.4, LapRLS 91.5 |
| Domain adaptation classifiers | ARSVM 89.2, ARRLS 91.4, CoIRSVM 89.5, CoIRLS 91.6 |

These are means over four tasks, each with a different target domain, using AlexNet features. See the
[example's README](examples/office_caltech_adapt/README.md) for the accuracy on each task and how to run all methods.

## Learn Common and Individual Features Across Groups

CIFE and AJIVE decompose multiblock data into a common feature subspace shared
by all blocks plus block-specific individual subspaces. Each block below is
generated from a shared two-dimensional common basis plus a block-specific
three-dimensional individual basis, so every 50x10 block is rank-deficient and
the common structure is identifiable. Blocks can be passed either as a stacked
matrix with a `groups` array of block ids or as a list of block matrices
sharing the same feature space.

```python
import numpy as np
from kalelinear.transformer import CIFE, AJIVE

rng = np.random.default_rng(0)
n_common, n_individual = 2, 3

# Shared common basis plus block-specific individual bases, so each block only
# spans 2 + 3 = 5 of the 10 feature dimensions.
common_basis, _ = np.linalg.qr(rng.normal(size=(10, n_common)))
blocks = []
for _ in range(3):
    individual_basis, _ = np.linalg.qr(rng.normal(size=(10, n_individual)))
    individual_basis -= common_basis @ (common_basis.T @ individual_basis)
    individual_basis, _ = np.linalg.qr(individual_basis)
    block = rng.normal(size=(50, n_common)) @ common_basis.T
    block += rng.normal(size=(50, n_individual)) @ individual_basis.T
    blocks.append(block)

X = np.vstack(blocks)
groups = np.repeat([0, 1, 2], 50)

cife = CIFE(n_individual_components=n_individual, random_state=0)
z_common = cife.fit_transform(X, groups=groups)
z_individual = cife.transform_individual(X, groups=groups)

ajive = AJIVE(n_resamples=50, random_state=0)
z_common_ajive = ajive.fit_transform(X, groups=groups)
```

`transform` returns the common feature scores of the samples (two common
components are recovered here), and `transform_individual` returns a list with
the block-specific individual scores (three per block).
