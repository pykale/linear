.. rubric:: Example: domain adaptation on toy data

The toy example compares the domain adaptation methods on two shifted domains
with two classes. View the
`notebook on GitHub <https://github.com/pykale/linear/blob/main/examples/toy_domain_adaptation/tutorial.ipynb>`__
or `open it in Colab <https://colab.research.google.com/github/pykale/linear/blob/main/examples/toy_domain_adaptation/tutorial.ipynb>`__.

* Transformers, followed by a ridge classifier:
  :class:`~kalelinear.transformer.TCA`,
  :class:`~kalelinear.transformer.JDA`,
  :class:`~kalelinear.transformer.BDA`,
  :class:`~kalelinear.transformer.CORAL`,
  :class:`~kalelinear.transformer.GFK` and
  :class:`~kalelinear.transformer.MIDA`.
* Classifiers:
  :class:`~kalelinear.estimator.LapSVM`,
  :class:`~kalelinear.estimator.LapRLS`,
  :class:`~kalelinear.estimator.ARSVM`,
  :class:`~kalelinear.estimator.ARRLS`,
  :class:`~kalelinear.estimator.CoIRSVM` and
  :class:`~kalelinear.estimator.CoIRLS`.

.. figure:: ../images/toy_decision_boundaries.png
   :alt: Decision boundaries of a ridge classifier and 12 domain adaptation methods on toy data
   :width: 100%

   Decision boundaries for target samples. The percentages are accuracies on the
   target domain. They show how the methods behave on one simple shift, not which
   one is best.
