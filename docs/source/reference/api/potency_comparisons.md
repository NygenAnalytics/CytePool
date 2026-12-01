---
myst:
  html_meta:
    description: Potency compared between cell types in CytePool, a gene's Hill curves in two cell types fitted together with the covariance between their dose-group means from the samples they share, under a shared shape, a shared Hill slope and free shapes, with the EC50 ratio, its profile-likelihood interval, the tests of equal potency, shape and lack of fit, and an equivalence test.
---

# Potency compared between cell types

Whether a gene responds at a lower dose in one cell type than in another: its Hill curves in two cell types fitted together, the ratio of their EC50s with its interval and tests; [Potency compared between cell types](../statistics/potency/#potency-between-cell-types) explains the fits, the covariance between cell types and how to read them.

```{eval-rst}
.. automodule:: cytepool.potency_comparisons
   :no-members:
   :no-index:

.. autofunction:: cytepool.compare_potency

.. autoclass:: cytepool.PotencyComparison
   :members: table
```
