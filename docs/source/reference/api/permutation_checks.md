---
myst:
  html_meta:
    description: The permutation check of CytePool, which permutes the dose labels of a dose series among the samples that its design treats alike, runs the analysis again and tests whether the true doses pass more genes through its gate, or give lower points of departure, than permuted ones.
---

# Permutation checks

Whether the true doses of a dose series pass more genes through its gate than permuted doses do, and how often the gate passes genes with the doses permuted; [Could the calls come from noise?](../statistics/dose-response/#dose-permutation-check) explains the check. Given a result's points of departure, the check also tests whether the true doses give lower ones; [Check a point of departure against the top dose and against noise](../statistics/potency/#point-of-departure-checks) explains that stage.

```{eval-rst}
.. automodule:: cytepool.permutation_checks
   :no-members:
   :no-index:

.. autofunction:: cytepool.permutation_check

.. autoclass:: cytepool.PermutationCheck
```
