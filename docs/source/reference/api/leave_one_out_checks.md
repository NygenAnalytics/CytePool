---
myst:
  html_meta:
    description: The leave-one-out check of CytePool, which runs each cell type's analysis of a dose series again without each of its samples and gives how far each point of departure moves, and without which sample.
---

# Leave-one-out checks

How far each cell type's points of departure move when its analysis runs again without each of its samples, and which samples' runs give the lowest and the highest values; [Does one sample drive a point of departure?](../statistics/potency/#leave-one-out-check) explains the check and how to read it.

```{eval-rst}
.. automodule:: cytepool.leave_one_out_checks
   :no-members:
   :no-index:

.. autofunction:: cytepool.leave_one_out_check

.. autoclass:: cytepool.LeaveOneOutCheck
```
