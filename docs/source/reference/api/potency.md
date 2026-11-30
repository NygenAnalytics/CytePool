---
myst:
  html_meta:
    description: Benchmark doses of fitted dose-response curves in CytePool, with one-sided 95% profile-likelihood or bootstrap bounds, of one model per gene or of curves averaged over models, and the checks of BMDS, NTP, EPA and EFSA; target doses with two-sided 95% bootstrap intervals; and EC50s with two-sided 95% profile-likelihood intervals, Hill slopes and plateaus.
---

# Potency

Benchmark doses of fitted dose-response curves, of each gene's chosen model or of its curve averaged over the models by their Akaike weights, with their bounds and the checks of BMDS, NTP 2018, EPA's ETAP 2024 and EFSA 2022; the target doses of a stated change, with bootstrap intervals; and the EC50s, Hill slopes and plateaus of their Hill curves, with the EC50s' intervals. [Potency and points of departure](../statistics/potency/) explains them, [Curves averaged over models](../statistics/potency/#averaged-curves) and [Target doses](../statistics/potency/#target-doses) the averaged curves and the target doses, and [NTP's and ETAP's rule sets](../statistics/potency/#rule-sets) the documents' choices of model.

```{eval-rst}
.. automodule:: cytepool.stats.potency
```
