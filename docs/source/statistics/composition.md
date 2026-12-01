---
description: Whether a condition changes the share of each cell type in the samples, tested by propeller on the cell numbers of a cube.
---

# Composition tests

[Mixed models and dream](mixed_models.md) closed the chapters on which genes change in each cell type. A condition can also change which cells a sample holds, when a cell type expands or contracts. A cube records how many cells of each type every sample holds ({api}`Cube.n_cells`), and {api}`propeller` tests whether the share of each cell type changes with the condition, by speckle's method [@phipson2022]; {api}`composition_dose_response` tests it along a dose, and reads the dose at which it has changed by a stated share ([Composition along dose](#composition-along-dose)). Proportions estimated from single-cell data are variable, so the test compares samples, the biological replicates, as the tests of genes do. [Cell-type composition](../guides/composition.ipynb) runs it on a simulated study whose answer is known.

(propeller-steps)=
## The steps

1. **Proportions.** Sample $j$, with $x_{ij}$ cells of type $i$ and $N_j$ cells in all, has the proportion $p_{ij} = x_{ij} / N_j$ of type $i$.
2. **Transform.** The logit, $\log(q_{ij} / (1 - q_{ij}))$, of the proportions after half a cell is added to every count, $q_{ij} = (x_{ij} + 0.5) / \sum_i (x_{ij} + 0.5)$, so that a cell type absent from a sample has a finite value; or the arcsine square root, $\arcsin\sqrt{p_{ij}}$.
3. **Linear model.** The transformed proportions of every cell type are fitted with the design, matched to the samples by `sample_id` ([Designs, linear models and contrasts](linear_models.md)).
4. **Moderation.** The residual variances of the cell types are moderated by empirical Bayes, robustly by default ([below](#composition-moderation)).
5. **Tests.** Each contrast is tested by its moderated t-statistic, as speckle's `propeller.ttest` does. `f_tests` names a factor, or several, each tested on its own: a moderated F-statistic asks whether all its levels share one mean, as `propeller.anova` does. The p-values of each test are adjusted by the method of Benjamini and Hochberg over the cell types.

The data are a cube that records its cell numbers, or a table of the cell numbers of every sample and cell type, such as a cross-tabulation of the labels of the cells.

(composition-moderation)=
## Moderation across cell types

A study has a few cell types to borrow strength from, where a test of genes has thousands, so step 4 rests on few variances. propeller estimates their prior robustly by default, as speckle calls limma's `eBayes(robust = TRUE)`: with 10 cell types or more, a cell type whose transformed proportions vary much more than the others' gets smaller prior degrees of freedom of its own, and does not lower those of the others [@phipson2016]. Fewer cell types are too few for the robust estimate, which is then the ordinary one, and two cell types are not moderated at all, as in limma ([Estimating the prior](#estimating-the-prior)). With `trend=True`, the prior variance is a trend in each cell type's mean transformed proportion.

(composition-result)=
## The result

The result, a {api}`CompositionResult`, holds a table for every contrast and F-test ({api}`CompositionResult.table`), with speckle's descriptive columns: each cell type's baseline proportion over the samples used and, for a contrast between the levels of a factor, the cell type's mean proportion at each level the contrast weighs and their ratio, such as $m_\text{stim} / m_\text{ctrl}$ for stimulated against control. A contrast compares levels when its weights, summing to zero, fall on the levels of one factor of the formula ({api}`CompositionResult` gives the rule): `conditionstim` in `~ donor + condition` compares stimulated with control, and `(groupA + groupB)/2 - groupC` in `~ 0 + group` three groups, but `groupA + groupB` compares none, and neither does the slope of a covariate, so their tables have no such columns. The summary says which cell types were left out, and why, the samples table which samples were, and the proportions table gives each proportion with its transformed value.

(composition-along-dose)=
## Composition along dose

From which dose does a cell type's abundance change? After TCDD, hepatocytes fell from 69% of the liver nuclei in the controls to 14% at 30 ug/kg, while macrophages rose from 10% to 39% [@nault2023], as [Dose response per cell type](../guides/dose_response.ipynb) measures, and a gene's change in a cell type that is losing cells can be the cells' dying rather than a response ([Benchmark doses where a cell type is lost](potency.md#cell-loss-flags)). {api}`composition_dose_response` tests each cell type's abundance along a dose with the tests, gate, curves and benchmark doses that {api}`dose_response` gives genes ([Dose response](dose_response.md)).

**The values.** Each cell type's cells per other cell of its sample, half a cell added to every count: for sample $j$ with $x_{ij}$ cells of type $i$, $N_j$ cells in all and $I$ cell types,

$$v_{ij} = \log_2 \frac{x_{ij} + 1/2}{N_j - x_{ij} + (I - 1)/2},$$

the logit of [the steps](#propeller-steps) in log2 units. t- and F-statistics and p-values do not depend on the base of the logarithm, so the tests are speckle's; estimates are changes in log2 units, as for genes. The ratio has no ceiling, while a share of 68% can rise at most 1.47-fold, and a relative change of the ratio is a constant change of its logarithm, so a change of 1.25-fold is `BenchmarkResponse.absolute(np.log2(1.25))`, with the bounds that genes get ([Benchmark doses](potency.md#benchmark-doses)).

**The fit.** The model of the dose groups that {api}`dose_response` fits, by limma's linear model without weights, with moderation across the cell types robust by default, as in propeller ([above](#composition-moderation)), where dose_response's own default for scores is not robust; Benjamini-Hochberg adjusts each test over the cell types, and the gate is the spline test at 5% FDR. A design with other terms, such as `"~ sex"`, fits curves with `variance="weighted"` or `"moderated"`, which read the dose-group means adjusted for them.

**The benchmark dose of abundance.** `bmr=BenchmarkResponse.absolute(np.log2(1.25))` reads the dose at which the ratio changes 1.25-fold, a 20% fall or a 25% rise, with the direction of each beside its BMD. It is a descriptive potency: the ratio falls when the cell type loses cells and also when the other cell types expand, and every other cell type counts in its denominator, so a BMD moves when a cell type joins or leaves the data, as it does when one lineage is selected alone. For a cell type with most of the cells, the ratio moves faster than the share: a ratio that falls 20% takes a share of 50% to 44%, and one of 68% to 63%, while for a cell type of 5% the two fall almost alike. NTP caps an in vitro study's top concentration at a 20% loss of viability [@ntp2018], a cap and not a benchmark response for abundance. The exponential models of `"epa"` need every dose-group mean above 0, so they are declined for a cell type whose mean log2 ratio is at or below 0 at any dose, which includes a dominant cell type that falls below half of the cells; the curves table's `not_fitted_reason` gives the reason.

**Cell recovery.** Where the cells loaded into each sample are known, such as the cells seeded into a well or loaded onto a channel, `cells_loaded` names their column, and each cell type's cells recovered per cell loaded, $\log_2((x_{ij} + 1/2) / L_j)$, are tested instead: the viability readout of hashed drug screens, where a viability score fitted to the cells recovered per well agreed with standard viability assays [@srivatsan2020]. With the same number loaded into every sample, $L$ cancels from every test and moves only the curves' level, so the linear, polynomial 2, power and Hill curves and their BMDs do not depend on it. The exponential models fit only where every dose group recovers more cells than were loaded, and their fits change with a shift of the values, so they depend on the unit of $L$: give it in cells. The dose of a 50% loss of recovery is the BMD of `BenchmarkResponse.absolute(1.0)`, a halving; the EC50 of the table `"ec50s"` lies midway between the Hill curve's plateaus in log2 units, which is not that dose. A sample without cells is kept, a complete loss being data, at $\log_2(1/2 / L_j)$, where the BMD of a loss depends on the half cell added. Recovery falls when cells die and also when they divide less during the assay, and potencies from cell numbers at the end of an assay mix the two [@hafner2016]; growth-rate metrics need the cells at the start of the treatment and are not implemented.

```python
import numpy as np
import cytepool as cp

axis = cp.DoseAxis("dose", unit="ug/kg", metric="administered")
design = cp.Design(cube.samples, "~ 1")
# A 1.25-fold change of each ratio: a 20% fall or a 25% rise.
change = cp.BenchmarkResponse.absolute(np.log2(1.25))
composition = cp.composition_dose_response(
    cube, design, dose=axis, models="epa", bmr=change, averaging="akaike", rng=1
)
# cell_type, bmr, model, direction, bmd, bmdl, bmdu and more columns.
composition.table(name="benchmark_doses")
```

The result is a {api}`DoseResponseResult` of one group, `"composition"` (`"recovery"` with `cells_loaded`), whose tables have a row per cell type, named in `cell_type`, with the columns of scores: `estimate`, the change from the vehicle in log2 units, and `average`, the mean value; its `provenance["scores"]` and its printout name the cell types left out and why. Read `direction` beside each BMD, and pass cell types as `genes` to `curve()` and {api}`plot_dose_response`. [Dose response per cell type](../guides/dose_response.ipynb) reads the composition of mouse livers along TCDD doses.

**How often noise passes.** When no cell type changes, any call is false, so the FDR is the share of series with a call, the rate Benjamini-Hochberg holds at 5%. On simulated series of the vehicle and five doses with the 6 cell types of the [validation](../validation.md#validation-composition-dose-response), none changing, the default gate called one or more in 14.6%, 10.7% and 6.4% of series at 2, 3 and 4 replicates, and 68%, 55% and 39% of its calls fell on the rarest cell type, of 2 expected cells per sample; with that cell type left out of the same draws, the gate still called one of the other five in 11.6%, 8.9% and 7.3% of series. This is propeller's moderation, which CytePool matches: it shrinks each cell type's variance towards a common one, which with a handful of cell types it often takes as the same for all, so the cell types that vary most, above all one of a few cells per sample, are called too often.

**How often bounds hold.** A 20% change of a ratio is a change of 0.32 in log2 units, small beside the spread between replicates of many cell types: on the TCDD livers, the SD between mice of a cell type's log2 ratio within a dose group was 0.12 for the central hepatocytes, 0.24 for the portal ones and 0.81 for the macrophages at the doses up to 0.3 ug/kg ([Dose response per cell type](../guides/dose_response.ipynb)). On simulated series where the dominant cell type's ratio falls along a Hill curve in dose, the best model's BMDL of a 20% fall held the true BMD in 83% to 87% of series at 2 to 4 replicates when replicates varied as little as the hepatocytes, against the 95% it claims, in 22% to 69% when they varied three times as much, and in 25% to 77% when the spread grew 5-fold along dose to about that size, so a growing spread costs about as much as a constant one of its size. The loss comes from the choice of model: at the large spread AICc chose the straight line in 73%, 34% and 20% of series, and the line's BMDL, which lies above a fall that comes early and levels off, never held the truth. Averaged curves (`averaging="akaike"`) held it in 79% to 86% and 47% to 77% at the two constant spreads ([Curves averaged over models](potency.md#averaged-curves)). Read a composition BMD as an order of magnitude, with averaged curves for its bounds.

(composition-defaults)=
## Defaults and choices

- **The denominator.** Proportions are taken over the cell types of the data, so a change in one cell type moves the shares of all the others. To test the composition within one lineage, such as the T cell subtypes, select its cell types first ({api}`Cube.select`); then a shift in another lineage does not move them.
- **The transform.** The logit, speckle's default, or the arcsine square root (`transform="asin"`).
- **Robust moderation.** On by default, as in speckle; it changes the prior only with 10 cell types or more ([above](#composition-moderation)), and `robust=False` turns it off.
- **The design.** Pair the samples of a donor when each donor gives one in every condition, as in `~ donor + condition`. speckle's test of two groups is `~ 0 + group` with the contrast of the first level against the second, its test of more groups `f_tests="group"`, and its tests with a covariate those of `~ 0 + group + age`.
- **Samples and cell types without cells.** A sample without cells has no proportions, and a cell type that has no cells in the samples used was not observed; both are left out.

(composition-limits)=
## Limits and differences

- **Fixed effects only.** A design with random effects is refused, and there is no `duplicateCorrelation`: a donor sampled in every condition enters the formula as a fixed effect. Precision-weighted mixed models of composition (crumblr; @hoffman2026b) and Bayesian count models, such as scCODA [@buttner2021] and sccomp [@mangiola2023], are not implemented ([Not implemented yet](choosing_a_method.md#not-implemented-yet)).
- **Cell numbers.** propeller reads whole numbers of cells; it does not take proportions with assumed totals, which speckle's `convertDataToList` accepts.
- **F-tests of all the levels.** An F-test compares all the levels of its factor; to compare some of them, test their contrasts. The t-tests of contrasts take limma's degrees of freedom, which cannot exceed the total residual degrees of freedom of the cell types, and the F-tests leave theirs uncapped, as limma does ([Moderated F-statistics](empirical_bayes.md#moderated-f-statistics)).
- **Unused levels.** Given cell labels as a factor with a level that no cell has, speckle keeps that cell type and tests it, where CytePool leaves it out; with the logit transform, the half cell added to it shifts the transformed proportions of all the other cell types. A level of the sample labels without cells is kept too: with the logit transform each cell type of that sample gets the proportion one over the number of cell types, a value that enters the fit as data, and with the arcsine transform limma leaves the sample out, as CytePool does with either.
- **Descriptive columns from the design's coding.** speckle regresses the proportions on the columns of the design that a contrast weighs and reports the coefficients as mean proportions. They are means only where those columns indicate groups of samples: for `(Intercept) + groupB` in `~ group + age` they are the mean of the samples outside B and a difference of means, and for `groupA + groupB`, which compares nothing, the ratio is a product of two means. CytePool reads the levels that a contrast compares from the design's coding ([The result](#composition-result)), so that any parametrization of one comparison gives one table, and it tests the contrasts of a single column that speckle refuses, such as the slope of a covariate.
- **Spread along dose.** The curves of {api}`composition_dose_response` assume one variance along dose, while the spread between replicates changes: on the TCDD livers it grew for the falling hepatocytes and shrank for the rising macrophages, and [above](#composition-along-dose) gives what a growing spread costs the bounds.
- **Few cell types.** With a handful of cell types and 2 to 4 replicates per dose, the gate's FDR when nothing changes exceeds the 5% it targets, most of all through cell types of a few cells per sample ([above](#composition-along-dose)); read their calls with care. Leaving such a cell type out, with {api}`Cube.select`, lowered the rate at 2 and 3 replicates but not to 5%, and it changes the other cell types' values.
- **Cells loaded per sample.** `cells_loaded` holds one number per sample, the cells loaded into it in all, so recovery compares each cell type with the sample's whole load; a co-culture loaded in known numbers per cell type is tested one cell type at a time, as its own cube.
- **Fixed effects along dose.** {api}`composition_dose_response` refuses random effects as {api}`propeller` does; crumblr fits composition with random effects [@hoffman2026b].
- **Data that the design fits exactly.** When the samples of each condition are copies of one another, say, no variance can be estimated, and CytePool raises an error where speckle returns statistics of the rounding errors, or NaN.

(composition-checks)=
## Checks and further reading

{api}`propeller` is compared with the three functions of speckle 1.6.0 (`propeller`, `propeller.ttest`, `propeller.anova`) and limma 3.62.1, run as a separate program on the same cell numbers: exact (1e-10), and close (1e-6) for the robust prior of 10 cell types or more, which limma solves only to a tolerance ([Validation](#validation-composition-tests)). {api}`composition_dose_response`'s values are compared with speckle's logit, its tests with limma's on speckle's values, and its benchmark doses with pybmds's and drc's on the same values ([Validation](#validation-composition-dose-response)).

Further reading:

- @phipson2022 introduced propeller, which tests transformed cell-type proportions with linear models and empirical Bayes moderation across replicates.
- @buttner2021 introduced scCODA, a Bayesian model of compositional single-cell data.
- @mangiola2023 introduced sccomp, which models composition and its variability together, and found that the variability of proportions depends on their mean in every technology examined.
- @hoffman2026b introduced crumblr, precision-weighted mixed models of cell-type composition that test several levels of the cell lineage at once.
- @dann2022 introduced Milo, which tests differential abundance in neighbourhoods of a k-nearest neighbour graph instead of clusters.
- @yi2024 benchmarked six differential abundance methods for condition-specific cell states, and gave recommendations by dataset.
- @stephenson2021 profiled over 780,000 blood cells of 130 COVID-19 patients and related the expansion of cell populations to disease severity.

[Dose response](dose_response.md) asks how each cell type responds to a dose, beginning with the design of a dose series.
