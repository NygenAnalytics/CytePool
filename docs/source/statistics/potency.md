---
description: Benchmark doses of chosen or averaged curves with profile or bootstrap bounds, the checks of guidance, NTP's and ETAP's workflows; EC50s; target doses; gene-set BMDs and points of departure.
---

# Potency and points of departure

[Dose response](dose_response.md) fitted curves of named models to each gene's dose groups. A curve says what shape a response takes; a toxicologist also asks at which dose the response reaches a size that matters, and reads that dose as a benchmark dose (BMD): the dose at which the curve's change from its level at dose 0 reaches a stated benchmark response (BMR), with a lower bound (BMDL) and an upper bound (BMDU) [@crump1984; @usepa2012]. {api}`dose_response` with `bmr` computes BMDs for every gene with a curve in each cell type, and {api}`benchmark_doses` for curves fitted outside a cube; [Dose response per cell type](../guides/dose_response.ipynb) runs both on the livers of mice dosed with TCDD [@nault2023]. The lowest dose that a test calls against the vehicle answers a neighbouring question, at an error rate and without a curve ([Choosing a method](choosing_a_method.md#from-which-dose)). A pharmacologist reads the same curve as its potency, steepness and efficacy: the EC50, the dose of half the curve's full change, with its interval, the Hill slope and the plateaus ([EC50s, Hill slopes and plateaus](#ec50s)); a BMD is the dose of a stated change. {api}`compare_potency` compares a gene's EC50 between two cell types of the same animals ([Potency compared between cell types](#potency-between-cell-types)). Curves averaged over the set's models carry the doubt about the model's choice into the BMD and its bootstrap bounds ([Curves averaged over models](#averaged-curves)), and a target dose is the dose of a stated change in its direction, as clinical dose finding reads it ([Target doses](#target-doses)). {api}`points_of_departure` reads one potency per cell type from the BMDs of its genes, a transcriptomic point of departure, under the documents' gene-set rules and rules on the distribution of the BMDs ([Points of departure](#points-of-departure)).

(benchmark-doses)=
## Benchmark doses

The BMD of a curve f is the lowest dose x above 0 at which |f(x) - f(0)| = R, R the BMR's size. Regulatory guidance states R in two ways for genes, and {api}`BenchmarkResponse` holds either:

| BMR | R | Guidance |
| --- | --- | --- |
| `BenchmarkResponse.sd(multiple)` | the multiple times the SD of a vehicle replicate | 1 SD: the default of EPA's Benchmark Dose Software (BMDS) and of the National Toxicology Program (NTP 2018) [@ntp2018]; 1.349 SD: EPA's Transcriptomic Assessment Products (ETAP) [@usepa2024], after @thomas2007, because a gene's adverse direction is unknown |
| `BenchmarkResponse.absolute(change)` | the change, in the values' units | on log2 values, `absolute(np.log2(1.5))` is a 1.5-fold change and `absolute(np.log2(1.1))` a 1.1-fold change, up or down |

On the series of [Dose response](dose_response.md#dose-response-tests):

```python
import numpy as np

import cytepool as cp

cube, truth = cp.simulate_dose_series(
    [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30],
    replicates=3,
    cell_types=["hepatocyte", "stellate", "cholangiocyte"],
    cells=[300, 60, 6],
    composition={"stellate": [1, 1, 1, 1, 1, 1, 1, 1, 0.1]},
    rng=7,
)
axis = cp.DoseAxis("dose", unit="ug/kg", metric="administered")
bmr = [cp.BenchmarkResponse.sd(1.349), cp.BenchmarkResponse.absolute(np.log2(1.5))]
result = cp.dose_response(
    cube,
    cp.Design(cube.samples, "~ 1"),
    dose=axis,
    models="epa",
    bmr=bmr,
    flags="etap_2024",
)
bmds = result.table("hepatocyte", "benchmark_doses")
```

The printout gains a line per cell type of where the BMDs of each BMR lie, such as `BMDs at 1.349 SD: 149 within the doses, 4 below the lowest dose, 2 below a hundredth of the lowest dose, 598 above the top dose, 64 not reached` for the hepatocytes' 817 genes. Most genes do not respond, and the slight slopes of their best curves reach the BMR only beyond the top dose, or never; read the BMDs of the genes that pass the gate, whose call `passes_gate` gives beside each BMD.

The SD of an SD-based BMR is that of the curve's likelihood, as BMDS estimates it with the curve: under constant variance the curve's maximum-likelihood SD, sqrt((S_w + Q) / n), with S_w the within-group sum of squares, Q the curve's weighted sum of squares about the dose-group means and n the samples. Where the curves weigh the dose-group means of a moderated fit, the likelihood holds the fit's variance s², on df degrees of freedom, with the curve, so the SD is its maximum-likelihood value sqrt((df s² + Q) / (df + K)) at K dose groups, scaled to one vehicle replicate by sqrt(n_0 C_00), with C_00 the unscaled variance of the vehicle's mean over its n_0 samples. `bmr_change` gives each row's R in the values' units, so that an SD-based BMR can be read as a change.

Whatever BMRs are given, the 1 SD BMD and its bounds are added last unless given, since @usepa2012 asks that they "always be presented for comparison purposes".

A curve that rises and then falls, a Gauss-probit bell, can reach the BMR twice, and the BMD is the first crossing, as in DRomics [@delignettemuller2023]: before the turn, or beyond it in the other direction when the curve falls back past its level at dose 0 by R. The search runs from a hundredth of the lowest positive dose, DRomics' `minBMD`, to 50 times the top dose for one model per gene and to the top dose for an averaged curve ([Curves averaged over models](#averaged-curves)), and `bmd_status` says where the BMD lies:

| `bmd_status` | `bmd` |
| --- | --- |
| `"within the doses"` | from the lowest positive dose to the top dose |
| `"below the lowest dose"` | from a hundredth of the lowest positive dose up to it |
| `"below a hundredth of the lowest dose"` | a crossing below the search, given as a hundredth of the lowest positive dose, as DRomics gives it |
| `"above the top dose"` | up to 50 times the top dose, as BMDS reports BMDs beyond the doses; for one model per gene |
| `"not reached"` | NaN: the curve never reaches the BMR up to 50 times the top dose, or an averaged curve by the top dose |
| `"no curve"` | NaN: no model to read, none fitted to the gene or none with a finite AICc |
| `"BMR undefined"` | NaN: an SD of 0, values without spread about the curve, or no vehicle group to scale the fit's SD to |

(benchmark-dose-bounds)=
## Bounds by profile likelihood

The BMDL and BMDU are the lowest and highest doses b whose profile log-likelihood lies within half of 2.7055, the chi-square(1) quantile at 0.90, of the curve's maximum: twice the drop, the deviance, lies within 2.7055. The profile log-likelihood at b is the largest log-likelihood of a curve of the same model whose change at b is R, in the direction of the change at the BMD, as BMDS and @usepa2012 (Sec. 2.3.8) define the BMDL. Each bound is one-sided 95%, given the gene's chosen model, and BMDL to BMDU is a two-sided 90% interval, as BMDS and the European Food Safety Authority (EFSA) [@efsa2022] state it. On a developmental toxicity data set, profile-likelihood bounds were similar to bootstrap bounds at a fraction of the cost, while delta-method bounds were usually narrower and appeared unreliable for nonlinear models [@moerbeek2004].

- **The SD inside the profile.** For an SD-based BMR, R moves with the SD, so the profile maximises over the SD too, as BMDS does. A bound that held the SD at its estimate would ignore its error: on straight lines of 9 dose groups x 3, BMDLs at 1.349 times the vehicle replicates' sample SD, held fixed, covered the true BMD in 65% and 78% of datasets at true BMDs of 1 and 10, against 97% with the SD inside the profile. The BMDU covers less, in 89.5% and 91.4% of the same datasets, against 94.7% and 94.1% at a change of 0.4, since the maximum-likelihood SD, with n in its denominator, is biased low, and the BMR's size with it; BMDL to BMDU covered 86.8% and 88.4%, and 88.7% and 88.3% at a change of 0.4, below the nominal 90% ([Validation](../validation.md#validation-dose-response-calibration)).
- **Weighted means.** Where the curves weigh the means of a moderated fit with variance s² on df degrees of freedom, an absolute BMR's deviance is the increase of the weighted sum of squares over s², against F(1, df) at 0.90: for a straight line this is Fieller's bound, exact at any df [@fieller1954]. An SD-based BMR's likelihood adds the scaled chi-square likelihood of s², so that its deviance reads chi-square(1); with infinite df both are the chi-square threshold.
- **The whole region.** The bounds are the ends of the region of doses within the threshold, which can have two pieces: in simulated Hill curves with a weak response, a step just above dose 0 fitted almost as well as the curve, and the region below the BMD reached doses thousands of times lower than the piece around the BMD. A BMDL of 0 says that the region reaches a hundredth of the lowest dose, where the search stops, and a BMDU of infinity that it reaches 50 times the top dose. For a BMD within the doses, the BMDL is at most the top dose, so a BMDU of infinity fails NTP's BMDU/BMDL < 40 and raises EFSA's BMDU/BMDL > 50 indicator whatever the bound's value beyond the search; for a BMD above the top dose, these verdicts can depend on where the search ends. Under NTP's and ETAP's choices of model, the bounds end at the piece that holds the BMD, as BMDS 2's do in BMDExpress ([NTP's and ETAP's rule sets](#rule-sets)).
- **A fit that is not the maximum.** The bounds are measured from the fit. Where the profile finds a curve of larger likelihood than the fit's, at a BMD or at any dose of the search, as a fit that did not converge can leave, the gene gets no bounds at any BMR, and the printout counts its BMDs. Values without spread about the curve, such as an exact line, give an absolute BMR's BMD without bounds.
- **How the profile is found.** At each of 8 doses per decade over the search's range, the curve's linear parameters and the SD are solved in closed form at each point of the curve's grid of nonlinear parameters, and the nonlinear parameters are refined, by a quasi-Newton method with the profile's exact gradient, from the grid's lowest minima and from the optima at the neighbouring dose, outward from the BMD, where the fit itself is the optimum. A parameter that reaches its bound is held there while the gradient points outward. Brent's method finds each bound between two doses of the scan. The search is deterministic and does not depend on the threads.

(benchmark-dose-table)=
## Read the table

`table(group, "benchmark_doses")` of {api}`DoseResponseResult`, and {api}`BenchmarkDoses.table` of {api}`DoseResponseResult.benchmark_doses` or {api}`benchmark_doses`, have one row per BMR and gene:

| Column | What it holds |
| --- | --- |
| `feature_id`, `symbol` | The gene, and its symbol when the cube has one |
| `passes_gate` | The gate's call of the gene, in `table(group, "benchmark_doses")` of a cell type where the gate ran ([Which genes count as responding](dose_response.md#dose-response-gate)) |
| `bmr` | The BMR's label, such as `1.349 SD` or `change of 0.584963` |
| `model` | The gene's model of lowest AICc, the model named with `model=`, or `average` for its curve averaged over the models ([Curves averaged over models](#averaged-curves)) |
| `direction` | `up` or `down`, the change at the BMD |
| `bmr_change` | The BMR's size R in the values' units |
| `bmd`, `bmdl`, `bmdu` | The BMD and its bounds |
| `bmd_status` | Where the BMD lies against the doses |
| `flags_<set>` | The checks of each set asked for that the row fails |

Read the BMD with its bounds: a wide interval says that the doses do not pin the BMD down, and NTP leaves out a gene whose BMDU/BMDL is 40 or more; a BMDL of 0 or a BMDU of infinity marks a bound beyond the search. Compare genes on rows of the same BMR. {api}`BenchmarkDoses` keeps the numbers as arrays of one row per BMR, with the statistics that the checks read and the genes' ids, so `result.benchmark_doses("hepatocyte").table(flags="ntp_2018")` gives NTP's checks without computing the bounds again. The result's `settings` record each BMR given as {api}`BenchmarkResponse.to_dict` writes it, and `BenchmarkResponse(**record)` rebuilds it.

(benchmark-dose-flags)=
## Flag sets

`flags` adds, for each named set, the checks of that guidance that a row fails, joined by "; ". The checks read the BMD, its bounds, the fit p-value, the scaled residual of the dose group nearest the BMD (the lower dose on a tie), and, under constant variance, the vehicle's scaled residual, the curve's SD over the vehicle replicates' sample SD and BMDS's test of one variance against a variance per dose group (test 2). The fit p-value is BMDS's test 4, the likelihood ratio test of the curve against a mean per dose group, (df + K) log(1 + (K - p) F / df) on a chi-square of K - p degrees of freedom, with F the curves' F-test of lack of fit ([Curves of named models](dose_response.md#dose-response-model-curves)): the fit p-value that BMDS, BMDExpress, NTP and ETAP read. Every parameter counts in p, as in the curves' AIC; BMDS's default leaves out those at a bound, such as a power curve's exponent at 1, which raises its fit p-value for such fits. A row that lacks what a check reads, such as the bounds of a cell type that supports only description, does not get that check.

| Set | Checks | What the guidance does with a failed check |
| --- | --- | --- |
| `"bmds_2026"` | Unusable: BMD or BMDL not computed (a BMDL of 0 counts). Questionable: fit p-value < 0.1; \|scaled residual near the BMD\| > 2; lowest dose / BMD or lowest dose / BMDL > 10; BMD / BMDL > 20; constant variance test p-value < 0.05. Warning: BMD or BMDL / highest dose > 1; lowest dose / BMD or BMDL > 3; BMD / BMDL > 3; curve's vehicle SD / observed vehicle SD > 1.5; \|scaled residual at the vehicle\| > 2 | BMDS recommends a model from those without questionable or unusable failures [@usepa2026b] |
| `"ntp_2018"` | BMD, BMDL or BMDU not computed, or beyond the search (a BMDL of 0 or a BMDU of infinity counts); BMD not below the highest dose; fit p-value <= 0.1; BMDU / BMDL >= 40; BMD more than 10-fold below the lowest dose (NTP keeps the gene) | A gene enters the gene-set analysis only without failures, except the last, which NTP reports and keeps [@ntp2018] |
| `"etap_2024"` | BMD or BMDL not computed; BMD not below the highest dose; fit p-value <= 0.1; BMD / BMDL >= 20 | A gene enters the transcriptomic point of departure only without failures [@usepa2024] |
| `"efsa_2022"` | BMD / BMDL > 20; BMDU / BMDL > 50; BMD more than 10 times below the lowest dose | Indicators for expert consideration, not exclusions [@efsa2022] |

In the hepatocytes of the example, 51 of the 88 genes that pass the gate pass ETAP's checks at 1.349 SD; 35 of the others fail its check of the fit p-value.

(rule-sets)=
## NTP's and ETAP's rule sets

A reviewer checks a transcriptomic point of departure against the workflow of an accepted document, and NTP 2018 and ETAP (US EPA 2024) both run BMDExpress 2 [@ntp2018; @usepa2024; @phillips2019], whose settings they leave partly to each platform or unstated. `rules="ntp_2018"` or `rules="etap_2024"` runs one document's workflow in every cell type that supports tests, as BMDExpress 2.30.520 runs it, on the counts of the cell type's samples:

```python
etap = cp.dose_response(
    cube, cp.Design(cube.samples, "~ 1"), dose=axis, rules="etap_2024", rng=1
)
settings = etap.rules("hepatocyte")
genes = etap.table("hepatocyte", "rule_set")
```

In the hepatocytes of the example, 59 of the 873 genes with a mean count of at least 5 pass the ANOVA pre-modelling test, so the cell type is analysed; 108 pass Williams' trend test and the fold change, and 59 of them pass ETAP's acceptance. The series has 3 animals per dose group where ETAP asks for 4, and its lowest step is half a log10 where ETAP asks for a full one, which the `outcome` of `rules("hepatocyte")` reports as deviations. The moderated tests and the gate run beside the rule set, unchanged.

| Setting | ETAP (US EPA 2024) | NTP 2018 | BMDExpress 2.30.520 |
| --- | --- | --- | --- |
| data set | one chemical, sex and tissue: the samples of one call in one cell type (Sec. 3.4.5.3) | one chemical: the samples of one call in one cell type (p. 5) | expressionDataConfigs: one file per data set |
| design minimums | 8 doses and a vehicle, spaced by half a log10 with the lowest step a full log10; 4 animals per dose group; a dose level with fewer than 2 passing samples is left out, and a cell type with fewer than 3 passing vehicle samples is not modelled (Sec. 3.4.1.3, 3.4.2 and 3.4.5.2) | none stated (pp. 10 to 11) |  |
| values | genes with a mean count of at least 5, counts per million over them, log2(CPM + 1) (Sec. 3.4.5.2) | as ETAP (p. 9: log2 values after normalization; Gwinn et al. 2020: log2(CPM + 1); ETAP's count filter) | logTransformation: BASE2 |
| ANOVA pre-modelling test | one-way ANOVA of the dose groups; the cell type is analysed when a gene's Benjamini-Hochberg adjusted p-value is below 0.05, and is inactive otherwise (Sec. 3.4.5.3) | one-way ANOVA of the dose groups; the cell type is analysed when a gene's Benjamini-Hochberg adjusted p-value is below 0.05 (p. 5) | anova prefilter: pValueCutoff 0.05, useMultipleTestingCorrection true |
| Williams' trend test | rising or falling, whichever statistic is larger, on 10,000 permutations; p < 0.05, not adjusted (Sec. 3.4.5.3; permutations not stated, Gwinn et al. 2020's) | as ETAP (pp. 5 to 6: thresholds set per platform; Gwinn et al. 2020, the S1500+ platform) | williams prefilter: numberOfPermutations 10000, pValueCutoff 0.05, useMultipleTestingCorrection false |
| fold change | at least 1.5-fold from the vehicle's mean at one dose or more, either way (Sec. 3.4.5.3) | as ETAP (pp. 5 to 6: set per platform; Gwinn et al. 2020: more than 1.5-fold, where ETAP's 1.5x or greater keeps 1.5 itself) | williams prefilter: useFoldChange true, foldChange 1.5 |
| models | linear, polynomial 2 (unrestricted), power, Hill and exponential 2 to 5, with the bounds of BMDS 2's programs (Sec. 3.4.5.3) | as ETAP (p. 6) | modelConfigs: poly 1, poly 2, power, hill, exp 2 to 5 |
| variance | constant (Sec. 3.4.5.3) | as ETAP (p. 7) | constantVariance true |
| power exponent | at least 1, at most 18 (Sec. 3.4.5.3) | at least 1, at most 18; NTP's equation allows exponents above 0 (p. 7; BMDExpress's default) | restrictPower true |
| benchmark response | 1.349 SD, the SD of the fitted curve as BMDExpress estimates it; the BMD at 1.349 times the vehicle replicates' SD, ETAP's wording, prints beside it (Sec. 3.4.5.3; Thomas et al. 2007) | 1 SD, the SD of the fitted curve under constant variance (p. 7) | ETAP: bmrFactor 1.349; NTP: bmrFactor 1 |
| bounds | one-sided 95% profile-likelihood bounds of the BMD, the ends of the piece of the likelihood's region that holds it (BMDS 2's programs in BMDExpress 2.30.520, observed) | as ETAP (BMDS 2's programs in BMDExpress 2.30.520, observed) | confidenceLevel 0.95 |
| model choice | the lowest AIC, counting the parameters not at a bound, among the models with a BMD, BMDL and BMDU, after leaving out a Hill fit whose k is below a third of the lowest dose (Sec. 3.4.5.3) | the lowest AIC, counting the parameters not at a bound, among the models with a BMD, BMDL and BMDU (p. 8) | ETAP: bestPolyTest 2; flagHillWithKParameter true, kParameterValue 3, bestModelSelectionWithFlaggedHill 2; NTP: bestPolyTest 2; flagHillWithKParameter false |
| fit test | BMDS's test 4: the likelihood ratio of the curve against a mean for each dose group (Sec. 3.4.5.3) | as ETAP (p. 9) | fitPValue |
| acceptance | BMD below the highest dose, fit p-value above 0.1 and BMD / BMDL below 20 (Sec. 3.4.5.3) | BMD, BMDL and BMDU computed, BMD below the highest dose, fit p-value above 0.1 and BMDU / BMDL below 40; a BMD more than 10-fold below the lowest dose is flagged and kept (pp. 8 to 9) | ETAP: categoryAnalysisConfigs: removeBMDGreaterHighDose true, bmdPValueCutoff 0.1, bmdBMDLRatioMin 20; NTP: categoryAnalysisConfigs: removeBMDGreaterHighDose true, bmdPValueCutoff 0.1, bmduBMDLRatioMin 40 |
| one gene per feature | applied by points_of_departure: each feature takes one gene id from the id column, and the BMD, BMDL and BMDU of a gene's accepted features are averaged (Sec. 3.4.5.4) | as ETAP (p. 9; averaging, BMDExpress 2) | categoryAnalysisConfigs: removePromiscuousProbes true; a gene's probes averaged |
| gene-set roll-up | applied by points_of_departure: GO biological process classes of at least 3 accepted genes, each with the median BMD and BMDL of its genes (Sec. 3.4.5.4) | applied by points_of_departure: gene sets of at least 3 accepted genes and at least 5% of their annotated genes are active, each with the median BMD, BMDL and BMDU of its genes (p. 9) | category analysis: median BMD, BMDL and BMDU per category |
| point of departure | applied by points_of_departure: the median BMDL of the class of lowest median BMD, ties broken by the lowest median BMDL, then the most genes, then the highest coverage; no value when that median BMD lies more than 3-fold below the lowest dose (Sec. 3.4.5.5) | applied by points_of_departure: the median BMD of the active set of lowest median BMD; below a tenth of the lowest dose it is reported as below that tenth, without BMDL or BMDU (pp. 3, 9 and 11) |  |

`rules()` gives these settings with their sources, and for a cell type what each step found there. NTP 2018 leaves the prefilter's thresholds to each platform, and the NTP rule set takes those of NTP's study of the S1500+ platform [@gwinn2020], which match ETAP's: a p-value of [Williams' trend test](dose_response.md#williams-trend-test) below 0.05 on 10,000 permutations, and a 1.5-fold change. Where neither states a setting, it takes ETAP's, since ETAP states that its steps are consistent with NTP 2018. ETAP states no number of permutations; at 10,000, a p-value near 0.05 has a Monte Carlo SD of about 0.003.

- **The SD of the BMR.** ETAP sets the BMR to "1.349 * standard deviation of replicate vehicle control samples" [@usepa2024], and BMDExpress, which ETAP runs, takes the SD of the fitted curve: on a straight line, its BMD is 1.349 sqrt(RSS / n) / |b1| to every digit it prints. The rule set follows BMDExpress, so that its BMDs are those of ETAP's software, and `bmd_vehicle_sd` gives the BMD at ETAP's wording beside each, without bounds. Among the hepatocytes' accepted genes, the vehicle's reading gave a median of 0.96 times the BMD, with quartiles of 0.51 and 1.06.
- **The model choice.** BMDExpress's AIC counts the parameters that are not at a bound of BMDS 2's programs, so a power curve at n = 1 ties a straight line, and it takes the lowest AIC among the models whose BMD, BMDL and BMDU are numbers, computing the bounds of each model it passes over. ETAP leaves out a Hill fit whose k is below a third of the lowest dose. `model_choice` says why each gene's model was chosen.
- **The bounds.** BMDS 2 bounds a BMD by the piece of the profile's region that holds it, where CytePool's bounds otherwise reach the region's far ends ([Bounds by profile likelihood](#benchmark-dose-bounds)); under the documents' choices the bounds follow BMDS 2, so that NTP's BMDU/BMDL and ETAP's BMD/BMDL read what BMDExpress reads. On the rat livers of the validation, where both programs chose one model, the documents' acceptance of CytePool's own BMDs kept the genes that BMDExpress keeps for 211 of 213 under NTP and all 207 under ETAP ([Validation](../validation.md#validation-toxicology-rule-sets)).
- **The fit test.** BMDS's test 4, the likelihood ratio of the curve against a mean for each dose group on K minus the counted parameters, is BMDExpress's fit p-value; under BMDS's recommended model, test 4 counts the parameters that pybmds does not flag as bounded. On CytePool's own curves, the flag sets read test 4 with every mean parameter counted.
- **The curves.** The set `"bmdexpress"` holds the eight models of `"epa"` as BMDS 2's programs fit them in BMDExpress: the polynomial of degree 2 has no restriction on the signs of b1 and b2, so it can rise and then fall, and Hill's k and the rates of exponential 4 and 5 are bounded only from below.

The table `"rule_set"` has one row per gene the rule set kept, with the steps' statistics, the gene's model, its BMD and bounds at the document's BMR, the document's checks that the BMD fails and whether it is `accepted`; {api}`DoseResponseResult` lists the columns. The tables `"curves"` and `"benchmark_doses"` hold the rule set's curves of the genes that pass its prefilter. With `model=`, {api}`plot_dose_response` draws those curves over the means of the rule set's log2(CPM + 1) values, where the spline's figure draws the analysis's values. For curves fitted outside a cube with `models="bmdexpress"`, {api}`benchmark_doses` with `model="ntp_2018"` or `"etap_2024"` makes the document's choice, and {api}`BenchmarkDoses.accepted` gives its acceptance. A cell type where no gene passes the ANOVA pre-modelling test is inactive, as both documents state, and its table keeps the ANOVA columns alone. ETAP's minimums leave out a dose level of fewer than 2 passing samples and do not model a cell type of fewer than 3 passing vehicle samples. A cell type left with fewer than 3 dose groups is not modelled either, since the smallest model, a line, needs a spare group; one with a sample that has no counts in the genes the rule set keeps is not analysed, and its status names the sample, which ETAP's checks of sample quality would have removed. The summary's counts of each step are NaN where the step did not run.

The rule sets read each cell type's counts, as BMDExpress reads a platform's, so they leave out the analysis's TMM factors, sample weights and moderated variances, and they analyse one data set, such as the samples of one sex: a design of other terms is refused. Where many genes rise with dose, they take a larger share of each profile's counts, so the counts per million of the others fall along the doses, a trend that Williams' trend test reads and the gate's TMM factors remove. Steps the documents name that CytePool does not apply are listed by `rules()` with the reason: the samples' sequencing quality and outliers, which belong to pooling; ETAP's flag of a gene whose probes conflict, which changes no value, and its GO level of a tie, which a collection of gene sets lacks; NTP's calibration of the prefilter on vehicle controls of each platform, which pseudobulk profiles lack; and models without a spare dose group, which CytePool does not fit [@ringblom2014].

(bmds-recommended-model)=
## BMDS's recommended model

`selection="bmds_2026"`, with `models="epa"` and a `bmr`, chooses each gene's model as BMDS recommends it, by the rule that pybmds 25.2 runs [@usepa2026b], outside both rule sets. Each of the six continuous models BMDS fits, linear, polynomial 2, power, Hill and exponential 3 and 5, is binned by the `"bmds_2026"` checks at the first BMR, with test 4 as the fit test; among the models with no questionable or unusable failure, BMDS takes the lowest AIC when their BMDLs lie within 3-fold of each other, and the lowest BMDL otherwise. A gene without such a model gets `"no model chosen"`, and `model_choice` gives the reason:

```python
bmds = cp.dose_response(
    cube,
    cp.Design(cube.samples, "~ 1"),
    dose=axis,
    models="epa",
    bmr=cp.BenchmarkResponse.sd(1),
    selection="bmds_2026",
    groups="hepatocyte",
)
recommended = bmds.table("hepatocyte", "benchmark_doses")
```

In the hepatocytes of the example, 63 of the 88 genes that pass the gate have no viable model at 1 SD; in 39 of them BMDS's test of one variance against a variance per dose group fails, a questionable failure of every model under the constant variance that BMDS's choice reads here.

(benchmark-doses-across-cell-types)=
## Benchmark doses across cell types

An SD-based BMR is a different change in each cell type: the SD of a pseudobulk profile shrinks as its cells add up, so 1.349 SD is a smaller change in a cell type of many cells per profile than in one of few, and its BMDs are lower for the same curve. In the example, 1.349 SD is a median change of 0.49 log2 units in the hepatocytes, with 300 cells per profile, and of 0.59 in the stellate cells, with 60. Compare cell types on an absolute BMR, and read `bmr_change` to see what an SD-based BMR amounts to in each. An absolute BMR compares like with like where counts suffice: log-CPM values compress the observed changes of genes with few counts, so that at 100 cells per profile a median of 0.40 of a true change was seen below 1 expected count per profile and 0.95 from 2 to 5 ([Validation](../validation.md#validation-simulate-dose-series)), more so in a cell type of few cells per profile. Compare the absolute BMDs of genes with enough counts in both cell types. To test whether a gene responds at a lower dose in one cell type than in another, with the covariance of cell types of the same animals, compare their EC50s ([Potency compared between cell types](#potency-between-cell-types)).

(averaged-curves)=
## Curves averaged over models

Does a gene's benchmark dose hold when the data cannot tell its best model from the next? The bounds of one model per gene take the model that AICc chose as given, and miss the doubt about the choice [@buckland1997]: AIC picks the sigmoid Emax model for quiet genes and simpler models for noisy ones, usually with no real advantage over the runner-up [@duda2022], and in simulations of four dose groups the BMDLs of chosen models failed to protect in up to 80% of some scenarios [@ringblom2014]. EFSA and WHO recommend averaging over models, EFSA by Bayesian weights [@efsa2022; @who2020]. With `averaging="akaike"`, {api}`dose_response` averages each gene's curves over the set's models fitted to it, by their Akaike weights, the `akaike_weight` column of the curves table [@burnham2002]:

f̄(x) = Σ_m w_m f_m(x), with w_m = exp(-Δ_m / 2) / Σ_j exp(-Δ_j / 2),

where Δ_m is model m's AICc minus the gene's lowest. The BMD is the first crossing of the BMR on the averaged curve, either way, as a single curve's is: the averaged curve, rather than an average of the models' BMDs, the indirect averaging of @aerts2020, so that the BMD, the figure and the target doses read one curve. On the series of [Benchmark doses](#benchmark-doses):

```python
averaged = cp.dose_response(
    cube,
    cp.Design(cube.samples, "~ 1"),
    dose=axis,
    groups="hepatocyte",
    models="epa",
    bmr=cp.BenchmarkResponse.absolute(np.log2(1.5)),
    averaging="akaike",
    n_resamples=200,
    rng=1,
)
doses = averaged.benchmark_doses("hepatocyte")
```

The printout's line of the hepatocytes reads `BMDs at a change of 0.584963: 127 within the doses, 1 below the lowest dose, 689 not reached` and ends `bootstrap bounds for 88 genes that pass the gate`. Most genes do not respond, and their averaged curves do not reach a 1.5-fold change within the doses, where an averaged curve is read (below). Of the 88 genes that pass the gate, 82 have an averaged BMD with both bounds, which lies a median of 1.01 times their best models' BMDs, and 24 of their BMDUs are infinite, against 14 of the best models'. Where both give closed bounds, for 57 genes, the bootstrap bounds span a median of 0.53 log10 units, against 0.42 for the best models' profile bounds. Of the 73 genes that pass the gate and whose true BMD lies within the doses, BMDL to BMDU holds it for 50, the 4 without an averaged BMD counting as missing it, and the best models' profile bounds for 41.

The bounds come from the bootstrap. Each of `n_resamples` resamples, 1,000 by default, draws the gene's dose-group means again from a normal distribution with their estimates and covariance, as DoseFinding's `bFitMod(type = "bootstrap")` draws them [@bornkamp2026], with the variance drawn on its degrees of freedom and, under constant variance, each dose group's sum of squares on its own, so that the resample is a parametric bootstrap of the samples about their means. Every model is refitted to the resample and weighted again, and the resample's averaged curve gives its BMD, in the direction of the gene's BMD: the BMDL and BMDU are the 5th and 95th percentiles of those BMDs, one-sided 95% bounds each, as for one model. Estimating the BMD on the averaged curve with a bootstrap BMDL was nominal in most simulated dichotomous cases and better than choosing the best model [@wheeler2007].

- **Which genes get bounds.** Each resample refits every model of the set, so 1,000 resamples of a gene took about 1 s with `"epa"` and 0.17 s with `"dosefinding"` on 2 threads in the benchmark, against 1.5 ms for a BMD and its profile bounds ([Timings](../validation.md#validation-timings)): a cell type of 200 genes that pass the gate takes about 3 minutes with `"epa"`. {api}`dose_response` bounds the genes that pass the gate, in cell types that support tests, and gives the other genes averaged BMDs without bounds; `bounded` of {api}`BenchmarkDoses` says which genes were bounded, and the flag sets and the documents' acceptance read each gene's.
- **Within the doses.** An averaged curve beyond the top dose follows whichever members still change there, however small their weight, and members that grow without bound, such as the power model and the exponentials, carry it. An averaged curve is therefore read within the doses: one that has not reached the BMR by the top dose has the `bmd_status` `"not reached"` and `bmd` NaN, and a resample whose averaged curve has not reached it counts as infinity, as DRomics' `bmdboot` counts resamples that do not reach it at the doses tested [@delignettemuller2023], so that a finite BMDL can stand beside an infinite BMDU. One model per gene is read up to 50 times the top dose, its BMD and its resamples alike.
- **Open ends.** The percentiles follow R's default rule, type 7, which DoseFinding reads: a BMDU is infinity where the 95th percentile falls among the resamples not reached, and a BMDL is 0 where the 5th falls among resamples that cross below a hundredth of the lowest dose, where R interpolates from 0. For an upper end, such resamples count as that hundredth, at which a BMD below it is given, so that a BMDU does not fall below such a BMD. More than half the resamples without a curve give no bounds, DRomics' `tol` of 0.5, and so do replicates that agree within each dose group but for rounding, as for profile bounds. Percentile bounds need not hold the BMD, as profile bounds do: a BMDL can lie above it, which {api}`gene_set_benchmark_doses` refuses as it refuses such a row of any table.
- **What the checks read.** An averaged row's `fit_p_value` is its best model's test 4, whether one of the models it averages fits the dose-group means; its scaled residuals are those of the means about the averaged curve, scaled by the averaged curve's SD, which an SD-based BMR also reads: sqrt((S_w + Q̄) / n) under constant variance and sqrt((df s² + Q̄) / (df + K)) otherwise, as for one curve, with Q̄ the weighted sum of squares of the means about the averaged curve. An averaged curve that has not reached the BMR within the doses has no BMD, and the flag sets read its row as any BMD not computed: BMDS's bin unusable and ETAP's `BMD or BMDL not computed`, where one model's BMD above the top dose fails their checks of the highest dose instead.
- **Seeds.** `rng` seeds the bootstrap with the rest of the run. Each cell type draws from a seed of its own, which the `seed` of {api}`TargetDoses` records, and under `averaging="akaike"` the `seed` of `benchmark_doses(group)`, and gene g of its curves from `numpy.random.default_rng([seed, g])`, so that a gene's resamples do not depend on the other genes, the threads or the genes bounded, and {api}`benchmark_doses` and {api}`target_doses` given `rng=` that seed draw the same resamples.
- **Coverage.** On simulated series of 9 dose groups x 3, over the 1,292 genes whose true shape lies in the `"epa"` set, whose true 1.1-fold BMD lies within the doses and whose best model has a BMD, the averaged curves' bootstrap BMDLs held the true BMD for 86.0% and the BMDUs for 88.7%, a gene without an averaged BMD counting as missing it, against 75.3% and 81.7% for the best models' profile bounds, with 100 resamples per gene ([Validation](../validation.md#validation-dose-response-calibration)). The best model chosen again in each of the same resamples held it for 89.7% and 95.0%. Refitting every model in each resample carries the doubt about the choice: the averaged BMDLs held as often, 89.6%, among the 96% of genes with an averaged BMD, and the others have none, since their averaged curves do not reach the change within the doses. At 2 replicates the BMDLs held for 80.3% averaged, 86.0% with the best model chosen again and 71.8% by profile likelihood. Every BMDL stays below the 95% it claims, and the bounds are wide, a median of 0.96 log10 units between the BMDL and a finite BMDU.
- **Other bounds.** {api}`benchmark_doses` gives the same bootstrap bounds outside a cube, with `model="average"`, and for one model per gene with `bounds="bootstrap"`: the best model chosen again in each resample, or a named model refitted alone, its resamples read up to 50 times the top dose.

(cell-loss-flags)=
## Benchmark doses where a cell type is lost

A curve at high doses describes the cells that survived, so a gene's BMD in a range where its cell type is lost can measure the cells' stress or dying rather than a response of the cells: in vitro, chemicals positive in at least two viability assays activated a median of 12% of 815 assay endpoints, against 1.3% for the other chemicals [@judson2016], and NTP caps an in vitro study's top concentration at a 20% loss of viability [@ntp2018]. {api}`cell_loss_flags` marks the BMDs of a cell type's genes that lie where the cell type's abundance falls, as {api}`composition_dose_response` reads it from the composition or, with `cells_loaded`, from the recovery ([Composition along dose](composition.md#composition-along-dose)):

```python
# A 1.25-fold change of the abundance: a 20% fall or a 25% rise.
change = cp.BenchmarkResponse.absolute(np.log2(1.25))
composition = cp.composition_dose_response(
    cube, design, dose=axis, models="epa", bmr=change, averaging="akaike", rng=1
)
genes = cp.dose_response(
    cube,
    design,
    dose=axis,
    models="epa",
    bmr=cp.BenchmarkResponse.absolute(np.log2(1.5)),
)
flags = cp.cell_loss_flags(genes, "Portal Hepatocytes", abundance=composition)
# The BMDs in the loss range.
flags.filter(flags["in_loss_range"])
```

- **The loss range.** It starts at the BMDL of the cell type's abundance, where the abundance's gate calls the cell type and its BMD is a fall: a dose from which the data cannot rule out that the cell type has lost cells. `loss_bmdl` holds it, NaN where the cell type does not pass that gate, rises, does not reach the BMR or has no bound, and `in_loss_range` says whether each row's BMD lies at or above it. A BMDL of 0, a bound that reaches a hundredth of the lowest dose, puts every BMD in the range.
- **The gate.** Curves are fitted to every cell type, so the best model's curve of a cell type that does not change often falls with a BMDL: on 10 simulated series of 3 cell types, none changing, it did so for 13 of the 30 cell types, which would have flagged 119 of the 788 1.5-fold BMDs of genes that pass the gate (15.1%). With the gate's call required, none of them had a range and no BMD was flagged ([Validation](../validation.md#validation-composition-dose-response)). Curves averaged over the models bound only the cell types that pass the gate already.
- **One BMR.** The range reads the composition's BMR, such as a 20% fall, and not the 1 SD comparison printed beside it; a composition of two BMRs is refused, so that one loss defines the range.
- **The same samples.** Both results must read the same samples at the same doses, on dose axes of the same unit and metric.
- **What a flag says.** A flag marks a BMD to read with care, as the flag sets of guidance mark theirs ([Flag sets](#benchmark-dose-flags)); it removes no gene from points of departure, so compare a cell type's point of departure with the start of its loss range. A gene's BMD is the dose of its own change, so a gene that starts to respond below the loss can have its BMD in the range: on 10 simulated series where one of three cell types loses 30% of its ratio at 1 ug/kg, 321 of the 708 1.5-fold BMDs of its genes that pass the gate lay in its loss range, 98 of them of genes whose true 1.5-fold BMD lies below 1 ug/kg, while the range started at a BMDL from 0.32 to 1.8 ug/kg, a median of 1.4, and so above the dose of the 30% fall in most series. A cell type whose ratio rises beside the loss has no range, and none of its 795 BMDs was flagged.

(ec50s)=
## EC50s, Hill slopes and plateaus

How potent and how steep is each response, as a pharmacologist reads it? A Hill curve answers with three numbers [@neubig2003]: its potency, the EC50, the dose of half the curve's change from its level at dose 0 to its plateau at high doses, the relative EC50 of @sebaugh2011; its steepness, the Hill slope; and its efficacy, the change between its two plateaus. `table(group, "ec50s")` of {api}`DoseResponseResult` reads them from each gene's Hill curve, the log-logistic curve of `models="ll4"` and `"dromics"` or the Hill model of `"epa"` and of `"bmdexpress"`, the set the [rule sets](#rule-sets) fit, for every gene it was fitted to, whether or not it is the gene's best model, as `best_model` says, and under `averaging="akaike"` too, since an averaged curve has no EC50 of its own. {api}`DoseResponseResult.ec50s` returns the same EC50s as an {api}`EC50s`, whose printout counts where they lie, the genes with two doses beyond each bend, the limits and the open intervals, and says why an interval was not computed; {api}`ec50s` reads them from curves fitted outside a cube, and {api}`EC50s.table` gives the table without the gene's symbol and the gate's call. On the series of [Dose response](dose_response.md#dose-response-tests):

```python
ll4 = cp.dose_response(cube, cp.Design(cube.samples, "~ 1"), dose=axis, models="ll4")
potencies = ll4.table("hepatocyte", "ec50s")
```

Of the hepatocytes' 817 genes, 611 have an EC50 within the doses, 101 below the lowest dose and 105 above the top dose: most genes do not respond, and the EC50 of a flat curve is arbitrary, with an interval from 0 to infinity, and so are its slope and its bends. Read the EC50s of the genes that pass the gate, beside `passes_gate`: 32 of the 88 have an EC50 within the doses, a closed interval and two doses beyond each bend.

| Column | What it holds |
| --- | --- |
| `feature_id`, `symbol`, `passes_gate` | The gene, its symbol, and the gate's call where the gate ran |
| `best_model` | Whether the Hill curve is the gene's best model by AICc; always True with `"ll4"`, a set of one model |
| `ec50`, `ec50_lower`, `ec50_upper` | The EC50 and its two-sided 95% interval ([Intervals for EC50s](#ec50-intervals)), in the doses' unit |
| `hill_slope` | The steepness, positive for a rise and negative for a fall |
| `bottom_plateau`, `top_plateau` | The two levels, in log2 units for expression |
| `ec50_status` | `within the doses`, `below the lowest dose`, `above the top dose`, or `no curve` for a gene without one |
| `two_doses_beyond_each_bend` | Whether the EC50 is reportable by the rule of @sebaugh2011 (below) |
| `parameters_at_bounds` | `ec50` or `hill_slope` where the fit sits at a bound or within 0.01% of it, a limit rather than an estimate |

The Hill slope takes GraphPad Prism's sign, positive for a rise and negative for a fall, the convention of the program named in 38% of 101,457 full texts on EC50s or IC50s, so that GraphPad's equation, Y = Bottom + (Top - Bottom) / (1 + 10^((log10 EC50 - X) HillSlope)) with X = log10 dose, gives the fitted curve with the table's values [@graphpad2026]. The curves' own parameters follow other conventions:

| Curve | Its parameters | EC50 | Hill slope | Bottom and Top |
| --- | --- | --- | --- | --- |
| `"ll4"`: c + (d - c) / (1 + (x/e)^b) | b of at least 0.1, d at dose 0 and c at high doses, as DRomics writes it | e | b for a rise (c > d), -b for a fall | the lower and higher of c and d |
| `"hill"` of `"epa"` and `"bmdexpress"`: g + v x^n / (k^n + x^n) | n of at least 1, g at dose 0 and g + v at high doses, as BMDS writes it | k | n for a rise (v > 0), -n for a fall | the lower and higher of g and g + v |
| drc's `LL.4`, the same mean | b below 0 for a rise when d is the upper plateau | e | -b sign(d - c) | the lower and higher of c and d |

The IC50 of an inhibitor is the EC50 of a fall. log10 of `ec50`, `ec50_lower` and `ec50_upper` gives Prism's LogEC50 and its interval; drc's `ED()` prints the EC50 itself. `top_plateau - bottom_plateau`, with the sign of `hill_slope`, gives the efficacy as a change in log2 units.

The plateau at high doses, `top_plateau` of a rise and `bottom_plateau` of a fall, is an extrapolation when the EC50 lies above the top dose: no dose was tested there, and with the EC50 at 5 times the top dose and the slope at 18 the plateau lies up to about 4 × 10^12 times the change at the top dose away, further in `"bmdexpress"`, whose EC50 can reach 1,000 times the top dose. `parameters_at_bounds` names the numbers that sit at a bound of the fit, or within 0.01% of one where the fit stopped short of a bound it was moving toward, which are limits rather than estimates: slopes of 0.1 and 18 for `"ll4"` and of 1 and 18 for the Hill model, and EC50s of a hundredth of the lowest positive dose (0 for the Hill model, whose slope is then NaN, since it no longer changes the curve at positive doses) and of 5 times the top dose (1,000 times in `"bmdexpress"`). A step between two doses fits with its slope at 18. 662 of the hepatocytes' 817 genes have a parameter at a bound, most of them flat genes whose EC50 the data do not pin down.

An EC50 is reportable when two tested doses lie beyond each bend of the curve, where the curve stops being nearly straight on log dose [@sebaugh2011]. The bends [@sebaugh2003] lie where the curve has covered 17.6% and 82.4% of its change, at EC50 / 4.6805^(1/|h|) and EC50 × 4.6805^(1/|h|), h the Hill slope, with the constant 4.6805 as @micheli2021 give it. `two_doses_beyond_each_bend` is True when two positive doses or more lie strictly below the lower bend and two or more strictly above the upper one. The vehicle is not counted, so a curve whose plateau at low doses only the vehicle measures fails the rule. To count the vehicle as one of the two doses below, ask for one positive dose below the lower bend, EC50 / 4.6805^(1/|h|). The rule needs four positive doses or more. A design of four dose groups has no EC50s, since a Hill curve needs five. With the vehicle and four doses, the rule holds only when no dose lies between the bends: a Hill slope above 1.34 on doses a decade apart.

(ec50-intervals)=
## Intervals for EC50s

How precisely do the doses pin each EC50 down? `ec50_lower` and `ec50_upper` give its two-sided 95% profile-likelihood interval: the EC50s whose profile lies not too far below the curve's maximum, where the profile at an EC50 E is the curve's fit with its EC50 held at E. A Hill curve with its EC50 held is linear in its two plateaus and has one other parameter, its slope, so each point of the profile is a fit of its own. The deviance at E is the increase of the curve's weighted sum of squares over a variance, read against an F quantile at 0.95:

- **Constant variance.** The curve's residual variance, (S_w + Q) / (n - 4), with S_w the within-group sum of squares and Q the curve's weighted sum of squares about the dose-group means, against F(1, n - 4): the extra-sum-of-squares F test of the curve with its EC50 held against the curve, the two differing by one parameter, as GraphPad Prism computes its profile-likelihood intervals [@graphpad2026; @venzon1988]. For a curve linear in its parameters the interval is exact.
- **Weighted or moderated variance.** The variance of the cell type's fit on its degrees of freedom df, against F(1, df), and chi-square(1) where df is infinite.

The ends are the lowest and highest EC50s of the region within the threshold, over the range of EC50s the fit allows: from a hundredth of the lowest positive dose (from 0 for the Hill model) to 5 times the top dose (1,000 times in `"bmdexpress"`). The profile is read at the EC50s of the fit's own grid over that range, 48 of them (96 in `"bmdexpress"`), with 0 before them for the Hill model, and Brent's method finds each end between the region's extreme and the grid's next EC50 beyond it; `ec50_lower` is 0 where the region reaches the range's lowest EC50, and `ec50_upper` infinity where it reaches the highest. Prism instead moves out from the best fit until the F test's P value reaches 0.05, and prints "???" where it finds no limit, so it can stop at the nearer end of a region in two pieces, where these ends are the extremes; and Prism's slope has no bound, where the profile holds it at or below 18, as the fit does, which sets the ends of a steep curve's interval ([Limits and differences](#potency-limits)). An interval is the same on dose and on log10 dose, so its log10 is the interval of the log EC50. Where the grid's own curves at an EC50 already lie within the threshold, the EC50 is inside without a fit of its own, so a gene costs about 5 ms of computing, a flat one least: 23 s for 10,000 genes on 2 threads in the benchmark; the result does not depend on the threads.

The intervals need replicates within dose groups. {api}`ec50s` refuses them for curves of dose groups without replicates, where Prism computes one from the residuals about the curve alone: those residuals hold any misfit of the curve as well as the noise, and CytePool reports such designs as description, without p-values or bounds. `intervals=False` gives the EC50s alone, as cell types that support only description get them. The intervals are also NaN where the values lie on the curve without spread, so that the variance is 0 to rounding. Both ends are NaN, and the printout of {api}`EC50s` counts the gene, where the profile found a curve better than the fit, which was then not the maximum; a fit that stopped at its iteration limit before converging (`converged` in the curves table) is read as it stands, and loses its interval only that way.

drc's `ED(interval = "delta")` gives an interval symmetric on the dose scale, whose lower end fell below 0 for 2 of the 7 genes of the validation where drc reached CytePool's fit, and the `"fls"` interval of its `LL2.4`, back-transformed from the log scale, rests on the same delta method ([Validation](../validation.md#validation-ec50)); pertpy returns an EC50 with a standard error and no interval. On curves with normal errors that the log-logistic model fits exactly, at 9 dose groups with 2 or 3 replicates, the intervals held the true EC50 in 92.7% to 93.2% of genes for an EC50 midway along the doses, below the 95% they claim, and in 95.2% to 95.7% for one near the top dose. On simulated series of counts, 69% of the intervals of Hill genes with a true EC50 within the doses were open at an end at 3 replicates and 75% at 2, and an open end holds every EC50 beyond it; the closed intervals held the true EC50 in 91.2% of genes at 3 replicates and 92.9% at 2, and those of genes that pass the gate with two doses beyond each bend in 91.2% and 91.7%, each with a standard error of 2 to 3 points ([Validation](../validation.md#validation-dose-response-calibration)).

(potency-between-cell-types)=
## Potency compared between cell types

Does a gene respond at a lower dose in one cell type than in another? {api}`compare_potency` fits the gene's Hill curves in two cell types of one {api}`dose_response` result together and reads the ratio of their EC50s, the first cell type's over the second's: below 1 where the first responds at lower doses, as drc's `EDcomp` orders it [@ritz2015]. Its test of equal potency, interval and fits answer the question for each gene named; [Dose response per cell type](../guides/dose_response.ipynb#potency-between-cell-types-guide) runs it on the two hepatocyte zones of TCDD-dosed mice. On the TCDD livers of the guide, with the genes that pass the gate in both zones:

```python
zones = ["Central Hepatocytes", "Portal Hepatocytes"]
hill = cp.dose_response(
    cube, cp.Design(cube.samples, "~ 1"), dose=axis, models="ll4", groups=zones
)
gates = [hill.table(group, "gate") for group in zones]
passing = [
    set(gate.filter(np.asarray(gate["passes_gate"]))["feature_id"]) for gate in gates
]
compared = cp.compare_potency(hill, zones, genes=sorted(passing[0] & passing[1]))
compared.table()
```

Name genes that pass the gate in both cell types: a flat gene's EC50 is arbitrary, and so is a ratio of two. Each gene costs about 0.6 s, so the 4,376 genes that pass both zones' gates take about 45 minutes on 2 threads, and a few genes named by symbol, such as `["Cyp1a1", "Tiparp"]`, take seconds. The result needs curves of `"ll4"`, `"dromics"` or `"dosefinding"`, whose EC50s lie at least a hundredth of the lowest positive dose above 0; the Hill model of `"epa"` and `"bmdexpress"` can put its EC50 at 0, a step at dose 0, where a ratio is 0, infinite or undefined, so such results are refused.

### A paired comparison

The cell types of a pseudobulk series come from the same animals, so one animal's profiles in two cell types co-vary: in the TCDD-dosed livers of the guide, the residuals of the two hepatocyte zones' profiles of one mouse correlate at a median of 0.70 over the genes of the test fixture that pass both zones' gates, and those of central hepatocytes and macrophages at 0.46 ([Validation](../validation.md#validation-potency-comparison)). Two EC50 intervals read apart treat the cell types as independent and misstate the difference between them, wider than it is for a positive correlation, as an unpaired test is beside a paired one. {api}`compare_potency` fits the two cell types' dose-group means stacked, by generalised least squares with their covariance: each cell type's own, as its curves read it, and between them the covariance from the samples they share, from the correlation ρ of the two cell types' residuals over those samples, each gene's own, since the correlation varies between genes far beyond its sampling error. When both cell types have every sample under constant variance, the variance of a difference of two dose-group means is the pooled within-group variance of the paired differences, so that its F test on n - K degrees of freedom is exact, as a paired t-test is. The tests and intervals read F on df, the smallest of the two cell types' degrees of freedom and those of the correlation (`correlation_df`), so that a correlation of few shared samples does not pass for many; cell types without a shared sample are compared as independent. [How the covariance between cell types is computed](#potency-covariance-between-cell-types) gives the formulas.

### Three fits and which one to read

| Fit | What the two curves share | What the ratio is |
| --- | --- | --- |
| `shared_shape` | One Hill slope and one maximal change; each cell type keeps its level at dose 0 | One curve is the other shifted along log dose, so the ratio is that of the doses giving any change, and of benchmark doses at an absolute benchmark response: the relative potency of parallel-curve assays [@slob2002], here of the second cell type relative to the first, so that 1 / `ec50_ratio` is the first's relative to the second's |
| `shared_slope` | One Hill slope; each cell type its own change | The ratio of half-maximal doses |
| `free_shapes` | Nothing | The ratio of half-maximal doses of curves that need not be parallel, which differs from the ratio at other levels of response [@ritz2006] |

GraphPad Prism's "EC50 shift" shares the bottom, top and slope [@graphpad2026b]; the shared shape here lets each cell type keep its level at dose 0, since cell types differ in their background expression of a gene. Each fit has the F test of what it shares against free shapes, on 2 numerator degrees of freedom for the shared shape and 1 for the shared slope (`shape_p_value`), the test of parallelism of bioassays, and of its curves against free dose-group means in both cell types (`lack_of_fit_p_value`). The reading order: read the shared shape where both give p of 0.1 or more, the shared slope where its shape test does, and free shapes otherwise, the order of `fit` in the table; where the row read has a lack-of-fit p below 0.1, its curves miss their means and its ratio is approximate. Better, choose the fit before seeing the data where the question allows: choosing it by a test makes the interval conditional on the test, and on curves of one slope whose changes differ 1.5- to 2-fold, the reading order picked the shared slope for 90% of genes and free shapes for the rest, and the rows it picked held the true ratio in 94.0% of genes ([Validation](../validation.md#validation-potency-comparison)). On the livers' test fixture, the shared shape was rejected at 5% FDR for 8% of the 103 genes passing both zones' gates and the shared slope for none; between central hepatocytes and macrophages for 24% of 91 genes and none ([Validation](../validation.md#validation-potency-comparison)): cell types differ in a response's size more often than in its steepness.

The fits are joint, so the covariance between the cell types moves each cell type's EC50s: free shapes give each cell type's own fit only when the cell types share no sample. Where one cell type's curve misses its means, the correlation passes the misfit into the other's estimates. On the livers' fixture, the free shapes' ratio of the two zones lay more than 3-fold from the ratio of the zones' own EC50s for 28 of the 103 genes passing both gates, and Cyp1a2's moved from 0.49 to 15.6; for the 31 genes whose free shapes fit their means (lack-of-fit p of 0.1 or more), with no parameter at a bound and both EC50s within the doses, the shift had a median of 0.057 log10 units and a 90th percentile of 0.20 ([Validation](../validation.md#validation-potency-comparison)). Compare the free shapes' EC50s with `table(group, "ec50s")` before reading them as each cell type's own potency.

### Agreement within a factor

Is a gene's potency the same in two cell types within a factor set in advance? `equivalence_fold=3` adds the two one-sided tests of an EC50 ratio within [1/3, 3] [@schuirmann1987]: each one-sided null hypothesis, a ratio at or below 1/3 and at or above 3, is tested by the smallest deviance of the profile over its region, the margin and every ratio beyond it, read on t(df), and the equivalence p-value is the larger of the two, the intersection-union test [@berger1996]. Equivalence at 5% holds exactly when the 90% interval lies within [1/3, 3], wherever the profile rises on each side of the estimate. At a true ratio of 3, the margin, the test declared equivalence for 5.7% of genes at 5%, within the simulation's error of 5% ([Validation](../validation.md#validation-potency-comparison)). Set the margin before seeing the data. A margin beyond the ratios that the two cell types' EC50 bounds allow, about 1.5 million-fold at the doses of the livers, is refused: no curve lies beyond it, so equivalence would hold by construction.

### Read the table

{api}`compare_potency` returns a {api}`PotencyComparison`, whose {api}`PotencyComparison.table` gives one row per gene and fit, and with `"curves"` one row per gene, fit and cell type, its EC50, slope and plateaus defined as in `table(group, "ec50s")`, from the joint fit.

| Column | What it holds |
| --- | --- |
| `fit` | `shared_shape`, `shared_slope` or `free_shapes` |
| `ec50_ratio`, `ec50_ratio_lower`, `ec50_ratio_upper` | The first cell type's EC50 over the second's, and its two-sided 95% profile-likelihood interval: 0 or infinity at an open end, NaN where the profile found a better curve than the fit |
| `p_value`, `adjusted_p_value` | The F test of a ratio of 1, and Benjamini-Hochberg over the genes within each fit |
| `shape_p_value` | The F test of the fit against free shapes, NaN for free shapes |
| `lack_of_fit_p_value` | The F test of the fit against free dose-group means |
| `df` | The denominator degrees of freedom of the row's tests and interval |
| `residual_correlation` | ρ, the correlation of the cell types' standardised residuals over the shared samples; NaN without them |
| `passes_both_gates` | Whether the gene passes the gate in both cell types, where the gate ran in both |
| `ec50s_within_the_doses` | Whether both EC50s lie from the lowest positive dose to the top dose |
| `parameters_at_bounds` | The fit's parameters at a bound or within 0.01% of one, each with its cell type, such as `hill_slope (shared)`, whose ratio is then a limit |
| `converged` | False where the fit's refinement stopped at its iteration limit, as steep curves' fits can along the slope's flat valley; the fit is read as it stands |
| `not_compared_reason` | Why the gene was not compared, empty where it was |
| `equivalence_p_value`, `adjusted_equivalence_p_value` | With `equivalence_fold`, the two one-sided tests and Benjamini-Hochberg within each fit |

A gene that was not compared has NaN in all its rows, and `not_compared_reason` says why: its Hill curve was not fitted in a cell type, which that cell type's `ec50_status` reads as `no curve` and the other's as `not compared`; its values in a cell type do not vary within dose groups; its residuals over the shared samples leave the correlation no degrees of freedom; or the two cell types' residuals correlate 1 or -1, so that the covariance of the stacked means is singular. The printout counts, for each fit and over every gene compared, the genes whose ratio differs from 1 at 5% FDR, below and above 1, those whose shape differs from free shapes and those whose curves miss their means at p below 0.1, those with a parameter at a bound or an EC50 outside the doses, and fits that stopped at the iteration limit; those counts include genes whose tests send the reading order to another fit. The line `reading order` gives how many genes the reading order reads under each fit, and how many of them have a ratio that differs from 1 at 5% FDR there. For one gene, the printout gives each fit's ratio with its interval.

(potency-covariance-between-cell-types)=
### How the covariance between cell types is computed

Each cell type's dose-group means are linear in its samples' values, m_j = L_j W_j^(1/2) y_j, through its fit's design, weights and contrasts, so the cross block of the stacked means' covariance is ρ s_1 s_2 L_1 J L_2', J matching the shared samples and s_j^2 each cell type's variance of its curves, the covariance of seemingly unrelated regressions [@zellner1962], in which each cell type keeps its own estimates. ρ is the correlation of the two cell types' standardised residuals over the shared samples. When both cell types have every sample, one design and one set of weights, ρ is the residual correlation of R's multivariate `lm`. The correlation's degrees of freedom are τ = tr((I - H_1) J (I - H_2) J'), H_j each cell type's weighted hat matrix: the expected cross-product of the two cell types' residuals over the shared samples in units of ρ s_1 s_2, n - K when every sample is shared. Where some samples are unshared, ρ lies nearer 0 than the truth by about τ / (τ_1 τ_2)^(1/2), τ_j = tr((I - H_j) J_j) the residual degrees of freedom of cell type j over the shared samples, the sum of 1 - h_ii over them: about 0.97 at 9 dose groups × 3 with one sample of each of three dose groups unshared, where τ is 15 and τ_1 and τ_2 are 16 and 15.

### How the fits are searched

Each fit minimises the weighted sum of squares of the stacked means about the two curves (`weighted_sum_of_squares`). At a point of the slopes and log EC50s the levels and changes are solved exactly, and the slopes and log EC50s are refined within their bounds by a projected quasi-Newton method, as the profiles of benchmark doses are refined; steep curves fall along a curved, nearly flat valley towards the slope's bound of 18, where the Gauss-Newton steps of each cell type's own fits crawl. The starts are the lowest local minima of a grid of both EC50s, each cell type's own Hill fit and, for the shared slope and free shapes, the fits they nest, so that the shared shape's minimum is never below the shared slope's, nor that below free shapes'. The interval holds the ratios whose profile, the fit's minimum with the ratio held, lies within F(1, df) at 0.95 of the minimum. The profile is read at 8 ratios per decade over the ratios the EC50 bounds allow, outward from the estimate, each point from the optima of its neighbour, from a grid four times as dense in EC50 as the fit's, and from each cell type's curve a step at each of its doses: a steep curve whose EC50 the held ratio puts near a dose has a basin about 1 / slope wide in log EC50, narrower than any grid's step. Each end is found by Brent's method between the region's extreme and the scan's next ratio beyond it. A gene takes about 0.6 s for the three fits, their intervals and the equivalence test on 2 threads in the benchmark ([Timings](../validation.md#validation-timings)), and each call computes the two cell types' fits again first; the result does not depend on the threads.

(target-doses)=
## Target doses

Which dose reaches a change that matters? Clinical dose finding states the change and estimates the dose: MCP-Mod's modelling step reads the target dose, DoseFinding's TD, the lowest dose whose change from dose 0 reaches a stated change Δ in its direction [@pinheiro2014; @bornkamp2026], and trials report it with a bootstrap interval, such as ligelizumab's smallest dose with an effect 15% above omalizumab's, 32.5 mg with a 60% interval of 27.5 to 42.5 mg [@maurer2019]. {api}`DoseResponseResult.target_doses` reads each gene's target dose from its curve, the averaged one under `averaging="akaike"` and the best otherwise, with a two-sided 95% bootstrap interval, the 2.5th and 97.5th percentiles of the resamples' target doses, DoseFinding's default summary of its draws. `models="dosefinding"` fits DoseFinding's Emax, sigmoid Emax, exponential and quadratic models ([The models of each set](dose_response.md#dose-curve-sets)), so that with the MCP step as the gate the run makes MCP-Mod's two steps, its test and its modelling, on every gene of each cell type:

```python
clinical = cp.dose_response(
    cube,
    cp.Design(cube.samples, "~ 1"),
    dose=axis,
    groups="hepatocyte",
    gate={"test": "mcp"},
    models="dosefinding",
    averaging="akaike",
    n_resamples=200,
    rng=1,
)
targets = clinical.target_doses("hepatocyte", change=[1.0, -1.0])
```

The MCP step passes 92 of the hepatocytes' genes, whose curves the run averages over DoseFinding's four models. The printout of `targets`, a {api}`TargetDoses`, counts where each change's target doses lie: `change 1: 36 within the doses, 56 not reached`, so that 36 genes reach a rise of 1 log2 unit, a doubling, within the doses, and `change -1: 25 within the doses, 67 not reached`. An averaged curve is read within the doses, so `not reached` means not reached by the top dose: none of the 25 genes whose fall of 1 lies within the doses reaches a rise there. {api}`TargetDoses.table` gives each gene's `target_dose` with `target_dose_lower` and `target_dose_upper` and its `target_dose_status`. Of the 36 rises within the doses, 20 have an interval closed at both ends; the others' resamples reach the change beyond the doses often enough to leave the upper end infinite.

- **The direction.** The change's sign gives the direction, as DoseFinding's `Delta` and `direction` do: a rise for a change above 0, a fall below, so that a gene that rises never reaches a fall, whatever its size. A BMD reads a change either way.
- **The range.** An averaged curve is read within the doses, as its BMD is: one that has not reached the change by the top dose has the status `"not reached"` and no value. One model per gene is read up to 50 times the top dose, as its BMD is, where DoseFinding's TD extrapolates without a limit; below a hundredth of the lowest dose, a target dose is given as that dose.
- **The interval.** A resample that does not reach the change within the range read counts as infinity, so the interval of a gene that barely reaches the change is open above, and a target dose not reached can have an interval whose lower end is a dose: some resamples reach the change from there.
- **Cost.** The intervals are computed when called, with the result's `n_resamples` and the cell type's seed, so a gene's interval is the same whether it is named or passes the gate; each call refits every model of the set to each resample of each gene, as bootstrap bounds do: about 1 s per gene with `"epa"` and 0.17 s with `"dosefinding"` at 1,000 resamples on 2 threads. Several changes in one call share the resamples' fits, `genes=` keeps the cost small, and `intervals=False` reads the target doses alone, at the cost of one crossing per gene. {api}`target_doses` reads them from curves fitted outside a cube.

(gene-set-benchmark-doses)=
## Gene-set benchmark doses

At what dose does a pathway respond? NTP 2018 and ETAP roll the BMDs of the accepted genes up into gene sets, Gene Ontology biological processes in ETAP, and give each set the median BMD, BMDL and BMDU of its genes [@ntp2018; @usepa2024]. {api}`gene_set_benchmark_doses` rolls up any table of gene BMDs, such as a bulk analysis's or BMDExpress's export, given the ids of every gene measured; {api}`points_of_departure` rolls up the genes of each cell type ([Points of departure](#points-of-departure)), and {api}`PointsOfDeparture.table` gives a cell type's roll-up as `"gene_sets"`.

- **One gene per feature.** Each feature takes one gene id, from a column of the cube's features such as `symbol`, and features that share an id are averaged into one gene, as ETAP averages the BMD and BMDL of a gene's valid probes (Sec. 3.4.5.4) and BMDExpress the BMD, BMDL and BMDU of a gene's probes. A feature therefore never maps to several genes, NTP's condition for a probe to enter (p. 9).
- **Coverage.** A set's coverage is the share of its measured genes that entered, `n_genes` / `n_genes_measured`: NTP's share of the "total annotated gene number", which BMDExpress counts on the platform, "All Genes (Platform)". In a cube the measured genes are the features with an id, so a gene that a cell type's filter removed, such as one with too few counts, still counts in the denominator and lowers the coverage, as a platform's genes that a study does not detect do.
- **The documents' criteria.** NTP calls a set active with at least 3 genes and at least 5% coverage (`active_ntp_2018`); ETAP keeps classes of at least 3 genes (`active_etap_2024`).
- **Medians.** The median of an even number of genes is the mean of the two middle values, as BMDExpress's category analysis computes it.

On the ETAP run of the [rule sets' example](#rule-sets), with gene sets built from the simulation's truth, since its genes carry no annotation:

```python
# Gene sets: the hepatocytes' responding genes in sets of 10 by true BMD, each with
# 20 flat genes, and 150 sets of 30 genes drawn at random.
genes = truth.table("hepatocyte")
ids = np.array(genes["feature_id"].tolist())
true_bmd = np.asarray(genes["bmd_expression_sd"])
responding = ids[np.argsort(true_bmd)][: int(np.isfinite(true_bmd).sum())]
flat = ids[np.asarray(genes["max_log2_change"]) == 0]
rng = np.random.default_rng(3)
pathways = {
    f"responding_{k}": [
        *responding[10 * k : 10 * k + 10],
        *rng.choice(flat, 20, replace=False),
    ]
    for k in range(responding.size // 10)
}
pathways |= {
    f"random_{k}": list(rng.choice(ids, 30, replace=False)) for k in range(150)
}

# The genes that ETAP accepted in the hepatocytes, rolled up into the sets.
accepted = etap.table("hepatocyte", "rule_set")
accepted = accepted.filter(accepted["accepted"])
sets = cp.gene_set_benchmark_doses(
    accepted, pathways, measured_genes=cube.features["feature_id"]
)
```

The table needs the columns `bmd`, `bmdl` and `bmdu`, so rename those of an export from another program first: BMDExpress's are `Best BMD`, `Best BMDL` and `Best BMDU`. Give infinity for a BMDU that the search did not reach, and leave out genes without a BMDL, as NTP's and ETAP's filters do. Sets without a measured gene are left out, so a collection as large as GO's runs on a targeted panel such as S1500+, and the provenance counts the sets given and those kept. The table has one row per set that holds a gene that entered, ordered by median BMD, then median BMDL, then more genes, then higher coverage, the order of ETAP's choice:

| Column | What it holds |
| --- | --- |
| `gene_set` | The set |
| `n_genes`, `n_genes_measured`, `percent_coverage` | The set's genes that entered, its measured genes, and 100 times their ratio |
| `median_bmd`, `median_bmdl`, `median_bmdu` | The medians of its genes' BMD, BMDL and BMDU |
| `active_ntp_2018`, `active_etap_2024` | Whether the set meets each document's criteria |
| `genes` | Its genes that entered, joined by "; " |
| `below_a_tenth_of_lowest_dose` | In a cell type's table, whether NTP reports the set's median BMD as below a tenth of the cell type's lowest positive dose |

A gene-set BMD rolls up the BMDs of genes that respond one by one. A set scored in each sample and tested along dose as a signature has a curve of its own ([Signatures along dose](dose_response.md#dose-response-signatures)): roll up the genes' BMDs to compare with the documents and with BMDExpress, and score the set to ask whether the set responds as a whole, which includes sets whose genes each change too little to pass alone. {api}`points_of_departure` refuses a result of scores, whose curves are one per set already.

(points-of-departure)=
## Points of departure

At what dose does a cell type respond? A toxicologist reports one potency per tissue, the transcriptomic point of departure (tPOD), read from the BMDs of its genes by a rule: the most sensitive gene set in NTP 2018 and ETAP [@ntp2018; @usepa2024], or a low quantile or the first mode of the BMDs [@reardon2023]. Seven rules applied to the same BMDs differed by a median of 0.84 to 1.87 log10 units per chemical across five groups of data sets [@reardon2023], so {api}`points_of_departure` reads six of them side by side in each cell type, on the same genes. On the ETAP run of the [rule sets' example](#rule-sets), with the gene sets of [Gene-set benchmark doses](#gene-set-benchmark-doses):

```python
pods = cp.points_of_departure(etap, gene_sets=pathways, study_rule="lowest", rng=3)
print(pods)
```

```text
PointsOfDeparture of 3 cell types, doses in ug/kg; genes accepted by the rule
    set etap_2024
  1,000 random collections of the gene sets, seed 3
  hepatocyte: 59 genes
    ntp_2018: 0.0244 (set random_76); random collections 0.0374, 100% with a
              value, p = 0.26
    etap_2024: 0.00444 (set random_76); random collections 0.0155, 100% with a
               value, p = 0.039
    5th_percentile: 0.0217
    25th_gene: 2.42
    first_mode: 7.03 (59 genes in its peak)
    lowest_consistent_response_dose: 0.988
  stellate: 34 genes
    ntp_2018: 0.105 (set responding_10); random collections 0.0222, 100% with a
              value, p = 0.77
    etap_2024: 0.0238 (set responding_10); random collections 0.0093, 100% with
               a value, p = 0.68
    5th_percentile: 0.0108
    25th_gene: 4.53
    first_mode: 0.0174 (7 genes in its peak)
    lowest_consistent_response_dose: 0.233
  cholangiocyte: not analysed: the cell type was refused: no vehicle sample is
                 left (3 vehicle samples left out); compare the doses with each
                 other with limma_voom
  study, by the lowest cell type:
    ntp_2018: 0.0244 in hepatocyte (2 of 3 cell types compared)
    etap_2024: 0.00444 in hepatocyte (2 of 3 cell types compared)
    5th_percentile: 0.0108 in stellate (2 of 3 cell types compared)
    25th_gene: 2.42 in hepatocyte (2 of 3 cell types compared)
    first_mode: 0.0174 in stellate (2 of 3 cell types compared)
    lowest_consistent_response_dose: 0.233 in stellate (2 of 3 cell types
        compared)
```

The genes that enter are, under a rule set, those that its table `"rule_set"` accepts at the document's BMR ([NTP's and ETAP's rule sets](#rule-sets)), and otherwise those that pass the gate whose BMD at the first BMR lies below the top dose, whose fit p-value, BMDS's test 4, lies above 0.1 and whose BMDL lies above 0: the checks that both documents make, with a BMDL of 0 read as a bound beyond the search rather than an estimate. The rules:

| Rule | The point of departure | Genes it needs | Source |
| --- | --- | --- | --- |
| `"ntp_2018"` | The median BMD of the active set of lowest median BMD; a median below a tenth of the lowest positive dose is reported as below that tenth, without BMDL or BMDU | 3 in a set, with 5% coverage | @ntp2018, pp. 3, 9 and 11 |
| `"etap_2024"` | The median BMDL of the set of 3 genes or more of lowest median BMD, ties broken by the lowest median BMDL, then the most genes, then the highest coverage; no value when that median BMD lies more than 3-fold below the lowest positive dose | 3 in a set | @usepa2024, Sec. 3.4.5.5 |
| `"5th_percentile"` | One gene's BMD: the gene at the 0-based rank floor(0.05 n) of the n BMDs in ascending order, CytePool's reading of Reardon et al.'s floor(0.05 n), which does not say where counting starts | 25 | @reardon2023 |
| `"25th_gene"` | The 25th lowest BMD | 25 | @reardon2023 |
| `"first_mode"` | The first local maximum of the Gaussian kernel density of the log10 BMDs, with Silverman's bandwidth, R's `bw.nrd0`; the genes of its peak are those below the density's next minimum | 25 | @reardon2023 |
| `"lowest_consistent_response_dose"` | The BMDs in ascending order, split wherever one is at least 1.66 times the one below it; the lowest BMD of the largest group, the lower group on a tie | 25 | @crizer2021, as @reardon2023 modified it |

`rules` names some of them; by default every rule runs, the two gene-set rules only with `gene_sets`. NTP states no rule for tied sets, so its sets are ordered as ETAP orders them, which cannot change the value, since tied sets share their median BMD; the summary names the chosen set with any sets still tied with it, joined by "; ". The four rules without gene sets need 25 genes, the minimum @costa2024 set for the first mode and the percentiles, which CytePool extends to the lowest consistent response dose: below 20 genes, the 5th percentile would be the lowest BMD.

{api}`PointsOfDeparture.summary` has one row per cell type and rule, with the value, its `status`, the `reason` for no value, the cell type's genes that entered (`n_genes_entered`), the chosen set and its medians, the sets that met the rule's criteria (`n_active_gene_sets`), the genes of the first mode's peak (`n_genes_in_first_mode`), the cell type's lowest and top doses, and what random gene sets give ([Random gene sets](#random-gene-sets)); {api}`PointsOfDeparture.table` with `"genes"` lists the genes that entered with their BMDs. The printout counts the features that entered without an id in `id_column`, which are left out, and the genes averaged from several features. Each value has a status:

| `status` | `point_of_departure` |
| --- | --- |
| `"within the doses"` | from the lowest positive dose up to the top dose |
| `"below the lowest dose"` | below the lowest positive dose, an extrapolation from the curves |
| `"below a tenth of the lowest dose"` | NTP's report of a median BMD below a tenth of the lowest positive dose, given as that tenth, a limit |
| `"no value"` | NaN: too few genes or sets, ETAP's case of a median BMD more than 3-fold below the lowest dose, or no gene entered, as in a cell type that a rule set finds inactive |
| `"not analysed"` | NaN: the cell type has no BMDs to read, such as one refused or one without a gate |

In the hepatocytes of the example, 59 genes entered, and the six values span 3.2 log10 units, from 0.00444 ug/kg under ETAP's rule, a median BMDL below the lowest dose of 0.01 ug/kg, to 7.03 ug/kg under the first mode. The 5th percentile, 0.0217, and NTP's rule, 0.0244, read the low end of the BMDs; the lowest consistent response dose, 0.988, the 25th gene, 2.42, and the first mode read their bulk. Both gene-set rules chose `random_76`, one of the random sets, which holds 3 of the 59 genes, 10% of its 30 genes, among the 47 sets that hold 3 genes or more.

{api}`plot_benchmark_doses` draws a cell type's genes as they accumulate along dose, the number of genes whose BMD lies at or below each dose, with each rule's value as a vertical line named in the legend with its value, so that six lines stay legible; NTP's limit is dotted:

```python
from cytepool.plotting import plot_benchmark_doses

ax = plot_benchmark_doses(pods, "hepatocyte")
```

The distribution rules fall where the steps reach their gene: the 5th percentile where the count reaches floor(0.05 n) + 1, the 25th gene where it reaches 25. NTP's line lies at its set's median BMD, wherever along the steps the set's genes lie, and ETAP's at the set's median BMDL, which can lie left of every gene's BMD. Rules of equal value share a line's hue and a legend entry, and a rule without a value has an entry that says so.

(random-gene-sets)=
## Random gene sets

Does a gene-set point of departure say more than the distribution of the BMDs? Random gene sets built to the sizes of real sets gave points of departure within a median absolute fold change of 1.3 to 1.4 of the real sets' under NTP's criteria of 3 genes and 5% coverage [@costa2024]: the lowest median among many sets follows the low end of the BMDs, whatever genes the sets hold. Beside each gene-set rule, {api}`points_of_departure` reads the same rule in random collections, 1,000 by default (`n_random_collections`), which keep the number of sets and each set's measured genes and draw the genes at random, as @costa2024 built theirs:

- each set of a collection draws its measured genes from the measured genes of any set, a pool that @costa2024 do not name and CytePool chooses, so it holds a hypergeometric number k of the K genes that entered among them, and those k are drawn uniformly from the K: the law of drawing the set's genes and keeping those that entered, at the cost of the k alone;
- the rule reads the collection as it reads the real sets, NTP's coverage and limit and ETAP's case of no value included;
- each cell type draws from the seed and the CRC-32 of its name, so its collections depend neither on the other cell types nor on the order of the features.

The summary gives `random_collections_point_of_departure`, the median of the collections' values where at least half of them give one, as @costa2024 report it, which can be NTP's limit of a tenth of the lowest dose; `share_of_random_collections_with_a_value`; and `random_collections_p_value`, (1 + b) / (1 + R) for the b of the R collections whose value is at most the real one. A collection without a value counts as above every value. A collection whose lowest median BMD lies more than 3-fold below the lowest dose, ETAP's case of no value, counts as below every value, since its sets are more potent than any value; a real set in that case gets the share of collections in it as its p-value. A small p-value says that random sets of the same sizes rarely give a value as low; a large one says that random sets of those sizes often give a value as low. The p-value tests a value against random sets, not a set's biology: a set can hold a few genes of low BMD by chance. In the hepatocytes of the example, random collections gave NTP's value of 0.0244 or lower in about a quarter of draws (median 0.0374, p = 0.26), as expected of a set drawn at random; ETAP's value, the same set's median BMDL of 0.00444, lay below most draws' (median 0.0155, p = 0.039), so a low p-value can come from a set drawn at random too.

(point-of-departure-checks)=
## Check a point of departure against the top dose and against noise

Does a point of departure depend on the top dose, and could it come from noise? The top dose moves the rules that read the bulk of the BMDs: in two HepaRG data sets, cyclophosphamide's 5th-percentile tPOD was 0.013 uM from 14 genes at a top concentration of 300 uM, and 804 uM from 394 genes at 10,000 uM [@reardon2023]. With `without_top_dose=True`, {api}`points_of_departure` runs the analysis again without each cell type's top dose, with every setting of the result, and gives the points of departure of those runs as `without_top_dose`, a {api}`PointsOfDeparture` of their own, with statuses, genes and sets:

```python
top = cp.points_of_departure(
    etap, gene_sets=pathways, without_top_dose=True, n_random_collections=0
)
moved = top.without_top_dose.summary
```

Each cell type drops its own top dose, the highest dose of its curves, so the stellate cells, whose dose group at 30 ug/kg kept too few cells, drop 10 ug/kg; a cell type needs 3 treated doses, and a recorded `spline_df` must fit the doses left. In the example, without 30 ug/kg the hepatocytes' 46 genes moved the 25th gene from 2.42 to 0.562, the first mode from 7.03 to 0.056 and the lowest consistent response dose from 0.988 to 0.0114, while NTP's rule moved from 0.0244 to 0.0357: the rules that read the bulk of the BMDs follow the doses tested. The first mode's peak held all 59 genes with the top dose and 17 of the 46 without it, so a small group of low BMDs became the first mode.

{api}`permutation_check` takes a {api}`PointsOfDeparture` and asks whether the true doses give lower points of departure than permuted ones. Each run analyses the cell type again on permuted doses, with every setting of the result, and reads the same rules with the same gene sets, without random collections; {api}`PermutationCheck.points_of_departure` gives for each cell type and rule the true value, how often the runs give one and the p-value (1 + b) / (1 + B), for the b of B runs whose value is at most the true one:

```python
check = cp.permutation_check(pods, n_permutations=20, groups="hepatocyte", rng=1)
check.points_of_departure
```

In the hepatocytes, the gene-set rules gave a value in 1 of the 20 runs, above the true one, and the other rules in none, so each p-value is 1/21, the smallest that 20 runs can give. The runs count as random collections count ([Random gene sets](#random-gene-sets)): a run without a value above every value, and one where ETAP finds the lowest median BMD more than 3-fold below the lowest dose below every value. {api}`PermutationCheck.table` gives each run's `n_genes_entered`: under a rule set the genes it accepts, which can outnumber those the gate passes, and on the gate's path NaN for a run that stopped at the gate with some genes passing. On the gate's path a run whose gate passes fewer genes than the rules need, 3 for a gene-set rule and 25 for the others, stops at the gate; otherwise each run fits curves and bounds for its genes, about 40 s per 10,000 genes on two threads, and a rule set stops a run early only where its ANOVA pre-modelling test passes no gene. In vehicle-only data, BMDExpress's default prefilter gave a 25th-gene tPOD in 93% of runs at 4 mock doses of 6 samples [@lee2024]; on 100 simulated vehicle-only cell types of that design, no cell type got a point of departure by any rule on the gate's path and 3% to 4% under the rule sets, whose ANOVA pre-modelling test stops the others, while the documents' prefilter alone, Williams' trend test with a 1.5-fold change, passed 3 genes or more in every one ([Validation](../validation.md#validation-points-of-departure)).

(leave-one-out-check)=
## Does one sample drive a point of departure?

Would a cell type's point of departure hold without any one of its animals? Genes enter a point of departure through a gate and the checks of their curves, and the rules read the few with the lowest benchmark doses, so a value can rest on genes that one animal's profile pushes through: filtering genes on significance before modelling shifted benchmark doses lower, and filters after the fit can bias the distribution of benchmark doses that the rules read [@webster2015; @obrien2025], so intervals computed from the genes that survived, as if they had been chosen at random, are too narrow. {api}`leave_one_out_check` runs each cell type's whole analysis again without each sample it used, with every setting of the result, its gate, curves and benchmark responses or rule set, and its seed and batch, reads the same rules with the same gene sets in each run, and gives how far each point of departure moves and without which sample. On the points of departure of the [example above](#points-of-departure):

```python
check = cp.leave_one_out_check(pods, groups="hepatocyte")
print(check)
```

```text
LeaveOneOutCheck of points of departure, genes accepted by the rule set
    etap_2024: 1 cell type, 1 checked; each run leaves out one sample
  hepatocyte: 27 runs, each without one sample
    ntp_2018: 0.0244; without one sample, lowest 0.0131 (-0.27) without d2_r2 at
              0.03 ug/kg, highest 0.0501 (+0.31) without d2_r3 at 0.03 ug/kg; a
              value in 24 of 27 runs; no value without d0_r1, d0_r2 or d0_r3 at
              0 ug/kg: not modelled: 2 passing vehicle samples, ETAP needs 3
    etap_2024: 0.00444; without one sample, lowest 0.00365 (-0.08) without d6_r2
               at 3 ug/kg, highest 0.0249 (+0.75) without d1_r1 at 0.01 ug/kg; a
               value in 24 of 27 runs; no value without d0_r1, d0_r2 or d0_r3 at
               0 ug/kg: not modelled: 2 passing vehicle samples, ETAP needs 3
    5th_percentile: 0.0217; without one sample, lowest 0.0125 (-0.24) without
                    d3_r1 at 0.1 ug/kg, highest 0.0436 (+0.30) without d2_r3 at
                    0.03 ug/kg; a value in 24 of 27 runs; no value without
                    d0_r1, d0_r2 or d0_r3 at 0 ug/kg: not modelled: 2 passing
                    vehicle samples, ETAP needs 3
    25th_gene: 2.42; without one sample, lowest 1.29 (-0.27) without d7_r3 at 10
               ug/kg, highest 2.74 (+0.05) without d4_r1 at 0.3 ug/kg; a value
               in 24 of 27 runs; no value without d0_r1, d0_r2 or d0_r3 at 0
               ug/kg: not modelled: 2 passing vehicle samples, ETAP needs 3
    first_mode: 7.03; without one sample, lowest 0.323 (-1.34) without d5_r3 at
                1 ug/kg, highest 12.8 (+0.26) without d5_r2 at 1 ug/kg; a value
                in 24 of 27 runs; no value without d0_r1, d0_r2 or d0_r3 at 0
                ug/kg: not modelled: 2 passing vehicle samples, ETAP needs 3
    lowest_consistent_response_dose: 0.988; without one sample, lowest 0.0753
        (-1.12) without d4_r1 at 0.3 ug/kg, highest 8.62 (+0.94) without d5_r1
        at 1 ug/kg; a value in 24 of 27 runs; no value without d0_r1, d0_r2 or
        d0_r3 at 0 ug/kg: not modelled: 2 passing vehicle samples, ETAP needs 3
```

Each value is followed by the lowest and the highest value of the runs, each with its change from the value in log10 units and the sample whose run gave it. In the hepatocytes, the three runs without a vehicle sample read no genes: ETAP does not model a cell type of fewer than 3 passing vehicle samples, and the series has 3. Without any one of the other samples, the 5th percentile and NTP's rule moved by at most 0.31 log10 units and ETAP's rule by up to 0.75, without d1_r1, one of the three animals at the lowest dose; the first mode fell by 1.34 log10 units without d5_r3 and the lowest consistent response dose by 1.12 without d4_r1, since both read where the BMDs bunch or break, which a few genes entering or leaving can move.

The check is a {api}`LeaveOneOutCheck`, and {api}`LeaveOneOutCheck.summary` has one row per cell type and rule:

| Column | What it holds |
| --- | --- |
| `group_id`, `rule` | The cell type and the rule |
| `checked`, `reason` | Whether the cell type ran without each sample, and why not |
| `point_of_departure` | The value checked |
| `n_runs` | The samples left out, one run each |
| `share_of_runs_with_a_point_of_departure` | The runs with a finite value over all runs |
| `lowest_point_of_departure`, `highest_point_of_departure` | The lowest and the highest value of the runs |
| `samples_left_out_at_lowest`, `samples_left_out_at_highest` | The sample left out in the run of each end, tied samples joined by "; " |

A value is NaN without one, and -inf where ETAP gives no value because the lowest median BMD lies more than 3-fold below the lowest dose: a potency below the doses, which counts below every value, as random collections count it, and which the printout writes in words. {api}`LeaveOneOutCheck.table` gives one row per run: the sample left out and its dose, the genes through the gate and those that entered, the lowest and top dose of the run's curves, the reason a run read no genes or was not made, and each rule's value.

A sample whose run moves a value much more than the others, or removes it, is the one to inspect: its cells and counts, its profile in {api}`plot_dose_response`, and the study's records of that animal. Leave it out only for a reason recorded apart from the value, since choosing samples by the value their absence gives moves the value towards the end chosen. Runs that change the design read as the analysis would: under ETAP a run without one of 3 vehicle samples is not modelled, and a run without either sample of a pair drops that dose, so the two runs are one analysis, with the same values and both samples named at an end. Such runs show how close the design sits to the rule set's minimums, which {api}`check_dose_design` reports without any run, and the runs' `lowest_dose` and `top_dose` show which ones changed the doses. A run whose remaining doses cannot hold a recorded `spline_df`, or the gate's spline or MCP test, is not made and counts as a run without a value, with the reason.

Each sample is taken as one replicate, a profile of one animal or well; several libraries of one animal would each be left out alone, which understates the animal's influence. A cell type of n samples costs n + 1 analyses of it, the run with every sample first, which must give the points of departure again: the 28 runs here took about 100 s on two threads. `samples` runs the samples named alone, such as animals that quality control flagged.

The range of the runs is no confidence interval. Leaving out one sample measures that sample's influence through every stage, the gate's calls included, and not the spread of repeated studies: for a smooth estimate, leave-one-out values spread sqrt(n)/(n - 1) times as much as repeated studies, 0.20 at 27 samples, and the jackknife scales them up by (n - 1)/sqrt(n), 5.0 at 27, while points of departure jump as genes cross the gate and the rules' cut-offs. On 12 repeated simulated series of 9 dose groups x 3 with one truth, the leave-one-out values of 6 of them spread 0.21 to 1.05 times as much as the 12 series' values, by rule and series, so a jackknife standard error would have overstated the series' SD 1.1- to 5.2-fold, and the runs' range held the median of the 12 series in 30 of 36 cases of rule and series ([Validation](../validation.md#validation-leave-one-out-check)). Resampling did not give intervals there either: bootstrap draws of each dose's replicates passed 2.19 times as many genes through the gate, since duplicated profiles shrink each dose group's variance and count as independent samples, and subsets of 2 of the 3 replicates per dose passed 17% fewer, a smaller study, while the leave-one-out runs, each an analysis of real, independent samples whose gate keeps its error control, passed from 18 fewer genes to 6 more than their series' 136 to 160. Subsampling a quail liver study of 11 dose groups and 5 replicates 637 ways, @ewald2022 found that points of departure varied more than tenfold across designs and depended more on the doses' range and spacing than on the replicates: a check of single samples covers the axis that moved them least there, and `without_top_dose=True` covers the top dose ([Check a point of departure against the top dose and against noise](#point-of-departure-checks)).

(point-of-departure-evidence)=
## How a cell type's point of departure is checked

How far can a cell type's point of departure be trusted? Four kinds of evidence support a transcriptomic point of departure, and the first three carry over to cell types.

- **Simulation with known truth.** Series drawn from known curves say how often a value lands near the truth at a design. CytePool's simulator draws them ({api}`simulate_dose_series`), and the calibration study gives the error rates, the recovery of shapes and the coverage of the bounds at 4 and 9 dose groups with 2 and 3 replicates ([Validation](../validation.md#validation-dose-response-calibration)).
- **Null data and permutations.** Series in which no gene responds say how often a pipeline invents a value, and permuted doses do the same within a real series: on 100 simulated vehicle-only cell types no rule gave a value on the gate's path and 3% to 4% did under the rule sets, and {api}`permutation_check` runs the same check on a user's data ([Check a point of departure against the top dose and against noise](#point-of-departure-checks)). The organoids of GSE335985, where @trovo2026 found no change, give no gene through the gate and no value under any rule ([Validation](../validation.md#validation-tcdd-liver-dose-response)).
- **Public benchmark series.** The bulk reference is BMDExpress on GSE147072, which the rule sets reproduce ([NTP's and ETAP's rule sets](#rule-sets)); per cell type the reference is the TCDD liver series of @nault2023, where the published composition changes and AhR responses come back ([Validation](../validation.md#validation-tcdd-liver-dose-response)).
- **Agreement with apical endpoints.** For bulk tissue this is the field's acceptance criterion: transcriptional points of departure track apical ones within about a factor of ten across chemicals and rules [@farmahin2017; @thomas2013]. No apical endpoint is measured per cell type, so this kind of evidence has no direct counterpart, and two indirect tests stand in its place.

The first indirect test pools every cell type per animal and compares the pooled value with the bulk value of the same tissue. On the TCDD livers, with bulk RNA of the same livers in GSE203302 [@orlowska2022], the pooled nuclei and the bulk samples give points of departure 0.30 and 0.43 log10 units apart under ETAP's and NTP's rule sets on the vehicle and the 7 doses both series hold, and the two series' fold changes at the top dose correlate at r = 0.82. The second asks whether the most sensitive cell type is the one whose lesions the tissue shows. The doses of the TCDD series were chosen to give lipid accumulation at 0.3 ug/kg and above, inflammation at 3 and fibrosis at 30, and steatosis and inflammation start in the periportal region [@nault2023]: every cell type's value lies below 0.3 ug/kg under ETAP's rule set, and the central hepatocytes give a lower value than the portal ones, so the ordering of cell types does not place the lesion. The series reports no histopathology of its own, so the comparison rests on the doses the paper cites for this regimen.

Read a cell type's point of departure as an order-of-magnitude estimate of where that cell type starts to respond, checked against the top dose and against permuted doses, with {api}`leave_one_out_check` asking whether one sample carries it ([Does one sample drive a point of departure?](#leave-one-out-check)), and not as a statement about which cell type the tissue's pathology comes from.

(study-point-of-departure)=
## A value for the study

How do cell types combine into one value? No document says. ETAP's rule across tissues and sexes is the nearest precedent: it takes the lowest median BMD across all tissues and both sexes, with the same ties, and that class's median BMDL [@usepa2024]. `study_rule="lowest"` applies that rule across cell types, and for the other rules takes the lowest cell type's value, the first in the result's order on a tie; NTP's rule takes the cell type whose chosen set has the lowest median BMD, with that cell type's limit. `study` has one row per rule with the value, its status, the cell type and set it comes from, `n_cell_types`, the cell types of the analysis, and `n_cell_types_compared`, the cell types whose chosen sets, or values for the other rules, the rule compared. In the example, the cholangiocytes were refused, so each rule compared 2 of the 3 cell types: the gene-set rules and the 25th gene took the hepatocytes' values, and the 5th percentile, the first mode and the lowest consistent response dose the stellate cells', at 0.0108, 0.0174 and 0.233 ug/kg.

No value for the study is given by default. A minimum over more cell types is lower in expectation, so annotating more cell types lowers it even where the biology does not change, and the counts say over how many cell types the minimum ran. A cell type's point of departure applies a document's workflow to one stratum of the study; ETAP does not say whether an analysis per cell type counts as a modification of its standard methods, so report one as an analysis outside the standard methods, not as an ETAP.

(dose-response-records)=
## Record each cell type's analysis

What does a reviewer need to judge a cell type's point of departure and repeat it? The OECD Omics Reporting Framework lists what a benchmark-dose analysis of omics data reports, in the 31 items of its module 4.3, from the input data and the software to the models, the benchmark responses and the files handed over [@oecd2023], and ETAP reports carry it as an appendix [@usepa2024]. The module has no field for what a pseudobulk analysis adds, such as the cells pooled per profile, voom's weights and the moderation's prior, and the framework has no module for single-cell data [@mitchell2025]. {api}`write_dose_response_records` writes one new directory with a dose-response record of each cell type in the shape of module 4.3, the tables behind the records, a methods paragraph with its references, and a manifest that lists every file with its description, rows, columns and SHA-256:

```python
manifest = cp.write_dose_response_records(
    etap,
    "records",
    points_of_departure=pods,
    study_conditions={"species": "mouse, simulated", "tissue": "liver"},
)
record = etap.record("hepatocyte", points_of_departure=pods)
print(etap.methods_text(points_of_departure=pods))
```

In the example the directory holds 12 files besides the manifest: the methods paragraph, the records of the 3 cell types, and 8 tab-separated tables, from the 81 rows of `samples.tsv`, one per sample and cell type, to the 1,416 of `rule_set.tsv`. {api}`DoseResponseResult.record` gives one cell type's record and {api}`DoseResponseResult.methods_text` the paragraph. Each record answers OECD's items by number, with what the run did or `"NA"` and the reason where it did not take a step, the framework's own convention: the hepatocytes' record leaves only model averaging, item 4.3.5.4, not applicable, and the refused cholangiocytes' leaves the tests and the curves. A record adds the cells and counts of each dose group's profiles, the run time of each stage, the computer and libraries that ran it, and `rerun`, every argument that runs the analysis again ([Dose-response record files](../reference/dose_response_records.md#dose-response-rerun)).

`r_odaf` states which rules of the Regulatory Omics Data Analysis Framework (R-ODAF) the run meets [@verheijen2022]. R-ODAF's checks of each sample's reads need the sequencing libraries, which a cube does not hold, so they are not assessed; its three filters of genes, relevance, spurious spikes and the third quartile, are checked on the genes the run selected, each treated dose against the vehicle, with the thresholds that [R-ODAF's rules](../reference/dose_response_records.md#dose-response-record-r-odaf) gives. In the hepatocytes all 108 genes that pass ETAP's prefilter meet the three filters; in the stellate cells, 2 of the 61 fail the spike rule. A filter that is not met names, in `selected_failing`, the genes that R-ODAF would drop: plot them with {api}`plot_dose_response` and check whether a point of departure rests on them. The record applies none of these filters and does not change the run.

Under a rule set, `rule_set` lists the departures from the document's methods: for ETAP, each unmet minimum, such as the example's 3 animals per dose group where ETAP asks for 4, each step CytePool does not apply, and the analysis of a cell type's pseudobulk profiles in place of bulk RNA of the tissue. It quotes ETAP's rule that an assessment with substantive modifications of the standardized methods also receives independent external peer review [@usepa2024], and leaves the judgement of whether these departures are such modifications to EPA. `study_conditions` sets what the analyst states about the study (species, strain, sex, age, route, exposure, tissue) beside ETAP's conditions.

(potency-defaults)=
## Defaults and choices

- **The BMR.** None by default: `bmr` names it, as the guidance disagrees ([Benchmark doses](#benchmark-doses)); the 1 SD BMD is always added.
- **The SD of an SD-based BMR.** The curve's, as BMDS and BMDExpress estimate it, inside the bounds' profile.
- **The model.** Each gene's model of lowest AICc, one model per gene as in BMDS's, NTP's and ETAP's workflows; `model=` names one model for every gene, `selection="bmds_2026"` takes BMDS's recommended model and a rule set its document's choice. `averaging="akaike"` averages the set's models instead, with bootstrap bounds from 1,000 resamples for the genes that pass the gate; it is not the default, since it costs a fit of the set per resample and the guidance's own workflows choose one model.
- **Bounds.** One-sided 95% profile-likelihood bounds; none for cell types that support only description, and {api}`benchmark_doses` refuses them for curves of dose groups without replicates.
- **The search.** From a hundredth of the lowest positive dose to 50 times the top dose, and to the top dose for averaged curves.
- **Variance.** That of the curves: constant, which the release grid leaves as it is. The weighted and moderated modes' BMDLs covered the true benchmark dose at most 8 points more often than constant variance, and by less than a point in six of the twelve designs; they reached the 93% that a change of default asks for only at 3 dose groups in duplicate, where the fitted models contain lines alone ([Curves of named models](dose_response.md#dose-response-model-curves)). The curves are functions of dose, so the offset of a vehicle on the axis changes no BMD.
- **Target doses.** Read when asked for, on the averaged curves under `averaging="akaike"` and on the best curves otherwise, with two-sided 95% bootstrap intervals from the result's resamples; none for cell types that support only description.
- **EC50s.** Those of the set's Hill curve, for every gene it was fitted to, with two-sided 95% profile-likelihood intervals at GraphPad's F threshold, the Hill slope in GraphPad's sign, and two doses beyond each bend, the vehicle not counted, as the reporting rule. Intervals need replicates within dose groups; `intervals=False` gives the EC50s alone.
- **Potency compared between cell types.** The three fits for every gene, since the shape tests say which to read; two-sided 95% intervals and tests on F(1, df), df the smallest of the two cell types' degrees of freedom and, with shared samples, of the correlation's: under constant variance each cell type's pooled within-group variance on n - K, where the EC50s' own intervals read the curve's residual variance on n - 4, since nested fits read one covariance and the paired difference of two means is exact on n - K; the result's variance mode; the genes named, Benjamini-Hochberg within each fit; no equivalence test unless a margin is given, and no ratio for the study.
- **Points of departure.** Every rule the inputs allow, side by side, since no rule is agreed; under a rule set the genes it accepts, and otherwise the genes that pass the gate with the documents' shared checks; 1,000 random collections beside the gene-set rules; no run without the top dose and no value for the study unless asked for.
- **Leave-one-out check.** Every sample each cell type used, one at a time, with every setting of the result, its seed and batch included; the run with every sample first, which must give the points of departure again.
- **Records.** A new directory for each run, never written over an existing one; a record of every cell type checked, refused ones included, with `"NA"` and the reason where a step did not run; R-ODAF's filters checked on the genes the run selected, not applied.

(potency-limits)=
## Limits and differences

- **The chosen model.** The bounds condition on the model chosen by AICc and on the direction of its change at the BMD, as BMDS's do, and so miss the uncertainty of the choice: on simulated series of 9 dose groups x 3, the BMDLs of a 1.1-fold change held the true BMD of 75% of the genes whose true shape lies in the `"epa"` set and whose true BMD lies within the doses, 86% where the chosen model contains the true shape and 72% where it does not ([Validation](../validation.md#validation-dose-response-calibration)). Bootstrap bounds, which refit every model in each resample, carry the doubt about the choice ([Curves averaged over models](#averaged-curves)). No kind of bound reaches the 95% it claims: over the twelve designs of the release grid, 3 to 9 dose groups in 2 to 4 replicates, the profile BMDLs of the chosen model held the true benchmark dose for 73% to 92% of the genes admitted, the bootstrap bounds of the best model chosen again in each resample for 84% to 92% and those of the averaged curves for 80% to 89%, with the weighted and moderated modes at most 8 points above constant variance, and within a point of it in half of them. Coverage is highest at 3 dose groups, where the fitted models contain only lines and the admitted genes are those whose true curve is a line; among the other ladders it rises with the dose groups and the replicates, and it does not move with the cells per profile ([Validation](../validation.md#validation-dose-response-calibration)).
- **Averaging depends on the set.** An averaged curve is an average over the set's models, so a set without the true shape averages curves that all miss it, and a model whose AICc ties with another counts twice where a set holds two forms of one curve. Its weights are AICc's, where DoseFinding's `MCPMod` weighs by AIC and `maFitMod` chooses one model per resample by its gAIC and takes the median of the curves; in the weighted and moderated modes the AICc counts the samples while the likelihood is of the K dose-group means. MCP-Mod fits only the shapes its test step finds; here every model of the set is fitted and weighted, and a model without support gets little weight.
- **Bootstrap bounds at a few replicates.** Bootstrap BMDLs, of averaged curves or of the best model chosen again in each resample, hold the true BMD less often than the 95% they claim at 3 and 2 replicates ([Curves averaged over models](#averaged-curves) gives the numbers), and the intervals of target doses on averaged `"dosefinding"` curves held the true target dose of 93.2% and 90.2% of genes whose shape the set holds, against 95% ([Validation](../validation.md#validation-dose-response-calibration)).
- **Few replicates.** The chi-square threshold is approximate at a few replicates, even when the model is right: for Hill curves with normal errors and the Hill model named, at 9 dose groups x 3, the BMDLs of a change of 0.5 held the true BMD in 92.4% of datasets, the BMDUs in 90.4% and BMDL to BMDU in 82.8%, against 95%, 95% and 90%; at 8 replicates, 93.5%, 93.4% and 86.8% ([Validation](../validation.md#validation-dose-response-calibration)). On straight lines the SD-based BMDU covers less than the absolute one, as [the SD inside the profile](#benchmark-dose-bounds) says.
- **Bells.** The profile constrains the change at a dose, not the first crossing, so the BMDU of a bell can extend beyond its peak, where the curve reaches the BMR a second time.
- **Parameters at bounds.** The chi-square threshold is approximate where a parameter of the profiled curve sits at a bound, as Hill's exponent at 18 does for step-like responses.
- **The fit p-value.** The flag sets read test 4, as BMDS, BMDExpress, NTP and ETAP do; it rejects a correct curve more often than `lack_of_fit_p_value`, the F-test, at a few replicates: for a correct straight line at 9 doses x 3, 25% of the time where the F-test does 10% ([Curves of named models](dose_response.md#dose-response-model-curves)). Read `lack_of_fit_p_value` for a test at its nominal level. Where a parameter sits at a bound, BMDS's default count gives test 4 more degrees of freedom than CytePool's, so its check of fit can pass a curve that CytePool's fails.
- **BMDS's own rules.** `"bmds_2026"` follows the default rules that pybmds 25.2 runs, which differ from BMDS's user guide: the guide warns at BMD/BMDL > 5 rather than 3 and when the BMDU is not computed, and leaves out the vehicle's scaled residual [@usepa2026b].
- **References.** DRomics' SD has n - p in its denominator, BMDS's and CytePool's n; BMDS reports BMDs beyond 50 times the top dose that CytePool gives as not reached; pybmds's bound search can stop short of the threshold ([Validation](../validation.md#validation-benchmark-doses)). DoseFinding's `TD` extrapolates beyond 50 times the top dose, where CytePool's target doses are not reached, and below a hundredth of the lowest dose, where CytePool gives that dose; DoseFinding's `fitMod` stopped above CytePool's minimum for 30 of 232 fits ([Validation](../validation.md#validation-model-averaging)).
- **The beta model.** `"dosefinding"` holds DoseFinding's quadratic in the place of its beta model, whose scale is fixed at 1.2 times the top dose rather than fitted; on log-spaced doses the quadratic follows trends at the top doses, and a response that rises and falls within a log ladder is a curve of `"dromics"` ([The models of each set](dose_response.md#dose-curve-sets)).
- **The vehicle's SD.** ETAP's text defines the 1.349 SD as the vehicle replicates' SD, and `rules="etap_2024"` gives the BMD at that SD beside BMDExpress's ([NTP's and ETAP's rule sets](#rule-sets)), without bounds: under constant variance the vehicle's SD and the curve's estimate the same SD, so no likelihood holds the vehicle's fixed, and bounds that held it fixed covered the true BMD less often than stated ([Bounds by profile likelihood](#benchmark-dose-bounds)).
- **BMDS 2's fits.** BMDExpress runs BMDS 2's programs, which often stop short of a model's maximum, exponential 3 and 5 most of all, so on the rat livers of @gwinn2020 the rule sets' choice on CytePool's fits named BMDExpress's model for 73% to 75% of the probes, near FastBMD's 76% [@ewald2021], and on BMDExpress's own fits for every probe ([Validation](../validation.md#validation-toxicology-rule-sets)). Exponential 4 and 5 keep c at most 1,000, as in `"epa"`, where BMDS 2 leaves it free and can take it further on log2(CPM + 1) values whose vehicle level lies near 0.
- **Williams' p-values.** A p-value near 0.05 has a Monte Carlo SD of about 0.003 at 10,000 permutations, so a gene near the threshold can pass the prefilter at one seed and not at another, and BMDExpress fixes a seed of its own: on the rat livers, the rule sets' prefilter calls agreed with BMDExpress's for 99.7% of the probes.
- **Relative BMRs.** A share of a log2 level has no meaning for expression, and log2 CPM can be 0 or negative; a relative change of expression is an absolute BMR on log2 values.
- **Flags.** Each set is a convention of its guidance, without error control [@efsa2022].
- **Loss ranges.** A loss range starts at an abundance BMDL, which held the true BMD less often than it claims on simulated series ([Composition along dose](composition.md#composition-along-dose)); a BMDL above the true one starts the range late and flags fewer BMDs, and a fall that the abundance's gate misses starts none.
- **EC50 intervals given the Hill curve.** An interval assumes the Hill curve's shape: a response of another shape, such as a bell, gets the EC50 of the Hill curve that fits it best, whose interval says nothing of the misfit; read `best_model` and the curves' lack-of-fit p-values beside it.
- **Low counts.** The prior counts of log-CPM values compress the observed changes of genes with few counts, so their plateaus lie closer together than the true ones, and their EC50s and slopes move with them; the compression differs between cell types of different depth, so two cell types' curves of such a gene can differ in shape and size without a difference in the response.
- **EC50 intervals at a few replicates.** GraphPad's F interval is exact only for a curve linear in its parameters, and the Hill curve is not linear in its EC50 and slope: with normal errors at 9 dose groups × 2 or 3, the intervals of EC50s midway along the doses held the truth in about 93% of genes, against 95% ([Intervals for EC50s](#ec50-intervals)).
- **Steep curves.** The profile holds the slope at or below 18, as the fit does, where Prism's slope has no bound. For a step between two doses the data cannot place the EC50 within the gap: with an unbounded slope, every EC50 in the gap fits as well. The bounded slope cuts off the gap's outer parts, so a step between doses 3 and 10 got the interval [3.17, 9.54], and a true step just above dose 3 falls outside it. Where `hill_slope` sits at its bound, read the interval as at least the gap between the doses around the EC50.
- **Thresholds of the two potencies.** Under constant variance BMD bounds read chi-square and EC50 intervals F, each as its community's tool reads it: BMDS for BMDs, Prism for EC50s. At few samples F's interval is the wider.
- **drc.** drc's `LL.4` stopped below CytePool's maximum for 16 of 23 genes of the validation, 10 of them steep curves whose slope CytePool holds at its bound of 18 ([Validation](../validation.md#validation-ec50)).
- **Shared shapes on omics data.** The parallel-curve model of relative potency comes from single endpoints [@slob2002], and whether cell types share a gene's curve shape is untested across omics data [@slob2025], so every comparison also prints the shared slope and free shapes, with the tests between them.
- **The correlation of one gene.** ρ is each gene's own, estimated on τ degrees of freedom, 15 in the livers of the guide: a single gene's estimate carries a standard error of about 0.27 on Fisher's scale there, against a spread between genes several times as wide, so no correlation is shared between genes; borrowing strength across genes, as empirical Bayes does for variances, is not implemented.
- **Misfit is not absorbed.** No factor scales the covariance by a lack of fit, as the weighted mode's EC50 intervals do not: a row whose lack-of-fit p lies below 0.1 gives an approximate ratio, and the covariance between the cell types passes one cell type's misfit into the other's EC50s ([Three fits and which one to read](#potency-between-cell-types)).
- **Ratios at bounds.** A ratio whose fit has a parameter at a bound is a limit: a step's EC50 sits anywhere between two doses, and an EC50 at the end of its range is not an estimate.
- **Coverage of EC50 ratios.** At the vehicle and 8 half-log doses x 3, with changes of 6 to 12 SDs, the shared shape's intervals held the true ratio in 94.2% to 95.8% of genes at correlations of 0 to 0.9, and its test of equal potency rejected a true ratio of 1 in 5.9%. The shared fits' test exceeds its level where the curves are weakly determined: at a true ratio of 1, the shared shape's rejected in 6.1% of 900 genes at 2 replicates, 6.6% at 5 doses and 12.2% with changes of 2 to 4 SDs, and the shared slope's in 6.0%, 5.8% and 10.5%, while the free shapes' rejected in 3.3%, 2.7% and 0.7%; the intervals' coverage at a ratio of 1 falls by as much ([Validation](../validation.md#validation-potency-comparison)). For weak responses, read a shared fit's p-value near 0.05 as borderline, or test equal potency with the free shapes' p-value, which keeps its level at the cost of power; choosing the row by the shape tests moves the coverage too ([Three fits and which one to read](#potency-between-cell-types)).
- **Comparisons not implemented.** The equivalence of two whole curves over the dose range [@dette2018], potencies between results or dose metrics, and a ratio for the study.
- **The range of a leave-one-out check.** The runs show each sample's influence, not the spread of repeated studies: on 12 repeated simulated series of 9 dose groups x 3, the runs' range was 0.36 to 1.28 times the range of the 12 series, by rule and series ([Does one sample drive a point of departure?](#leave-one-out-check)). Under a rule set Williams' permutations, and under averaging the bootstrap of bounds, add Monte Carlo error to each run: under ETAP, 6 seeds of the permutations left five rules' values unchanged and gave the first mode an SD of 0.35 log10 units, near the 0.40 of its leave-one-out values ([Validation](../validation.md#validation-leave-one-out-check)).
- **Rules of points of departure.** The rules read different parts of the BMDs, so their values differ by orders of magnitude on the same genes ([Points of departure](#points-of-departure)); give the rule with every value. Agreement is good only where the signal is strong: among molecules with at least 300 responsive probe sets, all rules agreed within 4-fold for 90% [@costa2024].
- **Gene-set rules.** The lowest median among many sets follows the low end of the BMDs, so a gene-set point of departure depends on the number and sizes of the sets as much as on their genes; read the random collections beside it ([Random gene sets](#random-gene-sets)).
- **How many genes entered.** The 5th percentile, the 25th gene and the first mode depend on how many genes entered, which grows with the top dose and the replicates, so compare them between cell types or studies with `n_genes_entered` beside them.
- **The first mode.** The bandwidth is R's default, Silverman's rule of thumb; @costa2024 took the Sheather-Jones bandwidth with a floor of 0.015 log10 units and a minimum density of 5.5%, whose scale the text does not state, so their first mode is not reproduced. A few genes can form the first mode, as Reardon et al.'s definition allows, and on measured data they often do: on CytePool's fits of the livers of DE-71 [@gwinn2020], the first mode was 0.282 mg/kg under NTP's rule set and 0.453 under ETAP's, below their 5th percentiles of 9.2 and 3.65, from a peak of 5 of 416 genes and 11 of 464 ([Validation](../validation.md#validation-points-of-departure)). Read `n_genes_in_first_mode` beside the value.
- **No apical endpoint per cell type.** Transcriptional points of departure are judged against the doses at which lesions appear, and no lesion is measured per cell type, so a cell type's value is checked by two indirect tests instead ([How a cell type's point of departure is checked](#point-of-departure-evidence)): all cell types pooled against bulk RNA of the same tissue, which on TCDD-treated mouse livers lay within a factor of 3 on the doses both series share and a factor of 9 on the 19 livers both sequenced, and whether the most sensitive cell type is the one whose lesions the tissue shows, which those livers cannot answer, since the two hepatocyte zones' values differ by less than either moves when the top dose is left out.
- **Cell types.** A point of departure per cell type applies a document's workflow to one stratum of the study, which no document addresses; it is not an ETAP ([A value for the study](#study-point-of-departure)).
- **R-ODAF's sample checks.** Read depth, base quality, alignment and outliers on a PCA plot are properties of the sequencing libraries or a judgement, which a cube does not hold, so a record states them not assessed. {api}`dose_response` calls genes by limma's moderated tests rather than DESeq2's Wald test, so that row reads `"differs"`; the FDR row is met when the gate's FDR is at most 0.01, and not under a rule set, whose prefilter reads Williams' p-value unadjusted.

(potency-checks)=
## Checks and further reading

Benchmark doses and their bounds are compared with DRomics, pybmds, scipy and mpmath, run as separate programs on the same inputs, and the flag sets with the same rules coded in R ([Validation](#validation-benchmark-doses)); their coverage of true BMDs is in [the calibration](#validation-dose-response-calibration). The rule sets are compared with BMDExpress 2.30.520 on the rat liver counts of @gwinn2020, and BMDS's recommended model with pybmds 25.2 ([Validation](#validation-toxicology-rule-sets)). EC50 intervals are compared with the documented profile computed by mpmath, the Hill slope's sign with drc and the map to GraphPad's equation with the equation itself ([Validation](#validation-ec50)). Akaike weights are compared with MuMIn's, averaged curves and their BMDs with R's arithmetic, `"dosefinding"`'s fits and target doses with DoseFinding's `fitMod` and `TD`, and the bootstrap with `bFitMod`'s draws and R's percentiles of its own averaged resamples ([Validation](#validation-model-averaging)). The roll-up into gene sets is compared with BMDExpress's category analysis and DRomics, the rules and the study rule with the same rules coded in R, and the random collections with sets that R draws whole ([Validation](#validation-points-of-departure)). The records' items are compared with module 4.3's numbers and titles extracted from the framework's PDF, the statement on R-ODAF's filters with the filters coded in R from the paper and with Health Canada's relevance filter, and the written tables, reruns and files with the result's own ([Validation](#validation-dose-response-records)). The flags of {api}`cell_loss_flags` are compared with their rule coded in R ([Validation](#validation-composition-dose-response)). Each run of {api}`leave_one_out_check` is compared with limma run without the sample and with the analysis that the script runs on the series without it, ETAP's minimums in the runs and the check's summary with the same rules coded in R, and the spread of the runs with that of repeated series ([Validation](#validation-leave-one-out-check)). The covariance of {api}`compare_potency` is compared with R's multivariate linear model and with its formula coded in R, and by simulation; its fits, intervals and tests with scipy's from the documented model and drc's joint fits; its coverage, size and equivalence test with the truth of simulated pairs of cell types ([Validation](#validation-potency-comparison)).

Further reading:

- @crump1984 defined the benchmark dose.
- @usepa2012 sets out benchmark dose modelling, with the 1 SD comparison and profile-likelihood bounds.
- @moerbeek2004 compared the coverage of profile-likelihood, delta-method and bootstrap bounds of BMDs.
- @buckland1997 set out why model selection belongs to inference, @burnham2002 the Akaike weights, @wheeler2007 the coverage of model-averaged BMDLs and @aerts2020 the averaging of curves for continuous and binary endpoints.
- @pinheiro2014 generalized MCP-Mod's modelling step and its target dose to estimates and their covariance, which DoseFinding implements [@bornkamp2026].
- @thomas2007 argued for 1.349 SD as the BMR of genes whose adverse direction is unknown.
- @efsa2022 gives EFSA's guidance on benchmark dose modelling and its indicators; @fieller1954 derived the exact bound of a ratio.
- @neubig2003 define potency, efficacy and the Hill slope for pharmacology; @sebaugh2011 sets out how to estimate and report EC50s, and @sebaugh2003 defines the bend points.
- @venzon1988 search for the ends of profile-likelihood intervals, as GraphPad Prism does [@graphpad2026].
- @slob2002 sets out relative potency between subgroups by shared curve shapes, @ritz2006 relative potency where curves are not similar, and @zellner1962 the regressions whose errors correlate across equations; @schuirmann1987 and @berger1996 the two one-sided tests of equivalence, and @dette2018 the equivalence of whole curves.
- @reardon2023 compared rules of transcriptomic points of departure on the same benchmark concentrations, @crizer2021 defined the lowest consistent response dose, and @costa2024 compared gene-set and distribution rules against random gene sets.
- @webster2015 showed that filtering genes on significance before modelling moves benchmark doses and points of departure, @obrien2025 reviewed the workflows of transcriptomic points of departure and their gaps, uncertainty among them, and @ewald2022 subsampled one study 637 ways to see what its points of departure depend on.
- @oecd2023 sets out what an omics study reports for regulatory use, and @verheijen2022 R-ODAF's rules for RNA-seq data.

[Gene-set tests](gene_set_tests.md) begins the part that turns the results for genes into results for pathways and regulators.
