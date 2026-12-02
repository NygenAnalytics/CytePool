# Third-party notices

CytePool is distributed under the BSD 3-Clause license (see [LICENSE](LICENSE)). This file records material adapted from other permissively licensed projects, and the source and license of every dataset used by the tests, the validation scripts or the documentation. Methods, formulas and coefficients taken from papers, books and specifications are cited in the `References` section of the module that implements them, not here.

## Adapted material

### MyST book theme

- Source: <https://github.com/jupyter-book/myst-theme>
- Copyright (c) 2023 Executable Books.
- License: MIT
- Used in: `docs/build_docs.py` adjusts the documentation theme so navigation sections are expanded in the initial page and remain expanded when browser code starts.

### PyDESeq2

`cytepool/stats/deseq2.py` takes from PyDESeq2 0.5.4 (https://github.com/owkin/PyDESeq2, `pydeseq2/utils.py`) the constants and structure of the robust dispersion behind Cook's distances (`trimmed_cell_variance`, `trimmed_variance`, `robust_method_of_moments_disp`: trimmed fractions 1/3, 1/4 and 1/8 with scales 2.04, 1.86 and 1.51 by group size, the maximum over design cells, and the floor 0.04), and its rough dispersions follow `fit_rough_dispersions` and `fit_moments_dispersions`. Where the parametric dispersion trend does not converge with positive coefficients, it uses the mean trend with a warning, as `DeseqDataSet._fit_parametric_dispersion_trend` (`pydeseq2/dds.py`) does. PyDESeq2 is described in Muzellec B, Telenczuk M, Cabeli V, Andreux M (2023). PyDESeq2: a python package for bulk RNA-seq differential expression analysis. Bioinformatics 39, btad547. doi:10.1093/bioinformatics/btad547. It is distributed under the MIT License:

```text
MIT License

Copyright (c) 2022 Owkin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### fgsea

`cytepool/gene_set_enrichment.py` ports the algorithms of fgsea 1.32.2 (https://bioconductor.org/packages/fgsea, https://github.com/ctlab/fgsea), keeping their structure, constants and order of operations, so that given fgsea's seeds it gives fgsea's results: from `src/fastGSEA.cpp`, the block prefix sums (`SegmentTree`), the scores of all the first genes of a random sample from the upper convex hulls of their walk (`gseaStats1`, `calcGseaStatCumulative`, with the hull tolerance 1e-13 and the floor of the statistics, the smaller of 1e-5 and the smallest nonzero one, divided by 1024) and the counts of `calcGseaStatCumulativeBatch`; from `src/fgseaMultilevelSupplement.cpp`, `src/fgseaMultilevel.cpp`, `src/esCalculation.cpp` and `src/util.cpp`, the multilevel method (`EsRuler`: `extend`, `duplicateSamples`, `perturbate` with its chunks, its remembered gene and its swaps of a tenth of a sample, `getPvalue`, `calcLogCorrection`), `calcES`, `calcPositiveES`, the sampler of distinct genes (`combination`, with its 100 draws per gene), the random integers of `uid_wrapper`, `betaMeanLog` and `fgseaMultilevelCpp`; and from `R/fgsea.R`, `R/fgseaMultilevel.R` and `R/util.R`, the enrichment score and leading edge of `calcGseaStat`, the normalized scores and p-values of `fgseaSimpleImpl`, the chunks of permutations of `fgseaSimple`, and the rules of `fgseaMultilevel` (sets with fewer than 10 random scores of their sign, the choice of the multilevel method by its expected error, `multilevelError`, the denominator of its p-values and `eps`). `cytepool/_ranked_genes.py` computes the walk of `calcGseaStat`, and `cytepool/plotting.py` draws `plotEnrichment` from the data of `plotEnrichmentData` and the rows of `plotGseaTable` with its numbers written as its `valueToExpExpression` writes them. `validation/gsea.py` states fgseaMultilevel's choice of the multilevel method in R, to compare CytePool's with it. fgsea is described in Korotkevich G, Sukhov V, Budin N, Shpak B, Artyomov MN, Sergushichev A (2021). Fast gene set enrichment analysis. bioRxiv 060012, version 3. doi:10.1101/060012. It is distributed under the MIT License (its `DESCRIPTION` says "MIT + file LICENCE"), as its `LICENCE` file states:

```text
YEAR: 2016-2019
COPYRIGHT HOLDER: Alexey Sergushichev

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### decoupler

`cytepool/activity.py` follows decoupler 2.2.0 (https://github.com/scverse/decoupler) in how it scores the sources of a network, so that given the same inputs it gives decoupler's activities: from `mt/_ulm.py`, the regression of each profile over all of its genes on a source's weights, zero for the genes that are not its targets, and the t-statistic of the slope from their correlation; from `mt/_mlm.py`, the one model of all the sources with an intercept and its t-statistics on n - m - 1 degrees of freedom; from `mt/_waggr.py`, the weighted mean (`_wmean`) and sum (`_wsum`) and the normalized score of `_perm`, the score less the mean of the permuted scores over their standard deviation with n - 1; from `mt/_gsea.py`, the permutations of `_ridx`, a tiled range of the genes shuffled row by row by numpy's generator from the seed; from `pp/net.py`, the sources left out by `prune` with fewer than `tmin` targets among the genes; from `pp/data.py`, the features left out by `_validate_mat` that are zero in every observation; and from `mt/_run.py`, the Benjamini-Hochberg adjustment over the sources of each observation. `cytepool/networks.py` follows `op/_collectri.py` in the address of CollecTRI's file and in how it writes the resources and references of each interaction, and `op/_progeny.py` in keeping PROGENy's genes with a p-value below 0.05. `plot_top_activities` in `cytepool/plotting.py` chooses and orders its bars as `pl/_barplot.py` does. Nothing is taken from `mt/_viper.py`. decoupler is described in Badia-i-Mompel P, Velez Santiago J, Braunger J, Geiss C, Dimitrov D, Mueller-Dott S, Taus P, Dugourd A, Holland CH, Ramirez Flores RO, Saez-Rodriguez J (2022). decoupleR: ensemble of computational methods to infer biological activities from omics data. Bioinformatics Advances 2, vbac016. doi:10.1093/bioadv/vbac016. It is distributed under the BSD 3-Clause License:

```text
BSD 3-Clause License

Copyright (c) 2025, scverse®
Copyright (c) 2025, Pau Badia i Mompel, Saez lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### SumRank

`cytepool/stats/sumrank.py`, `cytepool/sumrank_across_studies.py` and `cytepool/held_out_studies.py` implement SumRank and its held-out prediction from Nakatsuka et al. (2025), following conventions of the authors' code (https://github.com/nathan-nakatsuka/scRNA_Reproducibility, commit 46392f66; `SumRank.R`, `CalibratePValueswithPermutations.R`, `PermutingCaseControlStatus.R`, `UCell_AUC_code.R`): ties ranked by their average rank, floor(p k) of the studies summed and the cap at half their number, a dataset without the cell type left out, the null pooled over genes and permutations, and, for held-out scores, each cell type's scores scaled to [0, 1], a missing cell type at their mean and the scores of genes up minus those of genes down; `cytepool/plotting.py` draws `plot_sumrank` as their `MakeManhattanPlot` (`MakingManhattanPlots.R`) draws it. No code is copied. `validation/sumrank.py` downloads `SumRank.R`, `CalibratePValueswithPermutations.R` and `MakingManhattanPlots.R` of that commit and runs them. Nakatsuka et al. (2025) is: Nakatsuka N, Adler D, Jiang L, Hartman A, Cheng E, Klann E, Satija R. Improving reproducibility of differentially expressed genes in single-cell transcriptomic studies of neurodegenerative diseases through meta-analysis. Nature Communications 16, 7436. doi:10.1038/s41467-025-62579-z. The code is distributed under the Apache License, Version 2.0 (Copyright 2024 Nathan Nakatsuka; http://www.apache.org/licenses/LICENSE-2.0).

### scanpy

`plot_dotplot` in `cytepool/plotting.py` follows three conventions of scanpy 1.12.4's dot plot (https://github.com/scverse/scanpy, `src/scanpy/plotting/_dotplot.py`) that its documentation leaves open: the largest fraction rounded up to a tenth, the steps of the key of the dots' areas (0.2, 0.1 or 0.05), and a scaled row of equal values drawn as 0. No code is copied. scanpy is described in Wolf FA, Angerer P, Theis FJ (2018). SCANPY: large-scale single-cell gene expression data analysis. Genome Biology 19, 15. doi:10.1186/s13059-017-1382-0. It is distributed under the BSD 3-Clause License:

```text
BSD 3-Clause License

Copyright (c) 2025 scverse®
Copyright (c) 2017 F. Alexander Wolf, P. Angerer, Theis Lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### numba

`cytepool/_jit.py` places the cache of its compiled routines with subclasses of numba's cache classes (`numba/core/caching.py`), and its `PackageLocator` follows numba 0.68.0's `UserProvidedCacheLocator` and `_SourceFileBackedLocatorMixin`: the same attributes (`_py_file`, `_lineno`, `_cache_path`), the line number as disambiguator, and a `from_function` that returns no locator when the cache directory cannot be made. numba (https://github.com/numba/numba) is distributed under the BSD 2-Clause License:

```text
Copyright (c) 2012, Anaconda, Inc.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### pybmds

The set of checks `"bmds_2026"` in `cytepool/stats/_benchmark_dose_flags.py` reproduces the default rules of the model recommendation for continuous models of pybmds 25.2, the Python package of EPA's Benchmark Dose Software, as its wheel's `pybmds/recommender/default.json` and `pybmds/recommender/checks.py` define them: which checks are enabled, their thresholds, bins and strict inequalities, and a BMDL of 0 counted as not estimated. No code is copied. The choice `"bmds_2026"` of `benchmark_doses` in `cytepool/stats/potency.py` reproduces the rule of pybmds 25.2's `pybmds/recommender/recommender.py` among the models its checks leave viable: the lowest AIC when their BMDLs lie within 3-fold, the lowest BMDL otherwise, ties to the fewest parameters and then the list's order, with the AIC and test 4 leaving out parameters at a bound. No code is copied. pybmds is distributed under the MIT License:

```
MIT License

Copyright (c) 2024 U.S. Federal Government (in countries where recognized)

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

## Test, validation and documentation data

The files under `tests/data/` are written by the scripts in `validation/`. Except for the four GEO series below whose files they hold, GSE96583, GSE208161, GSE147072 and GSE184506, their inputs are generated with fixed random seeds. Reference values in those files come from the packages each script names.

The pages of the documentation (`docs/source/`) read the datasets that `docs/datasets.py` prepares in a cache outside the repository: five simulated with fixed random seeds by that script, and the five below, GEO series GSE96583, GSE184506 and GSE139944, the MSigDB Hallmark interferon-alpha response set and the Gene Ontology's biological processes of mouse genes. No file of these datasets is in the repository; the script records the source, licence, citation and checksum of each. Two guides also download the networks CollecTRI and PROGENy, as their sections below say.

### GEO series GSE96583 (Kang et al. 2018)

`validation/interferon_stimulated_pbmcs.py` downloads `GSE96583_RAW.tar`, `GSE96583_batch2.genes.tsv.gz` and `GSE96583_batch2.total.tsne.df.tsv.gz` from the Gene Expression Omnibus (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) into a cache outside the repository, and `tests/data/interferon_stimulated_pbmcs/limma.npz` holds pseudobulk counts derived from them. `docs/datasets.py` reads the same files, with the same checksums and from the same cache, and pools them into the cube that the documentation's pages read (`kang2018`), which it writes to its own cache outside the repository.

Kang HM, Subramaniam M, Targ S, Nguyen M, Maliskova L, McCarthy E, Wan E, Wong S, Byrnes L, Lanata CM, Gate RE, Mostafavi S, Marson A, Zaitlen N, Criswell LA, Ye CJ (2018). Multiplexed droplet single-cell RNA-sequencing using natural genetic variation. Nature Biotechnology 36, 89-94. doi:10.1038/nbt.4042

Terms, from NCBI's GEO disclaimer (https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html): "NCBI places no restrictions on the use or distribution of the GEO data. However, some submitters may claim patent, copyright, or other intellectual property rights in all or a portion of the data they have submitted. NCBI is not in a position to assess the validity of such claims, and therefore cannot provide comment or unrestricted permission concerning the use, copying, or distribution of the information contained in GEO."

### GEO series GSE208161 (Sonigra et al. 2022)

`validation/dose_design.py` downloads `GSE208161_Pt04_Pt11_Pt19_Pt21_integrated_metadata.csv.gz` (1,679,182 bytes, SHA-256 dd36521e006f18416d9c5a0db5741dd374966128bcd9b98510fd0a9c585af4fe), the per-cell metadata of a phase 1 trial, from the Gene Expression Omnibus (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE208161) into a cache outside the repository, and `tests/data/dose_design/gse208161.npz` holds the cells and summed RNA counts of each participant, day and Seurat cluster derived from it, with each participant's dose from GEO's sample records.

Sonigra A, Nel HJ, Wehr P, Ramnoruth N, Patel S, van Schie KA, Bladen MW, Mehdi AM, Tesiram J, Talekar M, Rossjohn J, Reid HH, Stuurman FE, Roberts H, Vecchio P, Gourley I, Rigby M, Becart S, Toes REM, Scherer HU, Lê Cao KA, Campbell K, Thomas R (2022). Randomized phase I trial of antigen-specific tolerizing immunotherapy with peptide/calcitriol liposomes in ACPA+ rheumatoid arthritis. JCI Insight 7, e160964. doi:10.1172/jci.insight.160964

Terms, from NCBI's GEO disclaimer (https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html): "NCBI places no restrictions on the use or distribution of the GEO data. However, some submitters may claim patent, copyright, or other intellectual property rights in all or a portion of the data they have submitted. NCBI is not in a position to assess the validity of such claims, and therefore cannot provide comment or unrestricted permission concerning the use, copying, or distribution of the information contained in GEO."

### GEO series GSE147072 (Gwinn et al. 2020)

`validation/toxicology_rule_sets.py` downloads `GSE147072_SRA_20_Chemical_matrix.txt.gz` (5,728,043 bytes, SHA-256 9da191f15dd7f56e88345c0a1ccbc3dfb7a9c0fe6396d0d5b955f82b24def594), the TempO-Seq counts of the rat S1500+ probes in the liver and kidney of male Sprague Dawley rats dosed with 20 test articles for 5 days, and `GSE147072_series_matrix.txt.gz` (60,807 bytes, SHA-256 26f1d85c1fa9ed92c2a64c5f28b5f47d565ccc573112fc571269c24cf4b5b50f), its sample records, from the Gene Expression Omnibus (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE147072) into a cache outside the repository; it reads the liver samples of DE-71, acrylamide and milk thistle extract. `tests/data/toxicology_rule_sets/` holds values derived from them, log2(CPM + 1) of 100 acrylamide probes (`williams.json`) and of 20 prefiltered probes of each of the three test articles (`bmdexpress.json`), with each sample's dose from GEO's sample records and BMDExpress 2.30.520's results on them; `tests/test_rule_sets.py` holds the same values of one DE-71 probe, LOC680097_9132, as float32. `validation/points_of_departure.py` reads the same two files and the liver samples of DE-71, and `tests/data/points_of_departure/bmdexpress.json` holds BMDExpress 2.30.520's benchmark doses of DE-71's probes that passed its filters, with their rat symbols, and its category analysis of 40 sets of the Gene Ontology's annotations below.

Gwinn WM, Auerbach SS, Parham F, Stout MD, Waidyanatha S, Mutlu E, Collins B, Paules RS, Merrick BA, Ferguson S, Ramaiahgari S, Bucher JR, Sparrow B, Toy H, Gorospe J, Machesky N, Shah RR, Balik-Meisner MR, Mav D, Phadke DP, Roberts G, DeVito MJ (2020). Evaluation of 5-day in vivo rat liver and kidney with high-throughput transcriptomics for estimating benchmark doses of apical outcomes. Toxicological Sciences 176, 343-354. doi:10.1093/toxsci/kfaa081

Terms, from NCBI's GEO disclaimer (https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html): "NCBI places no restrictions on the use or distribution of the GEO data. However, some submitters may claim patent, copyright, or other intellectual property rights in all or a portion of the data they have submitted. NCBI is not in a position to assess the validity of such claims, and therefore cannot provide comment or unrestricted permission concerning the use, copying, or distribution of the information contained in GEO."

`validation/points_of_departure.py` also downloads `BMDs_for_GO_BPs.xlsx` (1,014,652 bytes, SHA-256 03478a19425f8c6eef308a66eae367249b00f2ce6619189654507ea30a1817a0), the National Toxicology Program's category analyses of the study's GO biological processes, from its data set in NTP's Chemical Effects in Biological Systems database (https://cebs.niehs.nih.gov/cebs/paper/14731; doi:10.22427/NTP-DATA-002-00058-0002-0000-7) into the same cache, and reads the lowest median BMD of DE-71's liver; no file of the repository holds values derived from it. The National Toxicology Program is part of the US National Institute of Environmental Health Sciences, and its data are works of the US government, which US copyright law does not protect (17 U.S.C. 105).

### GEO series GSE139944 (Srivatsan et al. 2020)

`docs/datasets.py` downloads five files of GEO sample GSM4150378 of series GSE139944, the sci-Plex screen of 188 compounds in the A549, K562 and MCF7 cell lines (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378), into a cache outside the repository: `GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz` (3,096,224,606 bytes, SHA-256 7d632716aa6ed0fc1780996003d0abc440ff78340609bceaaa4c8ade9345d00a), the counts of every nucleus; `GSM4150378_sciPlex3_A549_MCF7_K562_screen_cell.annotations.txt.gz` (2,770,264 bytes, SHA-256 5db11591747a49f07ceb90a070971d60816591911f1022171adba7d8d032f379) and `GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz` (806,168 bytes, SHA-256 fbe43028cfb75dc5ebf383cbbbb100da6b51e7be8e2e74f6354f7c59b9fda7c2), the barcodes and genes of the matrix; `GSM4150378_sciPlex3_pData.txt.gz` (84,673,357 bytes, SHA-256 860ba5c21846e2cfe97c39c805895982ef9db4b108cdf8b841a4a91be65024c2), each nucleus's well, cell line and treatment; and `GSM4150378_sciPlex3_A549_MCF7_K562_hashTable_metadata.txt.gz` (64,715 bytes, SHA-256 98a65191d343d149c5742cf6e7b734d403e853d165da800fa2daea41b978a2ff), the table of the wells. It pools the nuclei of the A549 wells at 24 hours into the cube that the guide "Compound screens per cell line" reads (`srivatsan2020_a549`). GEO places no restrictions on the use or distribution of its data; some submitters may claim rights in the data they submitted (https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html).

### GEO series GSE184506 (Nault et al. 2022, 2023)

`validation/tcdd_liver_dose_response.py` downloads `GSE184506_RAW.tar` (961,239,040 bytes, SHA-256 cb5c312a53708641f8012f9d2680e2cabda675bb837dff33cd0140ddf9a0c0f0), CellRanger's count matrices of the liver nuclei of 24 male C57BL/6 mice gavaged with sesame oil or TCDD every 4 days for 28 days, and `GSE184506_metadata.txt.gz` (14,115,580 bytes, SHA-256 88eadf104c0f0d0cbf8b69b93bc07712927fd5e1d85e4367c2c954112427e3b5), the 131,613 nuclei that passed the authors' quality control with their cell types, from the Gene Expression Omnibus (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184506) into a cache outside the repository, with each liver's dose from GEO's sample records. `tests/data/tcdd_liver_dose_response/` holds pseudobulk counts derived from them, the counts of 306 genes per mouse and cell type and the nuclei of each (`profiles.npz`), with limma 3.62.1's and speckle 1.6.0's results on them. `validation/potency_comparison.py` and `tests/test_potency_comparisons.py` read that file too, and `tests/data/potency_comparison/tcdd.json` holds the log-CPM values of two of its genes in the two hepatocyte zones, Cyp1a1 and Tiparp, with scipy 1.18.1's comparisons of their potency on them. `docs/datasets.py` reads the same files, with the same checksums and from the same cache, and pools them into the cube that the documentation's pages read (`nault2022_liver`), which it writes to its own cache outside the repository.

Nault R, Saha S, Bhattacharya S, Dodson J, Sinha S, Maiti T, Zacharewski T (2022). Benchmarking of a Bayesian single cell RNAseq differential gene expression test for dose-response study designs. Nucleic Acids Research 50, e48. doi:10.1093/nar/gkac019

Nault R, Saha S, Bhattacharya S, Sinha S, Maiti T, Zacharewski T (2023). Single-cell transcriptomics shows dose-dependent disruption of hepatic zonation by TCDD in mice. Toxicological Sciences 191, 135-148. doi:10.1093/toxsci/kfac109

Terms, from NCBI's GEO disclaimer (https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html): "NCBI places no restrictions on the use or distribution of the GEO data. However, some submitters may claim patent, copyright, or other intellectual property rights in all or a portion of the data they have submitted. NCBI is not in a position to assess the validity of such claims, and therefore cannot provide comment or unrestricted permission concerning the use, copying, or distribution of the information contained in GEO."

### GEO series GSE203302 (Orlowska et al. 2022)

`validation/tcdd_liver_dose_response.py` downloads `GSE203302_RAW.tar` (12,165,120 bytes, SHA-256 5bdb4bd5ee409b31fae48083f5e3dcdb0a2893975886d28221e9947c11b48e6c), STAR's counts per gene of bulk RNA-seq of the livers of 40 male C57BL/6 mice gavaged with sesame oil or TCDD every 4 days for 28 days, from the Gene Expression Omnibus (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE203302) into a cache outside the repository, with each liver's dose from GEO's sample records. No file of the repository holds values derived from it.

Orlowska K, Fling RR, Nault R, Sink WJ, Schilmiller AL, Zacharewski T (2022). Dioxin-elicited decrease in cobalamin redirects propionyl-CoA metabolism to the β-oxidation-like pathway resulting in acrylyl-CoA conjugate buildup. Journal of Biological Chemistry 298, 102301. doi:10.1016/j.jbc.2022.102301

Terms, from NCBI's GEO disclaimer (https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html): "NCBI places no restrictions on the use or distribution of the GEO data. However, some submitters may claim patent, copyright, or other intellectual property rights in all or a portion of the data they have submitted. NCBI is not in a position to assess the validity of such claims, and therefore cannot provide comment or unrestricted permission concerning the use, copying, or distribution of the information contained in GEO."

### GEO series GSE335985 (Trovò et al. 2026)

`validation/tcdd_liver_dose_response.py` downloads `GSE335985_RAW.tar` (459,141,120 bytes, SHA-256 17ca10aaab3ba72f6c851f90824ca62ac429cf8cbd686af698d8601650dc9ff6), the filtered count matrices of the nuclei of human cortical organoids of two iPSC lines exposed to acetaminophen at 0, 25, 50 and 100 uM, from the Gene Expression Omnibus (https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE335985) into a cache outside the repository, with each library's line and concentration from GEO's sample records. No file of the repository holds values derived from it.

Trovò L, Kucera G, Gomez G, de Souza JS, Muotri AR, Iakoucheva LM (2026). Acetaminophen produces limited molecular and functional effects in human cortical organoids. Molecular Psychiatry. doi:10.1038/s41380-026-03920-w

Terms, from NCBI's GEO disclaimer (https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html): "NCBI places no restrictions on the use or distribution of the GEO data. However, some submitters may claim patent, copyright, or other intellectual property rights in all or a portion of the data they have submitted. NCBI is not in a position to assess the validity of such claims, and therefore cannot provide comment or unrestricted permission concerning the use, copying, or distribution of the information contained in GEO."

### Gene Ontology annotations of rat, mouse and human genes, release 2026-08-05

`validation/points_of_departure.py` downloads `RAT-mod.gaf.gz` (8,213,329 bytes, SHA-256 c34076e471912d3e00b2fc6ae4959d51d23d2d31de7dab35fcaa38955c8fa612), the Rat Genome Database's annotations of rat genes to GO terms, from the Gene Ontology's release of 2026-08-05 (https://release.geneontology.org/2026-08-05/annotations/gaf/RAT-mod.gaf.gz; archived as doi:10.5281/zenodo.21844811) into a cache outside the repository, and reads the direct annotations to biological processes without the NOT qualifier. `tests/data/points_of_departure/bmdexpress.json` holds the rat symbols of the GSE147072 probes and the genes of 40 of those processes among them. `validation/tcdd_liver_dose_response.py` downloads `MOUSE-mod.gaf.gz` (10,579,993 bytes, SHA-256 6cbefce3a2efd9862f102a2732e923fde525c8fa59a3e5ce22e8178c3ebb0093) and `HUMAN-uniprot.gaf.gz` (12,109,254 bytes, SHA-256 a0afba19dfb1f8fa996bc1bdcd61fd0c9bd4cf0d2bf2509d09ac86993c0e70a2), MGI's and UniProt's annotations of mouse and human genes, from the same release into a cache outside the repository, and reads them as it reads the rat genes. `docs/datasets.py` downloads `MOUSE-mod.gaf.gz` with the same checksum and the ontology `go-basic.obo` (32,227,785 bytes, SHA-256 b08d45b268b8c24ccb2513dbbbc7d4df9f6521c099b413f79eb31e06e0fa3bcc), the terms' names, from the same release into its cache, and writes the mouse genes' biological processes as a GMT file there (`go_biological_process_mouse`).

Ashburner M, Ball CA, Blake JA, Botstein D, Butler H, Cherry JM, Davis AP, Dolinski K, Dwight SS, Eppig JT, Harris MA, Hill DP, Issel-Tarver L, Kasarskis A, Lewis S, Matese JC, Richardson JE, Ringwald M, Rubin GM, Sherlock G (2000). Gene Ontology: tool for the unification of biology. Nature Genetics 25, 25-29. doi:10.1038/75556

The Gene Ontology Consortium, Aleksander SA, Balhoff JP, Carbon S, Cherry JM, et al. (2026). The Gene Ontology knowledgebase in 2026. Nucleic Acids Research 54, D1779-D1792. doi:10.1093/nar/gkaf1292

Terms, from the Gene Ontology's citation policy (https://geneontology.org/docs/go-citation-policy/): "Gene Ontology Consortium data and data products are licensed under the Creative Commons Attribution 4.0 Unported License." The policy asks users to cite the two papers above and to state the release date of downloaded data.

### MSigDB Hallmark gene set HALLMARK_INTERFERON_ALPHA_RESPONSE

The 97 gene symbols of this set (M5911, MSigDB release v2026.2.Hs, from https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_INTERFERON_ALPHA_RESPONSE) appear in `validation/interferon_stimulated_pbmcs.py` and in `docs/datasets.py`, which writes them for the documentation's pages (`hallmark_interferon_alpha`).

Liberzon A, Birger C, Thorvaldsdottir H, Ghandi M, Mesirov JP, Tamayo P (2015). The Molecular Signatures Database hallmark gene set collection. Cell Systems 1, 417-425. doi:10.1016/j.cels.2015.12.004

The contents of this gene set are protected by copyright (c) 2004-2026 Broad Institute, Inc., Massachusetts Institute of Technology, and Regents of the University of California, as its page states. MSigDB versions v6.0 to v7.5.1, and v2022.1 and above, are distributed under the Creative Commons Attribution 4.0 International License (https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp).

### CollecTRI (Mueller-Dott et al. 2023)

`collectri()` in `cytepool/networks.py`, called by `validation/activity.py` and by the guides `docs/source/guides/gene_sets.ipynb` and `docs/source/guides/pathway_activity.ipynb`, downloads `CollecTRI_regulons.csv`, version 2.0 of Zenodo record 8192729 (https://zenodo.org/records/8192729, doi:10.5281/zenodo.8192729), into a cache outside the repository. No row of it is in the repository: `tests/data/activity` holds rows in its format whose data are simulated. The record is distributed under the Creative Commons Attribution 4.0 International License; the resources that CollecTRI gathers keep their own terms, which OmniPath lists (https://omnipathdb.org/resources, read on 26 October 2026): Creative Commons Attribution 4.0 for ExTRI, NTNU Curated, TFactS, SIGNOR, IntAct, CytReg, GOA and Pavlidis2021, Creative Commons Attribution-ShareAlike 4.0 for TRRUST, the GNU Lesser General Public License 3.0 for HTRIdb, an informal licence for DoRothEA's level A, and the Academic Free License 3.0 for GEREDB, which OmniPath lists for academic use. `collectri(licence="commercial")`, the default, leaves out the interactions that GEREDB alone supports.

Mueller-Dott S, Tsirvouli E, Vazquez M, Ramirez Flores RO, Badia-i-Mompel P, Fallegger R, Tuerei D, Laegreid A, Saez-Rodriguez J (2023). Expanding the coverage of regulons from high-confidence prior knowledge for accurate estimation of transcription factor activities. Nucleic Acids Research 51, 10934-10949. doi:10.1093/nar/gkad841

### PROGENy (Schubert et al. 2018; Holland, Szalai and Saez-Rodriguez 2020)

`progeny()` in `cytepool/networks.py`, called by `validation/activity.py` and by the guide `docs/source/guides/pathway_activity.ipynb`, downloads the R package progeny 1.28.0 from Bioconductor 3.20 (https://bioconductor.org/packages/3.20/bioc/src/contrib/progeny_1.28.0.tar.gz) into a cache outside the repository and reads its data frames `model_human_full` and `model_mouse_full`. No value of them is in the repository: `tests/data/activity` holds a package in its layout whose data are simulated. progeny, its data included, is distributed under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).

Schubert M, Klinger B, Kluenemann M, Sieber A, Uhlitz F, Sauer S, Garnett MJ, Bluethgen N, Saez-Rodriguez J (2018). Perturbation-response genes reveal signaling footprints in cancer gene expression. Nature Communications 9, 20. doi:10.1038/s41467-017-02391-6

Holland CH, Szalai B, Saez-Rodriguez J (2020). Transfer of regulatory knowledge from human to mouse for functional genomics analysis. Biochimica et Biophysica Acta (BBA) - Gene Regulatory Mechanisms 1863, 194431. doi:10.1016/j.bbagrm.2019.194431

### OECD Omics Reporting Framework, items of modules 4.1 and 4.3 (OECD 2023)

`tests/data/dose_response_records/oecd_2023_items.json` lists the numbers, titles and pages of the 31 reporting items of module 4.3 and of items 4.1.4.2 (Covariance) and 4.1.5.3 (Effects Model) of the OECD Omics Reporting Framework, each with the sentence that says when to indicate NA, extracted with pypdf from the PDF of ENV/CBC/MONO(2023)41 (SHA-256 133cb6c381cc51efc453e2bda8a9c35fb7934c967de0e9269682ef87347d5358). `cytepool/_dose_response_records.py` uses the same numbers and titles as the keys of a record. Nothing else of the document is reproduced.

OECD (2023). OECD Omics Reporting Framework (OORF): Guidance on reporting elements for the regulatory use of omics data from laboratory-based toxicology studies. OECD Series on Testing and Assessment, No. 390. doi:10.1787/6bb2e6ce-en

Terms: "© OECD 2023". The document states that applications for permission to reproduce or translate all or part of it are made to OECD's Head of Publications Service.

### R-ODAF of Health Canada

`validation/dose_response_records.py` downloads `R.ODAF.utils/R/get_DESeq_results.R` of the repository R-ODAF/R-ODAF_Health_Canada at commit 8a56ccd480dbf42df5a8d26a8d2d3fbc07be2a2b (https://github.com/R-ODAF/R-ODAF_Health_Canada; SHA-256 e265920e0540e7736f17c16def15c2b35adee2328539a6536077cb98f844b1c5, checked) into a temporary directory and runs its function `apply_relevance_filter` as a reference for R-ODAF's relevance rule. No code of it is in the repository or adapted into CytePool; `cytepool/normalization.py` implements the rules from Verheijen et al. (2022), Sec. 4.2 and Fig. 2, published under CC BY 4.0, which `cytepool/_dose_response_records.py` checks on the genes a run selected, and `tests/data/dose_response_records/r_odaf.json` holds simulated counts with the verdicts of the same rules coded in R for the validation.

Verheijen MCT, Meier MJ, Asensio JO, Gant TW, Tong W, Yauk CL, Caiment F (2022). R-ODAF: omics data analysis framework for regulatory application. Regulatory Toxicology and Pharmacology 131, 105143. doi:10.1016/j.yrtph.2022.105143

Licence of the code: MIT License, Copyright (c) His Majesty the King in Right of Canada, as represented by the Minister of Health, 2023.
