---
description: Every work that the CytePool documentation and the References sections of its modules cite, grouped by the chapter that uses it, with full references.
---

# Bibliography

These are the works that the pages of this site cite and that CytePool's modules cite in their References sections, which `help()` shows. The groups below follow the chapters of [Understand the methods](../statistics/choosing_a_method.md) and say where each work is used, so that a work can appear in more than one; the list at the end of the page gives every work in full, with its DOI where it has one. [How to cite](citing.md) says which to cite for each function.

## Pseudobulk analysis and single-cell studies

Cells or samples [@squair2021; @zimmerman2021; @murphy2022; @junttila2022; @crowell2020; @lun2017; @hafner2025; @nguyen2023; @heumos2023]; studies and atlases [@kang2018; @perez2022; @stephenson2021; @murphy2023; @nakatsuka2025; @garg2021].

## Foundations

Pseudobulk profiles and cubes [@wolf2018; @virshup2024; @bredikhin2022; @miles2025; @nist2015].

Designs, linear models and contrasts [@wilkinson1973; @chambers1992; @becker1988; @venables2025; @rcoreteam2025; @searle1971; @hoaglin1978; @golub2013; @smyth2004; @smyth2005; @ritchie2015; @bates2015], with splines [@durrleman1989; @harrell2015; @harrell2026; @desquilbet2010; @perperoglou2019].

Empirical Bayes moderation [@smyth2004; @loennstedt2002; @phipson2016; @mccarthy2009; @chen2025].

Multiple testing [@holm1979; @hochberg1988; @hommel1988; @simes1986; @benjamini1995; @benjamini2001; @bourgon2010; @crowell2020; @storey2002; @storey2003; @storey2004], with several contrasts of one gene and multivariate t probabilities [@dunnett1955; @williams1971; @bretz2006; @hothorn2008; @vandenberge2017; @heller2009; @shaffer1986; @genz1992; @genz2002; @owen2019; @ding2016; @piessens1983].

## Differential expression

Normalization and filtering [@robinson2010a; @bullard2010; @anders2010; @chen2016; @heumos2023; @gower1966; @pearson1901].

limma-voom and limma-trend [@law2014; @ritchie2015; @cleveland1979; @scott1979; @freedman1981; @ritchie2006; @liu2015; @smyth2002; @smyth2025; @hoffman2026a; @kang2018; @perez2022].

edgeR and DESeq2 [@robinson2010b; @mccarthy2012; @lund2012; @chen2025; @baldoni2024; @love2014; @muzellec2023; @cox1987; @robinson2008; @bourgon2010; @cook1977; @phipson2013; @dunn2018; @levenberg1944; @marquardt1963].

Mixed models and dream [@bates2015; @patterson1971; @harville1977; @henderson1975; @bertsekas1982; @satterthwaite1946; @giesbrecht1985; @kuznetsova2017; @kenward1997; @halekoh2014; @fai1996; @hoffman2016; @hoffman2021; @hoffman2026a; @hintze1998; @silverman1986].

## Composition tests

Between conditions [@phipson2022; @buttner2021; @mangiola2023; @hoffman2026b; @dann2022; @yi2024; @stephenson2021], and along dose, with cell recovery [@phipson2016; @nault2023; @srivatsan2020; @hafner2016; @ntp2018].

## Dose response

Dose axes [@bornkamp2026; @mcfaline2024], the dose groups a design supports [@ema2014; @usepa2024] and the check of dose designs [@hoffman2026a; @lun2017; @searle1971; @crowell2020; @usepa2024; @sonigra2022], the dose tests of each cell type [@desquilbet2010; @harrell2015; @law2014; @ntp2018; @tukey1985; @delignettemuller2023], trends, candidate shapes and lowest effective doses [@dunnett1955; @bretz2006; @bretz2005; @pinheiro2014; @hothorn2008; @bornkamp2026; @ema2014; @duda2022; @ich1994; @holm1979; @shaffer1986; @heller2009; @vandenberge2017], curves of named models [@usepa2026; @usepa2024; @ntp2018; @ritz2015; @larras2018; @delignettemuller2023; @kappenberg2023; @golub1973; @kaufman1975; @levenberg1944; @marquardt1963; @hurvich1989; @burnham2002; @pinheiro2014; @usepa2012; @ringblom2014; @efsa2021], the gate and its permutation check [@bourgon2010; @mccarthy2009; @ntp2018; @lee2024; @bruns2026; @phipson2010], Williams' trend test as BMDExpress runs it [@ntp2018; @usepa2024; @phillips2019; @bartholomew1959; @williams1971; @phipson2010; @lee2024], signatures along dose and tests in one direction [@furie2025; @harrill2024b; @haenzelmann2013; @smyth2004; @hothorn2008], dose series crossed with genotype or time, and allele copies [@kiamari2026; @hoffman2021; @nelson2023], proliferating cells and ambient RNA along dose [@srivatsan2020; @janssen2023; @filipovic2024; @young2020], simulated dose series [@nault2022; @crowell2020; @song2024; @crump1984; @usepa2026; @ritz2015; @delignettemuller2023; @kappenberg2023], benchmark doses with their bounds and the checks of BMDS, NTP, ETAP and EFSA [@crump1984; @usepa2012; @moerbeek2004; @fieller1954; @thomas2007; @ntp2018; @usepa2024; @usepa2026b; @efsa2022; @delignettemuller2023], NTP's and ETAP's rule sets with BMDS's recommended model [@ntp2018; @usepa2024; @phillips2019; @thomas2007; @ringblom2014; @usepa2026b; @gwinn2020; @ewald2021], curves averaged over models with bootstrap bounds [@buckland1997; @burnham2002; @wheeler2007; @aerts2020; @duda2022; @ringblom2014; @efsa2022; @who2020; @bornkamp2026], target doses [@pinheiro2014; @bornkamp2026; @maurer2019], EC50s, Hill slopes and their intervals [@neubig2003; @sebaugh2011; @sebaugh2003; @micheli2021; @graphpad2026; @venzon1988], potency compared between cell types, with equivalence [@slob2002; @ritz2006; @ritz2015; @graphpad2026b; @zellner1962; @schuirmann1987; @berger1996; @dette2018; @slob2025; @rivm2025], the average change along dose [@barretina2012; @yadav2014; @fallahisichani2013], and gene-set benchmark doses and points of departure with random gene sets [@ntp2018; @usepa2024; @reardon2023; @crizer2021; @costa2024; @silverman1986; @lee2024; @phipson2010; @bruns2026], checked on the Gene Ontology's annotations [@ashburner2000; @geneontology2026], benchmark doses where a cell type is lost [@judson2016; @ntp2018], and dose-response records of each cell type [@oecd2023; @usepa2024; @verheijen2022; @mitchell2025; @usfda2015; @ich1998]. Dose response per cell type on published livers of mice dosed with TCDD, against bulk RNA of the same livers and a series in which nothing responds [@nault2022; @nault2023; @orlowska2022; @trovo2026], and how far a point of departure can be checked [@farmahin2017; @thomas2013; @reardon2023; @lee2024; @costa2024], and whether one sample drives it [@webster2015; @obrien2025; @ewald2022]. Compound screens with a vehicle shared by every compound, the plates in their model, their fit with the dose groups swept out and the compounds they call active [@srivatsan2020; @harrill2021; @lun2017; @frisch1933; @lovell1963; @benjamini2008; @simes1986; @heller2009].

## Gene sets and pathways

Gene-set tests [@goeman2007; @wu2012; @wu2010; @langsrud2005; @giner2016; @majewski2010; @phipson2010; @routledge1994; @barry2008; @liberzon2011; @liberzon2015; @gsea2026; @subramanian2005], with the z-scores of t-statistics that they use [@bailey1980; @hill1970; @brophy1987; @zar1999].

Over-representation and GSEA [@subramanian2005; @mootha2003; @tavazoie1999; @fisher1922; @rivals2007; @young2010; @yu2012; @timmons2015; @wijesooriya2022; @korotkevich2021], and the random numbers of GSEA [@matsumoto1998; @durstenfeld1964].

Pathway scores per sample [@haenzelmann2013; @barbie2009; @lee2008; @tomfohr2005; @smyth2004].

Activities from networks [@muellerdott2023; @schubert2018; @holland2020b; @holland2020; @badiaimompel2022; @tuerei2021; @benjamini1995], and the running mean and variance of their permutations [@welford1962].

## Several studies

Aligning studies [@nakatsuka2025; @diehl2016; @czi2025; @sikkema2023].

Meta-analysis [@viechtbauer2010; @dersimonian1986; @viechtbauer2005; @paule1982; @hartung1999; @sidik2002; @knapp2003; @cochran1954; @higgins2002; @lewis2001; @urbut2019].

Replication [@nakatsuka2025; @irwin1927; @hall1927; @phipson2010; @hanley1982; @andreatta2021; @robin2011; @fisher1932; @stouffer1949; @liptak1958; @tippett1931; @wilkinson1951; @pearson1933; @george1983; @simes1986; @zaykin2011; @owen2009; @benjamini2008; @storey2003; @heller2014].

## Questions not answered yet

Cell-cell interactions, responses to drugs and doses, and genetic effects on expression [@dimitrov2022; @dimitrov2024; @srivatsan2020; @yazar2022].

## Smoothing, distributions and numerical methods

[@cleveland1979; @cleveland1981; @deboor1978; @hastie1992; @scott1979; @freedman1981; @abramowitz1964; @johnson1995; @olver2026; @wichura1988; @paulson1942; @temme1979; @temme1982; @lentz1976; @thompson1986; @loader2000; @maechler2012; @dekker1971; @knuth1997; @ogita2005; @neumaier1974; @kendall1945; @golub2013; @giraud2005; @berrut2004; @brent1973; @dowell1971; @graham1969; @briggs1993; @goldberg1991; @hoare1961; @wirth1976]

## Figures

Classical scaling for MDS plots, forest plots, violin plots and the bandwidth of their densities, and the check of the colour palette for colour-vision deficiency [@gower1966; @lewis2001; @hintze1998; @silverman1986; @machado2009]; principal components [@pearson1901].

## Data structures, file formats and standards

[@virshup2024; @bredikhin2022; @wolf2018; @heumos2026; @miles2025; @zarr2023; @maitinshepard2025; @deutsch1996a; @deutsch1996b; @collet2021; @nist2015; @yergeau2003; @bray2017; @ieee2019; @iso2019]; the Cell Ontology, whose ids align the cell types of several studies [@diehl2016]
