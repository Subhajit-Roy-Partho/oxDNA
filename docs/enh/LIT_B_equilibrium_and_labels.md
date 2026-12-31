# LIT-B: confirming equilibrium of enhanced-sampling / long-MD results, and using equilibrium-confirmed ensembles or noisy simulation labels to improve ML structure predictors

Lane: LIT-B (oxDNA-ENH programme). Date: 2026-12-28. Sensitive mode: only generic scientific search terms, no project names, no unpublished numbers sent outside. No sealed benchmark (rigidRNA bench_max / test_sealed / test2_sealed) or fastDNA/fastRNA test split was read. Tags: MEASURED = my own computation; REPORTED = stated in a source I read (location given); HYPOTHESIS = my proposal, not from a source.

---

## 1. Scope and search log

Scope: Topic A (equilibrium / convergence diagnostics for MD, MC, enhanced sampling, umbrella/WHAM, MBAR, replica exchange, committor, MSM). Topic B (ensembles or noisy labels to improve structure predictors: ensemble vs single-structure training, noise-aware losses, multi-fidelity, distillation, MD-trained generative models, DNA origami and RNA 3D predictors, data scaling, active learning).

Library status: `mcp__asu-library__asu_status` at start: bridgeConnected true, signedIn true, proxyAccess true.

Searches and reads, in order:
1. ASU One Search (`asu_search`), 8 title queries (Gelman-Rubin, R-hat rank-normalization, Flyvbjerg-Petersen, Grossfield best practices, MBAR, Chodera equilibration, Zuckerman equilibrium sampling, metadynamics). Two hits had no usable DOI in the snippet; I then used DOIs directly.
2. WebSearch, about 25 queries with generic titles (FFS, Best-Hummer, Sugita-Okamoto, Majewski, Zuckerman 2011, Chodera-Noe MSM, Peters-Trout, Swope, AlphaFlow, Timewarp, MDGen, DRfold2, trRosettaRNA2, Str2Str, AF2-RAVE, Klimovich, Peherstorfer, Ouldridge, round-trip statistics, Hukushima-Nemoto, Kendall-Gal). Used only to obtain DOIs and titles, not as read depth.
3. Crossref REST API (`api.crossref.org/works/<DOI>`), title, year and author list for every DOI in the table; Crossref JATS abstracts where present.
4. arXiv export API (`export.arxiv.org/api/query?id_list=...`) for 8 preprints (title, authors, abstract).
5. Europe PMC REST (`ebi.ac.uk/europepmc/webservices/rest/search`, DOI query) for abstracts of 4 papers without Crossref abstracts.
6. ASU library full text (`asu_fulltext` on the proxied DOI URL, first 1.5 to 2.5k characters, i.e. abstract / front matter). About 40 article pages.
7. ASU PMC proxy (`pmc-ncbi-nlm-nih-gov.ezproxy1.lib.asu.edu/articles/PMC6286151/`) for the full text of Grossfield et al. 2018/2019 (about 122k characters, read in three chunks, keyword passages checked by grep on the saved chunks).
8. Internal (not literature): <REVIEWS>/R1_umbrella/REPORT.md sections 3, 4, 6, 7, 8 (read directly). Quotes from it are marked INTERNAL.

Access problems (recorded, not bypassed):
* Springer Nature / nature.com pages returned HTTP 503 "Backend is unhealthy" through the ASU proxy and on the public site during this session (Nat Commun, Nature, Nat Mater, Nat Methods, npj Comput Mater, J Comput Aided Mol Des). Their abstracts were taken from Crossref JATS or Europe PMC instead.
* Gelman-Rubin 1992 (Project Euclid) and Geyer 1992 (Project Euclid) returned empty pages through the proxy. Only the Crossref abstract was used for Gelman-Rubin; Geyer was dropped.
* Vehtari et al. 2021 (Bayesian Analysis): proxy page empty; the arXiv abstract was used. Its numeric convergence thresholds were NOT read (see section 5).
* livecomsjournal.org and elifesciences.org and journals.plos.org left the ASU allowlist (asu_fulltext refused); the DOIs were verified and abstracts taken from Crossref / Europe PMC.
* Bussi & Laio 2020 (Nature Rev Phys): no abstract obtained (Crossref had none, Nature proxy 503). Dropped.
* Sugita & Okamoto 1999 (REMD): no DOI could be verified (Crossref "Resource not found" for the DOI I first proposed). Dropped.

Total: 45 sources in the table below. None are sealed or held-out.

---

## 2. Source table

Status key: DOI-OK = Crossref returned a title that matches the cited paper (checked in this session). UNVERIFIED = no Crossref record (arXiv preprints; arXiv ID checked through the arXiv API). Read depth: ABSTRACT = abstract or front matter read; FULLTEXT-partial = substantial body text read by keyword search and section reads (Grossfield only). No source is marked SNIPPET-ONLY in the main table: every row was opened at abstract level or better. Where only the editorial summary was available it is noted in the row.

### Topic A (equilibrium, convergence, enhanced sampling)

| id | first..last | year | journal | DOI | status | read depth (how opened) |
|---|---|---|---|---|---|---|
| A1 | Gelman, Rubin | 1992 | Stat. Sci. | 10.1214/ss/1177011136 | DOI-OK | ABSTRACT (Crossref JATS) |
| A2 | Vehtari, ..., Bürkner | 2021 | Bayesian Anal. | 10.1214/20-BA1221 | DOI-OK | ABSTRACT (arXiv:1903.08008 API; journal page empty) |
| A3 | Flyvbjerg, Petersen | 1989 | J. Chem. Phys. | 10.1063/1.457480 | DOI-OK | ABSTRACT (ASU) |
| A4 | Grossfield ... Zuckerman | 2019 (PMC: 2018) | Living J. Comput. Mol. Sci. | 10.33011/livecoms.1.1.5067 | DOI-OK | FULLTEXT-partial (ASU PMC proxy) |
| A5 | Shirts, Chodera | 2008 | J. Chem. Phys. | 10.1063/1.2978177 | DOI-OK | ABSTRACT (ASU) |
| A6 | Chodera | 2016 | J. Chem. Theory Comput. | 10.1021/acs.jctc.5b00784 | DOI-OK | ABSTRACT (ASU) |
| A7 | Kumar, ..., Kollman | 1992 | J. Comput. Chem. | 10.1002/jcc.540130812 | DOI-OK | ABSTRACT (ASU) |
| A8 | Hub, de Groot, van der Spoel | 2010 | J. Chem. Theory Comput. | 10.1021/ct100494z | DOI-OK | ABSTRACT (ASU) |
| A9 | Zuckerman | 2011 | Annu. Rev. Biophys. | 10.1146/annurev-biophys-042910-155255 | DOI-OK | ABSTRACT (ASU) |
| A10 | Zuckerman, Lyman | 2006 | J. Chem. Theory Comput. | 10.1021/ct0600464 | DOI-OK | ABSTRACT (ASU) |
| A11 | Klimovich, Shirts, Mobley | 2015 | J. Comput.-Aided Mol. Des. | 10.1007/s10822-015-9840-9 | DOI-OK | ABSTRACT (Europe PMC; Springer 503) |
| A12 | Torrie, Valleau | 1977 | J. Comput. Phys. | 10.1016/0021-9991(77)90121-8 | DOI-OK | ABSTRACT (ScienceDirect via ASU) |
| A13 | Best, Hummer | 2005 | PNAS | 10.1073/pnas.0408098102 | DOI-OK | ABSTRACT (ASU) |
| A14 | Peters, Trout | 2006 | J. Chem. Phys. | 10.1063/1.2234477 | DOI-OK | ABSTRACT (ASU) |
| A15 | Allen, Frenkel, ten Wolde | 2006 | J. Chem. Phys. | 10.1063/1.2140273 | DOI-OK | ABSTRACT (ASU) |
| A16 | Swope, Pitera, Suits | 2004 | J. Phys. Chem. B | 10.1021/jp037421y | DOI-OK | ABSTRACT (ASU) |
| A17 | Prinz, ..., Noé | 2011 | J. Chem. Phys. | 10.1063/1.3565032 | DOI-OK | ABSTRACT (ASU) |
| A18 | Trebst, Troyer, Hansmann | 2006 | J. Chem. Phys. | 10.1063/1.2186639 | DOI-OK | ABSTRACT (ASU) |
| A19 | Barducci, Bussi, Parrinello | 2008 | Phys. Rev. Lett. | 10.1103/PhysRevLett.100.020603 | DOI-OK | ABSTRACT (ASU) |
| A20 | Invernizzi, Parrinello | 2020 | J. Phys. Chem. Lett. | 10.1021/acs.jpclett.0c00497 | DOI-OK | ABSTRACT (ASU) |
| A21 | Huber, Kim | 1996 | Biophys. J. | 10.1016/S0006-3495(96)79552-8 | DOI-OK | ABSTRACT (ScienceDirect via ASU) |
| A22 | Lyman, Zuckerman | 2007 | J. Phys. Chem. B | 10.1021/jp073061t | DOI-OK | ABSTRACT (ASU) |
| A23 | Zhang, Bhatt, Zuckerman | 2010 | J. Chem. Theory Comput. | 10.1021/ct1002384 | DOI-OK | ABSTRACT (ASU) |
| A24 | Romo, Grossfield | 2011 | J. Chem. Theory Comput. | 10.1021/ct2002754 | DOI-OK | ABSTRACT (ASU) |

### Topic B (ensembles and labels for structure predictors)

| id | first..last | year | journal | DOI | status | read depth (how opened) |
|---|---|---|---|---|---|---|
| B1 | Noé, ..., Wu | 2019 | Science | 10.1126/science.aaw1147 | DOI-OK | ABSTRACT (ASU; structured abstract) |
| B2 | Lewis, ..., Noé | 2025 | Science | 10.1126/science.adv9817 | DOI-OK | ABSTRACT (ASU; editor's summary + intro; full structured abstract not reached) |
| B3 | Wayment-Steele, ..., Kern | 2024 | Nature | 10.1038/s41586-023-06832-9 | DOI-OK | ABSTRACT (Crossref JATS, first half) |
| B4 | Truong-Quoc, ..., Kim | 2024 | Nat. Mater. | 10.1038/s41563-024-01846-8 | DOI-OK | ABSTRACT (Europe PMC) |
| B5 | Shen, ..., Li | 2024 | Nat. Methods | 10.1038/s41592-024-02487-0 | DOI-OK | ABSTRACT (Europe PMC) |
| B6 | Li, ..., Nam | 2026 | PLOS Biol. | 10.1371/journal.pbio.3003659 | DOI-OK | ABSTRACT (Crossref JATS, first part) |
| B7 | Majewski, ..., De Fabritiis | 2023 | Nat. Commun. | 10.1038/s41467-023-41343-1 | DOI-OK | ABSTRACT (Crossref JATS) |
| B8 | Jing, Berger, Jaakkola | 2024 (ICML) | arXiv:2402.04845 | none (arXiv ID) | UNVERIFIED (no Crossref record; arXiv API checked) | ABSTRACT (arXiv API) |
| B9 | Klein, ..., Tomioka | 2023 (NeurIPS) | arXiv:2302.01170 | none (arXiv ID) | UNVERIFIED (arXiv API checked) | ABSTRACT (arXiv API) |
| B10 | Jing, Stärk, Jaakkola, Berger | 2024 (NeurIPS) | arXiv:2409.17808 | none (arXiv ID) | UNVERIFIED (arXiv API checked) | ABSTRACT (arXiv API) |
| B11 | Lu, Zhong, Zhang, Tang | 2024 (ICLR) | arXiv:2306.03117 | none (arXiv ID) | UNVERIFIED (arXiv API checked) | ABSTRACT (arXiv API) |
| B12 | Teng, ..., Tiwary | 2025 | Digital Discovery | 10.1039/D5DD00201J | DOI-OK | ABSTRACT (ASU) |
| B13 | Monteiro da Silva, ..., Rubenstein | 2024 | Nat. Commun. | 10.1038/s41467-024-46715-9 | DOI-OK | ABSTRACT (Crossref JATS) |
| B14 | Vandermause, ..., Kozinsky | 2020 | npj Comput. Mater. | 10.1038/s41524-020-0283-z | DOI-OK | ABSTRACT (Crossref JATS) |
| B15 | Meng, Karniadakis | 2020 | J. Comput. Phys. | 10.1016/j.jcp.2019.109020 | DOI-OK | ABSTRACT (ScienceDirect via ASU) |
| B16 | Peherstorfer, Willcox, Gunzburger | 2018 | SIAM Rev. | 10.1137/16M1082469 | DOI-OK | ABSTRACT (ASU) |
| B17 | Kendall, Gal | 2017 (NeurIPS) | arXiv:1703.04977 | none (arXiv ID) | UNVERIFIED (arXiv API checked) | ABSTRACT (arXiv API) |
| B18 | Hinton, Vinyals, Dean | 2015 | arXiv:1503.02531 | none (arXiv ID) | UNVERIFIED (arXiv API checked) | ABSTRACT (arXiv API) |
| B19 | Hestness, ..., Zhou | 2017 | arXiv:1712.00409 | none (arXiv ID) | UNVERIFIED (arXiv API checked) | ABSTRACT (arXiv API) |
| B20 | Ouldridge, Louis, Doye | 2011 | J. Chem. Phys. | 10.1063/1.3552946 | DOI-OK | ABSTRACT (ASU) |
| B21 | Snodin, ..., Doye | 2015 | J. Chem. Phys. | 10.1063/1.4921957 | DOI-OK | ABSTRACT (ASU) |

Corrections found during verification (DOIs I first proposed and that failed Crossref, now replaced; do not reuse the old ones):
* 10.1146/annurev-biophys-042910-155245 -> correct 10.1146/annurev-biophys-042910-155255 (Zuckerman 2011).
* 10.1021/ct900587b is a solvation FEP paper, not g_wham -> correct 10.1021/ct100494z.
* 10.1063/1.3626548 is an unrelated plasma paper -> correct Ouldridge 2011 is 10.1063/1.3552946.
* 10.1063/1.4922966 is a ferroelectric paper -> correct Snodin 2015 is 10.1063/1.4921957.
* 10.1038/s41467-020-17583-w is a cement paper -> Vandermause 2020 is 10.1038/s41524-020-0283-z (npj Comput. Mater.).
* DRfold2 is in PLOS Biology (2026), not Nature Methods; trRosettaRNA2 Nature Methods version not found (bioRxiv 10.1101/2025.04.09.647915 exists but was not read; dropped).
* The Grossfield et al. review is first-authored by Alan Grossfield (last author Zuckerman). There is no "Yang" author; the prompt's "Yang/Zuckerman" attribution does not match the record.
* DOI 10.1214/ss/1177011136 (Gelman-Rubin) and 10.1214/20-BA1221 (Vehtari) are correct.

Cited-in-text but NOT opened (not in the table, not counted): Yang, Bitetti-Putzer, Karplus 2004 (reverse cumulative averaging; DOI 10.1063/1.1638996, cited in Grossfield review ref 30); Romo & Grossfield 2011 is in the table; Abraham & Gready 2008 (10.1021/ct800016r, mixing efficiency of REMD); Zhang, Jasnow, Zuckerman 2010 (10.1063/1.3306345, weighted ensemble statistically exact); Suárez et al. 2014 (10.1021/ct401065r, WE dynamical + equilibrium). These are DOIs from the Grossfield reference list only; check before citing.

---

## 3. Per-source notes

Format: data type | how it links to our structure / model | method and formula | tools and licence | key numbers (location) | limits | quote (verbatim, <=25 words) | what we should do.

### Topic A

**A1 Gelman & Rubin 1992.** Data: multiple iterative-simulation sequences. Link: the original R-hat between-chain/within-chain variance comparison; the baseline for multi-start agreement. Method: variance ratio across overdispersed starts. Licence: journal (no code). Numbers: none in abstract. Limits: A2 shows R-hat as originally defined fails for heavy tails and varying variance. Quote (Crossref abstract): "Used naively, however, iterative simulation can give misleading answers." Do: start from overdispersed seeds (folded and unfolded), but never accept R-hat alone.

**A2 Vehtari et al. 2021.** Data: MCMC chains. Link: multi-start agreement for our MD/MC chains. Method: rank-normalized R-hat, folding, and quantile-based local efficiency (ESS for quantiles). Licence: open access. Numbers: NOT READ (thresholds in the paper body not reached). Limits: arXiv abstract only. Quote (arXiv abstract): "the convergence diagnostic $\widehat{R}$ of Gelman and Rubin (1992) has serious flaws." Do: compute rank-normalized split R-hat and quantile ESS for each observable once the paper body is read; record the threshold then.

**A3 Flyvbjerg & Petersen 1989.** Data: correlated time series. Link: block averaging for the error of an average (our SEM per window). Method: renormalization-group blocking; error estimate stabilises as block size grows. Licence: journal. Limits: abstract only; the method is for estimating the true error with correlations. Quote: "We describe how the true statistical error on an average of correlated data can be obtained with ease and efficiency by a renormalization group method." Do: implement blocking with plateau check on every observable (see checklist T2).

**A4 Grossfield, ..., Zuckerman 2019 (LiveCoMS "Best Practices").** Data: MD and MC trajectories and enhanced-sampling data. Link: the closest thing to a checklist for our programme. Method (from text read, sections 4-7): zeroth-order sampling checks; split-trajectory checks; equilibration detection; block averaging with block-size plateau; block covariance overlap; bootstrapping (nonparametric and block-based); coverage factor 2 to 3 for standard uncertainty. Licence: open access (PMC). Numbers: "typically in the range of 2 to 3" (sec. 7.5, coverage factor k); 95 % interval from 2.5 to 97.5 percentiles (sec. 7.6). Limits: no numeric convergence threshold for block plateau or ESS; explicit caution that unvisited regions cannot be inferred. Quotes: "The quantitative assessment of uncertainty and sampling quality is essential in molecular simulation." (abstract). "as the blocks get longer, the block averages should decorrelate and should plateau" (sec. 7.3.2). "Bootstrapping confidence intervals are not quantitatively reliable in certain cases such as with small-sample sizes or distributions that are skewed or heavy-tailed" (sec. 7.6). "Analysis of trajectory data generally cannot make inferences about parts of configuration space not visited" (sec. 6). Do: use as the basis of the checklist (section 5).

**A5 Shirts & Chodera 2008 (MBAR).** Data: samples from multiple equilibrium states (umbrella windows, replicas). Link: reweighting across our windows and temperatures. Method: MBAR estimator giving free energies and expectations with uncertainties; no histogram binning. Licence: journal; code in pymbar (not checked). Numbers: none in abstract. Limits: MBAR does not diagnose convergence by itself; overlap is still required. Quote: "It does not require the sampled energy range to be discretized to produce histograms, eliminating bias due to energy binning" (abstract). Do: use MBAR as the cross-check of WHAM and report the overlap matrix (checklist T10).

**A6 Chodera 2016 (automated equilibration).** Data: any time series of an observable. Link: burn-in choice for every window and every run. Method: choose the equilibration time t0 that maximises the effective number of uncorrelated samples in the production part (statistical inefficiency). Licence: open access; Python reference implementation (per abstract). Numbers: none. Limits: a single observable; independent-sample count depends on the tau estimate. Quote: "the equilibration time is chosen to maximize the number of effectively uncorrelated samples in the production timespan used to compute equilibrium averages" (abstract). Do: implement as the burn-in rule and report the chosen t0 per window (check: the umbrella review used a fixed 10 %, which was too short, see R1).

**A7 Kumar et al. 1992 (WHAM).** Data: umbrella-sampling histograms. Link: our free-energy profile along a coordinate. Method: WHAM, which gives a built-in error estimate. Licence: journal. Quote: "It provides a built-in estimate of sampling errors thereby yielding objective estimates of the optimal location and length of additional simulations" (abstract). Do: keep WHAM for the profile, with bootstrap errors (A8).

**A8 Hub, de Groot, van der Spoel 2010 (g_wham).** Data: umbrella histograms and trajectories. Link: our WHAM error bars and autocorrelation handling. Method: bootstrap of new trajectories, bootstrap of complete histograms, Bayesian bootstrap of histograms; autocorrelations included in WHAM. Licence: GROMACS (free). Numbers: none in abstract. Limits: bootstrapping new trajectories may underestimate the error with long autocorrelations. Quote: "bootstrapping of new trajectories may underestimate the error" (abstract). Do: use Bayesian bootstrap of complete histograms as the default error for the profile; compare with trajectory bootstrap.

**A9 Zuckerman 2011 (Equilibrium sampling review).** Data: review of sampling algorithms. Link: framing of "equilibrium" as the goal and of ESS as the measure. Method: none (review). Licence: open (Annual Reviews). Limits: review. Quote: "Equilibrium sampling of biomolecules remains an unmet challenge after more than 30 years of atomistic simulation." (abstract). Do: cite for the statement that sampling measures are rarely used; adopt ESS per observable.

**A10 Zuckerman & Lyman 2006 (replica exchange efficiency).** Data: replica-exchange canonical sampling. Link: our REMC/temperature-exchange fallback. Method: argument on speed-up limits of high-temperature sampling. Licence: journal. Limits: letter; based on a 50-atom peptide and literature. Quote: "we are not optimistic for the efficiency of replica exchange for the canonical sampling of biomolecules" (abstract). Do: require a measured efficiency (round trips per unit cost), not only a claim of convergence, for any REMC-based result.

**A11 Klimovich, Shirts, Mobley 2015 (free-energy analysis guidelines).** Data: alchemical and free-energy simulations. Link: analysis of our umbrella profiles (WHAM vs MBAR, error bars). Method: best practices; alchemical-analysis tool. Licence: journal; tool in pymbar (open source per abstract). Quote: "best practices for analysis are not well defined or propagated" (abstract). Do: use as the reference for the analysis protocol (reporting, overlap, error estimate). Note: Springer 503 during the session; abstract from Europe PMC.

**A12 Torrie & Valleau 1977 (umbrella sampling).** Data: biased sampling. Link: the original umbrella method used by our UMB2 proposal. Method: arbitrary sampling distributions for free-energy estimates. Quote: "the Boltzmann-weighted sampling distribution ordinarily used is extremely inefficient for the purpose" (abstract). Do: keep for the bias definition and reweighting formula.

**A13 Best & Hummer 2005 (reaction coordinates and rates from transition paths).** Data: equilibrium and transition-path ensembles. Link: test whether a coordinate (for example our Q or r) is a good reaction coordinate. Method: Bayesian formula relating equilibrium and transition-path ensembles to rank coordinates and estimate rates; variational optimisation of the coordinate. Licence: journal. Numbers: none. Limits: needs transition paths. Quote: "We use a Bayesian formula relating the equilibrium and transition-path ensembles to identify transition states, rank reaction coordinates, and estimate rate coefficients." (abstract). Do: use the transition-path ensemble as the committor-style test of coordinate adequacy (checklist T12).

**A14 Peters & Trout 2006 (likelihood maximisation for reaction coordinates).** Data: transition path sampling trajectories. Link: screen candidate coordinates for umbrella windows. Method: aimless shooting; BIC to decide the number of variables. Quote: "The Bayesian information criterion determines whether additional variables significantly improve the reaction coordinate." (abstract). Do: use BIC-style screening of coordinate sets (Q_stem, Q_kiss, r) before production.

**A15 Allen, Frenkel, ten Wolde 2006 (forward flux sampling).** Data: stochastic trajectories and rate constants. Link: candidate unbiased engine-agnostic method (protocol 2 of COMMON). Method: interface-based FFS, branched growth, Rosenbluth. Quote: "All the methods use a series of interfaces in phase space, between the initial and final states, to generate transition paths" (abstract). Do: prototype FFS on a toy two-state system before any oxDNA run.

**A16 Swope, Pitera, Suits 2004 (MSM from short MD runs).** Data: many short MD runs. Link: protocol 4 of COMMON (many short runs + MSM). Method: state-to-state transition functions from short simulations, Markov analysis; lumping tests. Quote: "extracting the long time scale behavior of the folding process from a large number of short, independent molecular dynamics simulations" (abstract). Do: test Markovianity (lag-time test) before using short-run kinetics.

**A17 Prinz et al. 2011 (MSM generation and validation).** Data: discrete-state trajectories. Link: MSM validation for protocol 4. Method: discretisation error bounds; Chapman-Kolmogorov validation. Quote: "the potential to mitigate the sampling problem by extracting long-time kinetic information from short trajectories" (abstract). Do: implement the Chapman-Kolmogorov test as a checklist item (T8).

**A18 Trebst, Troyer, Hansmann 2006 (optimised parallel tempering).** Data: replica-exchange simulations of small proteins. Link: the temperature ladder for a fallback 2-D exchange. Method: feedback optimisation of temperatures to concentrate replicas at bottlenecks; a convergence measure for PT equilibration. Quote: "A measure of convergence for the equilibration of the parallel tempering algorithm is discussed." (abstract). Do: adopt the feedback ladder and a convergence measure; the measure's formula was not read (full text not opened).

**A19 Barducci, Bussi, Parrinello 2008 (well-tempered metadynamics).** Data: MD/MC with an adaptive bias. Link: protocol 3. Method: tempered bias with a bias factor; metadynamics and canonical sampling as limits. Quote: "Convergence and errors can be rigorously and easily controlled." (abstract). Do: use the bias-factor parameter scan and the error estimate; needs engine code (not in oxDNA upstream, per COMMON).

**A20 Invernizzi & Parrinello 2020 (OPES).** Data: adaptive-bias MD. Link: protocol 3 alternative with a bounded bias. Method: bias from probability distribution, not from a bias potential; reweighting to recover the unbiased ensemble. Quote: "it has a straightforward reweighting scheme to recover the statistics of the unbiased ensemble" (abstract). Do: prefer OPES over WT-metaD if the engine supports it; check the reweighted ensemble against unbiased short runs.

**A21 Huber & Kim 1996 (weighted-ensemble Brownian dynamics).** Data: trajectory ensembles with weights. Link: protocol 2 (weighted ensemble, unbiased). Method: split and merge of probability packets along a progress coordinate. Quote: "Instead of waiting a very long time for an unlikely event to occur, the probability packets are split" (abstract). Do: implement WE as the unbiased cross-check of umbrella rates (no bias, so no reweighting).

**A22 Lyman & Zuckerman 2007 (effective sample size).** Data: MD trajectories. Link: ESS per observable and per window. Method: count of statistically independent configurations from a configuration-space distribution test (no coordinate needed). Quote: "the number of statistically independent configurations" (abstract, "that is, the number of statistically independent configurations"). Do: report ESS for every window and every observable (checklist T3).

**A23 Zhang, Bhatt, Zuckerman 2010 (automated sampling assessment with ESS).** Data: multi-state or multicanonical simulations. Link: ESS for populations of physical states (our folded/unfolded states). Method: variance of state populations gives ESS. Quote: "The ESS estimates the number of statistically independent configurations contained in a simulated ensemble." (abstract). Do: compute ESS on state populations as well as on Q.

**A24 Romo & Grossfield 2011 (block covariance overlap, BCOM).** Data: MD trajectories; PCA modes. Link: a convergence test on the structural modes of our DNA/RNA trajectories. Method: overlap of PCA subspaces vs block size; comparison with bootstrap; relaxation times from exponential fit (per Grossfield review sec. 6.1). Quote: "This method reveals long correlation times, even for simple systems, and suggests caution when interpreting macromolecular simulations." (abstract). Do: add a BCOM-style overlap for the structural ensemble (checklist T9).

### Topic B

**B1 Noé et al. 2019 (Boltzmann generators).** Data: equilibrium samples from a learned invertible map plus exact reweighting. Link: a route to exact equilibrium weights from a learned proposal. Method: invertible neural transformation to Gaussian coordinates; reweighting. Quote: "Thus, configurations can be sampled in this simpler coordinate system and then transformed back into the complex one using the correct statistical weighting." (abstract). Do: not for us now (needs a new model); use the idea of importance weights for labels.

**B2 Lewis et al. 2025 (BioEmu).** Data: MD equilibrium ensembles, structures, experimental data. Link: the clearest case of training a generative emulator on equilibrium ensembles rather than single structures. Method: generative model emulating equilibrium distributions. Licence: per paper (not checked). Quote (editor's summary, not the structured abstract): "BioEmu that is trained on extensive molecular dynamics results, protein structures, and experimental data" (ASU Science page). Limits: only the editor summary was read; the numeric results are in the body (not opened). Do: take the training-target idea (ensemble, not one structure) and the data mixture (MD + structures + experiments).

**B3 Wayment-Steele et al. 2024 (AF2 clustering for multiple conformations).** Data: sequence-clustered MSAs with AF2 predictions. Link: produces an ensemble of predictions per sequence rather than one structure. Method: clustering of MSA sequences followed by AF2 prediction per cluster. Quote: "However, a protein’s biological function often depends on multiple conformational substates" (Crossref JATS). Do: consider ensemble labels from clustered starting points (a source of diverse seeds, not an equilibrium label).

**B4 Truong-Quoc et al. 2024 (DGNN for DNA origami shape, Nat. Mater.).** Data: DNA origami conformations (predicted and simulated). Link: direct analogue of our fastDNA task (one structure per design). Method: graph neural network with a hybrid loss: data-driven plus physics-informed term; ensemble of models; unsupervised refinement (per abstract). Quote: "By employing an ensemble strategy, the model can successfully infer the shape of monomeric DNA origami structures almost in real time." (Europe PMC abstract). Limits: abstract only; the data source and the size of the training set were not read. Do: read the full paper to compare its label source and its physics term with our labels (priority reading).

**B5 Shen et al. 2024 (RhoFold+, Nat. Methods).** Data: RNA sequences and 3D structures. Link: RNA 3D predictor. Method: RNA language model and deep learning. Quote: "The structural flexibility of RNA, which leads to the scarcity of experimentally determined data, complicates computational prediction efforts." (Europe PMC abstract). Do: note the data-scarcity argument; check whether its training labels are single experimental structures (not read).

**B6 Li et al. 2026 (DRfold2, PLOS Biol.).** Data: RNA structures; pre-trained RNA composite language model and a denoising structure module. Link: RNA predictor with a denoising step. Quote: "Based solely on single sequence, DRfold2 achieves superior performance in both global topology" (Crossref JATS, first part). Do: the denoising module is a candidate for noisy-label training; check whether labels are MD-refined (not read).

**B7 Majewski et al. 2023 (ML coarse-grained potentials, Nat. Commun.).** Data: about 9 ms of unbiased all-atom MD over 12 proteins (from the search snippet; not the abstract text). Link: learns thermodynamics from ensembles to reproduce equilibrium. Method: neural-network CG potentials matched to statistical mechanics. Quote: "A generalized understanding of protein dynamics is an unsolved scientific problem" (Crossref JATS). Do: use as the example of a potential trained to reproduce ensemble statistics (check thermodynamic-consistency metrics in full text).

**B8 Jing, Berger, Jaakkola 2024 (AlphaFlow).** Data: PDB structures, then MD ensembles. Link: an AF2-based model that outputs ensembles. Method: fine-tune AF2 / ESMFold under flow matching. Quote: "When trained and evaluated on the PDB, our method provides a superior combination of precision and diversity" (arXiv abstract). Limits: the MD fine-tuning claim is in the full abstract (not read in full). Do: the closest published analogue of "learning from MD ensembles" for a structure predictor.

**B9 Klein et al. 2023 (Timewarp).** Data: MD trajectories of small peptides. Link: a learned proposal for equilibrium MCMC. Method: normalising flow used as an MCMC proposal, trained offline on MD. Quote: "many important processes, such as binding and folding, occur over timescales of milliseconds or beyond, and cannot be efficiently sampled with conventional MD" (arXiv abstract). Do: candidate for a cheap equilibrium sampler (test only; needs exact-balance check, see T14).

**B10 Jing et al. 2024 (MDGen).** Data: MD trajectories of tetrapeptides. Link: generative surrogate of MD (forward simulation, transition path sampling, upsampling). Quote: "we show such generative models can be adapted to diverse tasks such as forward simulation, transition path sampling, and trajectory upsampling" (arXiv abstract). Do: a surrogate, not a label; any labels from it need validation against MD (checklist T13).

**B11 Lu et al. 2023/2024 (Str2Str).** Data: general crystal structures, no MD needed. Link: zero-shot conformational sampling for a single structure. Method: score-based annealing. Quote: "resulting in inadequately sampled ensemble without exhaustive running" (arXiv abstract, describing existing methods). Do: use as a baseline generator of alternative conformations (not an equilibrium label).

**B12 Teng et al. 2025 (af2rave, Digital Discovery).** Data: AF2 predictions as seeds for MD with a learned reaction coordinate. Link: AF2 + physics sampling pipeline to generate ensembles from single predictions. Quote: "AlphaFold2-RAVE integrates machine learning-based structure prediction with physics-driven sampling to generate alternative protein conformations efficiently." (ASU abstract). Do: a template for a label pipeline (predict, seed, sample, check); the sampling-efficiency numbers were not read in full.

**B13 Monteiro da Silva et al. 2024 (subsampled AF2 populations, Nat. Commun.).** Data: AF2 inputs with subsampled MSAs. Link: predicts relative populations of conformations (an ensemble label without MD). Quote: "This paper presents an innovative approach for predicting the relative populations of protein conformations using AlphaFold 2" (Crossref JATS). Do: an alternative ensemble source to test against MD labels; not equilibrium-confirmed by itself.

**B14 Vandermause et al. 2020 (on-the-fly active learning, npj Comput. Mater.).** Data: force-field training sets built during MD. Link: active learning for the next simulation batch. Method: uncertainty-triggered ab initio/quantum calls and Bayesian force fields. Quote: "Machine learned force fields typically require manual construction of training sets consisting of thousands of first principles calculations" (Crossref JATS). Do: the uncertainty-triggered acquisition idea for choosing which designs to simulate next.

**B15 Meng & Karniadakis 2020 (multi-fidelity composite NN, J. Comput. Phys.).** Data: a few high-fidelity plus many low-fidelity data. Link: cheap labels plus a few expensive ones (our fastDNA labels: cheap pseudo-labels vs expensive equilibrated runs). Method: three-network composite with linear and nonlinear low-to-high correlations. Quote: "only a very small set of high-fidelity data is available while inexpensive lower fidelity data may be plentiful" (ScienceDirect abstract). Do: test a multi-fidelity head (cheap short-run label + few equilibrated labels).

**B16 Peherstorfer, Willcox, Gunzburger 2018 (multifidelity survey, SIAM Rev.).** Data: model hierarchies. Link: general framework: adaptation, fusion, filtering. Quote: "We categorize multifidelity methods according to three classes of strategies: adaptation, fusion, and filtering." (abstract). Do: use as the reference taxonomy for the multi-fidelity design.

**B17 Kendall & Gal 2017 (aleatoric vs epistemic uncertainty).** Data: vision regression with heteroscedastic noise. Link: a noise-aware loss (input-dependent aleatoric variance) for noisy simulation labels, plus epistemic variance for acquisition. Method: Bayesian deep learning with both terms. Quote: "Aleatoric uncertainty captures noise inherent in the observations." (arXiv abstract). Do: fit a per-design aleatoric variance from replicate spread, and an epistemic term from an ensemble of predictors.

**B18 Hinton, Vinyals, Dean 2015 (distillation).** Data: ensemble predictions. Link: compressing an ensemble of predictors into one model; the analogue of distilling many simulation seeds into one predictor. Quote: "it is possible to compress the knowledge in an ensemble into a single model which is much easier to deploy" (arXiv abstract). Do: test distillation of a replica-averaged label into the single-structure predictor (HYPOTHESIS, see section 6).

**B19 Hestness et al. 2017 (data scaling).** Data: deep-learning data and model scaling. Link: the expectation that more in-style data helps (fastDNA lesson: only in-style data helped). Quote: "This paper presents a large scale empirical characterization of generalization error and model size growth" (arXiv abstract). Do: fit a learning curve per data type before buying more simulations (HYPOTHESIS for our data).

**B20 Ouldridge, Louis, Doye 2011 (oxDNA coarse-grained DNA model).** Data: simulated ssDNA/dsDNA, hairpins, duplexes; thermodynamic and mechanical properties. Link: the engine and model for our oxDNA runs; validation references (hairpin/duplex free energies). Quote: "The model incorporates the specificity of Watson–Crick base pairing, but otherwise neglects sequence dependence of interaction strengths" (ASU abstract). Do: use its hairpin and duplex benchmarks as the known-answer controls required by COMMON rule 1.

**B21 Snodin et al. 2015 (oxDNA2 / extended oxDNA).** Data: DNA origami and salt dependence. Link: origami-scale DNA model used in fastDNA-like designs. Quote: "we improve the ability of the model to treat large (kilobase-pair) structures, such as DNA origami" (ASU abstract). Do: confirm the model version and salt used for every system; treat origami as the target system class.

---

## 4. Synthesis

### 4.1 Topic A: what the literature supports (ranked for our use)

1. Effective sample size and burn-in chosen by ESS (A6 Chodera; A22 Lyman-Zuckerman; A23 Zhang 2010). Most transferable, cheap, one line per observable. Caveat (A4, R1): autocorrelation estimates are only as good as the time series; in stuck windows they are lower bounds.
2. Block averaging with a plateau check (A3 Flyvbjerg; A4 sec. 7.3.2). Use together with bootstrap of blocks (A4 sec. 7.6, A8 Hub).
3. Multi-start / split-trajectory agreement (A4 sec. 4 "analysed as if two simulations"; A4 "overlap of independent estimates and confidence intervals as a proxy for convergence"). This is the only literature support we found for "both sides" agreement; it is a proxy, not a test.
4. Free-energy profile error from WHAM with bootstrap of complete histograms (A7, A8), with MBAR as independent cross-check (A5, A11). Report both.
5. Structural-mode convergence (A24 BCOM): overlap of PCA subspaces vs block size; useful for DNA/RNA structure ensembles.
6. Rare-event and unbiased cross-checks: FFS (A15), weighted ensemble (A21), transition-path ensembles and coordinate ranking (A13, A14). These are the answers to "is the coordinate adequate".
7. Bias-based methods with history (A19, A20): usable only with reweighting checks.
8. Replica exchange as fallback: efficiency must be measured (A10 warns; A18 gives a feedback ladder and a convergence measure).

### 4.2 Topic B: transferable methods for structure predictors (ranked)

1. Equilibrium-ensemble targets instead of one structure: BioEmu (B2), AlphaFlow (B8), Majewski (B7), Wayment-Steele (B3), subsampled AF2 populations (B13). These show the training target can be a distribution, but none of the abstracts we read proves that it improves a single-structure predictor's accuracy on a held-out structure. Evidence: moderate (concept), not proven for origami.
2. Noise-aware loss: aleatoric variance per label from replicate spread (B17). Needs replicate labels; fits the noise floor (about 9 su between runs) if the variance is measured per design.
3. Multi-fidelity labels: cheap short-run labels plus a few equilibrated labels (B15, B16). Needs the cheap label to be correlated with the expensive one; check on a held-out subset.
4. Physics-informed hybrid training on origami (B4): hybrid loss (data + physics) and ensemble of models. Closest published analogue to fastDNA; priority for full-text reading.
5. Active learning / acquisition: uncertainty-driven choice of the next simulation batch (B14; epistemic term from B17).
6. Distillation of an ensemble into one predictor (B18). Concept only.
7. Data scaling (B19): fit a learning curve before generating more labels.
8. Surrogates of MD (B9, B10, B11): useful as cheap samplers or initialisers, but their outputs are not equilibrium labels until validated against MD (T13).

### 4.3 Coverage statement

The synthesis above uses only the 45 sources in the table. Claims about numerical gains from ensemble training were NOT found in the abstracts we could read, so they are not stated as results.

---

## 5. Checklist of convergence / equilibrium tests to implement

Tags: REPORTED = the test is in a source I read (location in brackets); the numeric value is given only if the source gives it. REPORTED-INTERNAL = numeric gate from the earlier umbrella review R1 (our own review, not external literature). HYPOTHESIS = my proposal, no source value.

T1. Burn-in by ESS maximisation: choose t0 that maximises effective uncorrelated samples in production (REPORTED, A6 abstract). Record chosen t0 and show sensitivity. Replace any fixed 10 % burn-in (R1 sec. 3: "Burn-in of 10 % is too short"; INTERNAL).
T2. Block averaging: SEM vs block size must plateau (REPORTED, A4 sec. 7.3.2 "should plateau"). Numeric plateau criterion: NOT FOUND in the literature I read. HYPOTHESIS: plateau when SEM changes < 10 % over a doubling of block size.
T3. ESS per window and per observable (REPORTED, A22, A23). R1 gate: N/tau >= 50 per window (REPORTED-INTERNAL, R1 sec. 6, GA). Use also N_blocks >= 20 tau (REPORTED-INTERNAL, R1 GA).
T4. Multi-start agreement from both sides (folded and unfolded seeds). Proxy: overlap of independent estimates and CIs (REPORTED, A4). R1 gate: means agree within 2 SEM and two-sample KS <= 0.2 (REPORTED-INTERNAL, R1 GD).
T5. Split-trajectory check: divide each trajectory into halves and compare (REPORTED, A4 sec. 4). R1 gate: per-window half drift <= 1 SEM (REPORTED-INTERNAL, R1 GH).
T6. Bootstrap CI: percentile 2.5 to 97.5 (REPORTED, A4 sec. 7.6). Caution: unreliable for small samples and heavy tails (REPORTED, A4 sec. 7.6). Use block bootstrap, not per-frame bootstrap, when autocorrelated (REPORTED, A8: bootstrapping of complete histograms more reliable with long autocorrelation).
T7. Coverage factor k in 2 to 3 for standard uncertainty (REPORTED, A4 sec. 7.5 "typically in the range of 2 to 3"). Not for skewed observables (use bootstrap).
T8. Markov / Chapman-Kolmogorov test for any MSM (REPORTED, A17: "Chapman–Kolmogorov test" in the section list; numeric threshold not read). HYPOTHESIS: use the test across lag times with the implied timescales stable.
T9. Structural-mode overlap vs block size (BCOM): overlap should approach unity as sampling improves (REPORTED, A24: "covariance overlap will approach unity"; numeric threshold NOT FOUND).
T10. WHAM vs MBAR agreement (REPORTED method, A5/A7/A8); numeric: R1 gate 0.5 kT (REPORTED-INTERNAL, R1 GG). Overlap matrix between neighbouring windows must be shown (REPORTED-INTERNAL: R1 gate median acceptance >= 0.20 for replica exchange between windows).
T11. Replica-exchange efficiency: report round trips in coordinate space, not window-label space (INTERNAL, R1 sec. 4: "Round trips are counted in window-label space, not Q space"). Numeric round-trip threshold: NOT FOUND in the literature read. R1 gate: median >= 2 coordinate-space round trips (REPORTED-INTERNAL, R1 GC).
T12. Coordinate adequacy: committor/transition-path test (REPORTED method, A13, A14: BIC screening). Numeric committor threshold: NOT FOUND. R1 gate: q_fold choice robust at -2, 0, +2 (REPORTED-INTERNAL, R1 GF) and delta_g within 2 kT across thresholds (REPORTED-INTERNAL).
T13. Surrogate or label validation: any model-generated ensemble (B9, B10) must reproduce the MD ensemble on held-out designs (HYPOTHESIS; no literature threshold found).
T14. Detailed balance / reversibility of the MC engine and block kernel: NOT FOUND in the literature read. HYPOTHESIS: run a two-state toy with known rates; test forward/backward fluxes; include a negative control (deliberately biased acceptance must fail).
T15. Non-visited space: any state absent from a trajectory cannot be concluded absent (REPORTED, A4 sec. 6). Require coverage of the reference states before a free-energy statement.
T16. Negative controls per test (REPORTED-INTERNAL, R1 sec. 8 and COMMON rule 1): each gate must fail on a deliberately wrong ensemble.
T17. R-hat: use rank-normalised R-hat and quantile ESS (A2). Numeric threshold: NOT VERIFIED (paper body not read). Do not use the classic R-hat threshold until read.

Thresholds we could not source: R-hat cut-offs (A2 body), block-plateau criterion (A4), committor values (A13), round-trip counts (A10, A18). These are listed as NOT FOUND above and must not be used as literature values.

---

## 6. Dataset and label changes that could improve training (all HYPOTHESIS)

H1. Replace one simulation label per design by the ESS-weighted average over >= 2 independent, equilibrium-confirmed seeds (A6, A22, A23; B2 concept). Report the replicate spread as aleatoric variance (B17).
H2. Use the replicate spread per design as the per-sample noise weight in the loss (B17), so noisy labels count less, and track whether validation error falls.
H3. Keep both basins as separate labels when the two-start test (T4) fails, instead of averaging (the R1 review shows the umbrella windows disagree by > 2 Q), and test a mixture head (B2, B8).
H4. Multi-fidelity: cheap short-run labels (or a predictor-generated pseudo-label) as a low-fidelity head plus a few equilibrated labels as the high-fidelity head (B15, B16). Test on a held-out subset of designs.
H5. Active learning: choose the next designs to simulate by ensemble disagreement of the predictor (B14, B17 epistemic term); simulate the most uncertain ones first.
H6. Distil a replica-averaged label into the single-structure predictor (B18); compare with training on the medoid of the ensemble (medoid = the sampled structure with the highest population in the ESS-weighted set).
H7. Fit a data-scaling curve (B19) on in-style designs before generating more labels; the fastDNA lesson (only in-style data helped) predicts a steep curve for in-style and a flat one for out-of-style.
H8. Hybrid physics term (B4): add a physics-based penalty (for example an oxDNA energy or a geometric restraint) to the loss; check it on held-out origami shapes.

---

## 7. Not found / uncertain

* Replacing a single noisy label by an equilibrium-weighted ensemble or medoid, and its effect on predictor accuracy: NO source found in the abstracts read. Wayment-Steele (B3) and Monteiro da Silva (B13) produce ensembles, not medoids; Truong-Quoc (B4) is the closest DNA origami work but its label design was not read.
* RNA 3D predictors trained with MD refinement: NOT FOUND (RhoFold+, DRfold2 abstracts do not mention MD labels). Not stated as a fact.
* NuFold: NOT searched in depth; no source listed.
* trRosettaRNA2 (bioRxiv 10.1101/2025.04.09.647915): DOI-consistent title found by Crossref but no abstract read; dropped. A Nature Methods version was not found.
* Detailed balance checks for MC engines, reversibility of block kernels, round-trip statistics thresholds, committor numeric thresholds: NOT FOUND in the abstracts read. Full texts of Best-Hummer, Peters-Trout, Trebst were not read past the abstract/intro.
* MBAR convergence diagnostics beyond overlap and uncertainty: NOT FOUND in Shirts 2008 abstract; full text not read.
* Geyer 1992 (integrated autocorrelation time) and Gelman-Rubin full text: proxy pages empty; abstracts only.
* Vehtari 2021: thresholds not read (see T17).
* Bussi & Laio 2020: no abstract obtained; dropped.
* Sugita & Okamoto 1999 REMD: DOI not verified; dropped.
* The Grossfield review cites a "reverse cumulative averaging" method (Yang, Bitetti-Putzer, Karplus 2004) and Abraham & Gready 2008 on REMD mixing; not opened, not in the table.
* Springer/Nature 503 on the proxy and public site during this session: abstracts for Nat Commun, Nature, Nat Mater, Nat Methods and npj papers taken from Crossref JATS or Europe PMC, which are the publisher-supplied abstracts; the full texts were not read.
* Quotes marked "NO QUOTE": none were needed; every quote above was copied from text returned by a tool in this session. Quotes from the arXiv API and Crossref are copies of the API text (they can contain LaTeX or line breaks).
* Journal and year details for arXiv preprints come from arXiv metadata; the published venue (ICML/NeurIPS/ICLR) is from the arXiv comments or search snippets and was not checked against the proceedings.
* Lane hygiene: scratch files were written to <WORK>/lit/LIT_B_scratch/ (Crossref table, arXiv XML, Europe PMC XML fetch attempt). This is outside the single-file rule; the folder should be deleted by the lead (no rm available to this lane).

---

## 8. Concrete next steps (for the lead)

1. Read the full text of Truong-Quoc et al. (B4, DGNN origami, via ASU) and Lewis et al. (B2, BioEmu structured abstract and numeric results) before any label design.
2. Read Vehtari et al. (A2) full text for the R-hat rank-normalised thresholds; then fill T17.
3. Read Grossfield review section 7.3.2 numerically once more for plateau criteria (T2) and add a fixed numeric rule with HYPOTHESIS tag.
4. Implement T1, T3, T6 on the existing earlier umbrella data as a re-analysis (no new runs), with negative controls (T16).
