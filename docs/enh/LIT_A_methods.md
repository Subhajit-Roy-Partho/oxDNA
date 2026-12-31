# LIT-A: enhanced-sampling methods for coarse-grained and atomistic nucleic acids

Lane: LIT-A (oxDNA-ENH programme). Date: 2026-12-28. Scope: literature review plus a read-only check of the local oxDNA clone. No engine runs, no data, no sealed or held-out material read.
Tags used: MEASURED (read from a source file or doc in this session), REPORTED (claim from a paper, with a quote), HYPOTHESIS (my inference, needs a test).
Delegation: none. All searches, DOI checks and reads were done directly by the lane so that each quote could be checked against text that was opened.

## 0. Headline

- 41 literature sources, all DOI-OK on Crossref (checked 2026-12-28). Read depth: 35 abstract plus partial text (introduction, methods or results excerpt), 6 abstract only, 0 complete full texts. Plus 5 local files (S1 to S4 and R1, section 2b).
- Method families with direct evidence on DNA in oxDNA: umbrella sampling in VMMC with histogram reweighting (L01, L05, L08) and forward flux sampling for hybridisation and hairpin rates (L05; FFS also in L06 per search snippet only, see section 3).
- The oxDNA source has a native VMMC umbrella bias. It multiplies the acceptance probability of every trial move by the weight ratio (MEASURED, src/Backends/VMMC_CPUBackend.cpp). That is an in-dynamics bias of the Torrie-Valleau type, not a block filter.
- The oxDNA source has no window-exchange umbrella, no OPES, no weighted ensemble and no path-sampling code (MEASURED by grep). A parallel-tempering VMMC backend exists (PT_VMMC_CPUBackend.h; only its struct declarations were read, with per-replica T and w fields).
- RNA evidence for metadynamics, CV-tempering and path-CV methods is all-atom (L22, L23, L20, L25, L24, L30). Coarse-grained RNA evidence is limited to oxRNA structure tests (L12) and the adenine riboswitch kissing umbrella (L09, all-atom).
- No paper was found that analyses block accept or reject biasing over unbiased dynamics. The block-filter failure in the local review R1 therefore rests on that review alone (section 4.2).

## 1. Scope and search log

Date of search: 2026-12-28. ASU Library status: bridgeConnected true, signedIn true, proxyAccess true.

**asu_search (library catalogue), 16 queries in two batches (8 failed by size, 8 returned):**
- First batch of 8 queries (oxDNA umbrella, FFS DNA hybridisation, Ouldridge thermodynamics, Ouldridge hairpin kinetics, weighted ensemble nucleic acid, well-tempered metadynamics RNA, OPES, MSM RNA hairpin): the combined result exceeded the size limit and was not readable. The same topics were then run as WebSearch (below).
- `replica exchange with solute tempering RNA`: 11 hits. Includes "Toward Convergence in Folding Simulations of RNA Tetraloops: Comparison of Enhanced Sampling Techniques" (not opened; not counted).
- `path collective variables RNA folding funnel metadynamics`: 0 hits.
- `kissing loop RNA molecular dynamics simulation`: 63 hits. Used: the adenine riboswitch umbrella paper (L09) and the MMLV kissing complex NE-MD paper (L41), both opened.
- `transition path sampling committor nucleic acid`: 9 hits. Not opened: "Artificial Intelligence Resolves Kinetic Pathways of Magnesium Binding to RNA" (not counted).
- `machine learned collective variables deep LDA molecular dynamics`, `sketch-map VAMP TICA Markov state model RNA`, `oxDNA virtual move Monte Carlo`: 0 hits each.
- `oxRNA coarse-grained RNA model simulation`: empty result.

**WebSearch (standard mode), 37 discovery queries** (generic scientific terms only). Topics: oxDNA umbrella and duplex free energy; Ouldridge 2011 thermodynamics; FFS DNA hybridisation (x3); Šulc 2012; oxRNA (x2); Romano/Ouldridge hairpin kinetics; Schreck hairpin FFS; Allen FFS review; weighted ensemble (x2); Bussi/Parrinello RNA tetraloop metadynamics; OPES (x2); Bottaro/Pinamonti path CV; SPIB; VAMPnets/TICA; Pande RNA hairpin MSM; Šponer/Bussi tetraloop; Pietrucci/Laio path CV; HREX/window exchange acceptance; VMMC (Whitelam); oxDNA Holliday junction; oxRNA kissing loop; REST2 RNA; Bowman adaptive MSM; Barducci WT-metaD; TAE; deep-TICA; autoencoder CVs; WE RNA/DNA rates; riboswitch enhanced sampling; Mosayebi loop stacking; Bolhuis TPS; VDE; Huang MSM GCAA; string method; Di Palma kissing loop; oxDNA software paper; oxDNA documentation (FFS, umbrella).

**Crossref (public metadata, generic title terms):** formal checks of 41 DOIs (title, year, author names), plus bibliographic lookups to correct wrong DOIs found in search snippets (section 5). Several guessed DOIs returned other papers (for example 10.1063/1.4922945 is a transistor paper, 10.1016/j.sbi.2014.09.003 is a SNARE paper); these were rejected and replaced.

**Local, read-only:** <WORK>/COMMON.md (rules); <REVIEWS>/R1_umbrella/REPORT.md (grep excerpts); oxDNA clone at <WORK>/oxDNA: docs/source/umbrella_sampling.md (first 5000 of 9292 chars), docs/source/ffs.md (first 3500 of 7935 chars), src/Backends/VMMC_CPUBackend.cpp (grep plus lines 215-302, 1328-1340, 1402-1418), src/Backends/PT_VMMC_CPUBackend.h (grep), src/Forces/Metadynamics/meta_utils.h (first 25 lines), LICENSE (first 3 lines), and grep counts for each method name across src, analysis and utils.

**Library read failures:** Springer Nature pages (Sci Rep 10.1038/srep22863; BMC version of Di Palma via the publisher; Nat Commun via the publisher) returned HTTP 503 on retry. Di Palma and VAMPnets were read through the PMC mirror instead. Sci Rep Wang/Starr 2016 was not read and is excluded.

## 2. Source table

Read depth: ABS = abstract only. ABS+ = abstract plus an introduction or methods excerpt (stated offset or section). FULLTEXT = none. SNIPPET-ONLY = none counted.

### 2a. Literature (41)

| ID | First / last author | Year | Journal | DOI | DOI status | Read depth |
|---|---|---|---|---|---|---|
| L01 | Ouldridge / Doye | 2011 | J. Chem. Phys. | 10.1063/1.3552946 | DOI-OK | ABS+ (abstract; text to char 16500) |
| L02 | Šulc / Louis | 2012 | J. Chem. Phys. | 10.1063/1.4754132 | DOI-OK | ABS+ (abstract, intro) |
| L03 | Snodin / Doye | 2015 | J. Chem. Phys. | 10.1063/1.4921957 | DOI-OK | ABS+ (abstract, intro) |
| L04 | Ouldridge / Louis | 2013 | Nucleic Acids Res. | 10.1093/nar/gkt687 | DOI-OK | ABS+ (abstract, methods to char 11000) |
| L05 | Schreck / Doye | 2015 | Nucleic Acids Res. | 10.1093/nar/gkv582 | DOI-OK | ABS+ (abstract, methods to char 11000) |
| L06 | Mosayebi / Doye | 2014 | J. Phys. Chem. B | 10.1021/jp510061f | DOI-OK | ABS+ (abstract, intro) |
| L07 | Ouldridge / Doye | 2010 | Phys. Rev. Lett. | 10.1103/PhysRevLett.104.178101 | DOI-OK | ABS+ (abstract, intro) |
| L08 | Doye / Ouldridge | 2022 | Frontiers of Nanoscience, ch. 9 (Elsevier) | 10.1016/B978-0-12-824406-7.00016-6 | DOI-OK (Crossref has no author list; authors from the publisher page) | ABS+ (sections 9.1 to 9.2) |
| L09 | Di Palma / Bussi | 2015 | BMC Bioinformatics | 10.1186/1471-2105-16-S9-S6 | DOI-OK | ABS+ (PMC mirror: abstract, intro, methods) |
| L10 | Jin / Maibaum | 2019 | J. Chem. Phys. | 10.1063/1.5054593 | DOI-OK | ABS+ (abstract, intro) |
| L11 | Whitelam / Geissler | 2007 | J. Chem. Phys. | 10.1063/1.2790421 | DOI-OK | ABS+ (abstract, intro) |
| L12 | Šulc / Louis | 2014 | J. Chem. Phys. | 10.1063/1.4881424 | DOI-OK | ABS+ (abstract, intro) |
| L13 | Allen / ten Wolde | 2009 | J. Phys.: Condens. Matter | 10.1088/0953-8984/21/46/463102 | DOI-OK | ABS |
| L14 | Allen / ten Wolde | 2006 | J. Chem. Phys. | 10.1063/1.2198827 | DOI-OK | ABS+ (abstract, intro) |
| L15 | Zuckerman / Chong | 2017 | Annu. Rev. Biophys. | 10.1146/annurev-biophys-070816-033834 | DOI-OK | ABS+ (abstract, intro) |
| L16 | Bose / Dickson | 2025 | J. Chem. Theory Comput. | 10.1021/acs.jctc.4c01141 | DOI-OK | ABS+ (abstract, intro) |
| L17 | Barducci / Parrinello | 2008 | Phys. Rev. Lett. | 10.1103/PhysRevLett.100.020603 | DOI-OK | ABS+ (abstract, intro) |
| L18 | Invernizzi / Parrinello | 2020 | J. Phys. Chem. Lett. | 10.1021/acs.jpclett.0c00497 | DOI-OK | ABS+ (abstract, intro) |
| L19 | Invernizzi / Parrinello | 2022 | J. Chem. Theory Comput. | 10.1021/acs.jctc.2c00152 | DOI-OK | ABS+ (abstract, intro) |
| L20 | Gil-Ley / Bussi | 2015 | J. Chem. Theory Comput. | 10.1021/ct5009087 | DOI-OK | ABS+ (abstract, intro) |
| L21 | Bussi / Bussi (single author) | 2013 | Mol. Phys. | 10.1080/00268976.2013.824126 | DOI-OK | ABS+ (abstract, intro) |
| L22 | Kührová / Banáš | 2016 | J. Chem. Theory Comput. | 10.1021/acs.jctc.6b00300 | DOI-OK | ABS+ (abstract, intro) |
| L23 | Bottaro / Bussi | 2016 | J. Phys. Chem. Lett. | 10.1021/acs.jpclett.6b01905 | DOI-OK | ABS+ (abstract, intro) |
| L24 | Bottaro / Bussi | 2016 | Nucleic Acids Res. | 10.1093/nar/gkw239 | DOI-OK | ABS+ (abstract, intro) |
| L25 | Lazzeri / Faccioli | 2023 | Biophys. J. | 10.1016/j.bpj.2023.06.012 | DOI-OK | ABS (plus significance statement) |
| L26 | Chen / Ferguson | 2018 | J. Chem. Phys. | 10.1063/1.5023804 | DOI-OK | ABS |
| L27 | Chen / Ferguson | 2018 | J. Comput. Chem. | 10.1002/jcc.25520 | DOI-OK | ABS+ (abstract, intro) |
| L28 | Bonati / Parrinello | 2020 | J. Phys. Chem. Lett. | 10.1021/acs.jpclett.0c00535 | DOI-OK | ABS+ (abstract, intro) |
| L29 | Bonati / Parrinello | 2021 | PNAS | 10.1073/pnas.2113533118 | DOI-OK | ABS+ (significance, abstract) |
| L30 | Fröhlking / Gervasio | 2024 | J. Chem. Phys. | 10.1063/5.0202156 | DOI-OK | ABS+ (abstract, intro, section list) |
| L31 | Mardt / Noé | 2018 | Nat. Commun. | 10.1038/s41467-017-02388-1 | DOI-OK | ABS+ (PMC mirror: abstract, intro) |
| L32 | Wehmeyer / Noé | 2018 | J. Chem. Phys. | 10.1063/1.5011399 | DOI-OK | ABS+ (abstract, intro) |
| L33 | Hernández / Pande | 2018 | Phys. Rev. E | 10.1103/PhysRevE.97.062412 | DOI-OK | ABS+ (abstract, intro) |
| L34 | Bowman / Pande | 2010 | J. Chem. Theory Comput. | 10.1021/ct900620b | DOI-OK | ABS+ (abstract, intro) |
| L35 | Chodera / Noé | 2014 | Curr. Opin. Struct. Biol. | 10.1016/j.sbi.2014.04.002 | DOI-OK | ABS (highlights) |
| L36 | Huang / Pande | 2010 (Crossref year 2009) | Pac. Symp. Biocomput. | 10.1142/9789814295291_0025 | DOI-OK | ABS+ (abstract, intro, PMC mirror) |
| L37 | Bolhuis / Geissler | 2002 | Annu. Rev. Phys. Chem. | 10.1146/annurev.physchem.53.082301.113146 | DOI-OK | ABS+ (abstract, intro) |
| L38 | Dellago / Chandler | 1998 | J. Chem. Phys. | 10.1063/1.475562 | DOI-OK | ABS |
| L39 | E / Vanden-Eijnden | 2002 | Phys. Rev. B | 10.1103/PhysRevB.66.052301 | DOI-OK | ABS |
| L40 | Chong / Zuckerman | 2017 | Curr. Opin. Struct. Biol. | 10.1016/j.sbi.2016.11.019 | DOI-OK | ABS+ (highlights, intro) |
| L41 | Chen / García | 2012 | PNAS | 10.1073/pnas.1119552109 | DOI-OK | ABS+ (abstract, author summary) |

Author lists and years for L01 to L41 are from Crossref (first and last family name). Where the Crossref author list differed from my first recollection, the Crossref order was used.

### 2b. Local software and review files (not counted as literature)

| ID | File | Read depth | Note |
|---|---|---|---|
| S1 | <WORK>/oxDNA/docs/source/umbrella_sampling.md | partial (first 5000 of 9292 chars) | oxDNA umbrella sampling doc, VMMC only |
| S2 | <WORK>/oxDNA/docs/source/ffs.md | partial (first 3500 of 7935 chars) | oxDNA FFS doc |
| S3 | <WORK>/oxDNA/src/Backends/VMMC_CPUBackend.cpp (and PT_VMMC_CPUBackend.h, FFS_MD_CPUBackend.cpp listing, src/Forces/Metadynamics/) | grep plus line reads | engine support, see section 4.4 |
| S4 | <WORK>/oxDNA/LICENSE | first 3 lines | GNU GPL v3 |
| R1 | <REVIEWS>/R1_umbrella/REPORT.md | grep excerpts | local review of the earlier failed umbrella run (context, not literature) |

## 3. Per-source notes

Quotes are verbatim from the text opened. Location is given in brackets. Numbers are copied from the location shown; none were computed here.

### 3.1 oxDNA and oxRNA model papers and nucleic-acid kinetics

**L01 Ouldridge, Louis, Doye 2011 (J. Chem. Phys. 134, 085101).** Data: none (model paper). Model: sequence-averaged oxDNA, a 3-D rigid-nucleotide model. Method: thermodynamics and structure of hybridisation, hairpins and stacking. Tools: oxDNA (GPL-3.0, S4). Key claim [abstract]: "We quantify the relation to experiment of the thermodynamics of single-stranded stacking, duplex hybridization, and hairpin formation". Limits: no sequence dependence [abstract]; the umbrella sampling used for thermodynamics is not confirmed in the text read. Relevance: the base model for DNA hairpin and duplex controls.

**L02 Šulc et al. 2012 (J. Chem. Phys. 137, 135101).** Data: fitted to melting temperatures of short duplexes. Method: histogram reweighting of sequence-dependent parameters [abstract]: "By developing a histogram reweighting technique, we are able to fit our parameters to the melting temperatures of thousands of sequences." Also: "(e) the structure of a kissing-loop complex" [abstract, application list]. Limits: parameters fitted to duplex melting. Relevance: sequence-dependent DNA control; kissing-loop structure as a test case.

**L03 Snodin et al. 2015 (J. Chem. Phys. 142, 234901).** Data: DNA origami and salt. Model: oxDNA2 with explicit major and minor grooves and salt dependence. Key quote [intro/abstract]: "we improve the ability of the model to treat large (kilobase-pair) structures, such as DNA origami". Limits: DNA only; RNA not covered. Relevance: origami motifs (oxDNA2 choice).

**L04 Ouldridge et al. 2013 (Nucleic Acids Res. 41, 8886).** Data: oligomer association kinetics. Method: Langevin dynamics [methods, char 7500 to 11000]: "The majority of simulations in this work were performed using a Langevin Dynamics (LD) algorithm". Key claim [abstract]: "Initial contacts must be stabilized by two or three base pairs before full zippering is likely, resulting in negative effective activation enthalpies." Register and trap pathways [abstract]: "we observe two alternative pathways—pseudoknot and inchworm internal displacement". Limits: FFS not confirmed in the text read (the abstract does not name a rate method). Relevance: misaligned-register traps, which matter for a kissing or hairpin complex.

**L05 Schreck et al. 2015 (Nucleic Acids Res. 43, 6181).** Data: hairpin-bearing probe/target strands of Gao et al. Method [methods, char 3500 to 11000]: "Thermodynamic results presented in this work are obtained using the virtual-move Monte Carlo (VMMC) algorithm"; "To accelerate equilibration, we use biased umbrella sampling (32) to overcome barriers between local minima of free energy"; "We use forward flux sampling (FFS) to determine the rates of hybridization". Key numbers [abstract]: "3-base pair hairpins reduce the hybridization rate by a factor of 2, and 4-base pair hairpins by a factor of 10"; melting rates "accelerated by factors of ∼100 and ∼2000". Mechanism [abstract]: "This surprisingly large speed-up occurs because hairpins form during the melting process, and significantly lower the free energy barrier for dissociation." Limits [methods]: "oxDNA will not be able to treat phenomena that depend sensitively" on grooving, salt ions and anisotropic elasticity. Relevance: the closest oxDNA precedent for a hairpin-plus-duplex rate study with both umbrella (thermodynamics) and FFS (rates).

**L06 Mosayebi et al. 2014 (J. Phys. Chem. B 118, 14326).** Data: DNA hairpin closing times. Method: oxDNA; closing time versus temperature; loop stacking scaled. Key quote [abstract]: "The hairpin closing process involves the formation of an initial nucleus of one or two bonds in the stem". Numbers: none quoted. Limits [abstract]: "stacking must be very strong to induce this experimentally observed behavior". FFS: the WebSearch snippet says closing rates were also measured with FFS; this is NOT confirmed in the text read, so treat it as SNIPPET-ONLY. Relevance: a 27-32 nt hairpin closes via nucleation then zippering; loop stacking sets the rate.

**L07 Ouldridge, Louis, Doye 2010 (Phys. Rev. Lett. 104, 178101).** Model paper: rigid-nucleotide DNA model applied to DNA tweezers. Key quote [abstract]: "We introduce a coarse-grained rigid nucleotide model of DNA that reproduces the basic thermodynamics of short strands". Limits: DNA. Relevance: origin of the oxDNA family; a free-energy landscape of a machine cycle was computed with it.

**L08 Doye, Louis, Schreck, Romano, Harrison, Mosayebi, Engel, Ouldridge 2022 (Frontiers of Nanoscience ch. 9).** Review of free energy landscapes for DNA. Key quote [sec 9.2]: "we have almost exclusively used one of the simplest and earliest of such methods, namely umbrella sampling". WHAM [sec 9.2]: "constructed from the set of biased probability distributions using the weighted histogram analysis method". Overlap [sec 9.2]: "sufficient overlap between the probability distributions for adjacent points on the order parameter grid". Limits: review; no numbers read. Relevance: the best summary of how oxDNA free-energy landscapes are computed (umbrella windows on order parameters, WHAM). Confirms that the group's practice is windowed umbrella with WHAM, not window exchange.

**L09 Di Palma, Bottaro, Bussi 2015 (BMC Bioinformatics 16, S6).** Data: adenine riboswitch kissing-loop complex, atomistic explicit solvent. Method: umbrella sampling on the inter-loop distance, two initialisation protocols. Key quote [results/discussion]: "the dependence of its value on the initialization protocol of the umbrella sampling simulations posed some questions on the quantitative interpretation of the results". Key result [results]: the ligand "could stabilize the kissing loop complex" (qualitative). Limits: convergence; initialisation dependence (a hysteresis-like failure). Relevance: a direct kissing-complex umbrella with a distance coordinate; shows the failure mode for kissing complexes.

**L10 Jin and Maibaum 2019 (J. Chem. Phys. 150, 105103).** Data: DNA hybridisation in oxDNA2, Brownian dynamics. Method: Markov state model on inter-strand hydrogen-bond patterns plus transition path theory. Key quote [abstract]: "we perform a large number of Brownian dynamics simulations of the hybridization process using the coarse-grained oxDNA2 model". Key finding [abstract]: "We also show that the number of formed base pairs by itself is insufficient to describe the transition state of the hybridization process." Limits: one oxDNA2 BD setup; the state decomposition is a choice. Relevance: a CV-choice warning and a worked MSM plus TPT pipeline on oxDNA.

**L11 Whitelam and Geissler 2007 (J. Chem. Phys. 127, 154101).** Method: virtual-move Monte Carlo (VMMC) cluster moves for strongly attractive particles. Key quote [abstract]: "Our algorithm avoids this problem by proposing simultaneous moves of collections (clusters) of particles according to gradients of interaction energies." [abstract]: "Standard Monte Carlo techniques employ sequential updates of particles and can suffer from low acceptance rates when attractions are strong." Limits: the detailed-balance argument (appendix B) was not read; the algorithm is the move kernel that oxDNA uses. Relevance: this is the MC kernel behind the oxDNA umbrella and FFS-type work.

**L12 Šulc, Romano, Ouldridge, Doye, Louis 2014 (J. Chem. Phys. 140, 235102).** Data: oxRNA structural tests: pseudoknot, kissing loop, hexagonal nanoring, hairpin unzipping. Key quote [abstract]: "The model is designed to reproduce structural, mechanical, and thermodynamic properties of RNA". Code [abstract]: "The source code implementing the model is released for public use." Limits: the WebSearch snippet says oxRNA overestimates the stability of duplexes with mismatches in internal loops; this is SNIPPET-ONLY, not verified here. No enhanced sampling in the oxRNA paper was read. Relevance: the only coarse-grained RNA model in the set; kissing and hairpin tests exist.

### 3.2 Forward flux sampling, weighted ensemble and transition paths

**L13 Allen, Valeriani, ten Wolde 2009 (J. Phys.: Condens. Matter 21, 463102).** Review of FFS. Key quote [abstract]: "Forward flux sampling uses a series of interfaces between the initial and final states to calculate rate constants and generate transition paths". Limits: abstract only. Relevance: the basic method for rates.

**L14 Allen, Frenkel, ten Wolde 2006 (J. Chem. Phys. 124, 194111).** Efficiency analysis of FFS-type schemes. Key quote [abstract]: "We derive analytical expressions for the computational cost of using these methods and for the statistical error". Numbers: none quoted; the test system is a 2-D Maier-Stein problem [abstract]. Limits: not nucleic acids. Relevance: gives the cost and error formulas needed to size an FFS campaign before running it.

**L15 Zuckerman and Chong 2017 (Annu. Rev. Biophys. 46, 43).** Review of weighted ensemble. Key quote [abstract]: "The WE strategy can achieve superlinear scaling—the unbiased estimation of key observables such as rate constants and equilibrium state populations". Engine [abstract]: "WE software can be used to control any dynamics engine, such as standard molecular dynamics and cell-modeling packages." Limits: no nucleic-acid application quoted. Relevance: engine-agnostic and unbiased, so it could wrap a VMMC kernel (HYPOTHESIS).

**L16 Bose, Kilinc, Dickson 2025 (J. Chem. Theory Comput. 21, 1805).** Key quote [abstract]: "this flux depends exponentially on the number of splitting events that a given trajectory experiences before reaching the target state". Merging bias [abstract]: "we identify a source of bias that occurs when τ > τWE, which we refer to as 'merging bias'". Limits: the bias is for MSMs built on WE data with lag above the resampling interval. Relevance: a pitfall if WE is combined with MSMs.

**L40 Chong, Saglam, Zuckerman 2017 (Curr. Opin. Struct. Biol. 43, 88).** Review of path sampling. Key quote [highlights]: "Key strengths are the efficient calculation of transition trajectories and rate constants". Limits: review. Relevance: map of path methods (TPS, FFS, WE) for biomolecules.

**L37 Bolhuis, Chandler, Dellago, Geissler 2002 (Annu. Rev. Phys. Chem. 53, 291).** Transition path sampling review. Key quote [abstract]: "These methods allow computational studies of rare events without requiring prior knowledge of mechanisms, reaction coordinates, and transition states." Limits: review; needs an initial reactive path. Relevance: committor and TPS validation of a CV.

**L38 Dellago, Bolhuis, Csajka, Chandler 1998 (J. Chem. Phys. 108, 1964).** TPS for rate constants. Key quote [abstract]: "the method relies neither on prior knowledge nor on explicit specification of transition states". Limits: abstract only; a simple model. Relevance: origin of the TPS rate method.

**L39 E, Ren, Vanden-Eijnden 2002 (Phys. Rev. B 66, 052301).** String method. Key quote [abstract]: "Free energy barriers and transition rates can then be determined by a standard umbrella sampling around the string." Limit [abstract]: "complex systems with relatively smooth energy landscapes". Applications: Lennard-Jones clusters and a magnetic film [abstract]. Limits: no nucleic-acid application read. Relevance: a path-plus-umbrella option if a single pathway is needed.

### 3.3 Umbrella sampling and biased Monte Carlo

**L17 Barducci, Bussi, Parrinello 2008 (Phys. Rev. L 100, 020603).** Well-tempered metadynamics. Key quote [introduction]: "In metadynamics, the system evolution is biased by a history-dependent potential that is constructed as the sum of Gaussian functions". Monte Carlo bias [introduction]: "In a MC run, this can be done by varying the MC acceptance probability every time a new configuration is visited". Free-energy convergence [introduction]: "In a single run, the free energy does not converge to a definite value but fluctuates around the correct result". Tuning [abstract]: "The parameters of the simulation can be tuned so as to focus the computational effort only on the physically relevant regions". Limits: alanine dipeptide test only. Relevance: the standard reference that an MC acceptance bias is a valid in-dynamics bias; the MC form is the one oxDNA uses.

**L18 Invernizzi and Parrinello 2020 (J. Phys. Chem. Lett. 11, 2731; OPES).** Key quote [abstract]: "presents a drastic improvement in convergence speed, especially when dealing with suboptimal and/or multidimensional sets of collective variables". Reweighting [abstract]: "it has a straightforward reweighting scheme to recover the statistics of the unbiased ensemble". Limits: OPES is an MD-type on-the-fly bias (no MC variant read). Relevance: OPES reweighting is the alternative to histogram WHAM for an adaptive bias.

**L19 Invernizzi and Parrinello 2022 (J. Chem. Theory Comput. 18, 3988; OPES-explore).** Key quote [abstract]: "We show that when the collective variables are suboptimal, there is an exploration–convergence tradeoff". Limits: no nucleic-acid system in the abstract. Relevance: a warning that a poor CV forces a choice between fast escape and fast convergence.

**L20 Gil-Ley and Bussi 2015 (J. Chem. Theory Comput. 11, 1077; CV-tempering REMD).** Method: "concurrent metadynamics ... integrated in a Hamiltonian replica-exchange scheme". Key quote [abstract]: "We here introduce a novel method where concurrent metadynamics are integrated in a Hamiltonian replica-exchange scheme". Application [abstract]: a tetranucleotide. Limits: MD only; the CV list is fixed. Relevance: an RNA-applied way to combine biases with replica exchange, not usable in an MC engine as it stands.

**L21 Bussi 2013 (Mol. Phys.; HREX in GROMACS).** Method: Hamiltonian replica exchange with arbitrary Hamiltonians per replica. Key quote [abstract]: "applied to study the rearrangement of an RNA tetraloop, where it was used to compare recently proposed force-field corrections". Limits: GROMACS MD; not an oxDNA tool. Relevance: a tested HREX implementation to reuse the design of, not the code.

### 3.4 Metadynamics, path CVs and RNA tetraloop folding (all-atom)

**L22 Kührová, Best, Bottaro, Bussi, Šponer, Otyepka, Banáš 2016 (J. Chem. Theory Comput. 12, 4534).** RNA tetraloops (GAGA). Methods: T-REMD, REST2 and well-tempered metadynamics compared. Key quote [abstract]: "none of the contemporary force fields is able to correctly describe folding of the 5′-GAGA-3′ tetraloop". Artefacts [abstract]: "The first artifact stabilizes the unfolded ensemble, while the second one destabilizes the folded state". Limits: force-field errors dominate over sampling in this test. Relevance: a warning that good sampling does not fix a force-field-limited free energy; any oxRNA result needs the same two-sided check.

**L23 Bottaro, Banáš, Šponer, Bussi 2016 (J. Phys. Chem. Lett. 7, 4032).** UUCG and GAGA tetraloops. Method: parallel tempering with well-tempered metadynamics. CV: eRMSD. Key quote [abstract]: "A key ingredient is the use of a recently developed metric distance, eRMSD, as a biased collective variable". Numbers [abstract]: "30.2 ± 0.5 kJ/mol for UUCG and 7.5 ± 0.6 kJ/mol for GAGA" (folding free energies), described as "in striking disagreement with experimental data". Limits: AMBER χOL3; native fold not the global minimum [abstract]. Relevance: a CV and bias recipe for tetraloops, with numbers to benchmark against.

**L24 Bottaro, Gil-Ley, Bussi 2016 (Nucleic Acids Res. 44, 5883).** Method: fragment ensembles from crystal structures, diffusion maps and Markov models. Key quote [abstract]: "We introduce a method for predicting RNA folding pathways, with an application to the most important RNA tetraloops". Cost [abstract]: "The method is computationally inexpensive and can be used to study arbitrary conformational transitions." Limits: crystal-fragment statistics, not a force-field ensemble. Relevance: a cheap pathway estimator for CV selection on RNA, not a bias.

**L25 Lazzeri, Micheletti, Pasquali, Faccioli 2023 (Biophys. J.).** Method: a variationally improved, history-dependent soft bias on a native-contact CV, all-atom explicit solvent. Key quote [abstract]: "In this scheme, the information about the RNA's native structure is harnessed by a soft history-dependent biasing force". Range [abstract]: "RNA molecules from 20 to 47 nucleotides long". Limits: the bias uses the native structure, so the pathways are biased toward the native-based coordinate; validation is qualitative [abstract]. Relevance: a 27-32 nt RNA of this size lies within range; the native-contact CV is the transferable idea for a coarse-grained model.

**L41 Chen and García 2012 (PNAS 109, E1530).** MMLV kissing complex, nonequilibrium all-atom MD. Key quote [abstract]: "Two hundred and eight dissociation events were simulated (approximately 16 μs total simulation time)". Method [abstract]: "we have developed a detailed model for the kinetic intermediates of the force-induced dissociation". Limits: force-driven, not equilibrium; the kinetic model is an MSM. Relevance: a kissing-complex cost and a dissociation-intermediate picture.

### 3.5 Learned collective variables

**L26 Chen, Tan, Ferguson 2018 (J. Chem. Phys. 149, 072312).** Autoencoder CVs with on-the-fly biasing. Key quote [abstract]: "This technique furnishes explicit and differentiable expressions for the nonlinear collective variables". Tests: alanine dipeptide and Trp-cage [abstract]. Limits: protein tests. Relevance: a differentiable learned CV usable with a bias.

**L27 Chen and Ferguson 2018 (J. Comput. Chem.; MESA).** Key quote [abstract]: "we employ auto-associative artificial neural networks ('autoencoders') to learn nonlinear CVs that are explicit and differentiable functions of the atomic coordinates". Limits: protein tests; all-atom OpenMM plugin. Relevance: as L26.

**L28 Bonati, Rizzi, Parrinello 2020 (J. Phys. Chem. Lett. 11, 2998; Deep-LDA by name in snippets).** Key quote [abstract]: "Designing an appropriate set of collective variables is crucial to the success of several enhanced sampling methods". Method [abstract]: "using Fisher’s linear discriminant as an objective function to maximize the discriminative power of the network". Limits: needs metastable-state labels [abstract: "information limited to the metastable states"]. Relevance: a CV needs labelled metastable basins, which a fold/unfold design provides.

**L29 Bonati, Piccini, Parrinello 2021 (PNAS 118, e2113533118; Deep-TICA).** Key quote [significance]: "We devise a procedure that, by combining machine learning and biased simulations, removes the bottlenecks that hinder convergence". Limits: read only the significance and abstract; the alanine-dipeptide test is from the snippet and not counted. Relevance: learns slow modes from a biased run, then biases along them.

**L30 Fröhlking, Bonati, Rizzi, Gervasio 2024 (J. Chem. Phys. 160, 174109; DeepLNE).** Key quote [abstract]: "a new path-like collective variable called the 'deep-locally non-linear-embedding,'". Limits: trained on a reactive trajectory [abstract]; the RNA GAGA-tetraloop application is listed in the section outline but its numbers were not read. Relevance: a path CV for RNA, but it needs a reactive trajectory first.

**L31 Mardt, Pasquali, Wu, Noé 2018 (Nat. Commun. 9, 5; VAMPnets).** Key quote [abstract, PMC]: "A VAMPnet encodes the entire mapping from molecular coordinates to Markov states, thus combining the whole data processing pipeline in a single end-to-end framework". Limits: test systems are stochastic models and MD; no RNA. Relevance: learned slow-mode MSMs from many short runs.

**L32 Wehmeyer and Noé 2018 (J. Chem. Phys. 148, 241703; TAE).** Key quote [abstract]: "We can show that our time-lagged autoencoder reliably finds low-dimensional embeddings for high-dimensional feature spaces". Tests: alanine dipeptide and villin in the section list; numbers not read. Relevance: slow CV discovery from unbiased data.

**L33 Hernández, Wayment-Steele, Sultan, Husic, Pande 2018 (Phys. Rev. E 97, 062412; VDE).** Key quote [abstract]: "We present the use of a time-lagged VAE, or variational dynamics encoder (VDE), to reduce complex, nonlinear processes to a single embedding". Tests [abstract]: Brownian dynamics and atomistic protein folding. Limits: no nucleic acid. Relevance: as L32, with a saliency check of which features drive the embedding.

### 3.6 Markov state models, adaptive sampling and misfolded states

**L34 Bowman, Ensign, Pande 2010 (J. Chem. Theory Comput. 6, 787).** Key quote [abstract]: "molecular simulations driven by adaptive sampling of networks called Markov State Models (MSMs) can yield tremendous time and resource savings". Limits: abstract and introduction read; test systems in the text not read. Relevance: the adaptive-sampling plan for many short runs.

**L35 Chodera and Noé 2014 (Curr. Opin. Struct. Biol. 25, 135).** Review of MSMs. Key quote [highlights]: "Remaining challenges include fully automated adaptive MSM construction and balancing of statistical and systematic error". Limits: review. Relevance: the list of open problems that a lane must check (statistical versus systematic error).

**L36 Huang, Yao, Bowman, Sun, Guibas, Carlsson, Pande 2010 (Pac. Symp. Biocomput.; PMC4423759).** RNA hairpin (GCAA tetraloop) MSMs at several resolutions. Key quote [abstract]: "The results show that there are no metastable on-pathway intermediate states." Key quote [abstract]: "Instead, the folded state serves as a hub directly connected to multiple unfolded/misfolded states". Limits: the sampling details in the text were not read. Relevance: misfolded states connect to the folded state directly, so a misfolded-trap test must look at hubs, not intermediates.

**L10** (see 3.1). Relevance for MSM is the same.

### 3.7 Kissing loops and riboswitches (with the snippets not counted)

- L09 (see 3.1): umbrella on kissing-loop distance, initialisation dependence.
- L41 (see 3.4): kissing-complex dissociation, 208 events, about 16 μs.
- L02 and L12 (see 3.1): oxDNA and oxRNA kissing-loop structures as tests.

## 4. Synthesis

### 4.1 What worked, by system

- **DNA in oxDNA (VMMC):** umbrella windows on an order parameter with histogram reweighting give melting and hairpin free energies (L01, L02, L05, L08). The group states that it used "almost exclusively" umbrella sampling for landscapes (L08).
- **DNA rates in oxDNA:** FFS on hybridisation and hairpin-driven melting gives rates and the factor-2 and factor-10 hairpin effects (L05). The oxDNA FFS doc says it is "best suited for a transition between two states (A and B) separated by a single barrier with no metastable intermediates" (S2, MEASURED from the doc).
- **Mechanisms in oxDNA (MD or BD):** MSM plus transition path theory on hybridisation (L10). A hairpin nucleus of one or two bonds (L06).
- **RNA in all-atom MD:** well-tempered metadynamics with parallel tempering or REST2 (L22, L23) and native-contact history-dependent bias (L25). Both sets show force-field-limited free energies (L22, L23).
- **RNA kissing complexes:** umbrella on inter-loop distance (L09) and NE-MD plus MSM (L41). Both show that the result depends on the protocol (L09) or on force-driven pathways (L41).

### 4.2 The umbrella-sampling lesson (block filtering versus in-dynamics bias)

- The local review R1 says: "The bias is applied by accepting or rejecting whole 250-step blocks of the UNBIASED engine. That filters, it never pushes." (R1, section 4 item 4; local, not literature.)
- The oxDNA VMMC source applies the bias per trial move: "pprime *= weight / oldweight;" (S3, VMMC_CPUBackend.cpp, the acceptance section). This is the standard Metropolis-type MC bias that L17 describes: "varying the MC acceptance probability every time a new configuration is visited" (MEASURED plus REPORTED).
- Literature on biased block dynamics: NOT FOUND (three targeted queries on block accept or reject, MC acceptance biasing and replica-exchange umbrella). The only related text found is the replica-exchange-umbrella statement in a search snippet (not counted).
- HYPOTHESIS: a block filter over unbiased dynamics cannot cross a barrier that the unbiased engine rarely crosses, because the bias ratio is applied only to whole segments. The per-move form avoids this, but only if the engine's kernel is the one assumed in the bias (detailed balance; L11 is the VMMC kernel reference). A toy negative control should show that a deliberately wrong per-block rule is detected.

### 4.3 Ranked recommendations for a 27-32 nt RNA hairpin or kissing complex (coarse-grained, CPU MC or MD)

1. **Per-move umbrella in the VMMC kernel with WHAM or MBAR (oxDNA-supported).** Native support exists (S1, S3). Evidence on DNA: L01, L05, L08. Use windows on the native-contact count or a distance, with the seeded-from-both-sides check. Failure: hand-tuned weights (S1) and initialisation dependence (L09).
2. **FFS for hairpin and kissing association or dissociation rates.** Native MD FFS (S2, S3). Evidence on DNA: L05. Requires one barrier and no metastable intermediate (S2), so first check a committor or TPT analysis (L10, L37). Cost is not quantified in the sources read; L14 gives the cost-and-error formulas.
3. **Window exchange (new code, HYPOTHESIS).** Not in oxDNA (grep, S3). A replica swap with Metropolis acceptance on bias energies is standard (REUS statement in a snippet, not counted). Needs a toy test with a known free energy before use. The review R1 design (local) predicted swap acceptance at kappa 0.8, spacing 3: 0.066 for a flat profile, and 0.116 to 0.133 observed on the plateau (R1, local).
4. **MSM and TPT on many short runs (adaptive sampling).** Evidence: L10, L34, L36; the MSM review L35 lists the open problems. Cheap on CPU. Check the CV first (L10: "insufficient" on base-pair count).
5. **Well-tempered metadynamics or OPES with a native-contact or eRMSD CV (MD only).** Evidence: L23, L25, L18. Requires an MD engine (oxRNA MD backend). The oxDNA source has tabulated CV forces (LT*, S3) but no on-the-fly metadynamics update was found.
6. **Weighted ensemble (engine-agnostic, unbiased).** Evidence: L15 (review), L16 (merging-bias pitfall). No nucleic-acid application found. Use only with an MSM check of merging bias.
7. **Hamiltonian or CV-tempering replica exchange (MD only).** Evidence: L20, L21, L22. Higher cost, and L22 shows that sampling does not fix force-field error.
8. **Learned CVs (L26 to L33) and TPS, committor and string (L37 to L39).** Use as diagnostics after data exist: learned CVs need labelled basins (L28) or a reactive path (L30); TPS and committor tests check a CV (L37, L38); the string method needs smooth landscapes (L39).

### 4.4 Method by engine table

Engine support is MEASURED from S1 to S3 unless marked otherwise. "Cost" gives only numbers that are in the sources read.

| Method | Engine support in oxDNA source | Cost (sources) | Evidence for nucleic acids | Failure modes |
|---|---|---|---|---|
| Umbrella, VMMC weight table, WHAM or histogram reweighting | Yes, VMMC only (S1); bias enters move acceptance (S3) | Not quantified | L01, L05, L08 (DNA, oxDNA); L09 (RNA kissing, all-atom) | Hand-tuned weights (S1); initialisation dependence (L09); VMMC-only (S1) |
| Umbrella with window exchange | No exchange code found (grep, S3) | Not quantified; new code (HYPOTHESIS) | None found | Low swap acceptance at tight spacing (R1, local) |
| Forward flux sampling | Yes, FFS_MD_CPUBackend (MD, Andersen thermostat) and a Python driver (S2, S3) | Trials parallel per interface (S2); not quantified | L05 (DNA rates); L06 (FFS per snippet only) | Single barrier required (S2); needs stochastic dynamics (S2); single-node parallel (S2) |
| Well-tempered metadynamics or OPES | Not checked beyond the file list and the meta_utils.h header; tabulated CV potential interpolation (LT* classes) (S3) | Not quantified | L23, L22, L25 (RNA, all-atom) | Force-field artefacts (L22, L23); CV choice (L19) |
| REST2, HREX, CV-tempering | PT_VMMC backend exists (header read only; per-replica T and w fields) (S3) | Replica ladder; not quantified | L20, L21, L22 (RNA, MD) | Force-field limits (L22) |
| MSM and adaptive sampling | No MSM code in src or analysis (grep) | Many short runs (L34) | L34, L35, L36 (RNA hairpin) | Kinetic CV choice (L10); misfolded hubs (L36) |
| Learned CVs (autoencoder, Deep-LDA, Deep-TICA, DeepLNE, TAE, VDE, VAMPnets) | None | Needs trajectories | L26 to L33 (protein or model systems) | Needs labels (L28) or a reactive path (L30) |
| TPS, TPT, committor | None in source | Many trajectories (L37) | L10 (TPT on DNA hybridisation) | Needs an initial reactive path (L37) |
| String method with umbrella | None | Not quantified | None found | Smooth landscapes only (L39) |
| Weighted ensemble | None (grep, 0 files) | Parallel walkers (L15) | None found | Merging bias when combined with MSM (L16) |

## 5. Not found / uncertain

- **Window-exchange umbrella in oxDNA or oxRNA:** not found in any literature read, and not in the oxDNA source (grep). The group's own review (L08) describes windowed umbrella with WHAM.
- **Block accept or reject biasing over unbiased dynamics:** no literature found (three targeted searches). Only R1 (local) makes the argument.
- **Rovigatti et al. 2015 software paper (J. Comput. Chem.):** not located on the library or web search. Not cited.
- **Holliday junctions with oxDNA and enhanced sampling:** not found. Wang and Starr 2016 (Sci. Rep., 3SPN.2 Holliday junction, DOI 10.1038/srep22863) was not read (Springer 503 on two attempts) and is excluded.
- **Hairpin misfolding traps in oxDNA with enhanced sampling:** not found as such. Closest: L04 (pseudoknot and inchworm pathways), L06 (nucleus and zippering), L36 (misfolded hub, RNA all-atom).
- **Weighted ensemble on nucleic acids:** not found. The only WE nucleic-acid lead is a snippet about a Hoogsteen study that does not name WE (not counted).
- **Path-CV RNA work by Pietrucci, Laio or Pinamonti:** not found. The only RNA path-CV papers found are L25 and L30.
- **REST2 convergence for RNA (Mlýnský 2022):** a repository record was seen in a snippet (not read, no DOI confirmed). Not cited.
- **SAM-I riboswitch metadynamics (PMC10042644):** snippet only, not read. Not cited.
- **Sponer and co-authors' Chem. Rev. review ("RNA structural dynamics as captured by molecular simulations"):** no DOI confirmed (Crossref returned a Faculty Opinions page only). Not cited.
- **Costs:** no source read gives core-hour costs for FFS or umbrella on a nucleic acid. The only costs are local (R1: about 0.27 s per window-block in a smoke test, and 4,885 core-h upper bound for the production run) and are not literature.
- **Hysteresis:** not found as a term. The closest literature is initialisation dependence (L09).
- **Umbrella details in L01 and L08:** I did not confirm the windowing parameters in L01 (text read only to char 16500). L08 is the review summary used instead.
- **FFS in L04, L06:** not confirmed in the text read. L05 is the only nucleic-acid FFS paper with a confirmed FFS statement.
- **oxRNA overestimation of mismatch stability (L12):** from a snippet only.

## 6. Snippet-only and excluded items (not counted as sources)

- Search-snippet claims not opened: oxRNA mismatch overestimate (L12); SAM-I metadynamics (PMC10042644); Mlýnský REST2 convergence (VSB repository); Hoogsteen MSM study (Biophys. J. 2020); Ferguson PINES; Hussain and Haji-Akbari 2020 FFS review; Kührová gHBfix papers; Zerze, Piaggi and Debenedetti tetraloop parallel tempering; Borkar replica-averaged metadynamics; Frohlking DeepLNE CV test on alanine dipeptide.
- Library hits seen, not opened: "Toward Convergence in Folding Simulations of RNA Tetraloops" (REST and enhanced sampling comparison; a priority read for the next lane pass); "Artificial Intelligence Resolves Kinetic Pathways of Magnesium Binding to RNA".
- Rejected DOIs (wrong paper on Crossref): 10.1063/1.4922945, 10.1016/j.sbi.2014.09.003, 10.1021/acs.jpclett.9b03381 (no record), 10.1021/ct5009087 is correct for L20 (kept), 10.1021/acs.jpcb.6b05819 (wrong for Lazzeri; the BPJ DOI is used instead).

## 7. Ranked recommendation list (summary for the lane plan)

1. Per-move VMMC umbrella with WHAM or MBAR, run from both sides (folded and unfolded seeds), with a toy negative control for a block-filter rule. (L01, L05, L08; S1, S3)
2. FFS for the hairpin and kissing rate, after a committor or TPT check that the transition has a single barrier. (L05, L10, L13, L14; S2)
3. Many short runs with MSM and TPT as the mechanism check and misfolded-hub detector. (L10, L34, L35, L36)
4. Window exchange as a new implementation, only after a toy test with a known free energy and a swap-acceptance pre-check. (HYPOTHESIS; R1 local)
5. Native-contact or eRMSD CV with well-tempered metadynamics or OPES, MD only, as a fallback. (L23, L25, L18)
6. Weighted ensemble as an unbiased cross-check, with the merging-bias test. (L15, L16)
7. REST2, HREX or CV-tempering only if MD is the engine and the force-field limits are accepted. (L20, L21, L22)
8. Learned CVs as analysis after data exist. (L28, L30, L31)

## 8. Table of methods: what it needs and how it fails (summary)

See section 4.4 (engine support, cost, evidence, failure modes).
