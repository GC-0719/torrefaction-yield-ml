# Machine learning for torrefaction solid-yield prediction: literature review and data collection

*Prepared 2026-11-25 for the forest-residue torrefaction-yield paper. Citation keys `[@key]` refer to
`references.bib`. Every DOI there resolved through doi.org when the file was built. The per-paper extraction is in
`review_matrix.csv`. The new experimental runs are in `../../data/raw/literature_additions.csv`, built by
`build_literature_additions.py`.*

---

## 1. Search and screening

**Sources.**
- Crossref bibliographic search.
- OpenAlex search and boolean title/abstract filter: `torrefaction AND (machine learning OR neural network OR random forest OR support vector OR gradient boosting OR XGBoost OR Gaussian process)`, 2010–2026. This returned 83 records.
- Semantic Scholar batch metadata, for abstracts.
- Europe PMC open-access full-text search, for woody torrefaction data (85 records).
- Targeted searches for each anchor paper.
- The bibliographies of Binns (2026) and Li et al. (2023), mined backwards.

**Inclusion criteria for `review_matrix.csv`.** A paper was included if it was published 2010–2026 and trained a
data-driven model whose target was one of:
- torrefaction solid/mass yield;
- energy yield, or a yield-derived index such as the torrefaction severity index (TSI);
- torrefied-product properties tightly coupled to yield (e.g. HHV);
- mild-pyrolysis biochar yield.

Two reviews, three non-ML baselines and the user's HHV-from-proximate reference paper were also kept for context.

**Depth of reading.** Many Elsevier papers had no abstract in the open APIs, and ScienceDirect presented a bot
check that we did not try to get past. For those rows the matrix says "title only". Their fields are left `n/r`
unless a full-text paper we *did* read reports them; the commonest such source is Binns (2026), whose
introduction tabulates earlier results. The `evidence_accessed` column records what was read for each row. The
claims below are limited to that evidence.

**Result.** 41 papers in the matrix:
- 36 that build ML models for torrefaction or mild-pyrolysis targets, including the HHV reference paper;
- 2 reviews;
- 2 mechanistic/kinetic baselines (Bach 2016; Niksa 2025);
- 1 RSM/stepwise-regression study (Oladosu 2023).

---

## 2. State of the art

### 2.1 Model families
Three model families dominate:

1. **Tree ensembles, mostly gradient boosting.** Onsree & Tippayawong first showed gradient tree boosting
   predicting torrefaction solid yield, with R² ≈ 0.90 under 10-fold CV and a full-factorial grid search
   [@onsree2021machine]. Follow-ups:
   - Onsree et al. added Shapley-value interpretation and a 22-feature set that includes cellulose, hemicellulose
     and lignin (R² up to 0.915, as summarised by Binns) [@onsree2022interpretable].
   - Su & Jiang: GBM gives R² of 0.89–0.94 for yield, HHV and composition, with SHAP [@su2024machine].
   - Park et al.: CatBoost, test R² 0.858, RMSE 6.3 points for mass yield [@park2026practical].
   - Chuathong et al.: GBM with SHAP on agricultural residues [@chuathong2026machine].
   - Binns: gradient boosting, random-split R² 0.925 [@binns2026general].
2. **Neural networks and metaheuristic-tuned kernel methods.**
   - ANN/ANFIS [@kartal2022prediction; @ozonoh2020optimization; @richa2023potassium]
   - GA-BPNN [@liu2023prediction]
   - SVM tuned by simulated annealing, PSO or sparrow search [@garcianieto2019forecast; @garcianieto2018predictive; @liu2023predicting]
   - Hybrid ANN-PSO / ANFIS / CSA-LSSVM plus gene-expression programming (GEP) correlations. Azarpour et al.
     report R² 0.98 for CSA-LSSVM on solid yield, with O₂/CO₂/N₂ concentration as inputs [@azarpour2025deterministic].
3. **Gaussian processes and physics-constrained models.**
   - GPR with ARD kernels and calibrated predictive intervals, in a preprint: R² 0.854 for mass yield, 93 %
     interval coverage under random 5-fold CV [@alattar2026active].
   - A multi-stage, physically constrained model that enforces mass-balance closure (CV R² 0.899 for mass yield)
     [@park2026multi].

**Severity indices.** One related line predicts the torrefaction severity index (TSI) with ML
[@chen2022comparative; @safar2025assessing]. TSI is itself a mass-loss–based index [@zhang2018torrefaction;
@chen2019torrefaction].

**Mild-pyrolysis biochar yield.** This work is broader and uses the same toolkit:
- RF/GBR [@zhu2019machine; @leng2022machine; @pradhan2023machine]
- MLP/ANFIS [@li2022machine]
- boosted trees with SHAP [@le2023precise]

**Non-ML baselines.** Kinetic and mechanistic models remain the reference:
- two-step and consecutive-reaction kinetics, including a forest-residue–specific model [@bach2016predictions];
- a universal mechanistic model [@niksa2025predicting];
- Binns' optimised 2-step kinetic model [@binns2026general].

**HHV.** HHV is the property most often modelled alongside yield. Proximate-analysis-based HHV models are
directly relevant to *imputing* missing raw-feedstock HHV in our data. Options include:
- the user's reference paper, which uses SVM and MLP on proximate analysis [@garcianieto2022forecast];
- classical correlations [@parikh2005correlation; @channiwala2002unified];
- ultimate-from-proximate estimation [@parikh2007correlation].

### 2.2 How models are validated

| Validation scheme | Papers (examples) |
|---|---|
| Random hold-out (typically 80/20) | Liu 2022, 2023 [@liu2022application; @liu2023prediction]; Naveed 2024 [@naveed2024torrefied]; Park 2026 (train/val/test) [@park2026practical]; Leng 2022 [@leng2022machine] |
| Random k-fold CV | Onsree 2021 (10-fold) [@onsree2021machine]; AlAttar 2026 (5-fold) [@alattar2026active]; Wei 2025 (5-fold) [@wei2025applying] |
| Training-set fit only, or not stated | Naveed 2024 reports *training* R² = 1.000 for mass loss; Aniza 2022 (R = 0.9999) [@aniza2022integrating]; Šafář 2025 (R² = 0.9998, single feedstock) [@safar2025assessing] |
| External literature set | Park 2026 (multi-stage) [@park2026multi]; Binns 2026 (extra test set) [@binns2026general] |
| **Group-based (whole experimental series held out)** | **Binns 2026 only** — 3 group splits, with nested CV for hyperparameters [@binns2026general] |
| Leave-one-feedstock-out / leave-one-study-out (systematic) | **none found** |

Binns (2026) is the only study we found that holds out whole experimental series. It shows the same collapse we
see in our pipeline: gradient boosting falls from a random-split test R² of **0.925** to **0.07–0.42** under the
group-based split. Its absolute error also rises from 3.4 % to 11.7 % outside the training range. Binns concludes
that "random sorting is important" so that ML gets diverse training data. Our reading is different: the
random-split numbers measure interpolation within known feedstocks, not generalisation to new ones.

Binns used only three group splits on a mixed, non-forest dataset, and did not quantify uncertainty. That leaves
room for a systematic, feedstock-grouped evaluation (Section 4).

### 2.3 Typical data sizes
- **Literature compilations:** 400–800 runs from 38–67 source studies.
  - Binns: 400 runs / 38 studies.
  - Kartal & Özveren: 448 / 61.
  - Liu et al.: 497 / 66 and 515 / 67.
  - AlAttar: 486.
  - Onsree 2021: ~800.
- **Single-laboratory studies:** 10–120 runs, e.g. Chuathong: 117 runs, 11 feedstocks.

The number of *independent feedstock series* is rarely reported. It is the quantity that limits generalisation:
our cleaned set has 309 runs but only 51 series.

### 2.4 Common pitfalls seen in the literature
1. **Random splits with repeated feedstocks.** Most compilations have 5–20 runs per feedstock series: one
   material across a time × temperature grid. Random splits put siblings of a test run into training, which is
   textbook group leakage [@roberts2017crossvalidation; @kapoor2023leakage]. Binns demonstrates it empirically.
2. **Product properties among the inputs, or product quantities feeding targets.** Several datasets carry
   torrefied-product HHV, C, H, O or energy yield next to the raw properties. Using these to predict yield leaks
   the answer, because energy yield = mass yield × HHV ratio. Examples:
   - Zhu et al. (2024) predict product HHV *through* solid yield [@zhu2024predicting]. That is legitimate for HHV,
     but shows how product-side variables circulate in these tables.
   - TSI models use variables derived from mass loss [@safar2025assessing].
   - The original version of our own dataset had torrefied-product properties entered as feedstock properties.
3. **Training-only or near-perfect metrics on tiny single-feedstock designs** (R² ≥ 0.999)
   [@naveed2024torrefied; @aniza2022integrating; @safar2025assessing].
4. **Preprocessing before the split.** Outlier removal (IQR/Z-score) and feature selection (GA/PSO) were
   fitted on the full dataset before splitting [@park2026practical; @naveed2024torrefied; @liu2022application].
   Hyperparameters were rarely tuned in a nested loop, which biases the error estimate
   [@varma2006bias]; Binns is the exception.
5. **Heterogeneous definitions pooled without harmonisation:**
   - inert and oxidative atmospheres [@onsree2021machine; @azarpour2025deterministic];
   - yield on as-received vs dry basis;
   - "time" including or excluding the heating ramp. Carrasco et al. (2014) label runs by ramp + hold
     [@carrasco2014observed].
6. **Units and reference rows.** Raw-feedstock reference rows (yield = 100) and HHV in the wrong units, both
   found in our original data, inflate R² if left in.
7. **No uncertainty and no tests between models.** Comparisons between models are point estimates, without
   resampling-corrected significance tests [@nadeau2003inference].

---

## 3. Gaps

1. **No forest-residue–specific, leakage-audited dataset with feedstock-grouped evaluation.**
   - The compilations mix agricultural residues, sludge, leaves and microalgae.
   - Forest-specific modelling is limited to single-material kinetic studies [@bach2016predictions] and a
     single-feedstock TSI model [@safar2025assessing].
2. **Grouped evaluation is nearly absent.** Only Binns (2026) holds out experimental series, and only three times.
   No one reports leave-one-feedstock-out or repeated GroupKFold estimates with confidence intervals.
3. **No distribution-free uncertainty under feedstock shift.** The only calibrated intervals come from a GP,
   validated under random CV, in a non-peer-reviewed preprint [@alattar2026active]. Conformal methods
   [@vovk2022algorithmic; @lei2018distribution; @barber2021predictive] have not been applied to torrefaction yield.
4. **Missing-data handling is ad hoc.** Missing composition or HHV values are either dropped (shrinking n) or
   imputed silently. No study compares multivariate imputation (MICE [@vanbuuren2011mice]) with
   physically-based correlations [@parikh2007correlation; @channiwala2002unified] or ML HHV models
   [@garcianieto2022forecast].
5. **Tuning protocols are not compared fairly.** Grid search, random search, metaheuristics (PSO/GA/SA) and
   Bayesian optimisation [@akiba2019optuna] are each used once, never compared inside a nested CV with a
   corrected test.
6. **No foundation-model baseline.** TabPFN is designed for exactly this small-n tabular regime
   [@hollmann2025accurate]; we found no torrefaction or biochar application.
7. **Interpretation is local and attribution-based only.** SHAP [@lundberg2017unified] and PDP are common, but no
   study reports variance-based global sensitivity (Sobol indices [@sobol2001global; @saltelli2002making;
   @saltelli2010variance]) over physically plausible input distributions.

## 4. Novelty statement for our study

> We build a forest-residue–specific torrefaction dataset from literature, every row traceable to a DOI and table.
> We audit it for leakage: product properties entered as feedstock properties, raw-feedstock reference rows,
> unit errors, and ramp vs hold time. We then evaluate models with **feedstock-grouped cross-validation**
> (leave-one-feedstock-series-out / repeated GroupKFold), not random splits, and report how far performance
> falls relative to random CV.
>
> Within that grouped protocol we:
> - compare imputation strategies for missing feedstock properties (MICE vs correlation-based vs ML-HHV);
> - compare grid, random and Bayesian (Optuna/TPE) hyperparameter search in **nested** CV, with the
>   Nadeau–Bengio corrected resampled t-test;
> - benchmark the TabPFN tabular foundation model against tuned gradient boosting;
> - attach distribution-free **conformal (CV+/jackknife+) prediction intervals** and check their coverage on
>   held-out feedstocks;
> - interpret the models with SHAP and Sobol global sensitivity indices, with Yeo–Johnson-transformed inputs
>   where needed [@yeo2000new].
>
> Binns (2026) is the closest prior work. It showed the random-vs-group gap on mixed biomass with three splits.
> We extend that to a systematic, uncertainty-quantified, forest-specific evaluation.

The novelty should be framed against Binns (2026). Do **not** claim to be "the first to note random-split
leakage". Claim to be the first *systematic feedstock-grouped, nested, uncertainty-quantified* study for *forest
residues*.

---

## 5. New data collected (`data/raw/literature_additions.csv`)

**Approach.**
- Screened about 50 open-access experimental papers on woody torrefaction: 33 MDPI, 12 BioResources, plus
  Europe PMC full texts (Heliyon, Data in Brief, PLoS One, ACS Omega, Materials).
- Extracted only runs whose solid yield is **tabulated**. No value was digitised from a figure, so
  `digitised = 0` throughout.
- Feedstock columns hold raw-feedstock values only. Torrefied-product values go only into `tor_solid_*` and
  `energy_yield`.
- Proximate analysis was converted to dry basis where the source reported as-received values with moisture.
- `torrefaction_time_min` is the isothermal **hold** time.
- Each run's yield basis, derivations and quality flags are in `notes`.

| Source (DOI) | Feedstock series | Runs | Reactor | Key notes |
|---|---|---|---|---|
| Lin et al., BioResources 17(1) [@lin2021influence] | *Cryptomeria japonica* residue (softwood); *Acacia confusa* residue (hardwood) | 18 + 18 | tube furnace, 290–330 °C, 10–60 min | full composition incl. lignin/holocellulose; yield basis as defined by authors (raw MC given, drying not stated) |
| Pierre et al., BioResources 6(2) [@pierre2011influence] | maritime pine; pedunculate oak (sapwood blocks) | 6 + 6 | N₂ oven, 220–280 °C, 1 h / 5 h | oven-dry basis; lignin = acid-insoluble material |
| Carrasco et al., BioResources 8(4) [@carrasco2013torrefaction] and 9(3) [@carrasco2014observed] | red oak sawmill chips (one series, two reactors) | 9 + 16 | fluidised bed (bench); rotary kiln (pilot) | 2013 as-received basis; 2014 dry basis, hold = label − 20 min ramp; raw N = 2.1 % as reported |
| Mutlu et al., Processes 10:1912 [@mutlu2022downstream] | ENplus A1 wood pellets | 4 | rotary kiln, 200–270 °C, 20 min | yield = 100 − Table 3 mass loss; text gives slightly different values (noted) |
| Deutsch et al., Energies 18:458 [@deutsch2025characteristics] | poplar chips with bark, pelletised | 4 | muffle retort, 285–340 °C peak, 20 min | dry-basis yield; integers only |
| Abdul Samad et al., Data in Brief [@samad2026dataset], dataset [@samad2025data] | Seraya, Meranti, Chengal, Kulim sawdust | 12 × 4 | vertical tube, 240–330 °C, 15–60 min | CC BY 4.0 workbook; **flags:** energy yield > 100 % for Seraya, wood N 3–7 % |
| **Total** | **11 new feedstock series** | **129** | | |

**Overlap check.** No duplicates. All 129 runs were compared with the 428 existing rows on
temperature (± 3 °C) and solid yield (± 0.6 points). 68 near-matches came back. Every one is a different
feedstock and/or residence time; none share the feedstock + temperature + time + yield combination. No raw-property
fingerprint (VM and ash) matched an existing feedstock. Along the way we noticed apparent *internal*
duplicates in the existing file: "logging residue (pine)" at 250 °C / 30 min / 81.0 appears twice, and
"Norway spruce stump" appears under two spellings. That is worth checking in the main pipeline.

**Screened but not extracted:**
- Yields only in figures (would need digitising): silver-fir residues (Energies 15:3483), white spruce sawdust
  (Fuels 4:8), wood sawdust in vacuum (Energies 12:3844), several Lunguleasa/Spirchez pellet papers.
- Calorific values rise in exact linear steps and look model-generated, and the mass-loss basis at 8 % MC is
  unclear: beech sawdust [BioRes 10(3):4726].
- Biomass dominated by leaves: Oxytree prunings (Materials 12:2228 / Data 4:55).
- Woody series only re-reported from earlier work, with no raw properties: PLoS One 2025 mass-reduction model.
- Oxidative atmosphere: patula pine in air (BioRes 12(3):5428).
- No yields: teak/melina (Heliyon 2020), red-pine sawdust biopellets (Heliyon 2024).

**Larger compiled datasets as future sources.** Binns (2026) and Liu et al. (2022, 2023) publish
literature-compiled datasets (400–515 rows) in their supplements. They are secondary compilations. Any rows taken
from them must be traced back to the primary paper, and checked for overlap with ours, before use.

---

## 6. Unverified or excluded references
These were considered but are **not** in `references.bib`, because no resolvable DOI was confirmed:
- Bergman et al. (2005), ECN report ECN-C-05-013 on torrefaction (no DOI).
- Bergstra & Bengio (2012), *JMLR* 13 — random search for hyper-parameter optimisation (JMLR has no DOIs).
- Pedregosa et al. (2011), scikit-learn, *JMLR* 12 (no DOI).
- Romano, Patterson & Candès (2019), conformalized quantile regression (NeurIPS, not checked).
- Lundberg & Lee (2017), NeurIPS proceedings version. **Cited instead through its verified arXiv DOI**
  10.48550/arXiv.1705.07874.

**Notes on what we did verify.**
- One DOI we tried for Parikh et al. (2007) resolved to an unrelated paper. It was replaced with the
  Crossref-confirmed 10.1016/j.fuel.2006.12.029.
- Citation strings in `review_matrix.csv` are generated from the verified BibTeX, not typed by hand.
- For rows marked "title only", the DOI and title are verified but the methodological fields are not.

---

## 7. Summary
- **Papers reviewed:** 41 in `review_matrix.csv`, of which 36 are ML model papers. Another
  ~50 open-access experimental papers were screened for data. `references.bib` holds 75 DOI-verified entries:
  review papers, data sources and methods references.
- **New data:** **129** torrefaction runs from **11 new forest/woody feedstock series**, taken from 7 open-access
  sources (6 papers + 1 CC BY dataset). All values come from tables; no duplicates with the existing 428 rows.
- **Top 3 gaps our paper can claim:**
  1. **Feedstock-grouped, nested evaluation for forest residues.** Only one study, on mixed biomass with three
     splits, has tested held-out experimental series. It found ML R² dropping from 0.93 to 0.07–0.42.
  2. **Distribution-free uncertainty that holds under feedstock shift.** No torrefaction-yield study uses
     conformal / CV+ intervals or checks coverage on unseen feedstocks.
  3. **Systematic handling of missing feedstock properties and of the modelling protocol.** That means the
     imputation study (MICE vs correlations vs ML-HHV), a nested grid/random/Optuna comparison with a corrected
     t-test, a TabPFN baseline, and Sobol global sensitivity. None of these has been reported for torrefaction.
