# B. Literature and Novelty Review

The full matrix, with the columns requested in the PRD, is in [literature-matrix.csv](literature-matrix.csv).

## Search method and limits

- Date: 24 December 2026. Targeted web searches covered most of the PRD's topic list.
- **No full paper was read.** The matrix's `Basis` column says whether a row rests on search excerpts or on background knowledge. "Not seen" means the excerpts did not mention something, not that the paper lacks it.
- This is a scoping review, not the systematic review the PRD requires. That needs database queries, recorded inclusion rules and full-text reading.

## The closest works

### 1. DIA-datasnooping and identifiability (Zaminpardaz and Teunissen, 2018)
- **Method:** statistical testing of many error hypotheses in measurement networks. It returns "undecided" when none is confidently identified and treats some hypotheses as nonseparable. Responses include remeasurement and declaring a solution unavailable.
- **Also relevant:** some functions of the parameters may still be recoverable when hypotheses are nonseparable. That is close to our question-level reporting.
- **Proposed distinction:** hypotheses generated from a provenance graph, discrete scene layouts alongside continuous positions, and posterior probabilities.
- **Threat: high.** The 2024 follow-up on optimal DIA-estimators adds penalties and an undecided region.

### 2. DC-GM (Lajoie, Hu, Beltrame and Carlone, 2019)
- **Method:** a discrete-continuous graphical model whose discrete part selects outliers and models their correlation.
- **Proposed distinction:** correlation comes from *documented* common causes with a parametric geometric effect. The output names the faulty step and may stay undecided.
- **Threat: high** for any claim about correlated errors.

### 3. Data-association-aware planning (Pathak et al., 2016 and 2018)
- **Method:** chooses viewpoints that increase confidence in one data-association hypothesis, without assuming a fully disambiguating action exists.
- **Proposed distinction:** hypotheses include process faults, and an action's value depends on which steps it shares with existing evidence.
- **Threat: high** for any general claim about disambiguating views.

### 4. VeriScene (Fu, Zheng, Yeong and Lam, 2026)
- **Method:** an LLM-agent pipeline from photos and witness statements to a structured scene and re-enactment video, with 25 synthetic scenarios and planted unreliability. Summaries differ on whether contradictions are resolved or reported.
- **Proposed distinction:** metric measurements, calibrated probabilities and attribution to a source step. We do not reconstruct events.
- **Threat: medium** on method, **high** on application framing.

### 5. Model-based diagnosis (de Kleer and Williams, 1987)
- **Method:** finds sets of faulty components that explain observations, and picks the next measurement using information.
- **Proposed distinction:** we apply this pattern to evidence-producing steps with continuous geometry. The paper should credit the lineage openly.
- **Threat: medium to high** on concept.

### 6. Amortized inference on graphs and structured models (2026)
- **Method:** neural networks trained on simulations to approximate posteriors for graph data and for models described by directed acyclic graphs.
- **Proposed distinction:** the network only *proposes* fault sets, and an explicit likelihood scores them.
- **Threat: medium.** The learned part must be presented as an application with a specific design, not a new inference family.

### 7. Conflict and abstention in vision-language models (2026)
- **Method:** VLM-DeflectionBench and TRAPSBench test whether models decline to answer under conflicting or insufficient evidence.
- **Proposed distinction:** hold the evidence content fixed and change only whether sources are independent.
- **Threat: medium.** This area moves quickly.

### 8. Forensic Bayesian networks (Vlek et al.; Taylor et al.; Vink)
- **Method:** competing scenarios or activities and their evidence in one network.
- **Proposed distinction:** metric 3D geometry and faults in the acquisition process.
- **Threat: low to medium.**

### 9. Uncertainty-aware scene graphs (PUF, SCOUT, Probabilistic Gaussian Grouping; 2026)
- **Method:** probabilistic fusion of uncertain or conflicting visual observations. SCOUT also plans viewpoints.
- **Proposed distinction:** shared acquisition faults and attribution.
- **Threat: medium.**

## Novelty position

| Claim | Position |
|---|---|
| First to detect contradictions in crime-scene reconstruction | **Do not claim** |
| First to detect non-identifiable reconstructions | **Do not claim** |
| First to model correlated outliers | **Do not claim** |
| First to choose views that resolve hypotheses | **Do not claim** |
| First to use neural inference on graphs | **Do not claim** |
| Fault hypotheses generated from provenance, inferred jointly with layout and geometry | **Investigate.** No match found so far. |
| A labelled benchmark of shared-step errors in forensic scenes | **Investigate.** Probably the safest contribution. |
| Neural fault proposals with exact scoring for this problem | **Investigate** |
| Source-independence test for vision-language models | **Investigate** |
| Lineage-aware value of additional evidence | A demonstrated consequence of the model, not a separate claim |

## Must read in full before claiming anything

1. Zaminpardaz and Teunissen (2018), and Teunissen (2024)
2. Lajoie et al. (2019)
3. Pathak et al. (2018)
4. Fu et al. (2026), VeriScene
5. de Kleer and Williams (1987)
6. The two 2026 amortized-inference papers (arXiv 2601.02241 and 2609.40024)
7. Daudigny et al. (2026), FFS, with the Zenodo README files
8. Rinaldi et al. (2026), CrossRow

Topics that need another search: block outliers in geodesy, structured-sparsity bias detection in process data reconciliation, goal-oriented Bayesian experimental design, and fault attribution in multi-sensor calibration. "InvestigationWorlds" (arXiv 2610.04129) and "Which Source Wins?" (arXiv 2608.17205) appeared in results and have not been examined.

## Sources

- **Datasets:** [FFS article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13200034/), [FFS PubMed record](https://pubmed.ncbi.nlm.nih.gov/42200050/), [earlier ISPRS paper](https://isprs-archives.copernicus.org/articles/XLVIII-2-W8-2024/117/2024/), [third-party FFS licence note](https://github.com/lekhyapillarikuppam/Project-3), [CrossRow article](https://www.nature.com/articles/s41597-026-09153-4), [CrossRow record](https://catalogue.eidf.ac.uk/dataset/eidf267-crossrow-multimodal-spatial-indoor-crime-scene-dataset)
- **Identifiability:** [DIA-datasnooping](https://link.springer.com/article/10.1007/s00190-018-1141-3), [optimal DIA-estimators](https://link.springer.com/article/10.1007/s00190-024-01859-w), [structural and practical identifiability](https://arxiv.org/abs/2102.05100v2)
- **Robust estimation:** [DC-GM](https://arxiv.org/pdf/1810.11692), [switchable constraints](https://eprints.qut.edu.au/109582), [comparison](https://nikosuenderhauf.github.io/assets/papers/ICRA13-comparisonRobustSLAM.pdf), [dynamic covariance scaling](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/agarwal13icra.pdf), [group-k consistency](https://www.cs.cmu.edu/%7Ekaess/pub/Forsgren22iros.pdf), [covariance intersection](https://www.wikipedia.org/wiki/Covariance_intersection)
- **Multiple hypotheses and planning:** [MH-iSAM2](https://www.cs.cmu.edu/%7Ekaess/pub/Hsiao19icra.html), [DC-SAM](https://arxiv.org/pdf/2204.11936), [association-aware planning](https://arxiv.org/abs/1606.05124), [journal version](https://indelman.github.io/ANPL-Website/Publications/Pathak18ijrr.pdf), [design with Jensen-Shannon divergence](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3946009/), [diagnosing multiple faults](https://www.academia.edu/16674637/Diagnosing_multiple_faults)
- **Neural inference:** [graph data](https://arxiv.org/abs/2601.02241), [structured models](https://arxiv.org/abs/2609.40024), [misspecification](https://paulbuerkner.com/publications/pdf/2023__Schmitt_et_al__GCPR.pdf)
- **Vision-language models:** [VLM-DeflectionBench](https://arxiv.org/html/2604.12033), [TRAPSBench](https://arxiv.org/abs/2608.13167v1)
- **Forensic and scene understanding:** [VeriScene](https://arxiv.org/html/2609.08342v1), [EFM3D evaluation](https://arxiv.org/html/2611.12259), [crime scenarios in Bayesian networks](https://webspace.science.uu.nl/~prakk101/pubs/icail13vlek.pdf), [LSU-E](https://doaj.org/article/18effa2473e040be940801c9f7250822), [PUF](https://arxiv.org/pdf/2607.07170), [SCOUT](https://arxiv.org/pdf/2606.06721), [Probabilistic Gaussian Grouping](https://www.sciencedirect.com/science/article/pii/S109396872603183X)
- **Abstention:** [reject-option survey](https://arxiv.org/abs/2107.11277)
