# FORGE-3D
## A Multimodal AI Framework for Forensic Scene Reconstruction, Evidence Sufficiency Analysis, Contradiction Reasoning and Uncertainty-Driven Investigation

**Project type:** Applied AI research + working software prototype  
**Research areas:** Artificial intelligence, computer vision, 3D reconstruction, probabilistic reasoning, forensic science, explainable AI  
**Primary output:** Research paper, custom AI algorithms, reproducible benchmark, functional application  
**Data strategy:** Open forensic datasets + synthetic ground-truth scenes + controlled physical experiments  
**Development target:** Research-grade prototype, not a forensic decision-making or suspect-identification system

---

# 1. Project Concept

## 1.1 What is the project?

FORGE-3D is a proposed AI-based forensic scene reconstruction and evidence reasoning system.

The central idea is to develop an AI system that can analyse different types of forensic scene information and construct a geometrically consistent 3D representation while reasoning about the reliability, uncertainty, contradictions and limitations of the available evidence.

Existing computer vision systems can detect objects, identify visual patterns, estimate camera positions and reconstruct 3D environments. However, a reconstruction that looks visually convincing does not necessarily mean that the underlying interpretation is scientifically supported.

Forensic reconstruction has a more demanding requirement.

The system must distinguish between:

- What is directly observed.
- What is measured.
- What is inferred by an AI model.
- What is geometrically or physically constrained.
- What is uncertain.
- What conflicts with other observations.
- What cannot be determined from the available evidence.

FORGE-3D should therefore go beyond producing a 3D scene.

It should reason about whether that reconstruction is supported by the observations, whether alternative configurations remain possible, and what additional evidence would be most useful to resolve uncertainty.

### The central research idea

**Can a multimodal AI system reconstruct a forensic scene while simultaneously evaluating the sufficiency, reliability, consistency and uncertainty of the evidence used to produce that reconstruction?**

This question defines the research direction.

The project is not intended to determine guilt, identify suspects or generate definitive accounts of criminal events. It is intended to support the technical analysis of scene geometry and documented evidence.

---

# 2. The Problem Being Addressed

## 2.1 Limitations in current approaches

The project should investigate the following limitations rather than assume that every existing system has all of them.

### A. Separate evidence modalities

Forensic scene information may include:

- Photographs.
- Panoramic images.
- 3D laser scans.
- Point clouds.
- Measurements.
- Object locations.
- Scene diagrams.
- Written observations.
- Evidence marker records.
- Metadata and acquisition information.

These sources are often processed through different software and analytical workflows.

A unified representation that preserves the relationship between all observations is required.

### B. Incomplete observations

A scene may have missing photographs, occluded surfaces, inaccessible areas, incomplete measurements or poorly documented objects.

Many reconstruction methods aim to estimate missing geometry. However, estimated geometry must not be confused with directly observed geometry.

The system should identify missing information and distinguish estimated content from measured content.

### C. Conflicting observations

Different sources may disagree.

For example:

- A photograph suggests an object is near one wall.
- A point cloud suggests a different position.
- A written record contains another measurement.
- The camera calibration may be inaccurate.

A conventional system may produce a compromised reconstruction without explaining the conflict.

FORGE-3D should detect, investigate and localise these disagreements.

### D. Uncertainty is not consistently represented

An object detector may assign a confidence score, a scanner may have measurement uncertainty, and a human observation may have a different reliability level.

These quantities are not interchangeable.

The system must distinguish:

1. Measurement uncertainty.
2. Visual recognition uncertainty.
3. Geometric reconstruction uncertainty.
4. Source reliability uncertainty.
5. Model uncertainty.
6. Ambiguity between competing scene configurations.

### E. False certainty

A system may generate one visually convincing reconstruction even when multiple configurations are consistent with the available observations.

FORGE-3D should be able to say that the evidence is insufficient to select one configuration.

This is a major design principle.

---

# 3. Proposed Research Contributions and Novelty

The research contribution must come from original algorithms, mathematical formulations, benchmark design and demonstrated improvements.

Combining existing models is not sufficient.

The following are the proposed contributions. Their novelty must be verified through a systematic literature review before publication.

## 3.1 Contribution 1: Forensic Evidence Constraint Graph (FECG)

Develop a custom graph representation that models forensic evidence and its relationships.

Unlike a conventional object relationship graph, the proposed graph should represent the provenance, uncertainty, dependencies and constraints associated with each observation.

### Graph entities

- Scene.
- Room.
- Surface.
- Object.
- Evidence marker.
- Image.
- Camera.
- Measurement.
- Point cloud.
- Observation.
- Hypothesis.
- Source.
- Uncertainty estimate.
- Physical or geometric constraint.

### Graph relationships

- Located on.
- Located inside.
- Adjacent to.
- Visible in.
- Measured by.
- Derived from.
- Observed by.
- Geometrically constrained by.
- Conflicts with.
- Dependent on.
- Supports hypothesis.
- Contradicts hypothesis.

### Custom feature: Observation provenance

Each observation should retain:

- Original source identifier.
- Acquisition method.
- Acquisition timestamp, when available.
- Coordinate system.
- Measurement uncertainty.
- Model-generated confidence.
- Human annotation status.
- Transformation history.
- Dependency on other observations.

For example, five photographs taken during the same camera session should not automatically count as five statistically independent confirmations.

The system should represent their shared source dependencies.

### Research objective

Develop a provenance-aware graph representation that improves evidence consistency analysis and prevents duplicated or dependent observations from artificially increasing confidence.

---

## 3.2 Contribution 2: FCR-I, Forensic Constraint Reasoning and Inference

This is the primary custom algorithm proposed for the project.

Develop a probabilistic inference engine that combines:

- Visual observations.
- Geometric measurements.
- Spatial relationships.
- Source provenance.
- Observation reliability.
- Physical constraints.
- Alternative scene configurations.

The algorithm should not blindly average conflicting observations.

It should evaluate how well each observation agrees with a proposed scene configuration while retaining the possibility that some observations are unreliable, dependent or genuinely ambiguous.

### Proposed mathematical formulation

Let:

- \(X\) represent the unknown scene configuration.
- \(H\) represent a scene hypothesis.
- \(Z\) represent the collected observations.
- \(C_i\) represent the reliability or validity state of observation \(i\).

The proposed posterior is:

\[
p(X,H,C\mid Z)
\propto
p(X,H,C)
\prod_i p(z_i\mid X,H,C_i)
\]

Observation dependencies must be represented explicitly rather than assuming every observation is independent.

A robust observation model may be:

\[
p(z_i\mid X,H)
=
\pi_i p_{\mathrm{inlier}}(z_i\mid X,H)
+
(1-\pi_i)p_{\mathrm{outlier}}(z_i)
\]

Here, \(\pi_i\) represents an estimated reliability probability.

It must be calibrated or subjected to sensitivity analysis. It must not be assigned arbitrary values that simply make the algorithm perform better.

For geometric constraints:

\[
r_j(X,H)=f_j(X,H)-y_j
\]

A normalised constraint residual can be calculated using:

\[
d_j^2=r_j^\top\Sigma_j^{-1}r_j
\]

The inference engine should use these residuals to evaluate whether a proposed configuration agrees with the measurements and constraints.

### Custom research objective

Develop a forensic-specific inference method that:

1. Retains multiple feasible configurations.
2. Separates observation uncertainty from model uncertainty.
3. Accounts for observation dependencies.
4. Detects inconsistent constraints.
5. Identifies which observations contribute to a conflict.
6. Avoids treating every disagreement as an outlier.
7. Produces calibrated confidence estimates.

The implementation should compare factor-graph inference, robust optimisation and the proposed method.

---

## 3.3 Contribution 3: Evidence Non-Identifiability Detector (ENID)

This is one of the strongest proposed research contributions.

### Concept

The system should detect when two or more different scene configurations explain the available evidence equally well.

For example, suppose a room contains several objects and only a limited number of photographs and measurements are available.

Two different object configurations may satisfy all recorded observations.

A conventional reconstruction system may select one configuration and display it as the final result.

ENID should identify that the available evidence does not distinguish between those configurations.

### Proposed functionality

- Generate candidate scene configurations.
- Compare their predicted observations.
- Calculate how distinguishable the configurations are.
- Identify observations that cannot distinguish between them.
- Estimate the remaining uncertainty.
- Report which additional measurement could resolve the ambiguity.

### Proposed mathematical direction

For two hypotheses \(H_a\) and \(H_b\), compare their predicted observation distributions:

\[
D_{ab}=D_{\mathrm{JS}}
\left(
p(Z\mid H_a),p(Z\mid H_b)
\right)
\]

Here, \(D_{\mathrm{JS}}\) is the Jensen-Shannon divergence.

Low distinguishability, combined with acceptable constraint satisfaction for both hypotheses, can indicate that the evidence is insufficient to distinguish them.

The actual decision rule must be developed and calibrated experimentally.

### Research questions

- Can the system detect when a reconstruction is non-identifiable?
- Can it avoid selecting a single unsupported configuration?
- Can it estimate how much additional information is required?
- Can it distinguish genuine ambiguity from simple model failure?

### Evaluation

Measure:

- Ambiguity detection precision.
- Ambiguity detection recall.
- False certainty rate.
- Hypothesis distinguishability.
- Calibration of ambiguity confidence.
- Performance under missing observations.

This should be a major experimental section in the research paper.

---

## 3.4 Contribution 4: AI Contradiction Investigator (AICI)

### Concept

Develop an AI module that does not merely identify conflicting observations but attempts to localise the reason for the conflict.

Example:

A photograph and a 3D scan suggest different positions for an object.

Possible explanations include:

- Incorrect camera pose.
- Coordinate-system mismatch.
- Image localisation error.
- Object detection error.
- Measurement error.
- Incorrect manual annotation.
- Genuine disagreement between observations.

### Proposed AI architecture

Use:

- FECG graph representation.
- Geometric constraint residuals.
- Source metadata.
- Learned observation representations.
- Probabilistic conflict scoring.
- Graph-based conflict localisation.

### Required outputs

For every detected conflict, produce:

1. The observations involved.
2. The violated constraint.
3. The estimated severity.
4. The possible sources of error.
5. The confidence of the diagnosis.
6. The evidence needed to investigate the conflict.

### Custom algorithm

Develop a Conflict Attribution Network that estimates the likely cause of a contradiction using graph structure, residual patterns and provenance information.

It must distinguish:

- A single unreliable observation.
- Multiple observations with a shared source error.
- A coordinate transformation error.
- A model prediction error.
- A conflict that remains unresolved.

### Evaluation

Create controlled scenes with known injected errors.

Measure:

- Conflict detection F1.
- Error-source classification accuracy.
- Conflict localisation accuracy.
- False conflict rate.
- Performance under multiple simultaneous errors.

---

## 3.5 Contribution 5: Uncertainty-Aware Multimodal AI

### Concept

Build a multimodal evidence understanding system that processes different forensic data types and passes structured observations to the reasoning engine.

### Input modalities

**Images**
- Object detection.
- Object segmentation.
- Surface classification.
- Evidence marker detection.
- Visual feature extraction.
- Image quality assessment.

**3D data**
- Point-cloud processing.
- Surface reconstruction.
- Object localisation.
- Geometric measurement.
- Spatial relationship extraction.

**Text**
- Scene record parsing.
- Measurement extraction.
- Evidence descriptions.
- Observation identification.
- Relationship extraction.
- Provenance extraction.

### Suggested architecture

Use specialised models for each modality rather than forcing one general-purpose model to do everything.

Possible components:

- Vision encoder for images.
- Point-cloud encoder for 3D data.
- Language model for structured text extraction.
- Cross-modal alignment module.
- Evidence graph builder.
- Probabilistic inference engine.

A CLIP-style image-text encoder, point-cloud networks, segmentation models and an instruction-following language model may be evaluated as starting points.

They are components, not the central research novelty.

### Important requirement

Every model-generated observation must be labelled as model-generated.

The system must not silently convert a predicted object or measurement into confirmed forensic evidence.

### Evaluation

- Object detection performance.
- Segmentation performance.
- Image-to-3D alignment error.
- Text extraction accuracy.
- Cross-modal consistency.
- Confidence calibration.
- Robustness to degraded inputs.

---

## 3.6 Contribution 6: Physics-Constrained Scene Hypothesis Generator

### Concept

Develop a hybrid neural-symbolic module that proposes alternative scene configurations and verifies them using explicit geometric and physical constraints.

The generative model should propose candidate configurations.

The constraint engine should evaluate them.

The generative model must never be allowed to invent evidence or silently fill unknown geometry with apparently observed content.

### Example constraints

- Object dimensions.
- Room dimensions.
- Surface boundaries.
- Object collisions.
- Spatial relationships.
- Camera visibility.
- Occlusion.
- Known object positions.
- Measurement constraints.

### Proposed workflow

1. Generate candidate configurations.
2. Evaluate geometric consistency.
3. Evaluate physical feasibility where the relevant physical model is validated.
4. Compare candidate configurations against observations.
5. Reject or flag configurations that violate constraints.
6. Preserve multiple feasible candidates.
7. Explain the evidence supporting each candidate.

### Research contribution

Develop a constraint-guided hypothesis generation process in which the candidate generation and evidence inference stages exchange uncertainty information.

### Important boundary

Do not claim to reconstruct the exact sequence of events from static images alone.

Dynamic or causal event reconstruction requires additional validated evidence and physical modelling.

---

## 3.7 Contribution 7: Evidence Sufficiency and Abstention AI

### Concept

The system should recognise when it cannot make a sufficiently supported prediction.

It should not always return a confident answer.

### Proposed functionality

- Detect low-quality evidence.
- Detect insufficient observations.
- Identify unresolved contradictions.
- Detect out-of-distribution inputs.
- Identify uncertain model predictions.
- Abstain from unsupported scene interpretations.
- Explain why a conclusion cannot be supported.

### Example output

"Object localisation is uncertain because the available photographs do not provide sufficient geometric overlap with the point cloud. The current data supports multiple possible positions."

### Custom research direction

Develop an evidence-aware selective prediction method.

The model should decide whether to:

- Provide a prediction.
- Provide multiple alternative predictions.
- Request more information.
- Abstain from the inference.

### Evaluation

- Risk-coverage curves.
- Selective accuracy.
- False confidence rate.
- Calibration error.
- Out-of-distribution detection.
- Abstention quality.

This is different from simply displaying a neural network confidence score.

---

## 3.8 Contribution 8: Conflict-Aware Active Evidence Acquisition

### Concept

The system should recommend what additional observation would be most useful.

A normal next-best-view system often seeks improved geometric coverage or reconstruction quality.

FORGE-3D should make observation selection specific to unresolved forensic questions and competing scene configurations.

### Example

The system identifies that two possible configurations explain the available evidence.

It recommends:

"Capture an additional view from this region because the two configurations predict different visible object boundaries from this position."

### Possible actions

- Capture another photograph.
- Scan a surface.
- Measure an object-to-wall distance.
- Inspect an occluded region.
- Verify a coordinate reference.
- Recheck a particular observation.

### Proposed mathematical formulation

\[
U(a)=
\mathbb{E}
\left[
D_{\mathrm{KL}}
\left(
p(H,X\mid Z,z_a)
\parallel
p(H,X\mid Z)
\right)
\right]
-\eta C(a)
\]

Where:

- \(a\) is a proposed observation.
- \(Z\) is the current evidence.
- \(z_a\) is the possible new observation.
- \(C(a)\) is the acquisition cost.
- \(\eta\) controls the cost trade-off.

The research contribution should be a conflict-aware acquisition objective that prioritises observations capable of distinguishing competing hypotheses, not merely improving general reconstruction quality.

Compare it with random selection, fixed geometric selection and established information-gain methods.

---

## 3.9 Contribution 9: Evidence Integrity and Quality Assessment

This is a supporting feature and should not be presented as a primary novelty claim unless a distinct detection method is developed.

### Features

- Image quality assessment.
- Blur detection.
- Exposure and resolution assessment.
- Duplicate image detection.
- Metadata consistency checks.
- Missing metadata warnings.
- Coordinate-system mismatch warnings.
- File hash verification.
- Transformation history tracking.
- Detection of possible image alteration indicators.

The system must distinguish between a technical anomaly and proof of manipulation.

It should not automatically declare an image authentic or manipulated.

Original files must remain unchanged, with all derived versions and transformations recorded.

---

## 3.10 Contribution 10: Bias-Aware Evidence Analysis

A further research direction is to reduce the effect of contextual information on visual interpretation.

### Proposed workflow

1. Record initial visual observations without revealing unnecessary contextual interpretations.
2. Store model-generated and human annotations separately.
3. Reveal additional contextual information in controlled stages.
4. Compare whether object classifications or interpretations change.
5. Record the provenance of every revised interpretation.

The research question is whether staged information exposure can reduce context-induced changes in evidence annotation.

This should be tested experimentally with appropriately designed human annotation studies if feasible.

Do not claim that the system eliminates cognitive bias.

---

# 4. Complete Proposed System Workflow

The system should follow this process:

### Stage 1: Evidence ingestion

Accept:

- Photographs.
- Panoramas.
- Point clouds.
- 3D meshes.
- Scene measurements.
- Textual records.
- Evidence marker information.
- Acquisition metadata.

### Stage 2: Evidence quality analysis

Evaluate image quality, point-cloud completeness, missing information and metadata consistency.

### Stage 3: Multimodal extraction

Use AI models to identify objects, surfaces, evidence markers, measurements and spatial relationships.

### Stage 4: 3D scene reconstruction

Use photogrammetry, camera pose estimation, point-cloud registration and geometric reconstruction.

### Stage 5: Evidence graph construction

Construct FECG and attach provenance, dependencies, uncertainty and source information to each observation.

### Stage 6: Probabilistic evidence reasoning

Run FCR-I to evaluate observations against scene configurations.

### Stage 7: Contradiction investigation

Use AICI to detect and localise disagreements.

### Stage 8: Alternative hypothesis generation

Generate and evaluate feasible alternative configurations.

### Stage 9: Evidence sufficiency analysis

Use ENID to determine whether the evidence distinguishes the competing configurations.

### Stage 10: Uncertainty and abstention

Determine which outputs are sufficiently supported and which require further evidence.

### Stage 11: Active observation recommendation

Recommend the next measurement, image or scan based on its expected ability to reduce uncertainty.

### Stage 12: Explainable reporting

Generate a report containing observations, inferred relationships, uncertainty, conflicts, alternative configurations and limitations.

---

# 5. Application Features and User Interface

Build a usable application, not just a collection of Python scripts.

## 5.1 Project dashboard

- Create a forensic research scene.
- Upload evidence files.
- Manage datasets.
- Track analysis status.
- View reconstruction progress.
- Display warnings and unresolved issues.

## 5.2 Evidence management

- Image gallery.
- Point-cloud viewer.
- Measurement table.
- Observation records.
- Source and provenance information.
- File integrity information.
- Annotation management.

## 5.3 Interactive 3D reconstruction

Use a 3D viewer that supports:

- Rotate, zoom and pan.
- Point-cloud visualisation.
- Mesh visualisation.
- Object selection.
- Evidence marker display.
- Camera position display.
- Measurement tools.
- Visibility and occlusion inspection.
- Uncertainty overlays.
- Alternative configuration comparison.

## 5.4 Evidence graph viewer

Display:

- Evidence nodes.
- Object relationships.
- Source dependencies.
- Constraint connections.
- Contradiction edges.
- Uncertainty information.

Selecting a graph node should reveal its source and related observations.

## 5.5 Contradiction analysis panel

Display:

- Conflicting observations.
- The violated constraints.
- Likely sources of conflict.
- Confidence in the conflict diagnosis.
- Recommended verification steps.

## 5.6 Alternative configuration comparison

Allow users to compare multiple feasible scene configurations.

Display:

- Geometric differences.
- Observations supporting each configuration.
- Conflicting observations.
- Uncertainty.
- Constraint satisfaction.

## 5.7 Evidence sufficiency dashboard

Show:

- Resolved observations.
- Unresolved observations.
- Ambiguous relationships.
- Multiple feasible configurations.
- Unsupported inferences.
- Remaining evidence requirements.

## 5.8 Active evidence collection panel

Display recommended additional observations, their expected information value, acquisition cost and the ambiguity they are intended to resolve.

## 5.9 Explainable research report

Generate a structured report containing:

1. Scene description.
2. Input evidence inventory.
3. Processing and reconstruction methods.
4. Observed objects and relationships.
5. Measurement results.
6. Uncertainty estimates.
7. Conflicting observations.
8. Alternative configurations.
9. Evidence sufficiency assessment.
10. Recommended additional observations.
11. Known limitations.
12. Provenance and processing history.

Reports must distinguish direct observations from model-generated inferences.

---

# 6. Dataset and Experimental Data Strategy

The research must not depend on one dataset.

Use three complementary sources.

## 6.1 Open forensic datasets

### Fictional Forensic Scenes (FFS)

A particularly relevant starting point is the 2026 published Fictional Forensic Scenes dataset.

It contains staged forensic scenes with:

- Documentation photographs.
- Terrestrial laser scanner data.
- 3D point clouds.
- Panoramic views.
- Structured scene descriptions.
- Recorded elements and traces.

Use it as the principal external forensic scene evaluation resource, subject to checking the dataset record's own access and licence conditions.

Research resource:

https://pubmed.ncbi.nlm.nih.gov/42200050/

Dataset article:

https://doi.org/10.1016/j.dib.2026.112825

### ScanNet

Use ScanNet as supplementary general-purpose 3D scene data for testing:

- Geometric reconstruction.
- Object localisation.
- Occlusion handling.
- Point-cloud processing.
- Scene understanding.

It is not a forensic dataset and must not be presented as one.

Check its access terms before use.

## 6.2 Synthetic ground-truth scenes

Develop a custom Blender-based scene generator.

Generate indoor scenes with:

- Different room sizes.
- Walls, floors and furniture.
- Objects and evidence markers.
- Multiple camera positions.
- Different lighting conditions.
- Occlusions.
- Known object coordinates.
- Known camera poses.
- Known measurements.
- Ground-truth scene geometry.

### Controlled corruption

Create test versions containing:

- Incorrect camera poses.
- Coordinate offsets.
- Missing observations.
- Incorrect object annotations.
- Duplicate images.
- Noisy measurements.
- Occluded objects.
- Inconsistent measurements.
- Different image resolutions.
- Partial point clouds.

Every injected error must have a known ground-truth label.

This enables rigorous testing of conflict detection and uncertainty estimation.

## 6.3 Physical controlled experiments

Create several safe, staged indoor environments.

Capture them using:

- Smartphone cameras.
- DSLR cameras where available.
- Tripods.
- Measuring tapes.
- Reference markers.
- LiDAR or depth sensors where available.

Independently measure room dimensions and object positions.

Use multiple capture sessions and deliberately introduce controlled observation errors.

The physical scenes provide a bridge between synthetic data and real-world acquisition conditions.

Use fictional, consented, non-hazardous staged environments. Do not use actual case evidence or human injury material.

## 6.4 Data splitting

Split by complete scene, not by individual photograph.

No images from the same scene should appear across training and testing partitions.

Create separate evaluations for:

- Synthetic training and synthetic testing.
- Synthetic training and physical testing.
- Open forensic dataset testing.
- Cross-source generalisation.

A starting split might be 60% training, 20% validation and 20% testing where the dataset size permits. Use scene-level grouping and report the actual number of independent scenes.

---

# 7. Experimental Design

The paper must include comparisons, ablations and quantitative evaluation.

## Experiment 1: Multimodal scene reconstruction

**Question:** Does the system accurately combine image and 3D evidence?

Metrics:

- Registration error.
- Camera pose error.
- Object localisation error.
- Point-cloud alignment error.
- Reconstruction completeness.
- Object detection and segmentation metrics.

Baselines:

- Conventional photogrammetry.
- COLMAP-based reconstruction.
- Standard point-cloud registration.
- Conventional multimodal fusion.

## Experiment 2: Contradiction detection

**Question:** Can the proposed model identify conflicting evidence and localise its source?

Inject known errors into controlled scenes.

Metrics:

- Precision.
- Recall.
- F1 score.
- Error-source classification accuracy.
- Conflict localisation accuracy.
- False conflict rate.

Baselines:

- Weighted least squares.
- Robust M-estimation.
- Conventional factor-graph optimisation.
- Proposed FCR-I and AICI.

## Experiment 3: Evidence sufficiency detection

**Question:** Can the system recognise when the available observations cannot distinguish competing scene configurations?

Create scenes where:

- Only one configuration is supported.
- Multiple configurations are feasible.
- Important observations are missing.
- The evidence is insufficient to resolve an object position.

Metrics:

- Ambiguity detection precision and recall.
- False certainty rate.
- Hypothesis discrimination.
- Calibration.
- Performance under missing data.

This experiment should be central to the paper.

## Experiment 4: Uncertainty calibration

**Question:** Are the confidence estimates meaningful?

Metrics:

- Negative log-likelihood.
- Expected calibration error.
- Brier score where applicable.
- Prediction interval coverage.
- Selective risk.
- Risk-coverage curves.

Compare calibrated and uncalibrated systems.

## Experiment 5: Alternative hypothesis evaluation

**Question:** Can the system preserve multiple feasible configurations instead of collapsing to one answer?

Metrics:

- Ground-truth configuration coverage.
- Constraint violation rate.
- Hypothesis ranking accuracy.
- Pairwise discrimination.
- Calibration of hypothesis probabilities.

Only use ranking accuracy where the experimental alternatives have independently established ground truth.

## Experiment 6: Active evidence collection

**Question:** Can the system select observations that resolve ambiguity more efficiently?

Compare:

- Random observation selection.
- Fixed geometric viewpoint selection.
- Standard information-gain selection.
- Proposed conflict-aware selection.

Metrics:

- Reduction in reconstruction error.
- Reduction in hypothesis ambiguity.
- Information gain per observation.
- Number of observations required to reach a target accuracy.
- Acquisition cost.

## Experiment 7: Ablation study

Remove one component at a time:

- Without provenance.
- Without source dependency modelling.
- Without robust likelihood.
- Without uncertainty propagation.
- Without contradiction attribution.
- Without ENID.
- Without alternative hypotheses.
- Without active observation selection.

Measure how each removal affects performance.

## Experiment 8: Generalisation and robustness

Test across:

- Different room sizes.
- Different lighting.
- Different camera types.
- Different point-cloud density.
- Different occlusion levels.
- Different scene layouts.
- Different observation quality.

The system should be evaluated on scenes not used during training or parameter selection.

---

# 8. Baseline Systems

The project must compare against credible alternatives.

At minimum:

1. Conventional photogrammetry.
2. COLMAP reconstruction pipeline.
3. Conventional point-cloud registration.
4. Weighted least-squares fusion.
5. Robust M-estimation.
6. Probabilistic factor graph without forensic provenance.
7. Standard object detection and segmentation models.
8. Random observation selection.
9. Geometric next-best-view selection.
10. Standard uncertainty-aware active reconstruction.
11. Proposed FORGE-3D.

Do not deliberately weaken baseline implementations.

Use published configurations, documented settings and fair computational budgets.

---

# 9. Technical Architecture

## 9.1 Frontend

- React.
- TypeScript.
- Three.js.
- Interactive 3D visualisation.
- Evidence graph visualisation.
- Data upload and project management.

## 9.2 Backend

- Python.
- FastAPI.
- PostgreSQL.
- Background processing for reconstruction and inference tasks.

## 9.3 AI and computer vision

- PyTorch.
- OpenCV.
- COLMAP.
- Open3D.
- Point-cloud processing models.
- Image segmentation models.
- Object detection models.
- Language models for structured text extraction.
- Multimodal representation learning.

## 9.4 Probabilistic reasoning

Evaluate:

- SciPy optimisation.
- GTSAM or an equivalent factor-graph framework.
- PyTorch-based differentiable optimisation.
- Custom probabilistic inference components.

## 9.5 Experiment management

- Docker.
- MLflow.
- DVC.
- Reproducible configuration files.
- Automated experiment scripts.
- Unit and integration tests.

The inference engine must work independently of the user interface.

The frontend should not contain research logic.

---

# 10. Custom Algorithms to Develop

The following are the proposed original research modules. These are not pre-existing packages to simply install.

| Algorithm | Main function | Priority |
|---|---|---|
| FECG | Provenance-aware evidence graph | Essential |
| FCR-I | Forensic constraint inference | Essential |
| AICI | Conflict detection and attribution | Essential |
| ENID | Evidence non-identifiability detection | Essential |
| UMAP-F | Uncertainty-aware multimodal fusion | High |
| PC-HG | Physics-constrained hypothesis generation | High |
| EASA | Evidence-aware selective prediction and abstention | High |
| CAFE | Conflict-aware active evidence acquisition | High |
| EQA | Evidence quality and integrity assessment | Supporting |
| BAEA | Bias-aware evidence analysis | Research extension |

Suggested module names are provisional. The implementation model should propose better names if needed.

### Priority order

Build and validate the four essential modules before attempting all extensions.

The primary research contribution should be the interaction between FECG, FCR-I, AICI and ENID.

The remaining modules should extend the system only where they produce measurable value.

---

# 11. Proposed Research Hypotheses

The project should test the following hypotheses.

**H1:** Provenance-aware evidence modelling reduces errors caused by dependent or duplicated observations compared with conventional fusion.

**H2:** The proposed contradiction reasoning method improves conflict detection and source attribution compared with standard robust optimisation and factor-graph baselines.

**H3:** Evidence non-identifiability detection reduces false certainty when multiple scene configurations are consistent with the observations.

**H4:** Explicit uncertainty propagation improves confidence calibration under missing and corrupted observations.

**H5:** Conflict-aware active observation selection reduces the number of additional observations required to resolve competing configurations.

**H6:** Physics-constrained hypothesis generation produces fewer invalid configurations than unconstrained candidate generation.

Each hypothesis must have a measurable outcome and a defined baseline.

---

# 12. Research Novelty and Related-Work Requirements

Before claiming novelty, conduct a systematic literature review covering:

- Multimodal forensic scene reconstruction.
- Probabilistic scene graphs.
- Factor-graph inference.
- Forensic evidence provenance.
- Contradiction detection.
- Uncertainty calibration.
- Selective prediction and abstention.
- Scene hypothesis generation.
- Counterfactual scene reasoning.
- Active 3D reconstruction.
- Forensic validation and reproducibility.

### Important novelty boundaries

Do not claim that the following are new by themselves:

- 3D reconstruction from photographs.
- Object detection in forensic images.
- Point-cloud processing.
- Multimodal AI.
- Bayesian inference.
- Factor graphs.
- Uncertainty estimation.
- Active viewpoint selection.
- Generative scene modelling.
- Explainable AI.

These are established research areas.

### Proposed novel combination to investigate

The central research gap to investigate is:

**Joint forensic evidence reasoning that combines provenance dependencies, contradiction attribution, scene non-identifiability detection, calibrated uncertainty and conflict-aware observation selection in one experimentally validated inference framework.**

The research contribution must be expressed as a specific algorithmic improvement, not merely a system architecture.

### Required literature matrix

Create a spreadsheet with these columns:

- Paper title.
- Authors.
- Publication year.
- Venue.
- Research problem.
- Dataset.
- AI method.
- Mathematical formulation.
- Uncertainty modelling.
- Provenance handling.
- Contradiction detection.
- Alternative hypothesis handling.
- Active evidence selection.
- Limitations.
- Overlap with FORGE-3D.
- Exact research gap.
- Citation and DOI.

The implementation model must identify the closest existing methods and explain exactly how the proposed algorithm differs.

If a proposed contribution is already substantially covered by existing research, revise it rather than claiming it as novel.

---

# 13. Implementation Roadmap

A practical first research prototype should be built in phases.

## Phase 1: Literature and feasibility

- Complete literature review.
- Audit FFS dataset and licences.
- Identify available modalities.
- Define the research problem.
- Finalise the mathematical formulation.
- Establish the baseline experiments.

## Phase 2: Dataset pipeline

- Build evidence ingestion.
- Develop synthetic scene generator.
- Create scene-level data splits.
- Implement controlled corruption.
- Define ground-truth annotations.

## Phase 3: 3D reconstruction

- Image processing.
- Camera calibration.
- Photogrammetry.
- Point-cloud registration.
- Object localisation.
- Scene coordinate management.

## Phase 4: FECG development

- Define graph schema.
- Implement nodes and relationships.
- Attach provenance.
- Track observation dependencies.
- Store uncertainty and constraints.

## Phase 5: FCR-I development

- Implement probabilistic inference.
- Implement robust observation likelihoods.
- Implement dependency modelling.
- Compare inference methods.
- Validate against baseline algorithms.

## Phase 6: AICI and ENID

- Implement contradiction detection.
- Implement conflict attribution.
- Generate alternative configurations.
- Implement non-identifiability detection.
- Evaluate false certainty.

## Phase 7: Uncertainty and hypothesis generation

- Implement uncertainty propagation.
- Implement calibration.
- Implement selective prediction.
- Add constraint-guided candidate generation.

## Phase 8: Active evidence acquisition

- Implement candidate observation generation.
- Estimate expected information value.
- Add conflict-aware selection.
- Compare against standard next-best-view methods.

## Phase 9: Physical validation

- Capture controlled physical scenes.
- Independently establish ground truth.
- Test generalisation.
- Analyse failure cases.

## Phase 10: Application and reporting

- Build the interactive frontend.
- Integrate the backend.
- Add 3D viewer.
- Add evidence graph viewer.
- Add contradiction and uncertainty dashboards.
- Add report generation.

## Phase 11: Publication

- Run final experiments.
- Run ablations.
- Document limitations.
- Publish reproducible scripts and appropriate data.
- Prepare research paper.

**Estimated duration:** 24 to 32 weeks for a focused research prototype, depending on available compute, dataset access and development support. A fully validated system with all optional modules may take longer.

---

# 14. Expected Deliverables

The project must produce:

1. A functional FORGE-3D application.
2. A custom FECG evidence graph implementation.
3. A working FCR-I inference engine.
4. An AICI contradiction investigation module.
5. An ENID evidence sufficiency module.
6. Multimodal evidence extraction.
7. 3D reconstruction and visualisation.
8. Alternative configuration evaluation.
9. Uncertainty and abstention reporting.
10. Active observation recommendation.
11. Synthetic scene generation tools.
12. Controlled benchmark dataset and documentation.
13. Baseline comparison scripts.
14. Ablation study results.
15. Reproducible experiment configurations.
16. Technical documentation.
17. Research paper draft.

---

# 15. Success Criteria

The project should not be considered successful simply because the interface works or a 3D model appears on screen.

The following evidence is required:

- Reconstruction performance is quantitatively evaluated.
- Conflicting observations are detected with measurable accuracy.
- The source of injected errors can be localised.
- Multiple feasible configurations are retained when appropriate.
- The system detects insufficient evidence.
- Confidence estimates are calibrated.
- Unsupported predictions can be rejected.
- Active observation selection improves over appropriate baselines.
- The results generalise beyond the synthetic training scenes.
- All major contributions have ablation experiments.

Set final numerical performance targets after a baseline pilot study. Do not invent impressive targets before knowing the difficulty of the data.

---

# 16. Limitations and Responsible Use

FORGE-3D is a research and technical evidence analysis prototype.

It must not:

- Identify suspects.
- Determine guilt or criminal responsibility.
- Claim that a particular event definitely occurred.
- Infer a complete event sequence without sufficient validated evidence.
- Treat generated scene content as observed evidence.
- Present model confidence as proof.
- Claim legal admissibility.
- Replace qualified forensic examiners.

The system should preserve original files, document transformations, retain provenance and make uncertainty visible.

It should be designed for fictional, public, consented or otherwise properly authorised research data.

---

# 17. Proposed Research Paper

## Suggested title

**FORGE-3D: Provenance-Aware Multimodal Forensic Scene Reasoning with Evidence Non-Identifiability Detection and Conflict-Aware Uncertainty Estimation**

## Proposed paper structure

1. Abstract.
2. Introduction.
3. Related Work.
4. Research Gap and Contributions.
5. Problem Formulation.
6. Forensic Evidence Constraint Graph.
7. Forensic Constraint Reasoning and Inference.
8. Contradiction Detection and Attribution.
9. Evidence Non-Identifiability Detection.
10. Uncertainty and Selective Prediction.
11. Experimental Setup.
12. Baseline Comparisons.
13. Results.
14. Ablation Studies.
15. Cross-Dataset Generalisation.
16. Limitations.
17. Conclusion.

## Potential publication areas

Investigate venues in:

- Computer vision and 3D reconstruction.
- Pattern recognition.
- Applied artificial intelligence.
- Digital forensics.
- Forensic science and evidence interpretation.

Potential computer vision venues include 3DV, WACV and ICPR. A forensic science venue may be a better fit if the strongest contribution is validation and evidence reasoning rather than a broadly applicable computer vision algorithm.

Publication acceptance cannot be guaranteed by the project concept. It will depend on the actual novelty, experimental strength, reproducibility and venue fit.

---

# 18. Instructions to the AI Model Building This Project

You are being asked to act as a research engineer, AI scientist and software architect.

Your task is to implement and experimentally evaluate FORGE-3D.

Do not merely create a frontend that displays mock outputs.

Do not simply connect existing AI APIs and claim the research is complete.

Do not treat the proposed research contributions as already proven.

## Mandatory development rules

1. Inspect existing research before finalising the novelty claims.
2. Identify the closest existing algorithms and datasets.
3. Define the exact mathematical contribution.
4. Build the custom inference modules.
5. Implement credible baseline methods.
6. Use reproducible experiments.
7. Maintain scene-level data separation.
8. Test with controlled injected errors.
9. Validate uncertainty estimates.
10. Document failure cases.
11. Separate observed evidence from model-generated inferences.
12. Never invent experimental results.
13. Do not use fabricated demo outputs as research results.
14. Do not hide incomplete modules behind a polished interface.
15. Keep the system modular and independently testable.

## Required first response before implementation

Before writing the full application, provide:

**A. Research feasibility report**
- What already exists.
- What is genuinely different.
- What is not novel.
- What requires a narrower definition.
- What can realistically be implemented.

**B. Literature and novelty matrix**
- At least the closest relevant research works.
- Their methods.
- Their limitations.
- The exact proposed distinction.

**C. Mathematical design**
- FECG schema.
- FCR-I formulation.
- AICI architecture.
- ENID formulation.
- Uncertainty representation.
- Active acquisition objective.

**D. Implementation architecture**
- Repository structure.
- Model selection.
- Backend and frontend.
- Dataset pipeline.
- Experiment pipeline.

**E. Milestone plan**
- Working prototype.
- First measurable experiment.
- Baseline comparison.
- Ablation plan.
- Final paper deliverables.

## Required implementation and testing sequence

Build in this order:

1. Dataset audit and reproducible scene pipeline.
2. Basic multimodal 3D reconstruction.
3. FECG graph.
4. FCR-I inference engine.
5. AICI contradiction investigation.
6. ENID non-identifiability detection.
7. Uncertainty calibration and abstention.
8. Alternative hypothesis generation.
9. Active evidence acquisition.
10. Application integration and research reporting.

At each stage, provide:

- Implemented functionality.
- Source code.
- Tests.
- Experiment results.
- Known limitations.
- Next milestone.

Do not proceed by marking unimplemented features as complete.

## Minimum proof-of-concept acceptance test

Create one controlled indoor scene with:

- Known room geometry.
- At least ten independently documented observations.
- Multiple photographs.
- A 3D scan or point cloud.
- Independently measured object positions.
- At least two deliberately corrupted observations.
- At least one missing or occluded observation.
- At least two competing configurations for one deliberately ambiguous relationship.

The prototype must demonstrate:

1. Construction of the evidence graph.
2. Reconstruction of the scene.
3. Detection of the deliberately corrupted observations.
4. Identification of the likely error sources.
5. Preservation of valid observations.
6. Detection of the ambiguous configuration.
7. An uncertainty-aware explanation.
8. A recommendation for an additional observation.
9. Comparison against weighted least squares and robust M-estimation.
10. Reproducible evaluation from scripts and configuration files.

The prototype must show its actual intermediate outputs and numerical results.

## Final instruction

The goal is to develop a scientifically defensible AI research contribution, not a visually impressive demonstration.

Prioritise the original inference algorithm and its experimental validation over the number of features.

If the proposed novelty is not supported by the literature review or experiments, revise the research contribution rather than exaggerating it.

**The final standard is simple: another researcher must be able to inspect the algorithm, reproduce the experiments, compare it with existing methods and understand exactly what FORGE-3D contributes.**
