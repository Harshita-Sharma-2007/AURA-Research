# Phase 5: ASL MRI Dataset Research & Availability Report

> **Access Date:** 2026-12-31
> **Scope Notice:** This report is a **desk-research survey only**. No datasets were downloaded, no patient data was added, no artifact labels were assumed, and no Phase 1–5A code files were modified.

---

## 1. Data-Category Definitions

To avoid conflating fundamentally different imaging sources during research planning, each candidate resource is classified using the following categories:

| Category | Definition |
| :--- | :--- |
| **Real in-vivo data** | MRI scans acquired on living human participants using a physical MRI scanner. |
| **Population-derived data** | Parameters, distributions, or anatomical templates derived from real human cohort measurements and used to construct reference models. |
| **Digital Reference Object (DRO)** | Computationally generated 3D/4D phantom with mathematically defined ground-truth parameters (e.g., known cerebral blood flow, CBF), often derived from population statistics and simulated forward physics. |
| **Simulated / placeholder data** | Synthetic numerical arrays or empty/stub files created for software testing, continuous integration, or BIDS schema demonstrations rather than physiological inference. |

---

## 2. At-a-Glance Comparison Matrix

| # | Resource | Data Category | Verified Subjects / Items | Imaging Data Available? | Artifact / QC Labels Available? | Verified License |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **OpenNeuro ds000240** | **Real in-vivo data** | 63 healthy participants | Yes (T1w, PCASL, M0; BIDS) | **Not verified / not assumed** | CC0 (Public Domain Dedication) |
| **2** | **OSIPI ASL MRI Challenge (TF6.1)** | **Population-derived DRO / simulated data** | 1 high-res T1w + 10 PCASL DRO datasets (per PMC11497242) | Yes (challenge DRO datasets; verify exact archive license before download) | Ground-truth CBF & known simulated motion states *(not real clinical artifact annotations)* | **Not verified in retrieved sources** — check Zenodo/challenge archive terms |
| **3** | **OSIPI Challenge Paper (PMC11497242)** | **Publication / methodological report** (describes DRO data above) | Reports on 8 international teams analyzing 10 PCASL DRO datasets | Paper/documentation only (links to challenge materials) | Reports pipeline error & motion impact vs DRO ground truth *(not a labeled QC dataset)* | Publication/PMCID open-access terms (verify journal page) |
| **4** | **CONP High-Resolution ASL at 3T** | **Real in-vivo data** | 8 subjects | Yes (~2.5 GB via DataLad / CONP) | **Not verified / not assumed** | CC BY-SA |
| **5** | **BIDS ASL Examples (`asl001`–`asl005`)** | **Simulated / empty placeholder data** | 5 vendor/protocol template datasets | **No full real imaging** (empty/placeholder NIfTI files for lightweight CI) | **No** | CC-BY-4.0 (repository convention) |

---

## 3. Detailed Candidate Reviews

### 3.1 OpenNeuro `ds000240` — *Resting State Perfusion in Healthy Aging*
- **Source URL:** https://openneuro.org/datasets/ds000240
- **Access Date:** 2026-12-31
- **Data Category:** **Real in-vivo data**
- **Dataset Purpose:** Investigates aging-related brain changes using structural neuroimaging and resting-state cerebral perfusion imaging (eyes-open resting paradigm). Commonly used as a benchmark/tutorial dataset for ASL processing pipelines such as ASLPrep.
- **Number of Subjects (verified):** **63 healthy participants** (authors: Alvaro Galiano, Reyes Garcia de Eulate, Marta Vidorreta, Miriam Recio, Mario Riverol, José L. Zubieta, and Maria A. Fernandez-Seara).
- **MRI Acquisition Type:** Siemens 3T (VB19); high-resolution anatomical **T1-weighted** images, **Pseudo-Continuous ASL (PCASL)** resting-state perfusion, and **M0** calibration scans.
- **Available File Formats:** **BIDS**-organized NIfTI (`.nii`/`.nii.gz`), JSON sidecars, and TSV metadata tables. *(Exact file-by-file BIDS ASL sidecar completeness — e.g., whether an updated `*_aslcontext.tsv` is present in the latest snapshot — must be verified locally after approved download.)*
- **License & Access Requirements:** **CC0 (Creative Commons Zero)** Public Domain Dedication (standard OpenNeuro open access; no data-use agreement barrier for research use, though proper citation is expected).
- **Actual Imaging Data Available?** **Yes.** Real in-vivo MRI volumes.
- **Artifact Labels Available?** **Not verified / assumed absent.** No standardized manual artifact or QC rating table was confirmed from the retrieved sources.
- **Potential Use in AURA-Research:**
  - Primary candidate for **real-data integration testing** of Phases 2–5A (`load_nifti`, `inspect_nifti_header`, `asl_metadata`, `qc` descriptive metrics, and `qc_feature_table.py`).
  - Evaluating how Phase 4 descriptive QC distributions behave across 63 real healthy-aging in-vivo scans (and detecting any metadata/schema edge cases).
  - Potential foundation for a future **manual QC annotation protocol** or cross-check against automated QC tools if real labels are created or sourced responsibly.
- **Limitations:**
  - Single-scanner, single-site cohort (Siemens 3T) — limits cross-vendor/cross-site generalizability.
  - Healthy aging population only — does not represent clinical pathology.
  - No confirmed ground-truth artifact/QC labels exist out of the box, so supervised ML training cannot begin simply by downloading this dataset.

---

### 3.2 OSIPI ASL MRI Challenge — Task Force 6.1 (TF6.1)
- **Source URL:** https://osipi.github.io/tf/tf6-1/
- **Related Links:**
  - Challenge manual: https://challenge.ismrm.org/wp-content/uploads/2021/05/OSIPI_ASL_Challenge_Manual.pdf
  - OSIPI Zenodo community: https://zenodo.org/communities/ismrm-osipi
  - OSIPI GitHub organization: https://github.com/OSIPI
- **Access Date:** 2026-12-31
- **Data Category:** **Population-derived Digital Reference Object (DRO) / simulated data**
- **Dataset Purpose:** Evaluates and compares reproducibility and quantification accuracy of ASL image-processing pipelines (motion correction, M0 calibration, kinetic modeling, etc.) against known ground-truth CBF values.
- **Number of Subjects / Datasets (verified via PMC11497242):** **1 high-resolution T1-weighted anatomical image + 10 PCASL DRO datasets** simulating normal and pathological perfusion states, including cases with realistic simulated subject motion and instrument noise.
- **MRI Acquisition Type:** Simulated **PCASL** 4D control–label time series + **M0** calibration reference + T1w anatomical reference (generated via ASLDRO using population-derived parameters).
- **Available File Formats:** Standard neuroimaging formats (exact per-archive packaging should be inspected directly on the challenge/Zenodo release before any download).
- **License & Access Requirements:** **Exact dataset license was not verified in the retrieved search results.** Confirm the specific license attached to the TF6.1 archive on Zenodo/GitHub/ISMRM before downloading or redistributing.
- **Actual Imaging Data Available?** **Yes — simulated DRO imaging volumes** (not real patient scans).
- **Artifact Labels Available?** Known simulated conditions exist (e.g., presence/absence of simulated subject motion, normal vs. pathological simulated states, ground-truth CBF). These are **simulation parameters**, **not** real clinical human-rated artifact labels.
- **Potential Use in AURA-Research:**
  - Excellent **controlled sensitivity testing** of Phase 4 metrics (for example, checking how `adj_vol_*` intensity-change indicators and pairwise `control - label` stability respond to known simulated motion vs. motionless DRO scans).
  - Useful for verifying ASL processing math against known ground-truth CBF in future preprocessing/quantification phases.
- **Limitations:**
  - **Not real in-vivo patient data** — does not capture the full complexity of real scanner artifacts, physiological pulsations, or clinical variability.
  - Small set of simulated datasets (10 PCASL DROs) — unsuitable for generalizable supervised ML training.
  - Results on DROs must never be presented as real-world clinical artifact detection performance.

---

### 3.3 OSIPI ASL Challenge Reproducibility Paper (`PMC11497242`)
- **Source URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC11497242/
- **Full Citation (verified):** Paschoal, A. M., Woods, J. G., Pinto, J., Anazodo, U., et al. (2024). *Reproducibility of arterial spin labeling cerebral blood flow image processing: A report of the ISMRM open science initiative for perfusion imaging (OSIPI) and the ASL MRI challenge*. *Magnetic Resonance in Medicine*. PMID: `38502108`, PMCID: `PMC11497242`.
- **Access Date:** 2026-12-31
- **Data Category:** **Peer-reviewed scientific report** (documents the population-derived DRO challenge in §3.2).
- **Dataset Purpose:** Reports inter-pipeline variability and replicability when **8 international teams** processed the standardized T1w + 10 PCASL DRO challenge datasets.
- **Key Verified Findings:**
  - Absolute CBF errors compared against DRO ground truth varied widely across pipelines (roughly 18 to >48 mL/100 g/min).
  - Datasets incorporating **simulated subject motion** caused the largest errors and lowest inter-team agreement, highlighting motion handling as a major source of pipeline divergence.
  - Independent re-execution of documented pipelines sometimes diverged, emphasizing the need for reproducible, transparent code and documentation.
- **Available File Formats:** Publication text/figures (PMC article); references the challenge manual and datasets.
- **License & Access Requirements:** Openly readable on PubMed Central (`PMC11497242`); verify individual figure/supplement reuse rights on the journal page.
- **Actual Imaging Data Available?** **No** (it is a paper, not a direct imaging archive — see §3.2 for the DRO data).
- **Artifact Labels Available?** **No** (reports aggregated pipeline performance against DRO ground truth).
- **Potential Use in AURA-Research:**
  - Authoritative **literature reference** justifying AURA-Research's emphasis on reproducibility, explicit metadata/sign conventions, and careful motion-indicator reporting.
  - Informs future benchmarking design (e.g., comparing pipeline choices transparently).
- **Limitations:** Not a dataset itself; findings come from simulated DRO data rather than large-scale real-world clinical cohorts.

---

### 3.4 CONP — *Feasibility of High-Resolution Perfusion Imaging Using Arterial Spin Labelling MRI at 3T*
- **Source URL:** https://portal.conp.ca/dataset?id=projects%2FFeasibility-of-high-resolution-perfusion-imaging-using-Arterial-Spin-Labelling-MRI-at-3
- **Access Date:** 2026-12-31
- **Data Category:** **Real in-vivo data**
- **Dataset Purpose:** Evaluates whole-brain high-resolution ASL (e.g., 2–2.5 mm isotropic voxels) against standard lower-resolution clinical protocols at 3T, including comparisons across 20-, 32-, and 64-channel receive head coils to reduce partial-volume effects.
- **Number of Subjects (verified):** **8 subjects** (~2.5 GB total).
- **MRI Acquisition Type:** **3T** in-vivo ASL MRI comparing **pCASL** and **FAIR-Q2TIPS PASL** protocols across multiple spatial resolutions and head coils.
- **Available File Formats:** **NIfTI**, **JSON**, and **TSV** (BIDS-style structure), accessible via **DataLad** / CONP portal (`CONP-PCNO/conp-dataset`).
- **License & Access Requirements:** **Creative Commons Attribution-ShareAlike (CC BY-SA)**; publicly discoverable and accessible via DataLad (note: ShareAlike requires compatible licensing for redistributed derivative datasets).
- **Actual Imaging Data Available?** **Yes.** Real in-vivo MRI volumes (~2.5 GB).
- **Artifact Labels Available?** **Not verified / assumed absent.** No standardized QC or artifact rating table was confirmed from the retrieved sources.
- **Potential Use in AURA-Research:**
  - Secondary real-data testbed for checking **multi-protocol / multi-labeling** support (`PCASL` **and** `PASL`) and different voxel resolutions (`2 mm` vs lower clinical resolution) in Phases 3–5A.
  - Helpful for verifying that Phase 3 conditional schema validation (`LabelingDuration` required for `PCASL`, optional for `PASL`) works accurately on real sidecar files.
- **Limitations:**
  - Very small sample size (**8 subjects**) — far too small for supervised ML training or cross-validated performance claims.
  - Single-site feasibility study focused on healthy protocol optimization rather than artifact cohorts.
  - `CC BY-SA` ShareAlike terms are slightly more restrictive than `CC0`.

---

### 3.5 BIDS ASL Examples (`asl001`–`asl005`)
- **Source URL:** https://bids.neuroimaging.io/datasets/examples.html
- **Access Date:** 2026-12-31
- **Data Category:** **Simulated / empty placeholder data** (with real-style compliant BIDS metadata)
- **Dataset Purpose:** Official BIDS community example datasets demonstrating how to structure ASL MRI datasets across major scanner vendors and acquisition schemes (`asl001`–`asl005`):
  - `asl001`: GE PCASL, 3D spiral, single-PLD (`m0scan` included in ASL time series)
  - `asl002`: Philips PCASL, 2D EPI, single-PLD (separate `m0scan`)
  - `asl003`: Siemens PASL, multi-TI (separate `m0scan`)
  - `asl004`: Siemens PCASL, multi-PLD with reverse phase-encoding fieldmap (`pepolar`)
  - `asl005`: Siemens PCASL, single-TI, 3D GRASE (separate `m0scan`)
- **Number of Subjects / Items (verified):** 5 example dataset templates covering GE, Philips, and Siemens configurations.
- **Available File Formats:** Compliant BIDS folder hierarchy (`perf/`, `anat/`, `fmap/`), `.json` sidecars, `*_aslcontext.tsv`, `*_asllabeling.tsv`, and **empty/placeholder** `.nii` / `.nii.gz` files.
- **License & Access Requirements:** Generally **CC-BY-4.0** (confirm exact `LICENSE` file in the `bids-examples` GitHub repo before redistribution). Openly accessible without registration.
- **Actual Imaging Data Available?** **No.** Raw NIfTI files are intentionally empty/placeholder files to keep the repository lightweight.
- **Artifact Labels Available?** **No.**
- **Potential Use in AURA-Research:**
  - Valuable for **Phase 3 metadata parsing & structural validation regression testing** across GE, Philips, and Siemens BIDS-ASL variations (single-PLD vs. multi-PLD, included vs. separate `m0scan`, `PCASL` vs. `PASL`).
- **Limitations:**
  - **Zero usable image intensities** — cannot test Phase 4 quantitative QC metrics, visualizations, or real-data feature values.

---

## 4. Recommended Investigation Order

### First Choice for Real-Data QC Testing: **OpenNeuro `ds000240`**
**Why investigate `ds000240` first:**
1. **Largest verified real in-vivo cohort (63 subjects)** among the reviewed candidates, enabling meaningful inspection of real-world QC metric distributions across participants.
2. **Permissive `CC0` license** on OpenNeuro with straightforward open-access provenance and no ShareAlike constraints.
3. **Standard BIDS layout with T1w, PCASL, and M0 scans** — widely used as a community reference (e.g., ASLPrep tutorials).
4. **Best fit for validating Phases 2–5A** on genuine human MRI intensities before any ML modeling is reconsidered.

> **Important Caveat:** Even after investigating `ds000240`, **do not assume artifact labels exist**. Before starting supervised ML, the project will still need either documented human QC annotations (with a clear rating rubric) or a verified external QC label source.

### Suggested Supporting Order
1. **OpenNeuro `ds000240`** — Primary real in-vivo test dataset (63 subjects, CC0).
2. **BIDS ASL Examples (`asl001`–`asl005`)** — Lightweight **metadata-only** validation checks across GE/Philips/Siemens (`PCASL`, `PASL`, multi-PLD, included/separate `m0scan`).
3. **CONP High-Resolution ASL at 3T** — Secondary real in-vivo dataset (8 subjects, CC BY-SA) specifically to test real `PCASL` vs. `PASL` and resolution differences.
4. **OSIPI TF6.1 DRO (+ `PMC11497242`)** — Controlled **simulated/DRO** sensitivity testing (known simulated motion & ground-truth CBF) and methodological reference — verify archive license before any download.

---

## 5. References & Access Record (Accessed 2026-12-31)

1. OpenNeuro Dataset `ds000240` (*Resting State Perfusion in Healthy Aging*): https://openneuro.org/datasets/ds000240
2. OSIPI Task Force 6.1 — ASL MRI Challenge: https://osipi.github.io/tf/tf6-1/
3. Paschoal, A. M., Woods, J. G., Pinto, J., Anazodo, U., et al. (2024). *Reproducibility of arterial spin labeling cerebral blood flow image processing: A report of the ISMRM open science initiative for perfusion imaging (OSIPI) and the ASL MRI challenge*. *Magnetic Resonance in Medicine*. PMCID: `PMC11497242`, PMID: `38502108`. https://pmc.ncbi.nlm.nih.gov/articles/PMC11497242/
4. CONP Portal — *Feasibility of high-resolution perfusion imaging using Arterial Spin Labelling MRI at 3T*: https://portal.conp.ca/dataset?id=projects%2FFeasibility-of-high-resolution-perfusion-imaging-using-Arterial-Spin-Labelling-MRI-at-3
5. BIDS Example Datasets (`asl001`–`asl005`): https://bids.neuroimaging.io/datasets/examples.html
6. OSIPI Zenodo Community: https://zenodo.org/communities/ismrm-osipi
7. OSIPI ASL Challenge Manual (PDF): https://challenge.ismrm.org/wp-content/uploads/2021/05/OSIPI_ASL_Challenge_Manual.pdf
