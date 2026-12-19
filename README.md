# Scale-up in silico: a machine learning approach to bridging high-throughput and mesoscale olefin copolymerisation

**Clement G. Collins Rice, Gabriella More O’Ferrall, Janelle Amegatse, Francesco Zaccaria, Luca Rongo and Dermot O’Hare**

*Digital Discovery*, Royal Society of Chemistry.

## Overview

This repository contains the experimental datasets, Python analysis scripts and computational results associated with the publication *Scale-up in silico: a machine learning approach to bridging high-throughput and mesoscale olefin copolymerisation*.

The study investigates the transferability of ethylene homopolymerisation and ethylene/1-hexene copolymerisation performance across three experimental regimes using a solid polymethylaluminoxane-supported permethylindenyl-phenoxy (PHENI*) titanium catalyst:

- High-throughput experimentation (HTE): 5 mL parallel pressure reactor.
- Bench scale: 50 mL glass ampoule.
- Mesoscale: 200 mL mechanically stirred autoclave.

Two complementary computational analyses are provided:

1. **Kinetic modelling:** fitting of ethylene uptake profiles to activation–deactivation kinetic models following correction for ethylene dissolution.
2. **Machine learning:** multi-output prediction of polymerisation performance and polymer properties, including an assessment of the predictive benefit of incorporating smaller-scale experimental observations into models calibrated at the mesoscale.

Further experimental details, methodological descriptions and discussion are available in the article and its Electronic Supplementary Information (ESI).

## Repository structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── ML_v14.py
├── CopolModelData.csv
├── analysis_final/
│   ├── tables/
│   ├── predictions/
│   ├── figures/
│   ├── metadata/
│   ├── scale_transfer/
│   ├── interpretation/
│   └── crystallinity_diagnostics/
└── kinetic_modelling/
    ├── kinetic_modelling.py
    ├── HTE/
    │   ├── data/
    │   ├── metadata.csv
    │   └── preactivation/
    │       ├── fitted_curves/
    │       ├── plots/
    │       └── kinetic_parameters_HTE.csv
    └── mesoscale/
        ├── data/
        ├── metadata.csv
        └── preactivation/
            ├── fitted_curves/
            ├── plots/
            └── kinetic_parameters_meso.csv
```

Precomputed analysis results are provided to facilitate inspection and reuse without requiring the complete computational workflow to be repeated.

## Installation and software requirements

The analysis scripts are written in Python and principally depend on the following libraries:

- NumPy
- Pandas
- SciPy
- Matplotlib
- scikit-learn
- Joblib
- CatBoost
- TensorFlow and Keras

CatBoost is required for gradient-boosted regression. TensorFlow and Keras are required for the dual-path neural network. These libraries are imported only when the corresponding models are enabled.

The kinetic modelling script requires NumPy, Pandas, SciPy and Matplotlib.

The software versions used for the reported analyses are documented in the accompanying dependency files and the ESI.

It is recommended that the dependencies are installed in an isolated Python virtual environment.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

## 1. Machine learning

### 1.1. Experimental dataset

`CopolModelData.csv` contains the aggregated experimental observations used for the machine learning analysis. Each row represents an experimental condition within one of the three reactor regimes.

The independent variables are polymerisation temperature, ethylene pressure, initial 1-hexene concentration and the categorical reactor-regime descriptor.

The following column names are used by the analysis script.

| Column | Description | Unit |
|---|---|---|
| `T (°C)` | Polymerisation temperature | °C |
| `p (bar)` | Ethylene pressure | bar |
| `[H] (mM)` | Initial 1-hexene concentration | mmol L⁻¹ |
| `Scale` | Experimental reactor regime | Categorical |
| `Activity (kg mol-1 h-1)` | Polymerisation activity | kg polymer mol Ti⁻¹ h⁻¹ |
| `GPC Mw (kDa)` | Weight-average molecular weight | kDa |
| `GPC Ð` | Molecular weight dispersity | Dimensionless |
| `GPCIR Incorporation (wt%)` | 1-Hexene incorporation | wt% |
| `DSC Tm (°C)` | Melting temperature | °C |
| `DSC α (%)` | Crystallinity | % |

The dataset contains aggregated experimental measurements. Details of experimental and analytical replication are provided in the ESI.

Melting temperature is undefined for amorphous materials and is therefore retained as a missing value rather than assigned an arbitrary numerical value.

### 1.2. Analysis workflow

`ML_v14.py` implements the following analyses:

- Exploratory data analysis and correlation statistics.
- Physically motivated feature engineering.
- Five-output regression for all materials with complete measurements.
- Six-output regression for the crystalline subset, including melting temperature.
- Regression using exclusively mesoscale observations.
- Logistic regression classification of crystalline and amorphous materials.
- Crystallinity classifier calibration and diagnostic plots.
- Paired mesoscale scale-transfer evaluation.
- Raw versus engineered feature comparison.
- Learning-curve analysis.
- Grouped permutation importance.
- Applicability-domain diagnostics.

The regression models comprise:

- Multi-output ridge regression.
- Partial least squares regression (PLS).
- Random forest.
- Extremely randomised trees (Extra Trees).
- CatBoost gradient-boosted regression.
- Dual-path neural network (dpNN).

Classical regression models are evaluated using repeated nested cross-validation, separating hyperparameter selection from held-out model evaluation. Input preprocessing and target standardisation are fitted within the appropriate training partitions.

The scale-transfer analysis compares models trained exclusively on mesoscale observations with models trained on the same mesoscale observations augmented with HTE- and bench-scale data. Both training conditions are evaluated on identical held-out mesoscale observations.

### 1.3. Running the analysis

From the repository root, execute:

```bash
python -u ML_v14.py
```

The input dataset and output directory are specified in the configuration section at the beginning of the script:

```python
DATA_PATH = Path("CopolModelData.csv")
OUTPUT_DIR = Path("analysis_final")
```

To preserve the supplied precomputed results, select a different output directory before executing the script.

### 1.4. Model selection

Individual regression models can be enabled or disabled using the Boolean configuration switches:

```python
RUN_RIDGE = True
RUN_PLS = True
RUN_RANDOM_FOREST = True
RUN_EXTRA_TREES = True
RUN_CATBOOST = True
RUN_NEURAL_NETWORK = True
```

Setting a model switch to `False` excludes that model from the regression analysis.

The dual-path neural network is evaluated for the combined multiscale datasets. Models eligible for the dedicated scale-transfer analysis are specified separately in `TRANSFER_MODEL_CANDIDATES`.

### 1.5. Analysis selection

The following switches control the individual components of the analysis:

| Configuration parameter | Function |
|---|---|
| `RUN_EDA` | Exploratory data analysis |
| `RUN_REGRESSION` | Multi-output regression |
| `RUN_MESOSCALE_ONLY_REGRESSION` | Regression using only mesoscale observations |
| `RUN_CRYSTALLINITY_CLASSIFIER` | Logistic regression classification |
| `RUN_CRYSTALLINITY_DIAGNOSTICS` | Classifier calibration and diagnostic plots |
| `RUN_SCALE_TRANSFER` | Paired scale-transfer evaluation |
| `RUN_TRANSFER_LEARNING_CURVES` | Learning-curve analysis |
| `RUN_FEATURE_ABLATION` | Raw versus engineered feature comparison |
| `RUN_MODEL_INTERPRETATION` | Grouped permutation importance |

Crystallinity diagnostics are generated automatically when the classifier is trained. They can also be regenerated independently using existing out-of-fold classifier predictions in the specified output directory.

The model used for learning-curve and feature-ablation analyses is specified by `ABLATION_MODEL`. To reproduce these analyses for different models, select the appropriate model and use separate output directories.

### 1.6. Parallelisation and checkpointing

The computational workload can be adjusted according to available hardware using the parallelisation settings in the configuration section.

```python
N_JOBS = 4
CV_BACKEND = "loky"
CATBOOST_CV_N_JOBS = 1
CATBOOST_THREAD_COUNT = 4
FOREST_THREAD_COUNT = 1
CV_INNER_MAX_THREADS = 1
```

The default parallelisation strategy limits nested parallelism. CatBoost is parallelised internally rather than by concurrent cross-validation fits.

The full analysis, particularly nested cross-validation and learning-curve evaluation, may require substantial computation time.

Completed calculations can be retained using:

```python
RESUME_COMPLETED_MODELS = True
SAVE_TRANSFER_CHECKPOINTS = True
```

Scale-transfer and learning-curve checkpoints are stored in a consolidated SQLite database.

To recompute enabled models rather than reuse existing checkpoints, set `RESUME_COMPLETED_MODELS = False`.

Checkpoint compatibility is not automatically validated. Existing checkpoints should not be reused following changes to the input dataset, feature definitions, hyperparameter search spaces or cross-validation settings.

Shared summary files contain the models enabled for the current execution. Separate output directories are recommended when conducting additional model-specific analyses.

### 1.7. Machine learning outputs

The analysis produces machine-readable CSV files and graphical outputs.

| File or directory | Contents |
|---|---|
| `tables/analysis_dataset_flow.csv` | Sample counts and dataset definitions |
| `tables/multioutput_model_summary_dimensionless.csv` | Aggregate regression performance |
| `tables/per_target_metrics_with_bootstrap_ci.csv` | Individual target statistics and bootstrap confidence intervals |
| `tables/fold_level_metrics.csv` | Cross-validation fold statistics |
| `predictions/all_repeated_outer_cv_predictions.csv` | Individual held-out regression predictions |
| `predictions/aggregated_repeated_oof_predictions.csv` | Observation-level predictions aggregated across repeated cross-validation |
| `predictions/crystallinity_repeated_oof_predictions.csv` | Individual held-out classifier predictions |
| `metadata/` | Analysis configuration, software versions and selected hyperparameters |
| `figures/` | Exploratory and predictive performance plots |
| `scale_transfer/` | Paired scale-transfer predictions, statistics and learning curves |
| `interpretation/` | Grouped permutation importance |
| `crystallinity_diagnostics/` | Calibration curve, probability histogram and confusion matrix |

The principal regression performance metrics are the coefficient of determination (R²), root-mean-square error (RMSE), mean absolute error (MAE), standard-deviation-normalised RMSE and interquartile-range-normalised MAE.

Repeated out-of-fold predictions are aggregated by experimental observation. Bootstrap confidence intervals quantify observation-level sampling uncertainty conditional on the cross-validated predictions; they do not represent the full uncertainty associated with model refitting.

## 2. Kinetic modelling

### 2.1. Overview

The kinetic modelling script analyses experimentally measured ethylene uptake-rate profiles.

Catalyst-free control measurements are used to account for ethylene dissolution in the reaction medium. Following blank correction, the experimental uptake profiles are fitted to kinetic models describing catalyst activation and deactivation.

The script supports both HTE pressure-rate measurements and mesoscale mass-flow measurements.

### 2.2. Input data

The kinetic modelling script requires:

- CSV files containing experimental ethylene uptake-rate traces.
- Corresponding catalyst-free control traces.
- A metadata CSV containing reaction conditions, catalyst loading and gravimetric correction factors.

Experimental and control filenames encode the polymerisation conditions.

```text
T40p030blank.csv
T60p060c050.csv
```

Here, `T` denotes temperature, `p` denotes ethylene pressure and `c` denotes the initial 1-hexene concentration. The suffix `blank` identifies a catalyst-free control.

The pressure units used in the filenames and metadata must be consistent.

The metadata file contains the following columns:

| Column | Description | Unit |
|---|---|---|
| `T` | Polymerisation temperature | °C |
| `p` | Ethylene pressure | psi or bar |
| `c` | Initial 1-hexene concentration | mM |
| `C2_mol_L` | Dissolved ethylene concentration | mol L⁻¹ |
| `cat_mg` | Catalyst mass | mg |
| `Ti_wt_percent` | Titanium content of catalyst | wt% |
| `cf_mg_psi` | HTE gravimetric correction factor | mg psi⁻¹ |
| `cf_g_g` | Mesoscale gravimetric correction factor | g g⁻¹ |

The correction factor `cf_mg_psi` is required for HTE pressure-rate data, whereas `cf_g_g` is required for mesoscale mass-rate data. The column name `cf` is also accepted for the latter.

### 2.3. Kinetic models

The script supports three kinetic models:

- First-order deactivation.
- Sequential first-order activation and deactivation.
- First-order activation and deactivation with a preactivated catalyst fraction.

The preactivated model allows a fraction of the catalyst to be active at the beginning of the fitting window, while the remaining fraction undergoes sequential activation and deactivation.

The mathematical formulation and interpretation of the fitted kinetic parameters are described in the ESI.

### 2.4. Running the kinetic analysis

The available command-line options can be displayed using:

```bash
python kinetic_modelling/kinetic_modelling.py --help
```

The input directory and metadata file are supplied as command-line arguments. Separate analyses should be performed for the HTE and mesoscale datasets because their uptake-rate units and gravimetric correction factors differ.

Example command for HTE pressure-rate data:

```bash
python kinetic_modelling/kinetic_modelling.py kinetic_modelling/HTE/data --metadata kinetic_modelling/HTE/metadata.csv --output-dir kinetic_modelling/HTE/results --pressure-unit psi --signal-unit psi_min --time-unit s --blank-model smooth --polymer-model preactivated
```

Example command for mesoscale mass-flow data:

```bash
python kinetic_modelling/kinetic_modelling.py kinetic_modelling/mesoscale/data --metadata kinetic_modelling/mesoscale/metadata.csv --output-dir kinetic_modelling/mesoscale/results --pressure-unit bar --signal-unit mg_s --time-unit s --blank-model smooth --polymer-model preactivated
```

The time units, smoothing parameters, valve-opening detection settings and fitting window should match those used for the reported kinetic analysis.

### 2.5. Kinetic modelling outputs

The kinetic modelling script generates:

| File or directory | Contents |
|---|---|
| `kinetic_parameters.csv` | Fitted kinetic parameters and fit statistics |
| `fitted_curves/` | Experimental, blank-corrected and fitted uptake profiles |
| `plots/` | Graphical representations of the experimental data and kinetic fits |

The fitted parameters should be interpreted in the context of the model assumptions. The uptake profiles may reflect both intrinsic catalyst kinetics and extrinsic reactor-dependent phenomena, including heat and mass transfer, mixing and catalyst fragmentation.

## 3. Reproducibility and interpretation

The supplied datasets and computational results are intended to facilitate reproduction and further analysis of the reported findings.

Random seeds, cross-validation settings, hyperparameter search spaces and other analysis parameters are specified in the Python scripts. Minor numerical differences may arise between software versions, hardware architectures and parallel execution environments.

The machine learning models describe the investigated catalyst system and experimental regimes. The categorical scale descriptor encompasses reactor configuration and operating protocol as well as reactor size.

## 4. Citation

If using the data or code provided in this repository, please cite the associated publication:

C. G. Collins Rice, G. More O’Ferrall, J. Amegatse, F. Zaccaria, L. Rongo and D. O’Hare, *Scale-up in silico: a machine learning approach to bridging high-throughput and mesoscale olefin copolymerisation*, Digital Discovery.

Article DOI: [article DOI]

Archived repository DOI: [Zenodo version-specific DOI]

All repository versions: [Zenodo concept DOI]

## 5. Licence

The conditions governing reuse and redistribution of the code and experimental data are specified in the accompanying licence information.

The Python analysis scripts in this repository are licensed under the MIT License.

The experimental datasets, computational outputs, figures and accompanying documentation are licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence, except where otherwise indicated.

Users of these materials are requested to cite the associated research article and Zenodo repository record.

## 6. Contact

Correspondence concerning the publication and associated experimental data should be addressed to:

Prof. Dermot O’Hare  
Chemistry Research Laboratory  
University of Oxford  
dermot.ohare@chem.ox.ac.uk
