# Understanding Affective Responses to Indoor Environments Using Machine Learning

This repository contains the code and materials for the article **"Environmental psychology with a touch of AI: understanding affective responses to indoor environments using machine learning"**.

- **Article:** Deniz, F. C., Chamilothori, K., Zhang, L., & de Kort, Y. A. W. (2026). Environmental psychology with a touch of AI: understanding affective responses to indoor environments using machine learning. PsyArXiv. https://doi.org/10.31234/vaaxb
- **Contact:** f.c.deniz@tue.nl (corresponding author)

## Getting started

Before running any code:

1. Download the IDEAS dataset from OSF: https://osf.io/g9ze5
2. Unzip it into a folder named `Images` at the root of this repository.

## Repository structure

```
.
├── Images/                         # IDEAS dataset (download separately, see above)
├── Python Code/
│   ├── LR_and_RF.ipynb
│   ├── DFNN.ipynb
│   ├── DCNN.ipynb
│   ├── Models/
│   ├── Results/
│   │   └── SHAP/
│   └── Utils/
│       ├── data_loaders.py
│       ├── neural_network_utils.py
│       ├── random_search_utils.py
│       ├── shap_utils.py
│       └── utils.py
└── Statistical Analysis Code/
    ├── statistical_analysis.Rmd
    └── utils.R
```

### Python Code

Each notebook trains and evaluates one or more of the models from the study:

| Notebook | Models |
|---|---|
| `LR_and_RF.ipynb` | LR and RF, plus all SHAP analyses |
| `DFNN.ipynb` | DFNN |
| `DCNN.ipynb` | DCNN and C-DCNN |

The folder also contains:

- `Models/`: the trained DFNN, DCNN and C-DCNN models for every cross-validation split and every dependent variable.
- `Results/`: model performance for each dependent variable, and the hyperparameter search results for each model.
- `Results/SHAP/`: the SHAP values reported in the article, for each dependent variable and model.

### Python Code/Utils

Helper modules used by the notebooks:

- `data_loaders.py`: loads the dataset used in the study.
- `neural_network_utils.py`: trains the DFNN, DCNN and C-DCNN models.
- `random_search_utils.py`: runs the random hyperparameter search.
- `shap_utils.py`: calculates and plots SHAP values.
- `utils.py`: general helper functions.

### Statistical Analysis Code

- `statistical_analysis.Rmd`: all statistical analyses reported in the paper. Running or knitting this file reproduces those analyses and generates every table and figure in the paper.
- `utils.R`: helper functions used by `statistical_analysis.Rmd`.

## Citation

If you use this code, please cite both the article and the IDEAS dataset:

- **Article:** Deniz, F. C., Chamilothori, K., Zhang, L., & de Kort, Y. A. W. (2026). Environmental psychology with a touch of AI: understanding affective responses to indoor environments using machine learning. PsyArXiv. https://doi.org/10.31234/vaaxb
- **IDEAS dataset:** Deniz, F., de Kort, Y., Zhang, L., & Chamilothori, K. Image Database for Everyday Affective Spaces (IDEAS): an open-access database of high-quality and standardized affective images of indoor environments.
