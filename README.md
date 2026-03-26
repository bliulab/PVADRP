# PVADRP
We present PVADRP, a novel framework for precision drug response prediction.

## Model Structure

<p align="center">
  <img src="./pic/pic.png" alt="PVADRP Architecture" width="800"/>
</p>
<p align="center"><em>Figure 1: The overall architecture of PVADRP</em></p>


## Installation

The PVADRP package is developed based on Python and supports GPU acceleration (recommended) and CPU execution.

### Step 1: Clone the Repository
```bash
git clone https://github.com/bliulab/PVADRP.git
cd PVADRP
```

### Step 2: Create a Conda Environment
We recommend creating a separate environment for running PVADRP:

```bash
# Create a conda environment named env_PVADRP with Python 3.10
conda create -n env_PVADRP python=3.10
# Activate the environment
conda activate env_PVADRP
```

### Step 3: Install Required Packages
```bash
# PyTorch (CUDA 11.8)
pip install torch==2.1.0+cu118

# Core libraries
pip install transformers
pip install pandas
pip install numpy

# RDKit
conda install -c conda-forge rdkit
```

## Data

Our dataset and pre-trained Molformer model are available at HuggingFace:

- Dataset: https://huggingface.co/datasets/shuuujia/LCLMA-CDR/tree/main
- Molformer: https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/tree/main

## Project Structure

```
PVADRP
├── data_process
│   ├── dataSet.py              # dataset definition
│   ├── dataLoader.py           # data loader
│   └── loadData00.py           # data cleaning and preprocessing
├── pic                         # figures and plots
├── zoo
│   └── model.pth               # trained model weights
├── model_molformer.py          # main model architecture
├── main.py                     # training script
├── main_helper.py              # training utilities
├── parameter.py                # experiment settings
└── case_study.py               # case study analysis
```

## Train Model

### Step 1: Download Pre-trained Molformer
Make sure the pre-trained Molformer model has been downloaded and placed in the appropriate directory.

### Step 2: Start Training
```bash
python main.py
```

## Experiments

### Generate Blind Test Data
```bash
cd data_process
python loadData00.py
```

### Run Blind Test Experiments

**Drug Blind Test**
Modify [main.py](file://c:\Users\liush\Desktop\PVADRP-main\main.py) to uncomment the drug blind test section:

```python
# drugbld test
args = parse_args()
args.epochs = 150
args.seed = 10
task = "drugbld"
drugbld_exp_init()
folds = [1,2,3,4,5]

for f in folds:
    pcc, scc, rmse = main_fold(args, f, task)
```

**Cell Blind Test**
Modify [main.py](file://c:\Users\liush\Desktop\PVADRP-main\main.py) to uncomment the cell blind test section:

```python
# cellbld test
args = parse_args()
task = "cellbld"
args.epochs = 200
exp_init(task)
folds = [1, 2, 3, 4, 5]

for f in folds:
    pcc, scc, rmse = main_fold(args, f, task)
```

## Generate Drug Annotation and Attention Heatmap

Download the trained model from the `zoo` directory first, then run:

```bash
python case_study.py
```

## Contact

For questions or support, please contact:

- Email: bliu@bliulab.net
- Email: shujialiu418@gmail.com
