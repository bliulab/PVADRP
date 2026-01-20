# LCLMA-CDR
We present LCLMA-CDR, xxx

## Model Structure

<p align="center">
  <img src="./pic/pic.png" alt="GramDRP Architecture" width="800"/>
</p>
<p align="center"><em>Figure 1: The overall architecture of LCLMA-CDR</em></p>


## 🔧 Dependencies
The following packages are required to run LCLMA-CDR:
```bash
# Python version
Python == 3.10

# PyTorch (CUDA 11.8)
pip install torch==2.1.0+cu118 

# Core libs
pip install transformers==4.46.3
pip install pandas==2.0.3
pip install numpy==1.24.4

# RDKit
conda install -c conda-forge rdkit

## Project structure
The structure of LCLMA-CDR
```bash
GramDRP
   |-----data_process
   |        |--------dataSet.py  # dataSet
   |        |--------dataLoader.py  # dataSet
   |        |--------loadData00.py  # data cleaning and data process
   |
   |-----pic
   |-----zoo
   |      |-------model.pth  # our trained state dict
   |
   |
   |-----model_molformer.py 
   |-----main.py  
   |-----main_helper.py 
   |-----parameter.py  # experiment settings
   |-----case_study.py  # experiment settings
```
## Data
our dataset and pre-trained Molformer is aviable at huggingface，

```bash
# data set
https://huggingface.co/datasets/shuuujia/LCLMA-CDR/tree/main

# Molformer
https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/tree/main
```

## Train model
```bash
# 1. make sure that Molformer has been downloaded

# 2. start train
python main.py
```

## Experiments
```bash
# genarate blind test data
cd data_process
python loadData00.py

# modify main.py
change here to do blind test experiments
# drugbld test
# args = parse_args()
# args.epochs = 150
# args.seed = 10
# task = "drugbld"
# drugbld_exp_init()
# folds = [1,2,3,4,5]
#
# for f in folds:
#     pcc, scc, rmse = main_fold(args, f, task)

# cellbld` test
# args = parse_args()
# task = "cellbld"
# args.epochs = 200
# exp_init(task)
# folds = [1, 2, 3, 4, 5]
#
# for f in folds:
#     pcc, scc, rmse = main_fold(args, f, task)
```

## Generate drug annotation and attention heatmap
```bash
# download model in zoo first
python case_study.py
```

## contact me
```bash
bliu@bliulab.net
shujialiu418@gmail.com
```