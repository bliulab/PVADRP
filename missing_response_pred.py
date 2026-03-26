from collections import defaultdict
from types import SimpleNamespace

import pandas as pd
import torch
from tqdm import tqdm

from data_process.dataLoader import loadNaNData
from model_molformer import MolFormerCDR
from utils import *
args = {
    "seed":42,
    "train_batch_size": 512,
    "test_batch_size": 512,
    "finetune_layers": 1
}
device = "cuda:3"
args_obj = SimpleNamespace(**args)


NAN_CONFIG = {
    "Gene_expression_ori_file": False,
    "Gene_expression_filter_file": True,
    "Methylation_ori_file": False,
    "Methylation_filter_file": True,
    "Gene_mutation_ori_file": False,
    "Gene_mutation_filter_file": True,
    "MiRNA_file": True,
    "Copy_number_file": False,
    "GDSC1": False,
    "GDSC2": False,
    "NAN_GDSC2": True
}

def predict_nan_response(loader, model, device):
    model.eval()

    all_pedicts = []  # 存储每一个 (drug, cell, ic50)

    # 每个药物的结果
    drug_results = defaultdict(lambda: {
        "ic50_pred": [],
    })

    for i, batch in tqdm(enumerate(loader), total=len(loader), desc="Test_Loader", leave=False, mininterval=60):
        with torch.no_grad():
            smiles = batch["smiles"]
            morgan = batch["morgan"].to(device)
            rdkit = batch["rdkit"].to(device)
            gexpr = batch["gexpr"].to(device)  # tensor [B, gexpr_dim]
            methylation = batch["methylation"].to(device)  # tensor [B, methyl_dim]
            mutation = batch["mutation"].to(device)  # tensor [B, methyl_dim]
            miRNA = batch["miRNA"].to(device)
            copynumber = batch["copynumber"].to(device)
            cellId_list = batch["cell_id"]
            drugId_list = batch["drug_id"]
            outputs = model({
                "smiles": smiles,
                "morgan": morgan,
                "rdkit": rdkit,
                "gexpr": gexpr,
                "methylation": methylation,
                "mutation": mutation,
                "miRNA": miRNA,
                "copynumber": copynumber
            })
            preds = outputs.detach().cpu().numpy().flatten()

            for d_id, c_id, p in zip(drugId_list, cellId_list, preds):
                # 存入所有组合记录
                all_pedicts.append({
                    "drugId": d_id,
                    "cellId": c_id,
                    "ic50": p
                })

            # 存入按药物分类的预测值
            drug_results[d_id]["ic50_pred"].append(p)

    # 1、所有 drug-cell 对的预测值
    df_all = pd.DataFrame(all_pedicts)
    df_all_sorted = df_all.sort_values(by="ic50", ascending=True)  # 药效强（低ic50）排前面

    # 2、用名字替代 id
    drugid2drugname = drugid_to_drugname()
    cellid2cellname = cellid_to_cellname()
    df_all_sorted["drugName"] = df_all_sorted["drugId"].map(drugid2drugname)
    df_all_sorted["cellName"] = df_all_sorted["cellId"].map(cellid2cellname)
    df_all_sorted.to_csv(
        f"./predict/predictions.csv",
        index=False,
        columns=["drugId", "cellId", "drugName", "cellName", "ic50"]
    )

def predict_nan_and_write():
    state_dict_path = "/home/liushujia/BertCDR/seeds/2aug_gate_2fp_selfAtt/model_20.pth"
    state_dict = torch.load(state_dict_path, map_location=device)
    model = MolFormerCDR(args_obj, do_down_stream=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    loader = loadNaNData(args_obj, NAN_CONFIG)
    predict_nan_response(loader, model, device)

df = pd.read_csv("/home/liushujia/BertCDR/predict/predictions.csv")
cellid2organ = cellid_to_organ()
df["Oragn"] = df["cellId"].map(cellid2organ)
df.to_csv(
    f"./predict/predictions.csv",
    index=False,
    columns=["drugId", "cellId", "drugName", "cellName", "Oragn", "ic50"]
)
