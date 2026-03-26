import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from sklearn import preprocessing
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
import seaborn as sns
import matplotlib.cm as cm
from data_process.loadData00 import loadDataFromFiles
from model_molformer import OmicsEncoderLight, MolFormerCDR

args = {
    "seed":42,
    "train_batch_size": 512,
    "test_batch_size": 512,
    "finetune_layers": 1
}
args_obj = SimpleNamespace(**args)

def get_cellid_type_dict(csv_path, selected_types=None):
    # 读入 CSV
    df = pd.read_csv(csv_path)
    df = df[["ModelID", "Lineage"]]
    df["OncotreeCode"] = df["Lineage"].fillna("Other")
    if selected_types is not None:
        df = df[df["Lineage"].isin(selected_types)]
        print(f"筛选后剩余 {len(df)} 个 cell line，TCGA types: {selected_types}")

    cellid2type = dict(zip(df["ModelID"], df["Lineage"]))

    return cellid2type


class MyDataset(Dataset):
    def __init__(self, gexpr_feature, methylation_feature, mutation_feature, miRNA):
        super().__init__()
        # 归一化处理
        self.gexpr_feature = self._scale_dataframe(gexpr_feature)
        self.methylation_feature = self._scale_dataframe(methylation_feature)
        self.mutation_feature = self._scale_dataframe(mutation_feature)
        self.miRNA = self._scale_dataframe(miRNA)
        with open('/data0/liushujia/omics_new/512dim_copynumber_dict.pkl', 'rb') as f:
            self.copynumber = pickle.load(f)

        # 确保所有 omics 的 cell_line 索引一致
        self.cell_lines = list(self.gexpr_feature.index)

        self.cellid2type = get_cellid_type_dict("/data0/liushujia/omics_new/OmicsProfiles.csv")
        self.cellid2type = {cid: t for cid, t in self.cellid2type.items() if cid in self.cell_lines}

        all_types = sorted(set(self.cellid2type.values()))  # 去重+排序
        print(all_types)
        self.type2id = {t: i for i, t in enumerate(all_types)}


    def _scale_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        scaler = preprocessing.MinMaxScaler(feature_range=(0, 1), copy=False)
        scaled_array = scaler.fit_transform(df.values)
        return pd.DataFrame(scaled_array, index=df.index, columns=df.columns)

    def __len__(self):
        return len(self.cell_lines)

    def __getitem__(self, idx):
        cell_line = self.cell_lines[idx]
        label_str = self.cellid2type[cell_line]  # e.g. "COAD"
        label = self.type2id[label_str]  # 转成 int

        return {
            "cell_id": cell_line,
            "gexpr": torch.tensor(self.gexpr_feature.loc[cell_line].values, dtype=torch.float),
            "methylation": torch.tensor(self.methylation_feature.loc[cell_line].values, dtype=torch.float),
            "mutation": torch.tensor(self.mutation_feature.loc[cell_line].values, dtype=torch.float),
            "miRNA": torch.tensor(self.miRNA.loc[cell_line].values, dtype=torch.float),
            "copynumber": torch.tensor(self.copynumber[cell_line], dtype=torch.float),
            "label": torch.tensor(label, dtype=torch.long),  # 多分类标签
        }

def loadData(config):
    print("start loading data from ./data ...")
    data = loadDataFromFiles(config)
    gexpr,methylation,mutation,miRNA= \
        data["Gene_expression_filter"], \
        data["Methylation_filter"], \
        data["Gene_mutation_filter"], \
        data["MiRNA"]
    aqed_dataset = MyDataset(gexpr, methylation, mutation, miRNA)
    train_dataset, test_dataset = train_test_split(aqed_dataset, test_size=0.1, random_state=42)

    # get loader
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, test_loader, len(aqed_dataset.type2id)

def loadAllData(config):
    print("start loading data from ./data ...")
    data = loadDataFromFiles(config)
    gexpr,methylation,mutation,miRNA= \
        data["Gene_expression_filter"], \
        data["Methylation_filter"], \
        data["Gene_mutation_filter"], \
        data["MiRNA"]
    dataset = MyDataset(gexpr, methylation, mutation, miRNA)

    loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=0, pin_memory=True)
    return loader, len(dataset.type2id)


# 分类器：接收 OmicsEncoderNerd 的三个 embedding，拼接后分类
class OmicsClassifier(nn.Module):
    def __init__(self, num_classes, embed_dim=384):
        super().__init__()
        self.encoder = OmicsEncoderLight()
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, gexpr, methy, mut, miRNA, copynumber):
        fused = self.encoder(gexpr, methy, mut, miRNA, copynumber)
        out = self.fc(fused)
        return out


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    preds, labels = [], []

    for batch in loader:
        gexpr = batch["gexpr"].to(device)
        methylation = batch["methylation"].to(device)
        mutation = batch["mutation"].to(device)
        miRNA = batch["miRNA"].to(device)
        copynumber = batch["copynumber"].to(device)
        label = batch["label"].to(device)

        # 1. Gaussian noise
        noise_std = 0.01
        gexpr_aug = gexpr + torch.randn_like(gexpr) * noise_std
        copynumber_aug = copynumber + torch.randn_like(copynumber) * noise_std
        miRNA_aug = miRNA + torch.randn_like(miRNA) * noise_std

        # 2. Feature dropout (随机置零部分特征)
        drop_prob = 0.1
        gexpr_mask = torch.bernoulli(torch.ones_like(gexpr_aug) * (1 - drop_prob)).to(device)
        copynumber_mask = torch.bernoulli(torch.ones_like(copynumber_aug) * (1 - drop_prob)).to(device)
        miRNA_mask = torch.bernoulli(torch.ones_like(miRNA_aug) * (1 - drop_prob)).to(device)

        gexpr_aug = gexpr_aug * gexpr_mask
        copynumber_aug = copynumber_aug * copynumber_mask
        miRNA_aug = miRNA_aug * miRNA_mask

        optimizer.zero_grad()
        # gexpr, methy, mut, miRNA, copynumber
        output = model(gexpr_aug, methylation, mutation, miRNA_aug, copynumber_aug)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds.extend(output.argmax(dim=1).cpu().tolist())
        labels.extend(label.cpu().tolist())

    acc = accuracy_score(labels, preds)
    return total_loss / len(loader), acc


def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    preds, labels = [], []

    with torch.no_grad():
        for batch in loader:
            gexpr = batch["gexpr"].to(device)
            methylation = batch["methylation"].to(device)
            mutation = batch["mutation"].to(device)
            miRNA = batch["miRNA"].to(device)
            copynumber = batch["copynumber"].to(device)
            label = batch["label"].to(device)

            output = model(gexpr, methylation, mutation, miRNA, copynumber)
            loss = criterion(output, label)

            total_loss += loss.item()
            preds.extend(output.argmax(dim=1).cpu().tolist())
            labels.extend(label.cpu().tolist())

    acc = accuracy_score(labels, preds)
    return total_loss / len(loader), acc


def main(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, num_classes = loadData(config)
    print("classes: ", num_classes)

    model = OmicsClassifier(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    best_acc = 0
    for epoch in range(1, 200):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_one_epoch(model, test_loader, criterion, device)

        print(f"Epoch {epoch:02d}: "
              f"Train Loss {train_loss:.4f}, Train Acc {train_acc:.4f} | "
              f"Val Loss {val_loss:.4f}, Val Acc {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.encoder.state_dict(), "./transfer_pretrain.pth")

    print(f"Best Val Acc: {best_acc:.4f}")


def test_raw_omics_with_selected_types(config, selected_types=None):
    """
    不经过 OmicsEncoder，仅用原始多组学特征拼接后进行 t-SNE 可视化
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader, num_classes = loadAllData(config)
    print("classes:", num_classes)

    # 加载 cell line -> type 映射
    cellid2type = get_cellid_type_dict("/data0/liushujia/omics_new/OmicsProfiles.csv", selected_types)

    all_features = []
    all_labels = []
    all_cell_types = []

    with torch.no_grad():
        for batch in test_loader:
            gexpr = batch["gexpr"].to(device)
            methylation = batch["methylation"].to(device)
            mutation = batch["mutation"].to(device)
            miRNA = batch["miRNA"].to(device)
            copynumber = batch["copynumber"].to(device)
            label = batch["label"].to(device)
            cell_ids = batch["cell_id"]

            # === 拼接原始多组学特征
            combined = torch.cat(
                [gexpr, methylation, mutation, miRNA, copynumber],
                dim=1
            ).cpu().numpy()
            labels_np = label.cpu().numpy()

            # === ✅ 筛选存在于 cellid2type 的样本
            valid_indices = [i for i, cid in enumerate(cell_ids) if cid in cellid2type]

            if not valid_indices:
                continue  # 该 batch 都不在映射中，直接跳过

            combined = combined[valid_indices]
            labels_np = labels_np[valid_indices]
            valid_cell_types = [cellid2type[cell_ids[i]] for i in valid_indices]

            all_features.append(combined)
            all_labels.extend(labels_np)
            all_cell_types.extend(valid_cell_types)

    # 拼接所有 batch
    all_features = np.concatenate(all_features, axis=0)

    # t-SNE 降维
    print("Running t-SNE on raw omics features...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=20, n_iter=1000)
    tsne_emb = tsne.fit_transform(all_features)

    # 可视化
    plt.figure(figsize=(8, 6))
    unique_types = sorted(list(set(all_cell_types)))

    # 使用区分度更高的调色板
    colors = cm.get_cmap('tab20', len(unique_types))
    color_map = {t: colors(i) for i, t in enumerate(unique_types)}

    for t in unique_types:
        idx = [i for i, ct in enumerate(all_cell_types) if ct == t]
        plt.scatter(tsne_emb[idx, 0], tsne_emb[idx, 1], s=20, color=color_map[t], label=t, alpha=1.0)

    plt.legend(markerscale=2, fontsize=16, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.title("t-SNE visualization of raw omics features", fontsize=16)
    plt.xlabel("t-SNE 1", fontsize=16)
    plt.ylabel("t-SNE 2", fontsize=16)
    plt.tight_layout()
    plt.savefig("./pic/raw_omics_tsne.png", dpi=300)
    plt.show()


def test_raw_omics(config):
    """
    不经过 OmicsEncoder，仅用原始多组学特征拼接后进行 t-SNE 可视化
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader, num_classes = loadAllData(config)
    print("classes:", num_classes)

    # 加载 cell line -> type 映射
    cellid2type = get_cellid_type_dict("/data0/liushujia/omics_new/OmicsProfiles.csv")

    all_features = []
    all_labels = []
    all_cell_types = []

    with torch.no_grad():
        for batch in test_loader:
            gexpr = batch["gexpr"].to(device)
            methylation = batch["methylation"].to(device)
            mutation = batch["mutation"].to(device)
            miRNA = batch["miRNA"].to(device)
            copynumber = batch["copynumber"].to(device)
            label = batch["label"].to(device)
            cell_ids = batch["cell_id"]

            # 直接拼接原始多组学特征
            combined = torch.cat(
                [gexpr, methylation, mutation, miRNA, copynumber],
                dim=1
            )

            all_features.append(combined.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            all_cell_types.extend([cellid2type[cid] for cid in cell_ids])

    # 拼接所有 batch
    all_features = np.concatenate(all_features, axis=0)

    # t-SNE 降维
    print("Running t-SNE on raw omics features...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=5, n_iter=1000)
    tsne_emb = tsne.fit_transform(all_features)

    # 可视化
    plt.figure(figsize=(10, 8))
    unique_types = sorted(list(set(all_cell_types)))

    # 使用区分度更高的调色板
    colors = cm.get_cmap('tab20', len(unique_types))
    color_map = {t: colors(i) for i, t in enumerate(unique_types)}

    for t in unique_types:
        idx = [i for i, ct in enumerate(all_cell_types) if ct == t]
        plt.scatter(tsne_emb[idx, 0], tsne_emb[idx, 1], s=20, color=color_map[t], label=t, alpha=1.0)

    plt.legend(markerscale=2, fontsize=12, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.title("t-SNE visualization of raw omics features", fontsize=18)
    plt.xlabel("t-SNE 1", fontsize=18)
    plt.ylabel("t-SNE 2", fontsize=18)
    plt.tight_layout()
    plt.savefig("./pic/raw_omics_tsne.png", dpi=300)
    plt.show()

def test_with_selected_types(config, selected_types=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader, num_classes = loadAllData(config)
    print("classes: ", num_classes)

    # 加载训练好的MolFormerCDR模型权重
    state_dict = torch.load("/home/liushujia/BertCDR/seeds/2aug_gate_2fp_g2/model_20.pth", map_location=device)
    omics_encoder_state_dict = {k.replace("OmicsEncoder.", ""): v
                                for k, v in state_dict.items() if k.startswith("OmicsEncoder")}
    # 初始化OmicsEncoder
    model = OmicsEncoderLight().to(device)
    model.load_state_dict(omics_encoder_state_dict)  # 加载OmicsEncoder权重
    model.eval()

    # 加载cell line -> type映射表
    cellid2type = get_cellid_type_dict("/data0/liushujia/omics_new/OmicsProfiles.csv", selected_types)

    all_embeddings = []
    all_labels = []
    all_cell_types = []

    with torch.no_grad():
        for batch in test_loader:
            gexpr = batch["gexpr"].to(device)
            methylation = batch["methylation"].to(device)
            mutation = batch["mutation"].to(device)
            miRNA = batch["miRNA"].to(device)
            copynumber = batch["copynumber"].to(device)
            label = batch["label"].to(device)
            cell_ids = batch["cell_id"]  # 需要在loadAllData里保证能返回cell_id

            omics_emb = model(gexpr, methylation, mutation, miRNA, copynumber).cpu().numpy()
            labels_np = label.cpu().numpy()

            # === ✅ 过滤掉 cellid2type 里不存在的 cell line
            valid_indices = [i for i, cid in enumerate(cell_ids) if cid in cellid2type]

            if not valid_indices:
                continue  # 如果本 batch 都被过滤掉，跳过

            omics_emb = omics_emb[valid_indices]
            labels_np = labels_np[valid_indices]
            valid_cell_types = [cellid2type[cell_ids[i]] for i in valid_indices]

            all_embeddings.append(omics_emb)
            all_labels.extend(labels_np)
            all_cell_types.extend(valid_cell_types)

    # 拼接所有batch
    all_embeddings = np.concatenate(all_embeddings, axis=0)

    # t-SNE降维
    print("Running t-SNE on embeddings...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=5, n_iter=1000)
    tsne_emb = tsne.fit_transform(all_embeddings)

    # 可视化
    plt.figure(figsize=(8, 6))
    unique_types = sorted(list(set(all_cell_types)))
    palette = sns.color_palette("husl", len(unique_types))
    # color_map = {t: palette[i] for i, t in enumerate(unique_types)}
    colors = cm.get_cmap('tab20', len(unique_types))
    color_map = {t: colors(i) for i, t in enumerate(unique_types)}

    for t in unique_types:
        idx = [i for i, ct in enumerate(all_cell_types) if ct == t]
        plt.scatter(tsne_emb[idx, 0], tsne_emb[idx, 1], s=20, color=color_map[t], label=t, alpha=1.0)

    plt.legend(markerscale=2, fontsize=16, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.title("t-SNE visualization of OmicsEncoder representations", fontsize=16)
    plt.xlabel("t-SNE 1", fontsize=16)
    plt.ylabel("t-SNE 2", fontsize=16)
    plt.tight_layout()
    plt.savefig("./pic/trained_omics_tsne10.png", dpi=300)
    plt.show()


def test(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader, num_classes = loadAllData(config)
    print("classes: ", num_classes)

    # 加载训练好的MolFormerCDR模型权重
    state_dict = torch.load("/home/liushujia/BertCDR/seeds/2aug_gate_2fp_g2/model_20.pth", map_location=device)
    omics_encoder_state_dict = {k.replace("OmicsEncoder.", ""): v
                      for k, v in state_dict.items() if k.startswith("OmicsEncoder")}
    # 初始化OmicsEncoder
    model = OmicsEncoderLight().to(device)
    model.load_state_dict(omics_encoder_state_dict)  # 加载OmicsEncoder权重
    model.eval()

    # 加载cell line -> type映射表
    cellid2type = get_cellid_type_dict("/data0/liushujia/omics_new/OmicsProfiles.csv")

    all_embeddings = []
    all_labels = []
    all_cell_types = []

    with torch.no_grad():
        for batch in test_loader:
            gexpr = batch["gexpr"].to(device)
            methylation = batch["methylation"].to(device)
            mutation = batch["mutation"].to(device)
            miRNA = batch["miRNA"].to(device)
            copynumber = batch["copynumber"].to(device)
            label = batch["label"].to(device)
            cell_ids = batch["cell_id"]  # 需要在loadAllData里保证能返回cell_id

            # 得到OmicsEncoder输出
            omics_emb = model(gexpr, methylation, mutation, miRNA, copynumber)
            all_embeddings.append(omics_emb.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            all_cell_types.extend([cellid2type[cid] for cid in cell_ids])

    # 拼接所有batch
    all_embeddings = np.concatenate(all_embeddings, axis=0)

    # t-SNE降维
    print("Running t-SNE on embeddings...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=5, n_iter=1000)
    tsne_emb = tsne.fit_transform(all_embeddings)

    # 可视化
    plt.figure(figsize=(8, 6))
    unique_types = sorted(list(set(all_cell_types)))
    palette = sns.color_palette("husl", len(unique_types))
    #color_map = {t: palette[i] for i, t in enumerate(unique_types)}
    colors = cm.get_cmap('tab20', len(unique_types))
    color_map = {t: colors(i) for i, t in enumerate(unique_types)}

    for t in unique_types:
        idx = [i for i, ct in enumerate(all_cell_types) if ct == t]
        plt.scatter(tsne_emb[idx, 0], tsne_emb[idx, 1], s=20, color=color_map[t], label=t, alpha=1.0)

    plt.legend(markerscale=2, fontsize=12, bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.title("t-SNE visualization of OmicsEncoder representations", fontsize=18)
    plt.xlabel("t-SNE 1", fontsize=18)
    plt.ylabel("t-SNE 2", fontsize=18)
    plt.tight_layout()
    plt.savefig("./pic/trained_omics_tsne10.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    config = {
        "Gene_expression_ori_file": False,
        "Gene_expression_filter_file": True,
        "Methylation_ori_file": False,
        "Methylation_filter_file": True,
        "Gene_mutation_ori_file": False,
        "Gene_mutation_filter_file": True,
        "MiRNA_file": True,
        "Copy_number_file": False,
        "GDSC1": False,
        "GDSC2": False
    }
    #main(config)
    #test(config)
    #test_raw_omics(config)

    # for i in range(5):
    #     test_raw_omics_with_selected_types(config, ["Skin", "Lymphoid", "Liver", "Bowel", "Myeloid", "Breast", "Kidney"])
    #     test_with_selected_types(config, ["Skin", "Lymphoid", "Liver", "Bowel", "Myeloid", "Breast", "Kidney"])