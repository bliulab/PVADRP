import pickle
import sys

import pandas as pd
import torch
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from torch import optim, nn
from torch.utils.data import Dataset
from data_process.loadData00 import loadDataFromFiles
from torch.utils.data import DataLoader
import torch.nn.functional as F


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
        # with open("/data0/liushujia/omics_new/v2_copynumber_mae_dict.pkl", 'rb') as f:
        # self.copynumber = pickle.load(f)

        # 确保所有 omics 的 cell_line 索引一致
        self.cell_lines = list(self.gexpr_feature.index)

    def _scale_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        scaler = preprocessing.MinMaxScaler(feature_range=(0, 1), copy=False)
        scaled_array = scaler.fit_transform(df.values)
        return pd.DataFrame(scaled_array, index=df.index, columns=df.columns)

    def __len__(self):
        return len(self.cell_lines)

    def __getitem__(self, idx):
        cell_line = self.cell_lines[idx]
        return {
            "cell_id": cell_line,
            "gexpr": torch.tensor(self.gexpr_feature.loc[cell_line].values, dtype=torch.float),
            "methylation": torch.tensor(self.methylation_feature.loc[cell_line].values, dtype=torch.float),
            "mutation": torch.tensor(self.mutation_feature.loc[cell_line].values, dtype=torch.float),
            "miRNA": torch.tensor(self.miRNA.loc[cell_line].values, dtype=torch.float),
            "copynumber": torch.tensor(self.copynumber[cell_line], dtype=torch.float),
        }

def loadData(config):
    print("start loading data from ./data ...")
    data = loadDataFromFiles(config)
    gexpr,methylation,mutation,miRNA= \
        data["Gene_expression_filter"], \
        data["Methylation_filter"], \
        data["Gene_mutation_filter"], \
        data["MiRNA"]
    dataset = MyDataset(gexpr, methylation, mutation, miRNA)

    # get loader
    train_loader = DataLoader(dataset, batch_size=256, shuffle=True, num_workers=0, pin_memory=True)


    return train_loader


class OmicsEncoderNerd(nn.Module):
    def __init__(self, gexpr_dim=739, methy_dim=627, mut_dim=1076,
                 copynuber_dim=512, rna_dim=735,
                 n_filters=4, hid_dim=512, output_dim=128):
        super().__init__()
        # miRNA
        self.miRNA_encoder1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=n_filters, kernel_size=8),
            nn.BatchNorm1d(n_filters),
            nn.ReLU(),
            nn.MaxPool1d(3),
            nn.Conv1d(in_channels=n_filters, out_channels=n_filters * 2, kernel_size=8),
            nn.BatchNorm1d(n_filters * 2),
            nn.ReLU(),
            nn.MaxPool1d(3),
            nn.Conv1d(in_channels=n_filters * 2, out_channels=n_filters * 4, kernel_size=8),
            nn.BatchNorm1d(n_filters * 4),
            nn.ReLU(),
            nn.MaxPool1d(3),
        )
        self.miRNA_encoder2 = nn.Sequential(
            nn.Linear(368, 512),
            nn.BatchNorm1d(512),
            nn.Linear(512, output_dim),
            nn.BatchNorm1d(output_dim)
        )

        # copynumber
        self.copynumber_encoder = nn.Sequential(
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
            nn.BatchNorm1d(output_dim)
        )

        # gene expression
        self.gexpr_encoder = nn.Sequential(
            nn.Linear(gexpr_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
            nn.BatchNorm1d(output_dim)
        )

    def forward(self, gexpr, copynumber, miRNA):
        miRNA = miRNA.unsqueeze(1)  # [B,1,L]
        miRNA_feat = self.miRNA_encoder1(miRNA)
        miRNA_feat = miRNA_feat.view(miRNA_feat.size(0), -1)
        miRNA_feat = self.miRNA_encoder2(miRNA_feat)

        gexpr_feat = self.gexpr_encoder(gexpr)
        copynumber_feat = self.copynumber_encoder(copynumber)

        return gexpr_feat, copynumber_feat, miRNA_feat


# -------------------------------
# 对比学习模块
# -------------------------------
class OmicsContrastiveModel(nn.Module):
    def __init__(self, encoder, temperature=0.1):
        super().__init__()
        self.encoder = encoder
        self.temperature = temperature

    def contrastive_loss(self, z1, z2):
        # z1, z2: [B, d]
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        logits = torch.mm(z1, z2.t()) / self.temperature   # [B, B]
        labels = torch.arange(z1.size(0)).long().to(z1.device)

        loss = F.cross_entropy(logits, labels)
        return loss

    def forward(self, gexpr, copynumber, miRNA):
        gexpr_feat, copynumber_feat, miRNA_feat = self.encoder(gexpr, copynumber, miRNA)

        # 任意选两个模态做对比学习
        loss1 = self.contrastive_loss(gexpr_feat, miRNA_feat)
        loss2 = self.contrastive_loss(gexpr_feat, copynumber_feat)
        loss3 = self.contrastive_loss(copynumber_feat, miRNA_feat)
        return (loss1 + loss2 + loss3) / 3


def train_contrastive(config, epochs=150, lr=5e-4, save_path="./omics_encoder_v2.pth"):
    # 设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据
    train_loader = loadData(config)

    # 初始化模型
    encoder = OmicsEncoderNerd().to(device)
    model = OmicsContrastiveModel(encoder).to(device)

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)


    for epoch in range(1, epochs + 1):
        # -------------------
        # Train
        # -------------------
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            gexpr = batch["gexpr"].to(device)
            copynumber = batch["copynumber"].to(device)
            miRNA = batch["miRNA"].to(device)

            # -----------------------------
            # 数据增强部分
            # -----------------------------
            # 1. Gaussian noise
            noise_std = 0.01
            gexpr_aug = gexpr + torch.randn_like(gexpr) * noise_std
            copynumber_aug = copynumber + torch.randn_like(copynumber) * noise_std
            miRNA_aug = miRNA + torch.randn_like(miRNA) * noise_std

            # 2. Feature dropout (随机置零部分特征)
            drop_prob = 0.10
            gexpr_mask = torch.bernoulli(torch.ones_like(gexpr_aug) * (1 - drop_prob)).to(device)
            copynumber_mask = torch.bernoulli(torch.ones_like(copynumber_aug) * (1 - drop_prob)).to(device)
            miRNA_mask = torch.bernoulli(torch.ones_like(miRNA_aug) * (1 - drop_prob)).to(device)

            gexpr_aug = gexpr_aug * gexpr_mask
            copynumber_aug = copynumber_aug * copynumber_mask
            miRNA_aug = miRNA_aug * miRNA_mask

            optimizer.zero_grad()
            loss = model(gexpr_aug, copynumber_aug, miRNA_aug)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        print(f"Epoch {epoch:03d}: train_loss={avg_train_loss:.4f}")

    torch.save(model.encoder.state_dict(), save_path)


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
    train_contrastive(config, epochs=150, lr=5e-4, save_path="./omics_encoder_v2.pth")



