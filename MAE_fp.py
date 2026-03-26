import torch
import torch.nn as nn
import torch.utils.data as Data
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
import numpy as np
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pickle

# ------------------------
# 参数
# ------------------------
FINGERPRINT_BITS = 512
MASK_RATE = 0.5
BATCH_SIZE = 1024
LR = 1e-4
EPOCHS = 200
DEVICE = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
SMILES_FILE = "/data0/liushujia/pretrain/pubchem-1m.txt"


# ------------------------
# 1. 读取 SMILES 并生成 Morgan Fingerprint
# ------------------------
def is_druglike(mol):
    if mol is None:
        return False
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    return (mw <= 500) and (logp <= 5) and (hbd <= 5) and (hba <= 10)

def smiles_to_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not is_druglike(mol):
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=FINGERPRINT_BITS)
    arr = np.zeros((FINGERPRINT_BITS,), dtype=np.float32)
    AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def load_fingerprints(file_path):
    fps = []
    with open(file_path, 'r') as f:
        for line in f:
            smiles = line.strip()
            arr = smiles_to_fp(smiles)
            if arr is not None:
                fps.append(arr)
    fps = np.array(fps)
    print(f"Loaded {fps.shape[0]} valid fingerprints.")
    return fps

# ------------------------
# 2. 数据集
# ------------------------
class FingerprintDataset(Data.Dataset):
    def __init__(self, fps):
        self.fps = torch.FloatTensor(fps)

    def __len__(self):
        return len(self.fps)

    def __getitem__(self, idx):
        return self.fps[idx]

# ------------------------
# 3. MAE AutoEncoder
# ------------------------
class FingerprintMAE(nn.Module):
    def __init__(self, input_dim=FINGERPRINT_BITS, latent_dim=128):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512)
        )

    def forward(self, x_masked):
        z = self.encoder(x_masked)
        x_recon = self.decoder(z)
        return z, x_recon

# ------------------------
# 4. 数据 mask 函数
# ------------------------
def mask_input(x, mask_rate=MASK_RATE):
    mask = (torch.rand_like(x) < mask_rate).float()
    x_masked = x * (1 - mask)
    return x_masked, mask

# ------------------------
# 5. 训练函数（BCE 版本）
# ------------------------
def train_mae(fps, device=DEVICE, patience=25):
    # 划分训练/测试集 8:2
    train_fps, test_fps = train_test_split(fps, test_size=0.2, random_state=42)
    train_dataset = FingerprintDataset(train_fps)
    test_dataset = FingerprintDataset(test_fps)
    train_loader = Data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = Data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = FingerprintMAE().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_func = nn.BCEWithLogitsLoss()

    best_loss = float('inf')
    no_improve = 0  # 早停计数器

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            batch = batch.to(device)
            batch_masked, mask = mask_input(batch, MASK_RATE)
            _, recon = model(batch_masked)
            loss = loss_func(recon, batch)  # BCE 不需要 mask

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch.size(0)

        avg_train_loss = train_loss / len(train_dataset)

        all_true, all_pred = [], []
        # 测试集
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                _, recon = model(batch)
                loss = loss_func(recon, batch)
                test_loss += loss.item() * batch.size(0)

                # 保存完整预测和真实值
                all_true.append(batch.detach().cpu().numpy())
                # Sigmoid 后再存预测值
                all_pred.append(torch.sigmoid(recon).detach().cpu().numpy())

        avg_test_loss = test_loss / len(test_dataset)

        # 计算 PCC（全 bit）
        all_true_np = np.concatenate(all_true, axis=0).ravel()
        all_pred_np = np.concatenate(all_pred, axis=0).ravel()
        pcc = 0.0
        if len(np.unique(all_true_np)) > 1:  # 防止全是常数
            pcc, _ = pearsonr(all_true_np, all_pred_np)

        print(f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | "
              f"Test Loss: {avg_test_loss:.4f} | PCC (all bits): {pcc:.4f}")

        # 早停判断 & 保存最优 encoder
        if avg_test_loss < best_loss:
            best_loss = avg_test_loss
            no_improve = 0
            torch.save(model.encoder.state_dict(), f"/data0/liushujia/pretrain/morgan_mae_{MASK_RATE}_bce.pth")
            print(f"Saved best encoder at epoch {epoch}, mask test loss={best_loss:.4f}")
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{patience})")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}, best_loss={best_loss:.4f}")
            break

    return model

# ------------------------
# 6. 主程序
# ------------------------
if __name__ == "__main__":
    fps = load_fingerprints(SMILES_FILE)
    model = train_mae(fps)

