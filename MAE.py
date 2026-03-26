import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn import preprocessing
import torch
import torch.utils.data as Data
from scipy.stats import pearsonr
import pickle

EPOCH = 500
BATCH_SIZE = 256
MASK_RATE = 0.3
LR = 1e-4

class ComboLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()

    def forward(self, pred, true):
        alpha = 0.5
        rmse = torch.sqrt(self.mse(pred, true))
        mae = self.mae(pred, true)
        return alpha * rmse + (1 - alpha) * mae

def loadCellLines(path):
    df = pd.read_csv(path)
    cell_lines = df.index.tolist()

    # Create dictionary with cell lines as keys
    cell_line_dict = {line: None for line in cell_lines}
    return cell_line_dict


def read_omics(filename):
    df = pd.read_csv(filename, index_col=0).fillna(0)
    cell_lines = df.index.tolist()
    cell_line_dict = {line: None for line in cell_lines}
    # Filter for cell lines we care about and convert to list of lists
    copynumber = df.loc[cell_line_dict.keys()].values.tolist()

    # Update dictionary with indices (0-based)
    cell_line_dict = {cell: idx for idx, cell in enumerate(cell_line_dict)}

    return copynumber, cell_line_dict


# class AutoEncoder(nn.Module):
#     def __init__(self):
#         super(AutoEncoder, self).__init__()
#
#         self.encoder = nn.Sequential(
#             nn.Linear(38590, 2048),
#             nn.BatchNorm1d(2048),
#             nn.ReLU(),
#             nn.Linear(2048, 1024),
#             nn.BatchNorm1d(1024),
#             nn.ReLU(),
#             nn.Linear(1024, 512),
#             nn.BatchNorm1d(512),
#         )
#         self.decoder = nn.Sequential(
#             nn.Linear(512, 2048),
#             nn.BatchNorm1d(2048),
#             nn.ReLU(),
#             nn.Linear(2048, 38590),
#             nn.Sigmoid(),  # compress to a range (0, 1)
#         )
#
#     def forward(self, x):
#         encoded = self.encoder(x)
#         decoded = self.decoder(encoded)
#         return encoded, decoded

class AutoEncoder(nn.Module):
    def __init__(self):
        super(AutoEncoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(739, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128)
        )
        self.decoder = nn.Sequential(
            nn.Linear(128, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 739),
            nn.Sigmoid(),  # compress to a range (0, 1)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

def shuffle_with_rate(X, shuffle_rate=0.1, noise_std = 0.005, seed=42):
    rng = np.random.RandomState(seed)
    X_aug = X.copy()
    n_samples, n_genes = X.shape

    rates = np.full(n_genes, shuffle_rate)

    for g in range(n_genes):
        r = float(rates[g])
        k = int(round(n_samples * r))
        if k <= 1:
            continue
        # 选取要打乱的索引（不重复）
        idx = rng.choice(n_samples, size=k, replace=False)
        # 在这些选中索引里随机打乱对应的值
        vals = X_aug[idx, g].copy()
        rng.shuffle(vals)
        X_aug[idx, g] = vals

    noise = rng.normal(loc=0.0, scale=noise_std, size=X_aug.shape)
    X_aug += noise
    return X_aug

def load_data(file_path):
    feature, cell_line_dict = read_omics(file_path)

    min_max_scaler = preprocessing.MinMaxScaler(feature_range=(0, 1), copy=False)
    feature = min_max_scaler.fit_transform(feature)
    shuffel_feature = shuffle_with_rate(feature)

    ori_data = torch.FloatTensor(feature)
    all_data = np.vstack([feature, shuffel_feature])
    all_data = torch.FloatTensor(all_data)

    train_size = int(all_data.shape[0] * 0.9)
    data_train = all_data[:train_size]
    data_test = all_data[train_size:]

    print("all_data shape:", all_data.shape)
    print("data_train shape:", data_train.shape)
    print("data_test shape:", data_test.shape)

    return data_train, data_test, ori_data, cell_line_dict


# save_mode=1 存结果； save_mode=2 存模型
def train(train_data, test_data, data_all, cell_line_dict, device, name, save_mode=1):
    patience = 25
    train_loader = Data.DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True)
    autoencoder = AutoEncoder().to(device)
    optimizer = torch.optim.AdamW(autoencoder.parameters(), lr=LR)
    loss_func = ComboLoss()
    #loss_func = nn.MSELoss()

    best_loss = float("inf")
    no_improve = 0  # 早停计数器

    for epoch in range(EPOCH):
        autoencoder.train()
        epoch_loss = 0.0

        for step, data in enumerate(train_loader):
            data = data.to(device)

            # ===== 随机 mask =====
            mask = (torch.rand_like(data) < MASK_RATE).float()
            data_masked = data * (1 - mask)  # 把被 mask 的部分置 0

            encoded, decoded = autoencoder(data_masked)

            # loss 只计算 mask 部分的误差
            loss = loss_func(decoded * mask, data * mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch} | avg train loss: {avg_train_loss:.4f}")

        # ===== eval (一个epoch结束后再做) =====
        autoencoder.eval()
        with torch.no_grad():
            test_data_dev = test_data.to(device)
            test_mask = (torch.rand_like(test_data_dev) < MASK_RATE).float()
            test_masked = test_data_dev * (1 - test_mask)

            test_en, test_de = autoencoder(test_masked)
            test_loss = loss_func(test_de * test_mask, test_data_dev * test_mask).item()
            pearson = pearsonr(test_de.view(-1).cpu().numpy(),
                               test_data_dev.view(-1).cpu().numpy())[0]

        print(f"Epoch {epoch} | test loss: {test_loss:.4f} | pearson: {pearson:.4f}")

        # ===== 早停判断 =====
        if test_loss < best_loss:
            best_loss = test_loss
            no_improve = 0

            if save_mode == 1:
                with torch.no_grad():
                    data_all_dev = data_all.to(device)
                    res, _ = autoencoder(data_all_dev)
                    res = res.cpu().numpy()

                save_dict = {k: res[idx] for k, idx in cell_line_dict.items()}
                with open(f'/data0/liushujia/omics_new/{name}_mae_dict.pkl', 'wb') as f:
                    pickle.dump(save_dict, f)
                print(f"Saved best dict to {name}_mae_dict.pkl")


            elif save_mode == 2:
                torch.save(autoencoder.state_dict(), f"/data0/liushujia/pretrain/{name}_encoder.pt")
                print("Saved encoder state_dict")

            print("best_loss:", best_loss)
        else:
            no_improve += 1
            print(f"No improvement ({no_improve}/{patience})")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}, best_loss={best_loss:.4f}")
            break


if __name__ == "__main__":
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    # train_data, test_data, all_data, cell_line_dict = load_data("/data0/liushujia/omics_new/dna_copynumber_38590dim.csv")
    # encoder_name = "v2_copynumber"
    # train(train_data, test_data, all_data, cell_line_dict, device, encoder_name, 1)

    train_data, test_data, all_data, cell_line_dict = load_data(
        "/data0/liushujia/omics_new/gene_expression_739dim.csv"
    )
    name = "v2_gexpr_0.3"
    train(train_data, test_data, all_data, cell_line_dict, device, name, 2)


# cell_line_dict = loadCellLines()
# copynumber, cell_line_dict = read_copynumber("/data0/liushujia/omics_new/dna_copynumber_less_38590dim.csv", cell_line_dict)
# with open('/data0/liushujia/omics_new/512dim_copynumber.pkl', 'rb') as f:
#     d = pickle.load(f)
# for k in cell_line_dict.keys():
#     cell_line_dict[k] = d[cell_line_dict[k]]
# with open('/data0/liushujia/omics_new/512dim_copynumber_dict.pkl', 'wb') as f:
#     pickle.dump(cell_line_dict, f)