from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn as nn
import pickle

class OmicsFeatureEncoder(nn.Module):
    def __init__(self, gexpr_dim=697, mut_dim=34673, methy_dim=808):
        super(OmicsFeatureEncoder, self).__init__()
        self.mulfc_gexpr1 = nn.Linear(gexpr_dim, 256)
        self.fc_gexpr2 = nn.Linear(256,128)

        self.mulfc_methy1 = nn.Linear(methy_dim, 256)
        self.fc_methy2 = nn.Linear(256,128)

        self.fc = nn.Linear(256,256)
        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.3)

    def forward(self, gexpr, methy):
        gexpr = self.relu(self.mulfc_gexpr1(gexpr))
        gexpr = self.dropout(gexpr)
        gexpr = self.relu(self.fc_gexpr2(gexpr))

        methy = self.relu(self.mulfc_methy1(methy))
        methy = self.dropout(methy)
        methy = self.relu(self.fc_methy2(methy))

        return self.relu(self.fc(torch.cat([gexpr,methy],dim=1)))

class BertCDR(nn.Module):
    def __init__(self):
        super().__init__()
        bert_dir = "/data0/liushujia/ChemBERTa/"
        self.Tokenizer = AutoTokenizer.from_pretrained(bert_dir)
        self.BertEncoder = AutoModel.from_pretrained(bert_dir)
        self.L1 = nn.Linear(768, 256)
        self.OmicsEncoder = OmicsFeatureEncoder()
        self.Predictor = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

        self.set_trainable_params()
        # 导入预训练模型
        encoder_dict = torch.load("/home/liushujia/Graphormer-master/pretrained_omics_encoder.pth")
        self.OmicsEncoder.load_state_dict(encoder_dict)

    def set_trainable_params(self):
        # 先冻结所有参数
        for param in self.BertEncoder.parameters():
            param.requires_grad = False

        # 解冻 Bert最后 3 层
        for layer in self.BertEncoder.encoder.layer[-3:]:
            for param in layer.parameters():
                param.requires_grad = True

        # 解冻我的模块 L1、OmicsEncoder、Predictor
        for param in self.L1.parameters():
            param.requires_grad = True
        for param in self.OmicsEncoder.parameters():
            param.requires_grad = True
        for param in self.Predictor.parameters():
            param.requires_grad = True

    def get_optimizer(self):
        optimizer = torch.optim.AdamW([
            {"params": self.BertEncoder.encoder.layer[-3:].parameters(), "lr": 5e-5},
            {"params": self.L1.parameters(), "lr": 5e-5},
            {"params": self.OmicsEncoder.parameters(), "lr": 5e-5},
            {"params": self.Predictor.parameters(), "lr": 5e-5},
        ])
        return optimizer

    def forward(self, data):
        # data 是一个 dict
        smiles_token = self.Tokenizer(
            data["smiles"],
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.BertEncoder.device)

        bert_outputs = self.BertEncoder(**smiles_token)

        # # mean pooling
        # last_hidden = bert_outputs.last_hidden_state
        # attention_mask = smiles_token["attention_mask"].unsqueeze(-1)
        #
        # mean_emb = (last_hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
        #drug_embedding = self.L1(mean_emb)

        # CLS
        cls_embed = bert_outputs.last_hidden_state[:, 0, :]  # [CLS] 向量
        drug_embedding = self.L1(cls_embed)

        cell_embedding = self.OmicsEncoder(data["gexpr"], data["methylation"])

        output = self.Predictor(torch.cat([drug_embedding, cell_embedding], dim=1))
        return output


