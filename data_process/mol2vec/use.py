import pickle

import torch
from rdkit import Chem
from features import mol2alt_sentence, MolSentence, DfVec, sentences2vec
from gensim.models import Word2Vec
import torch



# 1. 读取 SMILES 数据
with open("/data0/liushujia/omics_new/drugid2smiles.pkl", "rb") as f:
    drugid2smiles = pickle.load(f)

smiles_list = list(set(drugid2smiles.values()))
print("smiles数量:", len(smiles_list))

# 2. 转 RDKit Mol 对象
mols = [Chem.MolFromSmiles(s) for s in smiles_list]

# 3.  生成 MolSentence（子结构“句子”）
sentences = [MolSentence(mol2alt_sentence(m, radius=1)) for m in mols]

# 4. 加载预训练 Mol2Vec 模型
model = Word2Vec.load("/data0/liushujia/model_300dim.pkl")  # gensim 3.x

# 5. to vector
mol2vec_vectors = sentences2vec(sentences, model, unseen='UNK')

# 6. 构建 {SMILES: tensor} 字典
smiles2tensor = {s: torch.tensor(DfVec(vec).vec, dtype=torch.float)
                 for s, vec in zip(smiles_list, mol2vec_vectors)}

with open("/data0/liushujia/smiles2vec.pkl", "wb") as f:
    pickle.dump(smiles2tensor, f)
print("字典长度:", len(smiles2tensor))


