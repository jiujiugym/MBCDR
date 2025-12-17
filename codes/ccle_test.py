import pandas as pd
import numpy as np
import os
import hickle as hkl
import torch
import torch.nn as nn
from utils import MyDataset
from data_process import FeatureExtract
import torch.utils.data as utils_Data
from utils import _collate
from TGSG4 import arg_parse, test
from models import TGSG
import time
from sklearn.model_selection import train_test_split

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 细胞系三个特征文件
ccle_mutation_file = '../data/CCLE/ccle_mutation_feature.csv'
ccle_expression_file = '../data/CCLE/ccle_gex_feature.csv'
ccle_methylation_file = '../data/CCLE/ccle_methylation_feature.csv'

# 获取ccle cell的三个特征
print("cell line mutation feature loading...")
mutation_feature = pd.read_csv(ccle_mutation_file, sep=',', header=0, index_col=[0])

print("cell line expression feature loading...")
expression_feature = pd.read_csv(ccle_expression_file, sep=',', header=0, index_col=[0])

print("cell line methylation feature loading...")
methylation_feature = pd.read_csv(ccle_methylation_file, sep=',', header=0, index_col=[0])
assert mutation_feature.shape[0] == expression_feature.shape[0] == methylation_feature.shape[0]

# 加载drug的特征
Drug_feature_file = '../data/Drug/ccle_drug_graph_feature'
drug_pubchem_id_set = []
drug_feature = {}
for each in os.listdir(Drug_feature_file):
    drug_pubchem_id_set.append(each.split('.')[0])
    feat_mat, adj_list, degree_list = hkl.load('%s/%s' % (Drug_feature_file, each))
    drug_feature[each.split('.')[0]] = [feat_mat, adj_list, degree_list]
assert len(drug_pubchem_id_set) == len(drug_feature.values())

print("finish!")
# Z_SCORE > 0.8 is pos      neg: 5932 pos:1375
ccle_response_file = '../data/CCLE/CCLE_response.csv'
ccle_response = pd.read_csv(ccle_response_file, sep=',', header=0, index_col=[0])

cell_name = []
drug_name = []

for name in drug_feature.keys():
    drug_name.append(name)
for name in expression_feature.index:
    cell_name.append(name)

drug_id_to_index_map = list(zip(drug_name, list(range(len(drug_name)))))
cell_id_to_index_map = list(zip(cell_name, list(range(len(cell_name)))))

drug_id_to_index_dict = {}
drug_index_to_id_dict = {}
for item in drug_id_to_index_map:
    drug_id_to_index_dict[item[0]] = item[1]
    drug_index_to_id_dict[item[1]] = item[0]

cell_id_to_index_dict = {}
cell_index_to_id_dict = {}
for item in cell_id_to_index_map:
    cell_id_to_index_dict[item[0]] = item[1]
    cell_index_to_id_dict[item[1]] = item[0]

neg_dataset = []
pos_dataset = []
for i in range(206, 2206):
    temp = ccle_response.iloc[i]
    data = [cell_id_to_index_dict[temp.name], drug_id_to_index_dict[str(np.int64(temp.pubchem))], np.int64(0)]
    neg_dataset.append(data)

for i in range(5306, 7306):
    temp = ccle_response.iloc[i]
    data = [cell_id_to_index_dict[temp.name], drug_id_to_index_dict[str(np.int64(temp.pubchem))], np.int64(1)]
    pos_dataset.append(data)

expression_feature_np = np.array(expression_feature, dtype='float32')
mutation_feature_np = np.array(mutation_feature, dtype='float32')
methylation_feature_np = np.array(methylation_feature, dtype='float32')
cell_feature_all = np.hstack((mutation_feature_np, expression_feature_np, methylation_feature_np))

cell_dict = {}
for i in range(len(cell_feature_all)):
    cell_dict[i] = torch.Tensor(cell_feature_all[i])


drug_feature = pd.DataFrame(drug_feature).T
drug_data = FeatureExtract(drug_feature)
drug_dict = {}
for i in range(len(drug_data)):
    drug_dict[i] = drug_data[i]

# 正负样本拼接一下
train_neg_dataset, test_neg_dataset = train_test_split(neg_dataset, test_size=0, random_state=42)
train_pos_dataset, test_pos_dataset = train_test_split(pos_dataset, test_size=0, random_state=42)
train_dataset = np.vstack(train_neg_dataset, train_pos_dataset)
test_dataset = np.vstack(test_neg_dataset, test_pos_dataset)
# dataset = np.vstack((neg_dataset, pos_dataset))
np.random.shuffle(train_dataset)
np.random.shuffle(test_dataset)

collate_fn = _collate
train_dataset = MyDataset(drug_dict, cell_dict, train_dataset, device)
train_loader = utils_Data.DataLoader(train_dataset, batch_size=128, shuffle=True, collate_fn=collate_fn,
                                     num_workers=0)
test_dataset = MyDataset(drug_dict, cell_dict, test_dataset, device)
test_loader = utils_Data.DataLoader(test_dataset, batch_size=128, shuffle=True, collate_fn=collate_fn,
                                     num_workers=0)

dim_mutation = mutation_feature.shape[-1]
dim_express = expression_feature.shape[-1]
dim_methylation = methylation_feature.shape[-1]

print("ccle dataset length : ", len(train_loader.dataset))

args = arg_parse()
model = TGSG(args, dim_mutation=dim_mutation, dim_express=dim_express, dim_methylation=dim_methylation)
model.to(args.device)
criterion = nn.BCELoss()  # 使用交叉熵损失函数
# optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
# print(model)
# final_auc = 0
# final_aup = 0
# final_f1 = 0
# final_acc = 0
# for epoch in range(args.epoch):
#     print('\nepoch: ' + str(epoch))
#     print("begin train")
#     train(model, )

# 测试
weight = "model_dict_model_(wo)_0"
model.load_state_dict(torch.load('../model_saved/{}.pth'.format(weight),
                                 map_location=args.device)['model_state_dict'])
parameter = {'drug_emb': model.drug_emb, 'cell_emb': model.cell_emb, 'regression': model.regression}

print("begin test")

auc, aup, f1, acc = test(model, test_loader, criterion, 2001)
print('-------------------------------------------------------------------------------')
print('Final_AUC: ' + str(round(auc, 4)) + '  Final_AUPR: ' + str(round(aup, 4)) +
      '  Final_F1: ' + str(round(f1, 4)) + '  Final_ACC: ' + str(round(acc, 4)))
print('--------------------------------------------------------------------------------')
