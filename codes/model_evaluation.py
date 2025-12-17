import torch
import time
from data_process import process
from data_loader import dataload
from utils import set_random_seed
import torch.nn.functional as F
from sklearn.model_selection import train_test_split, KFold
from sklearn.model_selection import StratifiedKFold
from data_process import FeatureExtract
import torch.utils.data as utils_Data
import argparse
from models import *
from utils import *
from utils import _collate
import fitlog
import os
import pandas as pd
from TGSG4 import arg_parse, gene_data_loader, test, load_feature_data
# from TGSG2 import gene_data_loader
device = torch.device("cuda:0") # if torch.cuda.is_available() else "cpu")
dict_dir = '../data/'

Dasatinib_pubchem = '3062316'
GSK690693_pubchem = '16725726'
Dasatinib_response_set = np.load(dict_dir + 'Dasatinib_response_set.npy')
GSK690693_response_set = np.load(dict_dir + 'GSK690693_response_set.npy')


def main():
    start_time = time.time()
    args = arg_parse()
    args.batch_size = 64
    set_random_seed(args.seed)
    # args.device = torch.device("cpu")
    drug_feature, mutation_feature, gexpr_feature, methylation_feature, data_new, \
    nb_celllines, nb_drugs = load_feature_data()

    celline_id = list(set([item[0] for item in data_new]))
    celline_id.sort()
    cell_id_to_index_map = list(
        zip(celline_id, list(range(len(celline_id)))))  # cell id 与cell index 的映射('ACH-000001', 0)
    drug_id = list(set([item[1] for item in data_new]))
    drug_id.sort()
    drug_id_to_index_map = list(zip(drug_id, list(range(len(drug_id)))))  # drug id 与 drug index 的映射('10027278', 561)


    drug_id_to_index_dict = {}
    drug_index_to_id_dict = {}
    drug_dict = {}
    for item in drug_id_to_index_map:
        drug_id_to_index_dict[item[0]] = item[1]
        drug_index_to_id_dict[item[1]] = item[0]

    drug_feature = pd.DataFrame(drug_feature).T
    drug_feature = drug_feature.loc[drug_id]
    drug_data = FeatureExtract(drug_feature)
    for i in range(len(drug_data)):
        drug_dict[drug_id_to_index_dict[drug_id[i]]] = drug_data[i]

    gexpr_feature = gexpr_feature.loc[celline_id]  # 根据id获取基因表达特征
    mutation_feature = mutation_feature.loc[celline_id]  # 根据id获取基因突变特征
    methylation_feature = methylation_feature.loc[celline_id]  # 根据id获取甲基化特征

    mutation_1 = np.array(mutation_feature, dtype='float32')
    gexpr_1 = np.array(gexpr_feature, dtype='float32')
    methy_1 = np.array(methylation_feature, dtype='float32')
    cell_feature_all = np.hstack((mutation_1, gexpr_1, methy_1))
    cell_dict = {}

    for i in range(len(cell_feature_all)):
        cell_dict[i] = torch.Tensor(cell_feature_all[i])

    cell_id_to_index_dict = {}
    cell_index_to_id_dict = {}
    for item in cell_id_to_index_map:
        cell_id_to_index_dict[item[0]] = item[1]
        cell_index_to_id_dict[item[1]] = item[0]

    Dasatinib_dataset = MyDataset(drug_dict, cell_dict, Dasatinib_response_set, device)
    GSK690693_dataset = MyDataset(drug_dict, cell_dict, GSK690693_response_set, device)
    collate_fn = _collate
    Dasatinib_loader = utils_Data.DataLoader(Dasatinib_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn,
                                         num_workers=0)
    GSK690693_loader = utils_Data.DataLoader(GSK690693_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn,
                                        num_workers=0)

    print("train dataset length: ", len(Dasatinib_loader.dataset))
    print("test dataset length: ", len(GSK690693_loader.dataset))


    dim_mutation = mutation_feature.shape[-1]
    dim_express = gexpr_feature.shape[-1]
    dim_methylation = methylation_feature.shape[-1]


    model = TGSG(args, dim_mutation=dim_mutation, dim_express=dim_express, dim_methylation=dim_methylation)
    model.to(args.device)
    criterion = nn.BCELoss()  # 使用交叉熵损失函数
    # 测试
    weight = "model_dict_model_(wo)_0"
    model.load_state_dict(torch.load('../model_saved/{}.pth'.format(weight),
                                     map_location=args.device)['model_state_dict'])
    parameter = {'drug_emb': model.drug_emb, 'cell_emb': model.cell_emb, 'regression': model.regression}

    print("begin test")

    auc, aup, f1, acc = test(model, Dasatinib_loader, criterion, 2001)
    elapsed = time.time() - start_time
    print('-------------------------------------------------------------------------------')
    print('Elapsed time: ', round(elapsed, 4))
    print('Final_AUC: ' + str(round(auc, 4)) + '  Final_AUPR: ' + str(round(aup, 4)) +
          '  Final_F1: ' + str(round(f1, 4)) + '  Final_ACC: ' + str(round(acc, 4)))
    print('--------------------------------------------------------------------------------')
    auc, aup, f1, acc = test(model, GSK690693_loader, criterion, 2002)
    elapsed = time.time() - start_time
    print('-------------------------------------------------------------------------------')
    print('Elapsed time: ', round(elapsed, 4))
    print('Final_AUC: ' + str(round(auc, 4)) + '  Final_AUPR: ' + str(round(aup, 4)) +
          '  Final_F1: ' + str(round(f1, 4)) + '  Final_ACC: ' + str(round(acc, 4)))
    print('--------------------------------------------------------------------------------')


if __name__ == "__main__":
    main()
