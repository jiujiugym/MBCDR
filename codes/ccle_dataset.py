"""
加工 CCLE 数据集
"""
import pandas as pd
import numpy as np
import torch
import os
import pandas as pd
import hickle as hkl
from data_process import FeatureExtract

from TGSG import load_feature_data
save_data_path = '../data/CCLE/'
# Drug_info_file = '../data/Drug/1.Drug_listMon Jun 24 09_00_55 2019.csv'
# IC50_threds_file = '../data/Drug/drug_threshold.txt'
# Drug_feature_file = '../data/Drug/drug_graph_feat'
# Cell_line_info_file = '../data/Celline/Cell_lines_annotations.txt'
# Genomic_mutation_file = '../data/Celline/genomic_mutation_34673_demap_features.csv'
# Cancer_response_exp_file = '../data/Celline/GDSC_IC50.csv'
# Gene_expression_file = '../data/Celline/genomic_expression_561celllines_697genes_demap_features.csv'
# Methylation_file = '../data/Celline/genomic_methylation_561celllines_808genes_demap_features.csv'
#
# mutation_feature = pd.read_csv(Genomic_mutation_file, sep=',', header=0, index_col=[0])
# gexpr_feature = pd.read_csv(Gene_expression_file, sep=',', header=0, index_col=[0])
# methylation_feature = pd.read_csv(Methylation_file, sep=',', header=0, index_col=[0])
#
#
ccle_response_path = '../data/CCLE/CCLE_response.csv'
ccle_response = pd.read_csv(ccle_response_path, sep=',', header=0, index_col=[0])
ccle_name = list(set(ccle_response.index))
drug_pubchem = list(set(ccle_response['pubchem']))
ccle_name.sort()
drug_pubchem.sort()
drug_pubchem = [str(x) for x in drug_pubchem]
# ccle_mutation_feature = mutation_feature.loc[ccle_name]
# ccle_gex_feature = gexpr_feature.loc[ccle_name]
# ccle_methylation_feature = methylation_feature.loc[ccle_name]

# 直接加载已经提取好的数据
ccle_mutation_feature = pd.read_csv(save_data_path + 'ccle_mutation_feature.csv', sep=',', header=0, index_col=[0])
ccle_gex_feature = pd.read_csv(save_data_path + 'ccle_gex_feature.csv', sep=',', header=0, index_col=[0])
ccle_methylation_feature = pd.read_csv(save_data_path + 'ccle_methylation_feature.csv', sep=',', header=0, index_col=[0])

ccle_mutation_feature_np = np.array(ccle_mutation_feature, dtype='float32')
ccle_gex_feature_np = np.array(ccle_gex_feature, dtype='float32')
ccle_methylation_feature_np = np.array(ccle_methylation_feature, dtype='float32')
cell_feature_all = np.hstack((ccle_mutation_feature_np, ccle_gex_feature_np, ccle_methylation_feature_np))

cell_id_to_index_map = list(zip(ccle_name, list(range(len(ccle_name)))))
cell_dict = {}

for i in range(len(cell_feature_all)):
    cell_dict[i] = torch.Tensor(cell_feature_all[i])

cell_id_to_index_dict = {}
cell_index_to_id_dict = {}
for item in cell_id_to_index_map:
    cell_id_to_index_dict[item[0]] = item[1]
    cell_index_to_id_dict[item[1]] = item[0]
# 读取drug分子图特征
drug_id_to_index_map = list(zip(drug_pubchem, list(range(len(drug_pubchem)))))
ccle_drug_feature_file = '../data/Drug/ccle_drug_graph_feat'
ccle_drug_pubchem_id_set = []
ccle_drug_feature = {}

for each in os.listdir(ccle_drug_feature_file):
    ccle_drug_pubchem_id_set.append(each.split('.')[0])
    feat_mat, adj_list, degree_list = hkl.load('%s/%s' % (ccle_drug_feature_file, each))
    ccle_drug_feature[each.split('.')[0]] = [feat_mat, adj_list, degree_list]

ccle_drug_feature_pd = pd.DataFrame(ccle_drug_feature).T
ccle_drug_feature_1 = ccle_drug_feature_pd.loc[drug_pubchem]
ccle_drug_data = FeatureExtract(ccle_drug_feature_1)
drug_dict = {}
drug_id_to_index_dict = {}
drug_index_to_id_dict = {}
for item in drug_id_to_index_map:
    drug_id_to_index_dict[item[0]] = item[1]
    drug_index_to_id_dict[item[1]] = item[0]

for i in range(len(ccle_drug_data)):
    drug_dict[i] = ccle_drug_data[i]
# 获取ccle_name  所对应的特征
print("load success")



