import numpy as np
import csv
import pandas as pd
import hickle as hkl
import os
from collections import defaultdict
import pickle
from sklearn.metrics import roc_auc_score, precision_recall_curve, accuracy_score, roc_curve
import matplotlib.pyplot as plt
dict_dir = '../data/'

Cell_line_info_file = '../data/Celline/Cell_lines_annotations.txt'
data_new = np.load('../data/cell_drug_response.npy', allow_pickle=True).tolist()

# 读取细胞系和药物id-index映射关系
with open(dict_dir + 'cell_id_to_index_dict.pkl', 'rb') as f:
    cell_id_to_index_dict = pickle.load(f)

with open(dict_dir + 'cell_index_to_id_dict.pkl', 'rb') as f:
    cell_index_to_id_dict = pickle.load(f)

with open(dict_dir + 'drug_id_to_index_dict.pkl', 'rb') as f:
    drug_id_to_index_dict = pickle.load(f)

with open(dict_dir + 'drug_index_to_id_dict.pkl', 'rb') as f:
    drug_index_to_id_dict = pickle.load(f)

Dasatinib_pubchem = '3062316'
GSK690693_pubchem = '16725726'


# Dasatinib_know_response = []
# GSK690693_know_response = []
#
# for data in data_new:
#     if data[1] == Dasatinib_pubchem:
#         Dasatinib_know_response.append(data[0])
#     if data[1] == GSK690693_pubchem:
#         GSK690693_know_response.append(data[0])
#
# Dasatinib_unknow_response = []
# GSK690693_unknow_response = []
#
# for cell_id in cell_id_to_index_dict.keys():
#     if cell_id not in Dasatinib_know_response:
#         Dasatinib_unknow_response.append(cell_id)
#     if cell_id not in GSK690693_know_response:
#         GSK690693_unknow_response.append(cell_id)
#
# Dasatinib_index = drug_id_to_index_dict['3062316']
# GSK690693_index = drug_id_to_index_dict['16725726']
# Dasatinib_response_set = np.array([[cell_id_to_index_dict[cell_id], Dasatinib_index, 0] for cell_id in Dasatinib_unknow_response])
# GSK690693_response_set = np.array([[cell_id_to_index_dict[cell_id], GSK690693_index, 0] for cell_id in GSK690693_unknow_response])
Dasatinib_response_set = np.load(dict_dir + 'Dasatinib_response_set.npy')
GSK690693_response_set = np.load(dict_dir + 'GSK690693_response_set.npy')
dasatinib_pred = np.load('../result_info/y_pred_wo_case_2001.npy')
gsk_pred = np.load('../result_info/y_pred_wo_case_2002.npy')

cell_id_to_name_dict = {}
cell_name_to_id_dict = {}

for line in open(Cell_line_info_file).readlines()[1:]:
    component = line.split('\t')
    cell_name = component[0].split('_')[0]
    cell_id = component[1]
    cell_name_to_id_dict[cell_name] = cell_id
    cell_id_to_name_dict[cell_id] = cell_name


dasa_cell_rank = []
gsk_cell_rank = []
for i in range(len(dasatinib_pred)):
     dasa_cell_rank.append(
         [cell_id_to_name_dict[cell_index_to_id_dict[Dasatinib_response_set[i][0]]], dasatinib_pred[i]])

for i in range(len(gsk_pred)):
     gsk_cell_rank.append(
         [cell_id_to_name_dict[cell_index_to_id_dict[GSK690693_response_set[i][0]]], gsk_pred[i]])

dasa_cell_ranked = np.sort(dasa_cell_rank, 0)[::-1]
gsk_cell_ranked = np.sort(gsk_cell_rank, 0)[::-1]

print()

