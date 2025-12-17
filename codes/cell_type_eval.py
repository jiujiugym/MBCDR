import numpy as np
import csv
import pandas as pd
import hickle as hkl
import os
from collections import defaultdict
import pickle
from sklearn.metrics import roc_auc_score, precision_recall_curve, accuracy_score, roc_curve
import matplotlib.pyplot as plt
import xlsxwriter as xw


def xw_to_excel(data, fileName):
    workbook = xw.Workbook(fileName)
    worksheet1 = workbook.add_worksheet("sheet1")   # 创建子表
    worksheet1.activate()                           # 激活表
    title = ['Tissue', 'AUC', 'AUPR']               # 设置表头
    worksheet1.write_row('A1', title)               # 从A1单元格开始写表头
    idx = 2
    for j in data.keys():
        insertData = [j, data[j][0], data[j][1]]
        row = 'A' + str(idx)
        worksheet1.write_row(row, insertData)
        idx += 1
    workbook.close()                                 # 关闭表


dict_dir = '../data/'
# 从该文件中获取tissue
Cell_line_info_file = '../data/Celline/Cell_lines_annotations.txt'
# 从文件中获取pathway
Drug_info_file = '../data/Drug/1.Drug_listMon Jun 24 09_00_55 2019.csv'


# 读取细胞系和药物id-index映射关系
with open(dict_dir + 'cell_id_to_index_dict.pkl', 'rb') as f:
    cell_id_to_index_dict = pickle.load(f)

with open(dict_dir + 'cell_index_to_id_dict.pkl', 'rb') as f:
    cell_index_to_id_dict = pickle.load(f)

with open(dict_dir + 'drug_id_to_index_dict.pkl', 'rb') as f:
    drug_id_to_index_dict = pickle.load(f)

with open(dict_dir + 'drug_index_to_id_dict.pkl', 'rb') as f:
    drug_index_to_id_dict = pickle.load(f)

test_set = np.load('../data/test_set.npy')
y_true = np.load('/home/gsq/文档/package/TGSG_CDR/result_info/y_true_wo_GIN_1000.npy')
y_pred = np.load('/home/gsq/文档/package/TGSG_CDR/result_info/y_pred_wo_GIN_1000.npy')

#
cell_name_to_tissue = {}      # 细胞系对应的Tissue
cell_id_to_name = {}
cell_id_to_tissue = {}

cell_tissue_to_id = {}

drug_id_to_pathway = {}
drug_pathway_to_id = {}


for line in open(Cell_line_info_file).readlines()[1:]:
    component = line.split('\t')
    cell_name_include_tissue = component[0]
    cell_id = component[1]
    cell_and_tissue = cell_name_include_tissue.split('_')
    cell_name = cell_and_tissue[0]
    tissue = component[4]
    cell_name_to_tissue[cell_name] = tissue
    cell_id_to_tissue[cell_id] = tissue
    cell_id_to_name[cell_id] = cell_name
    if tissue not in cell_tissue_to_id:
        cell_tissue_to_id[tissue] = [cell_id]
    else:
        cell_tissue_to_id[tissue].append(cell_id)

reader = csv.reader(open(Drug_info_file, 'r'))
#  row中存储的信息为
# ['drug_id', 'Name', 'Synonyms', 'Targets', 'Target pathway', 'PubCHEM', 'Sample Size', 'Count']
rows = []
for i, item in enumerate(reader):
    if i == 0:
        continue
    rows.append(item)

for item in rows:
    drug_id_to_pathway[item[5]] = item[4]
    if item[4] not in drug_pathway_to_id:
        drug_pathway_to_id[item[4]] = [item[5]]
    else:
        drug_pathway_to_id[item[4]].append(item[5])

cell_tissue_yt = {}
cell_tissue_yp = {}

for i in range(len(test_set)):
    tissue = cell_id_to_tissue[cell_index_to_id_dict[test_set[i][0]]]
    if tissue not in cell_tissue_yt:
        cell_tissue_yt[tissue] = [y_true[i]]
        cell_tissue_yp[tissue] = [y_pred[i]]
    else:
        cell_tissue_yt[tissue].append(y_true[i])
        cell_tissue_yp[tissue].append(y_pred[i])

drug_pathway_yt = {}
drug_pathway_yp = {}


for i in range(len(test_set)):
    pathway = drug_id_to_pathway[drug_index_to_id_dict[test_set[i][1]]]
    if pathway not in drug_pathway_yt:
        drug_pathway_yt[pathway] = [y_true[i]]
        drug_pathway_yp[pathway] = [y_pred[i]]
    else:
        drug_pathway_yt[pathway].append(y_true[i])
        drug_pathway_yp[pathway].append(y_pred[i])

Tissue_score = {}
Pathway_score = {}

for cell_tissue in cell_tissue_yp.keys():
    tissue_yt = np.array(cell_tissue_yt[cell_tissue])
    tissue_yp = np.array(cell_tissue_yp[cell_tissue])

    precision, recall, _, = precision_recall_curve(tissue_yt, tissue_yp)
    aupr = -np.trapz(precision, recall)
    fpr, tpr, _ = roc_curve(tissue_yt, tissue_yp)
    auc = roc_auc_score(tissue_yt, tissue_yp)
    Tissue_score[cell_tissue] = [auc, aupr]

for drug_pathway in drug_pathway_yp.keys():
    pathway_yt = np.array(drug_pathway_yt[drug_pathway])
    pathway_yp = np.array(drug_pathway_yp[drug_pathway])
    precision, recall, _, = precision_recall_curve(pathway_yt, pathway_yp)
    aupr = -np.trapz(precision, recall)
    fpr, tpr, _ = roc_curve(pathway_yt, pathway_yp)
    auc = roc_auc_score(pathway_yt, pathway_yp)
    Pathway_score[drug_pathway] = [auc, aupr]


filename = '../result_info/Tissue.xlsx'
xw_to_excel(Tissue_score, filename)

filename = '../result_info/Pathway.xlsx'
xw_to_excel(Pathway_score, filename)

print()


