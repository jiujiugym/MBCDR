from data_loader import dataload
import pickle
import csv
import pandas as pd
# import hickle as hkl
import os
import numpy as np
from rdkit import DataStructs, Chem
from rdkit.Chem import AllChem


dict_dir = '../data/'
sim_dir = '../data/similarity_augment/'

# 加载所需文件
with open(dict_dir + 'drug_222_down_thred.pkl', 'rb') as f:
    drug_222_down_thred = pickle.load(f)

with open(dict_dir + 'drug_222_over_thred.pkl', 'rb') as f:
    drug_222_over_thred = pickle.load(f)

with open(dict_dir + 'cell_561_down_thred.pkl', 'rb') as f:
    cell_561_down_thred = pickle.load(f)

with open(dict_dir + 'cell_561_over_thred.pkl', 'rb') as f:
    cell_561_over_thred = pickle.load(f)

with open(dict_dir + 'drug_id_to_index_dict.pkl', 'rb') as f:
    drug_id_to_index_dict = pickle.load(f)

with open(dict_dir + 'cell_id_to_index_dict.pkl', 'rb') as f:
    cell_id_to_index_dict = pickle.load(f)

sort_drug_id = np.load(dict_dir + 'sort_drug_id.npy')

sort_cell_id = np.load(dict_dir + 'cell_id.npy')


def computing_sim_matrix():
    if os.path.exists(sim_dir + "cell_sim_matrix") and os.path.exists(sim_dir + "drug_sim_matrix.npy"):
        with open(sim_dir + "cell_sim_matrix", 'rb') as f:
            cell_sim_matrix = pickle.load(f)
        with open(sim_dir + "drug_sim_matrix", 'rb') as f:
            drug_sim_matrix = pickle.load(f)
        return drug_sim_matrix, cell_sim_matrix

    with open('../data/Drug/222drugs_pubchem_smiles.txt', 'r') as f:
        smiles = f.readlines()
    drug_222_smiles = {}
    for line in smiles:
        drug_222_smiles[line.split('\t')[0]] = line.strip().split('\t')[1]
    # 以drug_id_list索引为顺计算drug相似性
    drug_sim_matrix = np.zeros((len(sort_drug_id), len(sort_drug_id)))
    mi = [Chem.MolFromSmiles(drug_222_smiles[i]) for i in sort_drug_id]
    fps = [AllChem.GetMorganFingerprint(x, 4) for x in mi]
    for i in range(len(sort_drug_id)):
        for j in range(len(sort_drug_id)):
            if i != j:
                drug_sim_matrix[i][j] = DataStructs.DiceSimilarity(fps[i], fps[j])

    # 加载cell三个特征的皮尔逊相关系数
    mutation_pearson = np.load('../data/similarity_augment/mutation_pearson.npy')
    gex_pearson = np.load('../data/similarity_augment/methylation_pearson.npy')
    methy_pearson = np.load('../data/intermediate_products/methy_pearson.npy')
    # 计算cell的相似性矩阵
    cell_sim_matrix = (mutation_pearson + gex_pearson + methy_pearson) / 3
    # for i in range(len(cell_sim_matrix)):
    #     cell_sim_matrix[i][i] = 0
    np.save(sim_dir + "cell_sim_matrix", cell_sim_matrix)
    np.save(sim_dir + "drug_sim_matrix", drug_sim_matrix)
    return drug_sim_matrix, cell_sim_matrix


# 获取k阶邻接
def computing_knn(k):
    if os.path.exists(sim_dir + "drug_cell_edges_similarity_{}_knn.pkl".format(k)):
        # 读取邻接关系
        with open(sim_dir + "drug_cell_edges_similarity_{}_knn.pkl".format(k), 'rb') as f:
            drug_edges, cell_edges = pickle.load(f)
        return drug_edges, cell_edges

    drug_sim_matrix, cell_sim_matrix = computing_sim_matrix()
    drug_sim_matrix_new = np.zeros_like(drug_sim_matrix)
    cell_sim_matrix_new = np.zeros_like(cell_sim_matrix)
    for i in range(len(drug_sim_matrix)):
        j = drug_sim_matrix[i].argsort()[-k:]
        drug_sim_matrix_new[i][j] = drug_sim_matrix[i][j]
    drug_edges = np.argwhere(drug_sim_matrix_new > 0)   # 第198号drug与其他drug均不相似

    for i in range(len(cell_sim_matrix)):
        j = cell_sim_matrix[i].argsort()[-k:]
        cell_sim_matrix_new[i][j] = cell_sim_matrix[i][j]
    cell_edges = np.argwhere(cell_sim_matrix_new > 0)
    with open(sim_dir + "drug_cell_edges_similarity_{}_knn.pkl".format(k), 'wb') as f:
        pickle.dump((drug_edges, cell_edges), f)
    return drug_edges, cell_edges


def get_drug_response_knn(k):
    if os.path.exists(sim_dir + "drug_cell_edges_response_{}_knn.pkl".format(k)):
        with open(sim_dir + "drug_cell_edges_response_{}_knn.pkl".format(k), 'rb') as f:
            drug_cell_pos_edge, drug_cell_neg_edge = pickle.load(f)
        return drug_cell_pos_edge, drug_cell_neg_edge

    drug_cell_response_neg_matrix = np.zeros((len(sort_drug_id), len(sort_cell_id)))
    drug_cell_response_pos_matrix = np.zeros((len(sort_drug_id), len(sort_cell_id)))
    for idx in range(len(sort_drug_id)):
        drug_response_np = np.array(drug_222_down_thred[sort_drug_id[idx]])
        drug_id_k = drug_response_np[0:k, 0]

        for i in range(len(drug_id_k)):
            drug_cell_response_pos_matrix[idx][cell_id_to_index_dict[drug_id_k[i]]] = 1
    drug_cell_pos_edge = np.argwhere(drug_cell_response_pos_matrix > 0)
    for idx in range(len(sort_drug_id)):
        drug_response_np = np.array(drug_222_over_thred[sort_drug_id[idx]])
        drug_id_k = drug_response_np[-k:, 0]

        for i in range(len(drug_id_k)):
            drug_cell_response_neg_matrix[idx][cell_id_to_index_dict[drug_id_k[i]]] = 1
    drug_cell_neg_edge = np.argwhere(drug_cell_response_neg_matrix > 0)

    with open(sim_dir + "drug_cell_edges_response_{}_knn.pkl".format(k), 'wb') as f:
        pickle.dump((drug_cell_pos_edge, drug_cell_neg_edge), f)
    return drug_cell_pos_edge, drug_cell_neg_edge


def get_cell_response_knn(k):
    if os.path.exists(sim_dir + "cell_drug_edges_response_{}_knn.pkl".format(k)):
        with open(sim_dir + "cell_drug_edges_response_{}_knn.pkl".format(k), 'rb') as f:
            cell_drug_pos_edge, cell_drug_neg_edge = pickle.load(f)
        return cell_drug_pos_edge, cell_drug_neg_edge

    cell_drug_response_neg_matrix = np.zeros((len(sort_cell_id), len(sort_drug_id)))
    cell_drug_response_pos_matrix = np.zeros((len(sort_cell_id), len(sort_drug_id)))

    for idx in range(len(sort_cell_id)):
        cell_response_np = np.array(cell_561_down_thred[sort_cell_id[idx]])
        if len(cell_response_np) != 0:
            cell_id_k = cell_response_np[0:k, 0]
        for i in range(len(cell_id_k)):
            cell_drug_response_pos_matrix[idx][drug_id_to_index_dict[cell_id_k[i]]] = 1

    cell_drug_pos_edge = np.argwhere(cell_drug_response_pos_matrix > 0)

    for idx in range(len(sort_cell_id)):
        cell_response_np = np.array(cell_561_over_thred[sort_cell_id[idx]])
        if len(cell_response_np) != 0:
            cell_id_k = cell_response_np[-k:, 0]
        for i in range(len(cell_id_k)):
            cell_drug_response_neg_matrix[idx][drug_id_to_index_dict[cell_id_k[i]]] = 1

    cell_drug_neg_edge = np.argwhere(cell_drug_response_neg_matrix > 0)

    with open(sim_dir + "cell_drug_edges_response_{}_knn.pkl".format(k), 'wb') as f:
        pickle.dump((cell_drug_pos_edge, cell_drug_neg_edge), f)
    return cell_drug_pos_edge, cell_drug_neg_edge


drug_edges, cell_edges = computing_knn(12)
drug_cell_pos_edge, drug_cell_neg_edge = get_drug_response_knn(12)
cell_drug_pos_edge, cell_drug_neg_edge = get_cell_response_knn(12)
print("drug_edges shape: ", drug_edges.shape)
print("cell_edges shape: ", cell_edges.shape)
# # '2375' 3个连接  '6914657' 4个连接  '9826308' 7个连接
# print("drug_cell_pos_edge shape: ", drug_cell_pos_edge.shape)
# print("drug_cell_neg_edge shape: ", drug_cell_neg_edge.shape)
#
# print("cell_drug_pos_edge shape: ", cell_drug_pos_edge.shape)
# print("cell_drug_neg_edge shape: ", cell_drug_neg_edge.shape)
