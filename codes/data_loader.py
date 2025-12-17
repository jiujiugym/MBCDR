import numpy as np
import csv
import pandas as pd
import hickle as hkl
import os
from tqdm import tqdm


def dataload(Drug_info_file, IC50_threds_file, Drug_feature_file, Cell_line_info_file, Genomic_mutation_file,
             Cancer_response_exp_file, Gene_expression_file, Methylation_file):
    # -----drug_dataload
    print("drug dataload...")
    reader = csv.reader(open(Drug_info_file, 'r'))
    rows = [item for item in reader]
    drugid2pubchemid = {item[0]: item[5] for item in rows if item[5].isdigit()}  # drug id 和指纹映射关系
    drug2thred = {}       # drug的IC50阈值
    for line in open(IC50_threds_file).readlines()[1:]:
        # print(line)
        drug2thred[str(line.split('\t')[0])] = float(line.strip().split('\t')[1])

    drug_pubchem_id_set = []
    drug_feature = {}
    for each in os.listdir(Drug_feature_file):
        drug_pubchem_id_set.append(each.split('.')[0])
        feat_mat, adj_list, degree_list = hkl.load('%s/%s' % (Drug_feature_file, each))
        drug_feature[each.split('.')[0]] = [feat_mat, adj_list, degree_list]
    assert len(drug_pubchem_id_set) == len(drug_feature.values())

    # -----cell line_dataload
    print("cell line dataload...")
    cellline2cancertype = {}
    for line in tqdm(open(Cell_line_info_file).readlines()[1:], desc='Loading'):
        cellline_id = line.split('\t')[1]           # depMapID
        TCGA_label = line.strip().split('\t')[-1]   # tcga_code
        cellline2cancertype[cellline_id] = TCGA_label           # 将cell id 与cancertype相对应

    mutation_feature = pd.read_csv(Genomic_mutation_file, sep=',', header=0, index_col=[0])
    gexpr_feature = pd.read_csv(Gene_expression_file, sep=',', header=0, index_col=[0])
    mutation_feature = mutation_feature.loc[list(gexpr_feature.index)]      # 获取
    methylation_feature = pd.read_csv(Methylation_file, sep=',', header=0, index_col=[0])
    assert methylation_feature.shape[0] == gexpr_feature.shape[0] == mutation_feature.shape[0]
    experiment_data = pd.read_csv(Cancer_response_exp_file, sep=',', header=0, index_col=[0])

    # -----drug_cell line_pairs dataload
    print("drug cell line_pairs dataloading...")
    drug_match_list = [item for item in experiment_data.index if item.split(':')[1] in drugid2pubchemid.keys()]  # 取出在drugid2pubchemid中有对应的指纹ID
    experiment_data_filtered = experiment_data.loc[drug_match_list]         # drug-cell 的 IC50 值
    data_idx = []
    use_thred = True        # 使用阈值进行分类,大于阈值置为-1  小于则置为1
    for each_drug in tqdm(experiment_data_filtered.index, desc='Reading'):    # 遍历drug
        for each_cellline in experiment_data_filtered.columns:  # 遍历cell
            pubchem_id = drugid2pubchemid[each_drug.split(':')[-1]]     # 取出drug 指纹ID
            if str(pubchem_id) in drug_pubchem_id_set and each_cellline in mutation_feature.index:
                if not np.isnan(experiment_data_filtered.loc[each_drug, each_cellline]) and each_cellline in cellline2cancertype.keys():
                    ln_IC50 = float(experiment_data_filtered.loc[each_drug, each_cellline])
                    if use_thred:
                        if pubchem_id in drug2thred.keys():
                            binary_IC50 = 1 if ln_IC50 < drug2thred[pubchem_id] else -1
                            data_idx.append((each_cellline, pubchem_id, binary_IC50, cellline2cancertype[each_cellline]))
                    else:
                        binary_IC50 = 1 if ln_IC50 < -2 else -1
                        data_idx.append((each_cellline, pubchem_id, binary_IC50, cellline2cancertype[each_cellline]))
    # ----eliminate ambiguity responses
    print("eliminate ambiguity responses...")
    data_sort = sorted(data_idx, key=(lambda x: [x[0], x[1], x[2]]), reverse=True)  # 以cell Id 为参照进行排序 ('ACH-000070', '176870', 1, 'ALL')
    data_tmp = []
    data_new = []
    data_idx1 = [[i[0], i[1]] for i in data_sort]       # 提取cell id 和 drug pubchem id
    print(len(data_idx1))
    for i, k in tqdm(zip(data_idx1, data_sort), desc='Constructing'):
        # print("i:", i)
        # print("k:", k)
        if i not in data_tmp:
            data_tmp.append(i)
            data_new.append(k)
    nb_celllines = len(set([item[0] for item in data_new]))
    # cell_name_list = set([item[0] for item in data_new])
    nb_drugs = len(set([item[1] for item in data_new]))
    # drug_id_list = set([item[1] for item in data_new])
    # np.save('../data/cell_name_list.npy', np.array(cell_name_list))
    # np.save('../data/drug_id_list.npy', np.array(drug_id_list))
    # np.save('../data/cell_drug_response.npy', np.array(data_new))
    print('All %d pairs across %d cell lines and %d drugs.' % (len(data_new), nb_celllines, nb_drugs))

    return drug_feature, mutation_feature, gexpr_feature, methylation_feature, data_new, nb_celllines, nb_drugs
