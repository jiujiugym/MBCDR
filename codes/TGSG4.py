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

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# 参数设置
def arg_parse():
    """命令行选项 参数和子命令解析器"""
    parser = argparse.ArgumentParser(description='TGSG')
    parser.add_argument('--seed', type=int, default=42, help='seed')
    parser.add_argument('--device', type=str, default='cpu',
                        help='device')
    parser.add_argument('--model', type=str, default='TGSG', help='Name of the model')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='batch size (default: 128)')
    parser.add_argument('--lr', type=float, default=0.0000125,
                        help='learning rate')
    parser.add_argument('--layer_drug', type=int, default=3, help='layer for drug')
    parser.add_argument('--dim_drug', type=int, default=128, help='hidden dim for drug')
    parser.add_argument('--layer', type=int, default=3, help='number of GNN layer')
    parser.add_argument('--output_dim', type=int, default=128, help='output dim for cell')
    parser.add_argument('--weight_decay', type=float, default=0.0001,
                        help='weight decay')
    parser.add_argument('--dropout_ratio', type=float, default=0.35,
                        help='dropout ratio')
    parser.add_argument('--epochs', type=int, default=20,
                        help='maximum number of epochs (default: 300)')
    parser.add_argument('--patience', type=int, default=15,
                        help='patience for earlystopping (default: 20)')
    parser.add_argument('--pretrain', type=int, default=0,
                        help='whether use pre-trained weights (0 for False, 1 for True')
    parser.add_argument('--weight_path', type=str, default='',
                        help='filepath for pretrained weights')
    parser.add_argument('--mode', type=str, default='test',
                        help='train or test')
    parser.add_argument('--v', type=int, default='0', help='cv-v')
    return parser.parse_args()


def load_feature_data():
    Genomic_mutation_file = '../data/Celline/genomic_mutation_34673_demap_features.csv'
    Gene_expression_file = '../data/Celline/genomic_expression_561celllines_697genes_demap_features.csv'
    Methylation_file = '../data/Celline/genomic_methylation_561celllines_808genes_demap_features.csv'
    # 获取cell的三个特征
    print("cell line dataload...")
    mutation_feature = pd.read_csv(Genomic_mutation_file, sep=',', header=0, index_col=[0])
    print("mutation data load over")
    gexpr_feature = pd.read_csv(Gene_expression_file, sep=',', header=0, index_col=[0])
    print("gene expression data load over")
    mutation_feature = mutation_feature.loc[list(gexpr_feature.index)]  # 获取
    methylation_feature = pd.read_csv(Methylation_file, sep=',', header=0, index_col=[0])
    print("methylation data load over")
    assert methylation_feature.shape[0] == gexpr_feature.shape[0] == mutation_feature.shape[0]

    # 读取drug的特征
    print("drug dataload...")
    drug_feature = np.load('../data/intermediate_products/drug_feature.npy', allow_pickle=True).item()
    data_new = np.load('../data/cell_drug_response.npy', allow_pickle=True).tolist()
    print("drug data load over")
    nb_celllines = len(set([item[0] for item in data_new]))
    nb_drugs = len(set([item[1] for item in data_new]))
    cellline_name = []
    drug_name = []


    return drug_feature, mutation_feature, gexpr_feature, methylation_feature, data_new, nb_celllines, nb_drugs


def gene_data_loader(drug_feature, mutation_feature, gexpr_feature, methylation_feature, data_new, batch_size, nb_celllines, c):
    celline_id = list(set([item[0] for item in data_new]))
    celline_id.sort()
    cell_id_to_index_map = list(
        zip(celline_id, list(range(len(celline_id)))))  # cell id 与cell index 的映射('ACH-000001', 0)
    drug_id = list(set([item[1] for item in data_new]))
    drug_id.sort()
    drug_id_to_index_map = list(zip(drug_id, list(range(len(drug_id)))))  # drug id 与 drug index 的映射('10027278', 561)
    cellline_num = np.squeeze(
        [[j[1] for j in cell_id_to_index_map if i[0] == j[0]] for i in data_new])  # 关系对中对应位置的cell 索引号
    pubmed_num = np.squeeze(
        [[j[1] for j in drug_id_to_index_map if i[1] == j[0]] for i in data_new])  # 关系对中对应位置的drug 索引号
    IC_num = []
    for i in data_new:
        if i[2] == '-1':
            IC_num.append(np.int64(0))
        elif i[2] == '1':
            IC_num.append(np.int64(1))
    IC_num = np.array(IC_num)
    # IC_num = np.squeeze([np.int64(i[2]) for i in data_new])  # 关系对中cell与drug对应的label
    response_index = np.vstack((cellline_num, pubmed_num, IC_num)).T  # 构建关系对  [cell drug label]:[560 221  -1]
    # response_index[:, 1] -= nb_celllines        # 将次此关系对进行训练集划分 后续根据index寻找指定的特征信息
    response_pos_index = response_index[response_index[:, 2] == 1]
    response_neg_index = response_index[response_index[:, 2] == 0]
    # response_neg_pro_index = response_neg_index[:len(response_pos_index)]
    # response_neg_pro_index = response_neg_index[:]
    # 加载全部负样本
    # response_pro_index = np.vstack((response_pos_index, response_neg_index))
    # random.shuffle(response_pos_index)
    drug_id_to_index_dict = {}
    drug_index_to_id_dict = {}
    drug_dict = {}
    for item in drug_id_to_index_map:
        drug_id_to_index_dict[item[0]] = item[1]
        drug_index_to_id_dict[item[1]] = item[0]
    # drug特征提取
    # pubid = [item[0] for item in drug_id_to_index_map]
    drug_feature = pd.DataFrame(drug_feature).T
    drug_feature = drug_feature.loc[drug_id]
    atom_shape = drug_feature[0][0].shape[-1]
    drug_data = FeatureExtract(drug_feature)
    for i in range(len(drug_data)):
        drug_dict[drug_id_to_index_dict[drug_id[i]]] = drug_data[i]

    gexpr_feature = gexpr_feature.loc[celline_id]         # 根据id获取基因表达特征
    mutation_feature = mutation_feature.loc[celline_id]  # 根据id获取基因突变特征
    methylation_feature = methylation_feature.loc[celline_id]  # 根据id获取甲基化特征
    # mutation = torch.from_numpy(np.array(mutation_feature, dtype='float32'))
    # mutation = torch.unsqueeze(mutation, dim=1)
    # mutation = torch.unsqueeze(mutation, dim=1)  # 转为4维  [561, 1, 1, 34673]
    # gexpr = torch.from_numpy(np.array(gexpr_feature, dtype='float32'))  # [561, 697] tensor
    # methylation = torch.from_numpy(np.array(methylation_feature, dtype='float32'))  # [561, 808] tensor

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


    # for i in range(len(celline_id)):
    #     cell_dict[cell_id_to_index_dict[celline_id[i]]] = [mutation, gexpr, methylation]

    # train_set, val_test_set = train_test_split(response_index, test_size=0.2, random_state=42)
    np.random.seed(42)
    np.random.shuffle(response_pos_index)
    np.random.seed(42)
    np.random.shuffle(response_neg_index)
    # 修改 5-cv
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_set_pos = []
    train_set_neg = []
    test_set_pos = []
    test_set_neg = []
    for train_index, test_index in kf.split(response_pos_index):
        train_set_pos.append(response_pos_index[train_index])
        test_set_pos.append(response_pos_index[test_index])

    for train_index, test_index in kf.split(response_neg_index):
        train_set_neg.append(response_neg_index[train_index])
        test_set_neg.append(response_neg_index[test_index])

    train_loader_cv = []
    test_loader_cv = []
    for i in range(5):
        train_set = np.vstack((train_set_pos[i], train_set_neg[i]))
        test_set = np.vstack((test_set_pos[i], test_set_neg[i]))
        np.random.shuffle(train_set)
        np.random.shuffle(test_set)
        train_dataset = MyDataset(drug_dict, cell_dict, train_set, device)
        test_dataset = MyDataset(drug_dict, cell_dict, test_set, device)

        collate_fn = _collate
        train_loader = utils_Data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
                              num_workers=0)
        test_loader = utils_Data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                             num_workers=0)
        train_loader_cv.append(train_loader)
        test_loader_cv.append(test_loader)

    return train_loader_cv, test_loader_cv


def train(model, loader, criterion, optimizer,):
    model.train()
    loss_temp = 0
    train_true = []
    train_pred = []
    for idx, data in tqdm(enumerate(loader), desc='train'):
        cell, drug, label = data
        cell = cell.to(device)
        drug.x = drug.x.to(device)
        drug.edge_index = drug.edge_index.to(device)
        drug.batch = drug.batch.to(device)
        label = label.to(device)
        pred = model(drug.x, drug.edge_index, drug.batch, cell)
        loss = criterion(pred, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_temp += loss.item()
        # print("{} batch loss : {}".format(idx, loss.item()))
        # t_p = pred.detach().numpy()
        # t_label = label.detach().numpy()
        train_pred.append(pred)
        train_true.append(label)

    train_pred = torch.cat(train_pred, dim=0)
    train_true = torch.cat(train_true, dim=0)
    train_pred = train_pred.cpu().detach().numpy()
    train_true = train_true.cpu().detach().numpy()
    AUC, AUPR, F1, ACC = metrics_graph(train_true, train_pred)

    print('train loss: ', str(round(loss_temp / len(loader), 4)))
    print('train auc: ' + str(round(AUC, 4)) +
          '  train aupr: ' + str(round(AUPR, 4)) +
          '  train f1:' + str(round(F1, 4)) +
          '  train acc: ' + str(round(ACC, 4)))


def test(model, loader, criterion, v):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for idx, data in tqdm(enumerate(loader), desc='test'):
            cell, drug, label = data
            cell = cell.to(device)
            label = label.to(device)
            drug.x = drug.x.to(device)
            drug.edge_index = drug.edge_index.to(device)
            drug.batch = drug.batch.to(device)
            pred = model(drug.x, drug.edge_index, drug.batch, cell)
            loss = criterion(pred, label)
            # y_p = pred.detach().numpy()
            # y_label = label.detach().numpy()
            y_pred.append(pred)
            y_true.append(label)

        y_pred = torch.cat(y_pred, dim=0)
        y_true = torch.cat(y_true, dim=0)
        y_pred = y_pred.cpu().detach().numpy()
        y_true = y_true.cpu().detach().numpy()
        np.save('../picture/data/y_true_wo_GIN_{}.npy'.format(v), y_true)
        np.save('../picture/data/y_pred_wo_GIN_{}.npy'.format(v), y_pred)

        AUC, AUPR, F1, ACC = metrics_graph(y_true, y_pred)

        print('test loss: ', str(round(loss.item(), 4)))
        print('test auc: ' + str(round(AUC, 4)) +
              '  test aupr: ' + str(round(AUPR, 4)) +
              '  test f1:' + str(round(F1, 4)) +
              '  test acc: ' + str(round(ACC, 4)))
    return AUC, AUPR, F1, ACC


def main():
    start_time = time.time()
    args = arg_parse()
    set_random_seed(args.seed)
    print("data loading")
    drug_feature, mutation_feature, gexpr_feature, methylation_feature, data_new, \
                                        nb_celllines, nb_drugs = load_feature_data()
    c = 5
    train_loader, test_loader = gene_data_loader(drug_feature, mutation_feature,
                                 gexpr_feature, methylation_feature, data_new, args.batch_size, nb_celllines, c)
    for v in range(1):
        # train_loader, test_loader = gene_data_loader(drug_feature, mutation_feature,
        #                         gexpr_feature, methylation_feature, data_new, args.batch_size, nb_celllines, c, v)
        print("train dataset length: ", len(train_loader[v].dataset))
        print("test dataset length: ", len(test_loader[v].dataset))
        print("loading model")
        dim_mutation = mutation_feature.shape[-1]
        dim_express = gexpr_feature.shape[-1]
        dim_methylation = methylation_feature.shape[-1]
        model = TGSG(args, dim_mutation=dim_mutation, dim_express=dim_express, dim_methylation=dim_methylation)
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.BCELoss()  # 使用交叉熵损失函数
        print(model)

        log_folder = os.path.join(os.getcwd(), "../logs", model._get_name())
        if not os.path.exists(log_folder):
            os.makedirs(log_folder)
        # 加载日志数据信息
        fitlog.set_log_dir(log_folder)
        fitlog.add_hyper(args)
        fitlog.add_hyper_in_file(__file__)

        final_auc = 0
        final_aup = 0
        final_f1 = 0
        final_acc = 0
        print("{}-cv num:{} cv".format(c, v))
        for epoch in range(args.epochs):
            print('\nepoch: ' + str(epoch))
            # ================train=================
            print("begin train...")
            train(model, train_loader[v], criterion, optimizer)
            print("begin test")
            auc, aup, f1, acc = test(model, test_loader[v], criterion, v)
            fitlog.add_loss({'val': {'AUPR': aup}}, step=epoch)
            fitlog.add_metric({'val': {'AUC': auc}}, step=epoch)
            if auc > final_auc:
                final_auc = auc
                final_aup = aup
                final_f1 = f1
                final_acc = acc

        elapsed = time.time() - start_time
        print('-------------------------------------------------------------------------------')
        print('Elapsed time: ', round(elapsed, 4))
        print('Final_AUC: ' + str(round(final_auc, 4)) + '  Final_AUPR: ' + str(round(final_aup, 4)) +
              '  Final_F1: ' + str(round(final_f1, 4)) + '  Final_ACC: ' + str(round(final_acc, 4)))
        print('--------------------------------------------------------------------------------')
        PATH = '../model_saved/model_dict_model_example' + str(v) + '.pth'
        # torch.save(model.state_dict(), PATH)
        torch.save({'model_state_dict': model.state_dict()}, PATH)


if __name__ == "__main__":
    main()
