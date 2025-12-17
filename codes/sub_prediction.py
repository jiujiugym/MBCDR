from utils import Drug_Cell_Response_dataset_InMemory, Drug_Cell_Response_Similarity_dataset_InMemory
import sys
import os.path as osp
import os
import time
import random
from torch_geometric.data.data import Data
from torch_geometric.data.dataset import Dataset
from torch_geometric.data.in_memory_dataset import InMemoryDataset
from tqdm import tqdm
from models import SubGraphNet
from torch_geometric.data import DataLoader
from utils import metrics_graph
from torch_geometric.nn import GCNConv, TopKPooling, SAGEConv, EdgePooling
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from sklearn.metrics import roc_auc_score, precision_recall_curve, accuracy_score, f1_score, auc
import torch
import torch.nn.functional as F
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="generate_dataset.")
    parser.add_argument('--fold', default=5, type=int, help='this is part of cross validation, the ith fold')
    parser.add_argument('--epochs', default=100, type=int, help='number of training epoch')
    parser.add_argument('--hopNumber', default=1, type=int, help='hop number of subgraph')
    parser.add_argument('--node2vecWindowSize', default=5, type=int, help='node2vec window size')
    parser.add_argument('--lr', default=0.0001, type=float, help='Initial learning rate')
    parser.add_argument('--l2WeightDecay', default=0.00001, type=float, help='L2 weight')
    parser.add_argument('--batchSize', default=200, type=int, help='batch size')
    parser.add_argument('--hidden_dim', default=128, type=int, help='model hidden layer size')

    return parser.parse_args()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
saving_path = '../model_saved'
if not osp.exists(saving_path):
    print(f'创建文件夹：{saving_path}')
    os.makedirs(saving_path)


def train(model, loader, criterion, optimizer):
    model.train()
    loss_all = 0
    train_true = []
    train_pred = []
    for idx, data in tqdm(enumerate(loader)):
        data = data.to(device)
        optimizer.zero_grad()
        output = model(data)        # 通过将output和data.y 转为detach().numpy  可使用precision_recall_curve, accuracy_score计算值
        # data.y = data.y.long()                      # 在构建数据时已经修改过了
        loss = criterion(output, data.y)       # 损失函数也可使用交叉熵函数
        loss.backward()
        # loss_all += data.num_graphs * loss.item()
        loss_all += loss.item()
        optimizer.step()
        train_pred.append(output.max(dim=1)[1])
        train_true.append(data.y)
        # if idx % 5 == 0:
        #     print("{} batch loss: {}".format(idx, loss.item()))
    train_pred = torch.cat(train_pred, dim=0)
    train_true = torch.cat(train_true, dim=0)
    train_pred = train_pred.detach().numpy()
    train_true = train_true.detach().numpy()
    AUC = roc_auc_score(train_true, train_pred)
    pre, recall, thre = precision_recall_curve(train_true, train_pred)
    AUPR = auc(recall, pre)
    F1 = f1_score(train_true, train_pred)
    ACC = accuracy_score(train_true, train_pred)
    return loss_all / len(loader), AUC, AUPR, F1, ACC


def test(model, loader, criterion):
    model.eval()
    loss_all = 0
    test_true = []
    test_pred = []
    with torch.no_grad():
        for idx, data in tqdm(enumerate(loader)):
            data = data.to(device)
            output = model(data)
            loss = criterion(output, data.y)  # 损失函数也可使用交叉熵函数
            # loss.backward()
            loss_all += loss.item()
            test_pred.append(output.max(dim=1)[1])
            test_true.append(data.y)
            # if idx % 5 == 0:
            #     print("{} batch loss: {}".format(idx, loss.item()))
        test_pred = torch.cat(test_pred, dim=0)
        test_true = torch.cat(test_true, dim=0)
        test_pred = test_pred.detach().numpy()
        test_true = test_true.detach().numpy()
        AUC = roc_auc_score(test_true, test_pred)
        pre, recall, thre = precision_recall_curve(test_true, test_pred)
        AUPR = auc(recall, pre)
        F1 = f1_score(test_true, test_pred)
        ACC = accuracy_score(test_true, test_pred)
        return loss_all / len(loader), AUC, AUPR, F1, ACC


def Accuracy_Precision_Sensitivity_Specificity_MCC(model, loader, device):
    model.eval()
    TP = 0
    TN = 0
    FP = 0
    FN = 0
    for data in loader:
        data = data.to(device)
        pred = model(data).max(dim=1)[1]
        for index in range(len(pred)):
            if pred[index] == 1 and data.y[index] == 1:
                TP += 1
            elif pred[index] == 1 and data.y[index] == 0:
                FP += 1
            elif pred[index] == 0 and data.y[index] == 1:
                FN += 1
            else:
                TN += 1
    print('TP: %d, FN: %d, TN: %d, FP: %d' % (TP, FN, TN, FP))
    if (TP + TN + FP + FN) != 0:
        Accuracy = (TP + TN) / (TP + TN + FP + FN)
    else:
        Accuracy = 0
    if (TP + FP) != 0:
        Precision = (TP) / (TP + FP)
    else:
        Precision = 0
    if (TP + FN) != 0:
        Sensitivity = (TP) / (TP + FN)
    else:
        Sensitivity = 0
    if (((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) ** 0.5) != 0:
        MCC = (TP * TN - FP * FN) / (((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) ** 0.5)
    else:
        MCC = 0
    if (FP + TN) != 0:
        Specificity = TN / (FP + TN)
    else:
        Specificity = 0
    return Accuracy, Precision, Sensitivity, Specificity, MCC


def main():
    args = parse_args()
    # train_dataset_path = '../data/dataset/_inMemory_train'
    # test_dataset_path = '../data/dataset/_inMemory_test'
    # train_dataset = Drug_Cell_Response_dataset_InMemory(root=train_dataset_path)
    # test_dataset = Drug_Cell_Response_dataset_InMemory(root=test_dataset_path)
    train_dataset_path = '../data/dataset_new/_inMemory_train'
    test_dataset_path = '../data/dataset_new/_inMemory_test'
    train_dataset = Drug_Cell_Response_Similarity_dataset_InMemory(root=train_dataset_path)
    test_dataset = Drug_Cell_Response_Similarity_dataset_InMemory(root=test_dataset_path)
    print('number of samples in training dataset：', len(train_dataset))
    print('number of samples in testing dataset：', len(test_dataset))

    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=args.batchSize)
    test_loader = DataLoader(test_dataset, shuffle=True, batch_size=args.batchSize)

    model = SubGraphNet(train_dataset.num_node_features, args.hidden_dim)
    # model = SubGraphNet(test_dataset.num_node_features, args.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2WeightDecay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.95)
    criterion = torch.nn.CrossEntropyLoss()
    # criterion = F.nll_loss()
    # MCC_max = -1  # 马修斯相关系数
    # epoch_MCC_max = 0
    # ACC_MCC_max = 0
    # Pre_MCC_max = 0
    # Sen_MCC_max = 0
    # Spe_MCC_max = 0
    loss_last = float('inf')
    best_test_auc = 0
    best_test_aupr = 0
    best_test_f1 = 0
    best_test_acc = 0
    for epoch in range(args.epochs):

        print('\nepoch: ' + str(epoch))
        print("============================begin train================================")
        train_loss, AUC, AUPR, F1, ACC = train(model, train_loader, criterion, optimizer)
        print('train loss: ', str(round(train_loss, 4)))
        print('train auc: ' + str(round(AUC, 4)) +
              '  train aupr: ' + str(round(AUPR, 4)) +
              '  train f1:' + str(round(F1, 4)) +
              '  train acc: ' + str(round(ACC, 4)))
        # loss增大时,降低学习率
        if train_loss > loss_last:
            scheduler.step()
        loss_last = train_loss
        print("==============================begin test==============================")
        test_loss, test_auc, test_aupr, test_f1, test_acc = test(model, test_loader, criterion)
        print('test loss: ', str(round(test_loss, 4)))
        print('test auc: ' + str(round(test_auc, 4)) +
              '  test aupr: ' + str(round(test_aupr, 4)) +
              '  test f1:' + str(round(test_f1, 4)) +
              '  test acc: ' + str(round(test_acc, 4)))
        if test_auc > best_test_auc:
            best_test_auc = test_auc
            best_test_aupr = test_aupr
            best_test_f1 = test_f1
            best_test_acc = test_acc
    print("============================test result======================================= ")
    print('test auc: ' + str(round(best_test_auc, 4)) +
          '  test aupr: ' + str(round(best_test_aupr, 4)) +
          '  test f1:' + str(round(best_test_f1, 4)) +
          '  test acc: ' + str(round(best_test_acc, 4)))

        # 训练中评价模型，监视训练过程中的模型变化, 并且每5epoch写入文件
        # if (epoch + 1) % 5 == 0 and epoch != args.epochs - 1:
            # Accuracy, Precision, Sensitivity, Specificity, MCC = \
            #     Accuracy_Precision_Sensitivity_Specificity_MCC(model, train_loader, device)
            # output = 'Epoch: {:03d}, training dataset, Accuracy: {:.5f}, Precision: {:.5f}, ' \
            #          'Sensitivity: {:.5f}, Specificity: {:.5f}, MCC: {:.5f}'.format(epoch + 1, Accuracy,
            #             Precision, Sensitivity, Specificity, MCC)
            # print(output)
        #
            # Accuracy, Precision, Sensitivity, Specificity, MCC = \
            #     Accuracy_Precision_Sensitivity_Specificity_MCC(model, test_loader, device)
            # output = 'Epoch: {:03d}, testing dataset, Accuracy: {:.5f}, Precision: {:.5f}, ' \
            #          'Sensitivity: {:.5f}, Specificity: {:.5f}, MCC: {:.5f}'.format(epoch + 1, Accuracy,
            #             Precision, Sensitivity, Specificity, MCC)
            # print(output)
        #
        #     if MCC > MCC_max:
        #         MCC_max = MCC
        #         epoch_MCC_max = epoch+1
        #         ACC_MCC_max = Accuracy
        #         Pre_MCC_max = Precision
        #         Sen_MCC_max = Sensitivity
        #         Spe_MCC_max = Specificity
        #     network_model_path = saving_path + f'/model_{args.fold}_fold/{epoch+1}'
        #     torch.save(model.state_dict(), network_model_path)





if __name__ == "__main__":
    main()
