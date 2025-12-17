import math
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, precision_recall_curve, accuracy_score, roc_curve
from torch_geometric.data import Data, InMemoryDataset
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch


def uniform(size, tensor):
    if tensor is not None:
        bound = 1.0 / math.sqrt(size)
        tensor.data.uniform_(-bound, bound)


def kaiming_uniform(tensor, fan, a):
    if tensor is not None:
        bound = math.sqrt(6 / ((1 + a**2) * fan))
        tensor.data.uniform_(-bound, bound)


def glorot(tensor):
    if tensor is not None:
        stdv = math.sqrt(6.0 / (tensor.size(-2) + tensor.size(-1)))
        tensor.data.uniform_(-stdv, stdv)


def glorot_orthogonal(tensor, scale):
    if tensor is not None:
        torch.nn.init.orthogonal_(tensor.data)
        scale /= ((tensor.size(-2) + tensor.size(-1)) * tensor.var())
        tensor.data *= scale.sqrt()


def zeros(tensor):
    if tensor is not None:
        tensor.data.fill_(0)


def ones(tensor):
    if tensor is not None:
        tensor.data.fill_(1)


def normal(tensor, mean, std):
    if tensor is not None:
        tensor.data.normal_(mean, std)


def reset(nn):
    def _reset(item):
        if hasattr(item, 'reset_parameters'):
            item.reset_parameters()
    if nn is not None:
        if hasattr(nn, 'children') and len(list(nn.children())) > 0:
            for item in nn.children():
                _reset(item)
        else:
            _reset(nn)


def metrics_graph(yt, yp):
    precision, recall, _, = precision_recall_curve(yt, yp)
    aupr = -np.trapz(precision, recall)
    fpr, tpr, _ = roc_curve(yt, yp)
    auc = roc_auc_score(yt, yp)
    # plt.figure()
    # plt.plot(fpr, tpr, color='darkorange', lw=2, label='AUC:%0.4f' % auc)
    # plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    # plt.xlim([-0.1, 1.05])
    # plt.ylim([-0.1, 1.05])
    # plt.xlabel('False Positive Rate')
    # plt.ylabel('True Positive Rate')
    # plt.legend(loc='lower right')
    # plt.savefig('../picture/ROC/roc.png')
    #
    # plt.figure()
    # plt.plot(recall, precision, color='red', lw=2, label='AUPR:%0.4f' % aupr)
    # plt.xlim([0, 1])
    # plt.ylim([0, 1])
    # plt.xlabel('Recall')
    # plt.ylabel('Precision')
    # plt.legend(loc=0)
    # plt.savefig('../picture/ROC/aupr.png')

    # ---f1,acc,recall, specificity, precision
    real_score = np.mat(yt)
    predict_score = np.mat(yp)
    sorted_predict_score = np.array(sorted(list(set(np.array(predict_score).flatten()))))
    sorted_predict_score_num = len(sorted_predict_score)
    thresholds = sorted_predict_score[np.int32(sorted_predict_score_num * np.arange(1, 1000) / 1000)]
    thresholds = np.mat(thresholds)
    thresholds_num = thresholds.shape[1]
    predict_score_matrix = np.tile(predict_score, (thresholds_num, 1))
    negative_index = np.where(predict_score_matrix < thresholds.T)
    positive_index = np.where(predict_score_matrix >= thresholds.T)
    predict_score_matrix[negative_index] = 0
    predict_score_matrix[positive_index] = 1
    TP = predict_score_matrix.dot(real_score.T)
    FP = predict_score_matrix.sum(axis=1) - TP
    FN = real_score.sum() - TP
    TN = len(real_score.T) - TP - FP - FN
    tpr = TP / (TP + FN)
    recall_list = tpr
    precision_list = TP / (TP + FP)
    f1_score_list = 2 * TP / (len(real_score.T) + TP - TN)
    accuracy_list = (TP + TN) / len(real_score.T)
    specificity_list = TN / (TN + FP)
    max_index = np.argmax(f1_score_list)
    f1_score = f1_score_list[max_index]
    accuracy = accuracy_list[max_index]
    specificity = specificity_list[max_index]
    recall = recall_list[max_index]
    precision = precision_list[max_index]
    return auc, aupr, f1_score[0, 0], accuracy[0, 0]  # recall[0, 0], specificity[0, 0], precision[0, 0]


def set_random_seed(seed, deterministic=True):
    """Set random seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # 在生成随机数是,确保每次运行py文件时,生成的随机数都是固定的.
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # 设置使用非确定性算法



class Node:
    def __init__(self, name, serial_number, node_type):
        self.name = name
        self.response_list = []     # 其中元素为Drug_Cell_Response类型, 是与该节点的关联对
        self.similarity_list = []  # 节点相似性  其中元素为drug_drug_sim / cell_cell_sim
        self.serial_number = serial_number
        self.embedded_vector = []
        self.node_type = node_type


class Drug(Node):
    def __init__(self, Drug_name, Serial_number, Node_type):
        Node.__init__(self, Drug_name, Serial_number, Node_type)


class Cell(Node):
    def __init__(self, Cell_name, Serial_number, Node_type):
        Node.__init__(self, Cell_name, Serial_number, Node_type)


class Drug_Cell_Response:
    def __init__(self, drug, cell, label, key=None):
        self.drug = drug
        self.cell = cell
        # if label == -1:
        #     self.label = 0
        # elif label == 1:
        #     self.label = 1
        self.label = label
        self.key = key


class Drug_Cell_Response_dataset_InMemory(InMemoryDataset):
    def __init__(self, root, response_list=None, hop=None, response_list_forGenerate=None, response_list_cannotUse=None, transform=None, pre_trainform=None):
        self.response_list = response_list
        self.hop = hop
        self.sum_node = 0
        self.response_list_forGenerate = response_list_forGenerate
        self.response_list_cannotUse = response_list_cannotUse
        super(Drug_Cell_Response_dataset_InMemory, self).__init__(root, transform, pre_trainform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):  # 返回一个列表，该列表存储着原始数据文件的文件名
        return []

    @property
    def processed_file_names(self):  # 返回一个列表，该列表存储着已处理数据文件的文件名
        return ['data.pt']

    def download(self):  # 下载数据集原始文件到raw_dir
        # Download to `self.raw_dir`.
        pass

    def process(self):
        """处理数据"""
        if self.response_list is not None and self.hop is not None:
            num_data = len(self.response_list_forGenerate)
            print("the number of samples: {}".format(num_data))
            data_list = []
            count = 0
            for response in tqdm(self.response_list, desc='dataset Constructing'):
                response_key = (response.drug.serial_number, response.cell.serial_number)
                if response_key in self.response_list_forGenerate:
                    data = self.local_subgraph_generation(response, self.hop)
                    data_list.append(data)
                    count = count + 1
                    if count % 100 == 0:
                        print(f'{count}/{num_data}')
                        print(f'average node number = {self.sum_node / count}')
            if self.pre_filter is not None:
                data_list = [data for data in data_list if self.pre_filter(data)]

            if self.pre_transform is not None:
                data_list = [self.pre_transform(data) for data in data_list]

            data, slices = self.collate(data_list)
            print(f'average node number = {self.sum_node / count}')
            torch.save((data, slices), self.processed_paths[0])

    def local_subgraph_generation(self, response, hop):
        """构建子图, 传进来的是一个关联对,根据这一对关联对,取出关联对中drug和cell连带的边和节点,来构建一个子图"""
        x = []
        edge_index = [[], []]
        # 子图中每个节点都有一个serial number 和 structural label

        # 节点序列号与子图序列号的映射存储 可以用来判断节点属于那个子图
        node_serial_number_to_subgraph_serial_number_dict = {}
        #  子图序列号与节点 可以判断一个子图包含哪些节点
        subgraph_serial_number_to_node_dict = {}
        # 局部子图中边的集合
        response_serial_number_edge = set()
        response_serial_number_edge.add((response.drug.serial_number, response.cell.serial_number))

        subgraph_serial_number = 0      # 子图序列号
        #  将关联对中的drug节点添加至子图,并将其设为0号序列
        node_serial_number_to_subgraph_serial_number_dict[response.drug.serial_number] = subgraph_serial_number
        subgraph_serial_number_to_node_dict[subgraph_serial_number] = response.drug

        subgraph_serial_number = subgraph_serial_number + 1
        # 将关联对中的cell节点添加至子图,并将其设为1号序列
        node_serial_number_to_subgraph_serial_number_dict[response.cell.serial_number] = subgraph_serial_number
        subgraph_serial_number_to_node_dict[subgraph_serial_number] = response.cell
        subgraph_serial_number = subgraph_serial_number + 1
        drug_adj_num = 0
        cell_adj_num = 0
        # 取出关联对中与drug有连接的边 由一个drug出发,按照与其相连的边,寻找其相连的节点
        for response_temp in response.drug.response_list:           # 一个drug有多少个关联
            if drug_adj_num == 200:
                break
            drug_adj_num += 1
            response_temp_key = (response_temp.drug.serial_number, response_temp.cell.serial_number)
            if response_temp_key not in self.response_list_cannotUse:
                # 其相关联的边不在测试集中 则将其收录到子图的边集合中
                response_serial_number_edge.add(response_temp_key)
                if response_temp.cell.serial_number not in node_serial_number_to_subgraph_serial_number_dict.keys():
                    node_serial_number_to_subgraph_serial_number_dict[response_temp.cell.serial_number] = subgraph_serial_number
                    subgraph_serial_number_to_node_dict[subgraph_serial_number] = response_temp.cell
                    subgraph_serial_number = subgraph_serial_number + 1

        for response_temp in response.cell.response_list:           # 一个cell有多少个关联
            if cell_adj_num == 200:
                break
            cell_adj_num += 1
            response_temp_key = (response_temp.drug.serial_number, response_temp.cell.serial_number)
            if response_temp_key not in self.response_list_cannotUse:
                response_serial_number_edge.add(response_temp_key)
                if response_temp.drug.serial_number not in node_serial_number_to_subgraph_serial_number_dict.keys():
                    node_serial_number_to_subgraph_serial_number_dict[response_temp.drug.serial_number] = subgraph_serial_number
                    subgraph_serial_number_to_node_dict[subgraph_serial_number] = response_temp.drug
                    subgraph_serial_number = subgraph_serial_number + 1

        # 两个for循环之后就将drug cell相关联的边和节点收录到相应的字典中
        # 构造edge_list
        for response_serial_number_pair in response_serial_number_edge:
            node1_subgraph_serial_number = node_serial_number_to_subgraph_serial_number_dict[response_serial_number_pair[0]]
            node2_subgraph_serial_number = node_serial_number_to_subgraph_serial_number_dict[response_serial_number_pair[1]]
            edge_index[0].append(node1_subgraph_serial_number)
            edge_index[1].append(node2_subgraph_serial_number)
            edge_index[0].append(node2_subgraph_serial_number)
            edge_index[1].append(node1_subgraph_serial_number)

        for i in range(len(subgraph_serial_number_to_node_dict.keys())):
            node_temp = subgraph_serial_number_to_node_dict[i]
            vector = []
            if i == 0 or i == 1:    # 0号和1号为起始的drug节点和cell节点
                vector.append(0)
            else:                   # 除了0号和1号,其他均为它们俩的1hop节点
                vector.append(1)
            for v in node_temp.embedded_vector:
                vector.append(float(v))
            x.append(vector)

        self.sum_node += len(x)
        x = torch.tensor(x, dtype=torch.float32)
        y = response.label
        y = torch.tensor(y, dtype=torch.int64)
        edge_index = torch.tensor(edge_index, dtype=torch.long)
        data = Data(x=x, y=y, edge_index=edge_index)
        return data


class Drug_Cell_Response_Similarity_dataset_InMemory(InMemoryDataset):
    def __init__(self, root, cell_nodes=None, drug_nodes=None, data_set=None, hop=None,
                 response_list_cannotUse=None, response_list_Use=None, transform=None, pre_trainform=None):
        self.data_set = data_set
        self.cell_nodes_list = cell_nodes
        self.drug_nodes_list = drug_nodes
        self.hop = hop
        self.sum_node = 0
        self.cannotUse = response_list_cannotUse
        self.Use = response_list_Use
        super(Drug_Cell_Response_Similarity_dataset_InMemory, self).__init__(root, transform, pre_trainform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):  # 返回一个列表，该列表存储着原始数据文件的文件名
        return []

    @property
    def processed_file_names(self):  # 返回一个列表，该列表存储着已处理数据文件的文件名
        return ['data.pt']

    def download(self):  # 下载数据集原始文件到raw_dir
        # Download to `self.raw_dir`.
        pass

    def process(self):
        """处理数据"""
        if self.data_set is not None and self.hop is not None:
            num_data = len(self.data_set)
            print("the number of samples: {}".format(num_data))
            data_list = []
            count = 0
            for response in tqdm(self.data_set, desc='dataset Constructing'):
                if (response[0], response[1] + 561) in self.Use:
                    data = self.local_subgraph_generation(response, self.hop)
                    data_list.append(data)
                    count = count + 1
                    if count % 10000 == 0:
                        print(f'{count}/{num_data}')
                        print(f'average node number = {self.sum_node / count}')
            if self.pre_filter is not None:
                data_list = [data for data in data_list if self.pre_filter(data)]

            if self.pre_transform is not None:
                data_list = [self.pre_transform(data) for data in data_list]

            data, slices = self.collate(data_list)
            print(f'average node number = {self.sum_node / count}')
            torch.save((data, slices), self.processed_paths[0])


    def local_subgraph_generation(self, response, hop):
        """构建子图, 传进来的是一个关联对,根据这一对关联对,取出关联对中drug和cell连带的边和节点,来构建一个子图"""
        x = []
        edge_index = [[], []]
        # 子图中每个节点都有一个serial number 和 structural label
        # 节点序列号与子图序列号的映射存储 可以用来判断节点属于那个子图
        node_serial_number_to_subgraph_serial_number_dict = {}
        #  子图序列号与节点 可以判断一个子图包含哪些节点
        subgraph_serial_number_to_node_dict = {}
        # 局部子图中边的集合
        response_serial_number_edge = set()
        # 子图序列号
        subgraph_serial_number = 0
        # 获取关联对中的drug 和cell
        temp_drug = self.drug_nodes_list[response[1]]
        temp_cell = self.cell_nodes_list[response[0]]
        label = response[2]
        # 先将主关联对添加到子图中
        response_serial_number_edge.add((temp_cell.serial_number, temp_drug.serial_number))
        # 节点本身的序列号与子图中的序列号进行映射
        node_serial_number_to_subgraph_serial_number_dict[temp_drug.serial_number] = subgraph_serial_number
        subgraph_serial_number_to_node_dict[subgraph_serial_number] = temp_drug
        subgraph_serial_number = subgraph_serial_number + 1

        node_serial_number_to_subgraph_serial_number_dict[temp_cell.serial_number] = subgraph_serial_number
        subgraph_serial_number_to_node_dict[subgraph_serial_number] = temp_cell
        subgraph_serial_number = subgraph_serial_number + 1

        # 添加附属节点  2 * (10 关联节点  10个相似节点) = 20 + 20 + 2 = 42
        # 添加drug关联节点
        # if label == 1:
        for temp_response_node in temp_drug.response_pos_list:
            temp_response_key = (temp_response_node.serial_number, temp_drug.serial_number)
            # if temp_response_key not in self.cannotUse and temp_response_key in self.Use:
            #     self.Use.remove(temp_response_key)
            if temp_response_key not in self.Use:
                response_serial_number_edge.add(temp_response_key)
                if temp_response_node.serial_number not in node_serial_number_to_subgraph_serial_number_dict.keys():
                    node_serial_number_to_subgraph_serial_number_dict[
                        temp_response_node.serial_number] = subgraph_serial_number
                    subgraph_serial_number_to_node_dict[subgraph_serial_number] = temp_response_node
                    subgraph_serial_number += 1
        # else:
        for temp_response_node in temp_drug.response_neg_list:
            temp_response_key = (temp_response_node.serial_number, temp_drug.serial_number)
            # if temp_response_key not in self.cannotUse and temp_response_key in self.Use:
            if temp_response_key not in self.Use:
                # self.Use.remove(temp_response_key)
                response_serial_number_edge.add(temp_response_key)
                if temp_response_node.serial_number not in node_serial_number_to_subgraph_serial_number_dict.keys():
                    node_serial_number_to_subgraph_serial_number_dict[
                        temp_response_node.serial_number] = subgraph_serial_number
                    subgraph_serial_number_to_node_dict[subgraph_serial_number] = temp_response_node
                    subgraph_serial_number += 1
        # 添加drug相似性节点
        for temp_similarity_node in temp_drug.similarity_list:
            temp_similarity_key = (temp_drug.serial_number, temp_similarity_node.serial_number)
            response_serial_number_edge.add(temp_similarity_key)
            if temp_similarity_node.serial_number not in node_serial_number_to_subgraph_serial_number_dict.keys():
                node_serial_number_to_subgraph_serial_number_dict[temp_similarity_node.serial_number] = subgraph_serial_number
                subgraph_serial_number_to_node_dict[subgraph_serial_number] = temp_similarity_node
                subgraph_serial_number += 1


        # 添加cell关联节点
        # if label == 1:
        for temp_response_node in temp_cell.response_pos_list:
            temp_response_key = (temp_cell.serial_number, temp_response_node.serial_number)
            # if temp_response_key not in self.cannotUse and temp_response_key in self.Use:
            #     self.Use.remove(temp_response_key)
            if temp_response_key not in self.Use:
                response_serial_number_edge.add(temp_response_key)
                if temp_response_node.serial_number not in node_serial_number_to_subgraph_serial_number_dict.keys():
                    node_serial_number_to_subgraph_serial_number_dict[
                        temp_response_node.serial_number] = subgraph_serial_number
                    subgraph_serial_number_to_node_dict[subgraph_serial_number] = temp_response_node
                    subgraph_serial_number += 1
        # else:
        for temp_response_node in temp_cell.response_neg_list:
            temp_response_key = (temp_cell.serial_number, temp_response_node.serial_number)
            # if temp_response_key not in self.cannotUse and temp_response_key in self.Use:
            #     self.Use.remove(temp_response_key)
            if temp_response_key not in self.Use:
                response_serial_number_edge.add(temp_response_key)
                if temp_response_node.serial_number not in node_serial_number_to_subgraph_serial_number_dict.keys():
                    node_serial_number_to_subgraph_serial_number_dict[
                        temp_response_node.serial_number] = subgraph_serial_number
                    subgraph_serial_number_to_node_dict[subgraph_serial_number] = temp_response_node
                    subgraph_serial_number += 1

        # 添加cell相似性节点
        for temp_similarity_node in temp_cell.similarity_list:
            temp_similarity_key = (temp_cell.serial_number, temp_similarity_node.serial_number)
            response_serial_number_edge.add(temp_similarity_key)
            if temp_similarity_node.serial_number not in node_serial_number_to_subgraph_serial_number_dict.keys():
                node_serial_number_to_subgraph_serial_number_dict[temp_similarity_node.serial_number] = subgraph_serial_number
                subgraph_serial_number_to_node_dict[subgraph_serial_number] = temp_similarity_node
                subgraph_serial_number += 1

        # 子图中记录节点对应的序列号
        for response_serial_number_pair in response_serial_number_edge:
            node1_subgraph_serial_number = node_serial_number_to_subgraph_serial_number_dict[
                response_serial_number_pair[0]]
            node2_subgraph_serial_number = node_serial_number_to_subgraph_serial_number_dict[
                response_serial_number_pair[1]]
            edge_index[0].append(node1_subgraph_serial_number)
            edge_index[1].append(node2_subgraph_serial_number)
            edge_index[0].append(node2_subgraph_serial_number)
            edge_index[1].append(node1_subgraph_serial_number)

        for i in range(len(subgraph_serial_number_to_node_dict.keys())):
            node_temp = subgraph_serial_number_to_node_dict[i]
            vector = []
            if i == 0 or i == 1:  # 0号和1号为起始的drug节点和cell节点
                vector.append(0)
            else:  # 除了0号和1号,其他均为它们俩的1hop节点
                vector.append(1)
            for v in node_temp.embedded_vector:
                vector.append(float(v))
            x.append(vector)

        self.sum_node += len(x)
        x = torch.tensor(x, dtype=torch.float32)
        y = response[2]
        y = torch.tensor(y, dtype=torch.int64)
        edge_index = torch.tensor(edge_index, dtype=torch.long)
        data = Data(x=x, y=y, edge_index=edge_index)
        return data



def exam_set_allInteractionKey_train_test(set_interactionKey_train, set_interactionKey_test):
    if len(set_interactionKey_train & set_interactionKey_test) != 0:
        raise Exception('训练集和测试集有重合')


class MyDataset(Dataset):
    def __init__(self, drug_dict, cell_dict, response_index, device):
            super(MyDataset, self).__init__()
            self.drug = drug_dict
            self.cell = cell_dict
            self.Cell_line_name = response_index[:, 0]
            self.drug_name = response_index[:, 1]
            self.label = response_index[:, 2]
            # self.edge_index = torch.tensor(edge_index, dtype=torch.long)
            self.drug_list = []
            for i in range(len(drug_dict)):
                data_mol = drug_dict[i]
                features, edge_index = data_mol[0], data_mol[1]
                pro_data = Data(x=torch.Tensor(features), edge_index=torch.LongTensor(edge_index))
                pro_data.x = pro_data.x.to(device)
                self.drug_list.append(pro_data)

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        return self.cell[self.Cell_line_name[index]], self.drug_list[self.drug_name[index]], self.label[index]


class MyDatasetPro(Dataset):
    def __init__(self, response_index):
        super(MyDatasetPro, self).__init__()
        self.response_index = response_index

    def __len__(self):
        return len(self.response_index)

    def __getitem__(self, item):
        return self.response_index[item]


def _collate(samples):
    cells, drugs, labels = map(list, zip(*samples))
    cells = torch.vstack(cells)
    batch_drug = Batch.from_data_list([data for data in drugs])
    labels = torch.tensor(labels).type(torch.FloatTensor)
    return cells, batch_drug, labels



def exam_set_allInteractionKey_train_test(set_interactionKey_train, set_interactionKey_test):
    if len(set_interactionKey_train & set_interactionKey_test) != 0:
        raise Exception('训练集和测试集有重合')


def div_list(ls, n):
    """将列表分批次"""
    ls_len = len(ls)
    j = ls_len // n  # 整数除法，返回一个不大于结果的最大整数
    ls_return = []
    for i in range(0, (n-1)*j, j):
        ls_return.append(ls[i:i+j])
    ls_return.append(ls[(n-1)*j:])
    return ls_return

