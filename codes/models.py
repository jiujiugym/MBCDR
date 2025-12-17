import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from utils import *
from torch_geometric.nn import GINConv, JumpingKnowledge, SAGEConv, TopKPooling, GATConv
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from GCNConv import GCNConv

EPS = 1e-15


class DnnCell(nn.Module):
    def __init__(self, dim_mutation, dim_express, dim_methylation, output_dim, use_mutation=True, use_express=True, use_methylation=True):
        super(DnnCell, self).__init__()
        self.use_mutation = use_mutation
        self.use_express = use_express
        self.use_methylation = use_methylation
        self.dim_mutation = dim_mutation
        self.dim_express = dim_express
        self.dim_methylation = dim_methylation
        self.output_dim = output_dim        # 设置为 256

        # -------mut_layer   突变层
        self.cov_mutation_1 = nn.Conv2d(1, 50, (1, 700), stride=(1, 5))  # 输入1  输出50 卷积核 (1, 700) 步长 (1, 5)
        self.cov_mutation_2 = nn.Conv2d(50, 30, (1, 5), stride=(1, 2))  # 输入50  输出30 卷积核 (1, 5) 步长 (1, 2)
        self.flatten_mutation = nn.Flatten()
        self.fc_mutation = nn.Linear(2010, 512)     # 修改前(2010, 512) 修改后 第一层卷积核大小为500 (2040, 512)
        self.fc2_mutation = nn.Linear(512, self.output_dim)

        # -------express_layer  基因表达层
        self.fc_express_1 = nn.Linear(self.dim_express, 256)
        self.batch_express_1 = nn.BatchNorm1d(256)
        self.fc_express_2 = nn.Linear(256, self.output_dim)         # (256,128)

        # -------methylation_layer    甲基化层
        self.fc_methylation_1 = nn.Linear(self.dim_methylation, 256)  # in 808 256
        self.batch_methylation_1 = nn.BatchNorm1d(256)
        self.fc_methylation_2 = nn.Linear(256, self.output_dim)         # (256, 128)

        # --------concatenate three layer
        self.fc_three_con = nn.Linear(self.output_dim * 3, self.output_dim)

        self.batch_three_con = nn.BatchNorm1d(self.output_dim)
        self.drop_three_con = nn.Dropout(p=0.2)
        self.reset_para()

    def reset_para(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        return

    def forward(self, cell_feature):
        # 突变层处理
        mutation_data = cell_feature[:, :self.dim_mutation]
        express_data = cell_feature[:, self.dim_mutation:self.dim_mutation + self.dim_express]
        methylation_data = cell_feature[:, self.dim_mutation + self.dim_express:]
        mutation_data = torch.unsqueeze(mutation_data, dim=1)
        mutation_data = torch.unsqueeze(mutation_data, dim=1)
        if self.use_mutation:
            x_mutation = torch.tanh(self.cov_mutation_1(mutation_data))     # [561,1,1,34673]经过卷积 [561,50,1,6795]
            x_mutation = F.max_pool2d(x_mutation, (1, 5))                   # [561,50,1,1359]
            x_mutation = F.relu(self.cov_mutation_2(x_mutation))            # [561,30,1,678]
            x_mutation = F.max_pool2d(x_mutation, (1, 10))                  # [561,30,1,67]
            x_mutation = self.flatten_mutation(x_mutation)                  # [561, 2010]
            x_mutation = F.relu(self.fc_mutation(x_mutation))               # [561, 512]
            x_mutation = F.relu(self.fc2_mutation(x_mutation))              # [561, self.output_dim]

        # 表达层处理
        if self.use_express:
            x_express = torch.tanh(self.fc_express_1(express_data))         # [561,697] -> [561, 256]
            x_express = self.batch_express_1(x_express)
            x_express = torch.dropout(x_express, 0.15, train=False)
            x_express = F.relu(self.fc_express_2(x_express))                # [561,256] -> [561, output_dim]

        # 甲基化层
        if self.use_methylation:
            x_methylation = torch.tanh(self.fc_methylation_1(methylation_data))    # [561, 808]-> [561, 256]
            x_methylation = self.batch_methylation_1(x_methylation)
            x_methylation = torch.dropout(x_methylation, 0.15, train=False)
            x_methylation = F.relu(self.fc_methylation_2(x_methylation))       # [561, 256] -> [561, output_dim]

        # ------Concatenate representations of three omics  连接三个组学的表征
        if self.use_mutation is False:
            x_cell = torch.cat((x_express, x_methylation), 1)
        elif self.use_express is False:
            x_cell = torch.cat((x_mutation, x_methylation), 1)
        elif self.use_methylation is False:
            x_cell = torch.cat((x_express, x_mutation), 1)
        else:
            x_cell = torch.cat((x_mutation, x_express, x_methylation), 1)   # 三个特征进行拼接 [561, 256*3]
        # x_cell = F.relu(self.fc_three_con(x_cell))
        # x_cell = self.batch_three_con(x_cell)
        # x_cell = self.drop_three_con(x_cell)
        return x_cell                                                       # (561,256*3)


class GnnDrug(nn.Module):
    def __init__(self, layer_drug, dim_drug):
        super().__init__()
        self.layer_drug = layer_drug
        self.dim_drug = dim_drug        #
        self.JK = JumpingKnowledge('cat')
        # self.JK = JumpingKnowledge('max')
        self.conv_drug = torch.nn.ModuleList()  # ModuleList 为容器 以列表形式存储每一个模块
        self.bns_drug = torch.nn.ModuleList()
        self.top_pool = torch.nn.ModuleList()
        for i in range(self.layer_drug):
            if i:
                block = nn.Sequential(nn.Linear(self.dim_drug, self.dim_drug), nn.ReLU(),
                                      nn.Linear(self.dim_drug, self.dim_drug))
            else:
                block = nn.Sequential(nn.Linear(75, self.dim_drug), nn.ReLU(), nn.Linear(self.dim_drug, self.dim_drug))
            conv = GINConv(block)
            bn = torch.nn.BatchNorm1d(self.dim_drug)
            pool = TopKPooling(self.dim_drug, ratio=0.7)
            self.conv_drug.append(conv)
            self.bns_drug.append(bn)
            self.top_pool.append(pool)

    def forward(self, drug_x, drug_egde_index, drug_batch):
        x, edge_index, batch = drug_x, drug_egde_index, drug_batch

        x_drug_list = []
        x_drug_list_top = []
        for i in range(self.layer_drug):
            x = F.relu(self.conv_drug[i](x, edge_index))    # 75 -> dim_drug
            x = self.bns_drug[i](x)
            # x, edge_index, _, batch, _, _ = self.top_pool[i](x, edge_index, None, batch)
            x_drug_list.append(x)
            # x_drug_list_top.append(x)

        node_representation = self.JK(x_drug_list)  # 将每一层的输出进行融合(7015, 384)
        x_drug = gmp(node_representation, batch)  # batch 7015   考虑使用gap和gam拼接
        # JK_1 = JumpingKnowledge('lstm', channels=128, num_layers=4)
        # node_representation_1 = JK_1(x_drug_list)     # 经过的三层中每层128维 经过JK之后依旧是128 不变
        return x_drug                   # (222, 384)


# class Encoder(nn.Module):       # drug embedding
#     def __init__(self, in_channels, hidden_channels):
#         super(Encoder, self).__init__()
#         self.conv1 = GCNConv(in_channels, hidden_channels, cached=True)
#         self.prelu1 = nn.PReLU(hidden_channels)
#         # self.conv2 = GCNConv(hidden_channels, hidden_channels, cached=True)
#         # self.prelu2 = nn.PReLU(hidden_channels)
#
#
#     def forward(self, x, edge_index):
#         x = self.conv1(x, edge_index)
#         x = self.prelu1(x)
#         # x = self.conv2(x, edge_index)
#         # x = self.prelu2(x)
#         return x
#
#
# class Summary(nn.Module):
#     def __init__(self, ino, inn):
#         super(Summary, self).__init__()
#         self.fc1 = nn.Linear(ino + inn, 1)
#
#     def forward(self, xo, xn):
#         m = self.fc1(torch.cat((xo, xn), 1))        # feature  pos_z 拼接  xo [783, 256]  xn [783,100]
#         m = torch.tanh(torch.squeeze(m))
#         m = torch.exp(m) / (torch.exp(m)).sum()
#         x = torch.matmul(m, xn)         # (*, 1)
#         return x


class TGSGDRP(nn.Module):
    def __init__(self, args, dim_mutation, dim_express, dim_methylation, index):
        super().__init__()
        self.batch_size = args.batch_size  # 128
        self.layer_drug = args.layer_drug  # 3
        self.dim_drug = args.dim_drug  # 128
        self.dropout_ratio = args.dropout_ratio  # 0.2
        self.output_dim = args.output_dim       # 128
        self.dim_mutation = dim_mutation
        self.dim_express = dim_express
        self.dim_methylation = dim_methylation
        self.index = index
        self.hidden_channels = args.hidden_channels
        self.weight = Parameter(torch.Tensor(100, 100))   # [100, 100]
        # self.weight = Parameter(torch.Tensor(64, 64))  # [128, 128]
        self.fc = nn.Linear(self.output_dim, 64)
        self.fd = nn.Linear(self.output_dim, 64)
        # self.fc = nn.Sequential(
        #     nn.Linear(self.output_dim, 64),
        #     nn.ReLU(),
        #     nn.Dropout(p=self.output_dim),
        # )
        # self.fd = nn.Sequential(
        #     nn.Linear(self.output_dim, 64),
        #     nn.ReLU(),
        #     nn.Dropout(p=self.output_dim),
        # )
        self.act = nn.Sigmoid()


        # drug graph branch 输入维度128 输出维度128*3=384
        self.Gnn_Drug = GnnDrug(self.layer_drug, self.dim_drug)
        self.drug_emb = nn.Sequential(
            nn.Linear(self.dim_drug * self.layer_drug, self.output_dim),        # (222, 384) -> (222, 100)
            nn.ReLU(),
            nn.Dropout(p=self.dropout_ratio),
            nn.Linear(self.output_dim, 100),                            # (222, 100)
            nn.BatchNorm1d(100),
            nn.ReLU(),
        )

        # cell graph branch  dnn 输入维度256 输入维度 256*3
        self.DNN_Cell = DnnCell(self.dim_mutation, self.dim_express, self.dim_methylation, self.output_dim)
        self.cell_emb = nn.Sequential(
            nn.Linear(self.output_dim * 3, self.output_dim),
            nn.BatchNorm1d(self.output_dim),
            nn.ReLU(),
            nn.Linear(self.output_dim, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(),
        )
        # self.x_all_bn = nn.BatchNorm1d(128)
        # self.x_all_relu = nn.ReLU()
        # self.x_all_dropout = nn.Dropout(p=self.dropout_ratio)
        # self.encoder = Encoder(self.output_dim, 64)        # 输入维度(256, 100) 输出也为100
        # self.summary = Summary(self.output_dim, 28)        # Summary 中输入维度256+100 输出为100
        self.pro_bn = nn.BatchNorm1d(222)
        self.reset_parameters()

    def reset_parameters(self):
        # reset(self.encoder)
        # reset(self.summary)
        glorot(self.weight)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, drug_x, drug_egde_index, drug_batch, mutation_data, express_data, methylation_data, edge):
        # pos_edge = torch.from_numpy(edge[edge[:, 2] == 1, 0:2].T)  # 正样本  (2, 10447)
        # neg_edge = torch.from_numpy(edge[edge[:, 2] == -1, 0:2].T)  # 负样本 (2, 80068)

        x_drug = self.Gnn_Drug(drug_x, drug_egde_index, drug_batch)                 # (222,384)
        x_drug = self.drug_emb(x_drug)                                              # (222,100)

        x_cell = self.DNN_Cell(mutation_data, express_data, methylation_data)       # (561, 256*3)
        x_cell = self.cell_emb(x_cell)                                              # (561, 100)
        # x_all = torch.cat((x_cell, x_drug), 0)
        # x_all = self.x_all_relu(x_all)
        # x_all = self.x_all_bn(x_all)                                                 # (783, 128)
        # x_all = self.x_all_dropout(x_all)

        # ---cell+drug embedding from the CDR graph and the corrupted CDR graph
        # pos_z = self.encoder(x_all, pos_edge)  # 正样本编码  [783, 64]->[783, 64]
        # neg_z = self.encoder(x_all, neg_edge)  # 负样本编码  [783, 64]->[783, 64]

        # # ---graph-level embedding (summary)
        # summary_pos = self.summary(x_all, pos_z)        # (783, 128+100) -> (100)
        # summary_neg = self.summary(x_all, neg_z)        # (783, 256+100) -> (100)

        # cell_pos = pos_z[:self.index, ]                 # (561,100)
        # drug_pos = pos_z[self.index:, ]                 # (222,100)
        # cell_fea = self.fc(x_all[:self.index, ])        # (561, 64)
        # drug_fea = self.fd(x_all[self.index:, ])        # (222, 64)

        # cell_fea = torch.sigmoid(cell_fea)
        # drug_fea = torch.sigmoid(drug_fea)            # (222, 64)
        #
        # cell_pos = torch.cat((cell_pos, cell_fea), 1)       # (561, 100+128)
        # drug_pos = torch.cat((drug_pos, drug_fea), 1)       # (222, 100+128)
        # pos_adj = torch.matmul(cell_pos, drug_pos.t())
        # pos_adj = self.act(pos_adj)                         # (561, 222)
        # return pos_z, neg_z, summary_pos, summary_neg, pos_adj.view(-1)
        pos_adj = torch.matmul(x_cell, torch.matmul(self.weight, x_drug.t()))  # (561, 100)*(100, 222) = (561, 222)
        pos_adj = self.pro_bn(pos_adj)
        pos_adj = self.act(pos_adj)
        return pos_adj.view(-1), x_cell, x_drug           # 561 * 222 = 124542

    # def discriminate(self, z, summary, sigmoid=True):       # 判别器 T(hWs)
    #     value = torch.matmul(z, torch.matmul(self.weight, summary))
    #     return torch.sigmoid(value) if sigmoid else value
    #
    # def loss(self, pos_z, neg_z, summary):
    #     pos_loss = -torch.log(
    #         self.discriminate(pos_z, summary, sigmoid=True) + EPS).mean()
    #     neg_loss = -torch.log(
    #         1 - self.discriminate(neg_z, summary, sigmoid=True) + EPS).mean()
    #     return pos_loss + neg_loss

    def __repr__(self):
        return '{}({})'.format(self.__class__.__name__, self.hidden_channels)


class TGSG(nn.Module):
    def __init__(self, args, dim_mutation, dim_express, dim_methylation):
        super().__init__()
        self.batch_size = args.batch_size  # 128
        self.layer_drug = args.layer_drug  # 3
        self.dim_drug = args.dim_drug  # 128
        self.dropout_ratio = args.dropout_ratio  # 0.2
        self.output_dim = args.output_dim  # 256
        self.dim_mutation = dim_mutation
        self.dim_express = dim_express
        self.dim_methylation = dim_methylation
        self.Gnn_Drug = GnnDrug(self.layer_drug, self.dim_drug)             # output_dim: 384
        self.DNN_Cell = DnnCell(self.dim_mutation, self.dim_express, self.dim_methylation, self.output_dim)     # output_dim:256*3
        self.drug_emb = nn.Sequential(
            nn.Linear(self.dim_drug * self.layer_drug, 256),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_ratio),
        )
        self.cell_emb = nn.Sequential(
            nn.Linear(self.output_dim * 3, 512),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_ratio),
            nn.Linear(512, 256),
            # nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_ratio),
        )
        self.regression = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            # nn.BatchNorm1d(512),
            nn.Dropout(p=self.dropout_ratio),
            nn.Linear(512, 512),
            nn.ReLU(),
            # nn.BatchNorm1d(512),
            nn.Dropout(p=self.dropout_ratio),
            nn.Linear(512, 256),
            nn.ReLU(),
            # nn.BatchNorm1d(256),
            nn.Linear(256, 1),
        )

    def forward(self, drug_x, drug_egde_index, drug_batch, cell_feature):
        x_drug = self.Gnn_Drug(drug_x, drug_egde_index, drug_batch)  # (batch,384)
        x_drug = self.drug_emb(x_drug)                               # (batch, 256)

        x_cell = self.DNN_Cell(cell_feature)   # (561, 256*3)
        x_cell = self.cell_emb(x_cell)                                          # (batch, 256)
        # x_cell_index = x_cell[cell_index]

        x = torch.cat([x_cell, x_drug], -1)
        x = self.regression(x)
        x = torch.sigmoid(x)
        x = torch.squeeze(x)
        return x


class SubGraphNet(nn.Module):
    def __init__(self, num_node_feature, hidden_dim, classes=2):
        super(SubGraphNet, self).__init__()
        self.input_dim = num_node_feature
        self.hidden_dim = hidden_dim
        self.output_dim = classes
        # self.sage1 = SAGEConv(num_node_feature, hidden_dim)
        self.gat1 = GATConv(num_node_feature, hidden_dim)
        self.pool1 = TopKPooling(hidden_dim, ratio=0.5)
        self.bn1 = nn.BatchNorm1d(hidden_dim * 2, affine=False)

        # self.sage2 = SAGEConv(hidden_dim, hidden_dim)
        self.gat2 = GATConv(hidden_dim, hidden_dim)
        self.pool2 = TopKPooling(hidden_dim, ratio=0.5)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2, affine=False)

        # self.sage3 = SAGEConv(hidden_dim, hidden_dim)
        self.gat3 = GATConv(hidden_dim, hidden_dim)
        self.pool3 = TopKPooling(hidden_dim, ratio=0.5)
        self.bn3 = nn.BatchNorm1d(hidden_dim * 2, affine=False)

        # self.sage4 = SAGEConv(hidden_dim, hidden_dim)
        self.gat4 = GATConv(hidden_dim, hidden_dim)
        self.pool4 = TopKPooling(hidden_dim, ratio=0.5)
        self.bn4 = nn.BatchNorm1d(hidden_dim * 2, affine=False)
        self.regression = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, self.output_dim),
        )


    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        # x = F.relu(self.sage1(x, edge_index))
        x = F.relu(self.gat1(x, edge_index))
        x, edge_index, _, batch, _, _ = self.pool1(x, edge_index, None, batch)
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)       # out: 128 + 128 = 256
        x1 = self.bn1(x1)

        # x = F.relu(self.sage2(x, edge_index))
        x = F.relu(self.gat2(x, edge_index))
        x, edge_index, _, batch, _, _ = self.pool2(x, edge_index, None, batch)
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        x2 = self.bn2(x2)

        # x = F.relu(self.sage3(x, edge_index))
        x = F.relu(self.gat3(x, edge_index))
        x, edge_index, _, batch, _, _ = self.pool3(x, edge_index, None, batch)
        x3 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        x3 = self.bn3(x3)

        # x = F.relu(self.sage4(x, edge_index))
        x = F.relu(self.gat4(x, edge_index))
        x, edge_index, _, batch, _, _ = self.pool4(x, edge_index, None, batch)
        x4 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        x4 = self.bn4(x4)

        x_all = x1 + x2 + x3 + x4
        x_all = self.regression(x_all)
        # x_all = F.log_softmax(x_all, dim=-1)
        x_all = F.softmax(x_all, dim=-1)
        return x_all


class SubGraphNetPro(nn.Module):
    def __init__(self, hidden_dim, index, args, mutation_feature_dim, gexpr_feature_dim, methylation_feature_dim):
        super(SubGraphNetPro, self).__init__()
        self.feature = TGSG(args, dim_mutation=mutation_feature_dim, dim_express=gexpr_feature_dim,
                 dim_methylation=methylation_feature_dim)
        self.hidden_dim = hidden_dim    # 子图节点中的特征维度 即TGSG输出的维度 预设256
        self.sage1 = SAGEConv(hidden_dim, hidden_dim)
        self.sage2 = SAGEConv(hidden_dim, hidden_dim)
        self.prelu1 = nn.PReLU(hidden_dim)
        self.prelu2 = nn.PReLU(hidden_dim)
        self.index = index
        self.act = nn.Sigmoid()
        self.softmax = nn.Softmax()
        self.summary_fc = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Linear(hidden_dim, 10)
        self.fd = nn.Linear(hidden_dim, 10)
        self.weight = Parameter(torch.Tensor(hidden_dim, hidden_dim))

    def forward(self, cell_nodes, drug_nodes, pos_edge, neg_edge):
        # drug_nodes = self.feature.Gnn_Drug(batch_drug.x, batch_drug.edge_index, batch_drug.batch)
        # drug_nodes = self.feature.drug_emb(drug_nodes).detach()
        #
        # cell_nodes = self.feature.DNN_Cell(batch_cell)
        # cell_nodes = self.feature.cell_emb(cell_nodes).detach()

        embedding = torch.vstack((cell_nodes, drug_nodes))

        pos_z = self.sage1(embedding, pos_edge)      # torch.Size([783, 256])
        pos_z = self.prelu1(pos_z)
        pos_z = self.sage2(pos_z, pos_edge)
        pos_z = self.prelu2(pos_z)

        neg_z = self.sage1(embedding, neg_edge)      # torch.Size([783, 256])
        neg_z = self.prelu1(neg_z)
        neg_z = self.sage2(neg_z, neg_edge)
        neg_z = self.prelu2(neg_z)

        # ====================== summary pos ==========================
        summary_pos_m = self.summary_fc(torch.cat((embedding, pos_z), 1))       # shape: [783, 1]
        summary_pos_m = torch.tanh(torch.squeeze(summary_pos_m))                # shape: 783
        summary_pos_m = torch.exp(summary_pos_m) / (torch.exp(summary_pos_m)).sum()     # 783
        summary_pos = torch.matmul(summary_pos_m, pos_z)
        # ====================== summary neg ==========================
        summary_neg_m = self.summary_fc(torch.cat((embedding, pos_z), 1))
        summary_neg_m = torch.tanh(torch.squeeze(summary_neg_m))
        summary_neg_m = torch.exp(summary_neg_m) / (torch.exp(summary_neg_m)).sum()
        summary_neg = torch.matmul(summary_neg_m, neg_z)

        cell_pos = pos_z[:self.index]
        drug_pos = pos_z[self.index:]

        cell_embed = torch.sigmoid(self.fc(embedding[:self.index]))     # torch.Size([561, 10])
        drug_embed = torch.sigmoid(self.fd(embedding[self.index:]))     # torch.Size([222, 10])

        cell_pos = torch.cat((cell_pos, cell_embed), 1)     # torch.Size([561, 266])
        drug_pos = torch.cat((drug_pos, drug_embed), 1)     # torch.Size([222, 256])

        pos_adj = torch.matmul(cell_pos, drug_pos.t())
        pos_adj = self.act(pos_adj)
        return pos_z, neg_z, summary_pos, summary_neg, pos_adj.view(-1)

    def discriminate(self, z, summary, sigmoid=True):
        value = torch.matmul(z, torch.matmul(self.weight, summary))
        return torch.sigmoid(value) if sigmoid else value

    def loss(self, pos_z, neg_z, summary):
        pos_loss = -torch.log(self.discriminate(pos_z, summary, sigmoid=True) + EPS).mean()
        neg_loss = -torch.log(self.discriminate(neg_z, summary, sigmoid=True) + EPS).mean()
        return pos_loss + neg_loss

