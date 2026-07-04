"""
MDFG 模型定义
包含:
  - HM_LSTMCell / HM_LSTM / HM_Net: Stage 1 可信样本提取用模型
  - DNN_Net: Stage 3 最终分类 + 元学习模型

参考: MDFG: Multi-Dimensional Fine-Grained Modeling for Fatigue Detection (AAAI 2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable, Function
from torch.nn import Module, Parameter
import math
import numpy as np
import random


# ==============================================================================
# Stage 1: HM-LSTM (Hierarchical Modular LSTM)
# ==============================================================================

def hard_sigm(a, x):
    """硬 sigmoid 函数: clamp((a*x + 1) / 2, 0, 1)"""
    temp = torch.div(torch.add(torch.mul(x, a), 1), 2.0)
    output = torch.clamp(temp, min=0, max=1)
    return output


class Bound(Function):
    """Straight-through estimator: 前向离散化, 反向直通梯度"""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        output = x > 0.5
        return output.float()

    @staticmethod
    def backward(ctx, output_grad):
        x, = ctx.saved_tensors
        x_grad = None
        if ctx.needs_input_grad[0]:
            x_grad = output_grad.clone()
        return x_grad


bound = Bound.apply


class HM_LSTMCell(Module):
    """
    HM-LSTM 单层 Cell
    支持三种操作: FLUSH (新段), COPY (保持), UPDATE (标准 LSTM 更新)
    由边界变量 z 和 z_bottom 控制
    """

    def __init__(self, bottom_size, hidden_size, top_size, a, last_layer, device='cpu'):
        super(HM_LSTMCell, self).__init__()
        self.bottom_size = bottom_size
        self.hidden_size = hidden_size
        self.top_size = top_size
        self.a = a
        self.last_layer = last_layer
        self._device = device

        # 权重矩阵
        self.W_bottomup = Parameter(torch.FloatTensor(4 * self.hidden_size + 1, self.bottom_size).to(device))
        self.U_recur = Parameter(torch.FloatTensor(4 * self.hidden_size + 1, self.hidden_size).to(device))

        if not self.last_layer:
            self.U_topdown = Parameter(torch.FloatTensor(4 * self.hidden_size + 1, self.top_size).to(device))

        self.bias = Parameter(torch.FloatTensor(4 * self.hidden_size + 1).to(device))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for par in self.parameters():
            par.data.uniform_(-stdv, stdv)

    def forward(self, c, h_bottomup, h_recur, h_topdown, z, z_bottom):
        # 计算 s 矩阵
        s_recur = torch.mm(self.U_recur, h_recur)

        h_bottomup = h_bottomup.to(self._device)
        s_bottomup_init = torch.mm(self.W_bottomup, h_bottomup)
        s_bottomup = z_bottom.expand_as(s_bottomup_init) * s_bottomup_init

        if not self.last_layer:
            s_topdown_init = torch.mm(self.U_topdown, h_topdown)
            s_topdown = z.expand_as(s_topdown_init) * s_topdown_init
        else:
            s_topdown = Variable(torch.zeros(s_recur.size(), device=self._device), requires_grad=False)

        # 合并信号
        f_s = s_recur + s_topdown + s_bottomup + self.bias.unsqueeze(1).expand_as(s_recur)

        # 标准 LSTM 门控
        H = self.hidden_size
        f = torch.sigmoid(f_s[0:H, :])
        i = torch.sigmoid(f_s[H:2 * H, :])
        o = torch.sigmoid(f_s[2 * H:3 * H, :])
        g = torch.tanh(f_s[3 * H:4 * H, :])
        z_hat = hard_sigm(self.a, f_s[4 * H:4 * H + 1, :])

        one = Variable(torch.ones(f.size(), device=self._device), requires_grad=False)
        z = z.expand_as(f)
        z_bottom = z_bottom.expand_as(f)

        # 三操作门控更新
        c_new = z * (i * g) + (one - z) * (one - z_bottom) * c + (one - z) * z_bottom * (f * c + i * g)
        h_new = z * o * torch.tanh(c_new) + (one - z) * (one - z_bottom) * h_recur + (one - z) * z_bottom * o * torch.tanh(c_new)

        z_new = bound(z_hat)
        return h_new, c_new, z_new


class HM_LSTM(Module):
    """3 层 HM-LSTM 堆叠"""

    def __init__(self, a, input_size, size_list, device='cpu'):
        super(HM_LSTM, self).__init__()
        self.a = a
        self.input_size = input_size
        self.size_list = size_list
        self._device = device

        self.cell_1 = HM_LSTMCell(input_size, size_list[0], size_list[1], a, False, device)
        self.cell_2 = HM_LSTMCell(size_list[0], size_list[1], size_list[2], a, False, device)
        self.cell_3 = HM_LSTMCell(size_list[1], size_list[2], None, a, True, device)

    def forward(self, inputs, hidden):
        time_steps = inputs.size(1)
        batch_size = inputs.size(0)

        if hidden is None:
            h_t1 = Variable(torch.zeros(self.size_list[0], batch_size, device=self._device), requires_grad=False)
            c_t1 = Variable(torch.zeros(self.size_list[0], batch_size, device=self._device), requires_grad=False)
            z_t1 = Variable(torch.zeros(1, batch_size, device=self._device), requires_grad=False)
            h_t2 = Variable(torch.zeros(self.size_list[1], batch_size, device=self._device), requires_grad=False)
            c_t2 = Variable(torch.zeros(self.size_list[1], batch_size, device=self._device), requires_grad=False)
            z_t2 = Variable(torch.zeros(1, batch_size, device=self._device), requires_grad=False)
            h_t3 = Variable(torch.zeros(self.size_list[2], batch_size, device=self._device), requires_grad=False)
            c_t3 = Variable(torch.zeros(self.size_list[2], batch_size, device=self._device), requires_grad=False)
            z_t3 = Variable(torch.zeros(1, batch_size, device=self._device), requires_grad=False)
        else:
            (h_t1, c_t1, z_t1, h_t2, c_t2, z_t2, h_t3, c_t3, z_t3) = hidden

        z_one = Variable(torch.ones(1, batch_size, device=self._device), requires_grad=False)

        h_1, h_2, h_3, z_1, z_2, z_3 = [], [], [], [], [], []

        for t in range(time_steps):
            h_t1, c_t1, z_t1 = self.cell_1(c=c_t1, h_bottomup=inputs[:, t, :].t(),
                                            h_recur=h_t1, h_topdown=h_t2, z=z_t1, z_bottom=z_one)
            h_t2, c_t2, z_t2 = self.cell_2(c=c_t2, h_bottomup=h_t1,
                                            h_recur=h_t2, h_topdown=h_t3, z=z_t2, z_bottom=z_t1)
            h_t3, c_t3, z_t3 = self.cell_3(c=c_t3, h_bottomup=h_t2,
                                            h_recur=h_t3, h_topdown=None, z=z_t3, z_bottom=z_t2)

            h_1 += [h_t1.t()]
            h_2 += [h_t2.t()]
            h_3 += [h_t3.t()]
            z_1 += [z_t1.t()]
            z_2 += [z_t2.t()]
            z_3 += [z_t2.t()]

        hidden = (h_t1, c_t1, z_t1, h_t2, c_t2, z_t2, h_t3, c_t3, z_t3)
        return (torch.stack(h_1, dim=1), torch.stack(h_2, dim=1),
                torch.stack(h_3, dim=1), torch.stack(z_1, dim=1),
                torch.stack(z_2, dim=1), torch.stack(z_3, dim=1), hidden)


class HM_Net(Module):
    """
    HM-LSTM 网络: 3 层 HM-LSTM + 门控输出头
    用于 MDFG Stage 1 可信样本提取
    """

    def __init__(self, a, size_list, dict_size, embed_size, seq_len, device='cpu'):
        super(HM_Net, self).__init__()
        self.dict_size = dict_size
        self.size_list = size_list
        self.HM_LSTM = HM_LSTM(a, embed_size, size_list, device)
        self._device = device

        total_hidden = (size_list[0] + size_list[1] + size_list[2]) * seq_len
        self.weight = nn.Linear(total_hidden, 3)
        self.embed_out1 = nn.Linear(size_list[0] * seq_len, dict_size)
        self.embed_out2 = nn.Linear(size_list[1] * seq_len, dict_size)
        self.embed_out3 = nn.Linear(size_list[2] * seq_len, dict_size)
        self.output_layer = nn.Linear(total_hidden, 2)

    def forward(self, inputs, hidden):
        h_1, h_2, h_3, z_1, z_2, z_3, hidden = self.HM_LSTM(inputs, hidden)
        h = torch.cat((h_1, h_2, h_3), 2)

        g = torch.sigmoid(self.weight(h.view(h.size(0), h.size(1) * h.size(2))))
        g_1 = g[:, 0:1]
        g_2 = g[:, 1:2]
        g_3 = g[:, 2:3]

        h_e1 = g_1.expand(g_1.size(0), self.dict_size) * self.embed_out1(
            h_1.view(h_1.size(0), h_1.size(1) * h_1.size(2)))
        h_e2 = g_2.expand(g_2.size(0), self.dict_size) * self.embed_out2(
            h_2.view(h_2.size(0), h_2.size(1) * h_2.size(2)))
        h_e3 = g_3.expand(g_3.size(0), self.dict_size) * self.embed_out3(
            h_3.view(h_3.size(0), h_3.size(1) * h_3.size(2)))

        output = self.output_layer(h.view(h.size(0), h.size(1) * h.size(2)))
        return output

    def init_hidden(self, batch_size):
        h_t1 = Variable(torch.zeros(self.size_list[0], batch_size, device=self._device), requires_grad=False)
        c_t1 = Variable(torch.zeros(self.size_list[0], batch_size, device=self._device), requires_grad=False)
        z_t1 = Variable(torch.zeros(1, batch_size, device=self._device), requires_grad=False)
        h_t2 = Variable(torch.zeros(self.size_list[1], batch_size, device=self._device), requires_grad=False)
        c_t2 = Variable(torch.zeros(self.size_list[1], batch_size, device=self._device), requires_grad=False)
        z_t2 = Variable(torch.zeros(1, batch_size, device=self._device), requires_grad=False)
        h_t3 = Variable(torch.zeros(self.size_list[2], batch_size, device=self._device), requires_grad=False)
        c_t3 = Variable(torch.zeros(self.size_list[2], batch_size, device=self._device), requires_grad=False)
        z_t3 = Variable(torch.zeros(1, batch_size, device=self._device), requires_grad=False)
        return (h_t1, c_t1, z_t1, h_t2, c_t2, z_t2, h_t3, c_t3, z_t3)


# ==============================================================================
# Stage 3: DNN_Net (Meta-Learning DNN Classifier)
# ==============================================================================

class DNN_Net(nn.Module):
    """
    MDFG Stage 3 分类网络:
    - 主干: 3 层 MLP (128 → 64 → 32) + BN + ReLU + Dropout
    - 分类头: Linear(32, 2) + Softmax
    - 元学习头: Linear(32, 1) + Sigmoid (用于 pair-wise 相似度评分)

    forward(x, concat=False):
        - 正常模式: 返回 (softmax_prob, pre_meta_features_32d)
        - 元学习模式 (concat=True): 输入 64d 拼接对, 降维后返回 sigmoid 相似度分
    """

    def __init__(self, input_size, output_size):
        super(DNN_Net, self).__init__()
        # 降维层 (用于 meta pair 输入)
        self.fc4 = nn.Linear(64, input_size)
        self.bn4 = nn.BatchNorm1d(input_size)
        # 主干网络
        self.fc1 = nn.Linear(input_size, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        # 输出头
        self.output_layer = nn.Linear(32, output_size)
        self.output_layer1 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.5)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, concat=False):
        if concat:
            x = torch.relu(self.bn4(self.fc4(x)))
        x = torch.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = torch.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = torch.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)

        output = F.softmax(self.output_layer(x), dim=1)

        if concat:
            x = self.output_layer1(x)
            x = self.sigmoid(x)
            return x
        return output, x


# ==============================================================================
# 元学习辅助函数
# ==============================================================================

def get_minority_majority_classes(targets):
    """获取少数类和多数类"""
    unique_classes, counts = np.unique(targets, return_counts=True)
    minority_class = unique_classes[np.argmin(counts)]
    majority_class = unique_classes[np.argmax(counts)]
    return minority_class, majority_class


def construct_meta_batch(pre_meta_inputs, targets, minority_class, majority_class,
                         n_pairs=5, device='cpu'):
    """
    构造元学习 pair batch

    对少数类样本 A:
    - 1 个正对 (A, A) target=1
    - (n_pairs-1) 个负对 (A, B) where B 来自多数类, target=0

    Args:
        pre_meta_inputs: 32d 特征 (N, 32)
        targets: 标签 (N,)
        minority_class: 少数类标签
        majority_class: 多数类标签
        n_pairs: 每组的 pair 数
        device: 设备

    Returns:
        meta_inputs: (n_pairs, 64) 拼接的特征对
        meta_targets: (n_pairs,) pair 标签
    """
    minority_indices = np.where(targets == minority_class)[0]
    majority_indices = np.where(targets == majority_class)[0]

    if len(minority_indices) == 0 or len(majority_indices) == 0:
        return None, None

    # 随机选一个少数类样本作为 anchor
    A_idx = random.choice(minority_indices)
    A = pre_meta_inputs[A_idx]

    meta_inputs = []
    meta_targets = []

    # 正对 (A, A)
    meta_inputs.append(torch.cat([A, A]))
    meta_targets.append(1)

    # 负对 (A, B) from majority
    n_neg = min(n_pairs - 1, len(majority_indices))
    B_indices = random.sample(list(majority_indices), n_neg)
    for idx in B_indices:
        B = pre_meta_inputs[idx]
        meta_inputs.append(torch.cat([A, B]))
        meta_targets.append(0)

    meta_inputs = torch.stack(meta_inputs).to(device)
    meta_targets = torch.tensor(meta_targets, dtype=torch.float32).to(device)

    return meta_inputs, meta_targets


def meta_learning_loss(pairwise_scores, targets, inputs):
    """
    元学习损失: Binary Cross-Entropy on pair scores

    Args:
        pairwise_scores: sigmoid 输出的相似度分
        targets: pair 标签 (1=同类, 0=不同类)
        inputs: 原始输入 (用于归一化)

    Returns:
        loss: 标量
    """
    eps = 1e-7
    total_loss = 0
    for score, y_j in zip(pairwise_scores, targets):
        score = score.clamp(eps, 1 - eps)
        total_loss += y_j * torch.log(score) + (1 - y_j) * torch.log(1 - score)
    total_loss = -(1.0 / len(inputs)) * total_loss
    return total_loss
