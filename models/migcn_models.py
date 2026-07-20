"""
MIGCN: Prior Knowledge-Guided Multi-Information Graph Convolutional Network
for Driver Drowsiness Detection (ESWA 2025)

核心模块:
  1. MIRM (Multi-Information Representation Module):
     - 类别信息: K-means 聚类
     - 注意力信息: 参数无关的注意力机制
     - 时间信息: 动态 EMA 更新
     - 均值特征: 类内均值增强
  2. GCNLayer: 图卷积层 (Kipf & Welling 2017)
  3. MIGCN_F: 多信息图卷积与融合模块
  4. MIGCN: 完整模型

参考: Expert Systems With Applications 275 (2025) 127028
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans


# ==============================================================================
# 图卷积层
# ==============================================================================

class GCNLayer(nn.Module):
    """
    标准图卷积层 (Kipf & Welling, 2017)

    论文 Eq.16: H_l = δ(Â · H_{l-1} · W_{l-1})
    其中 δ 为 ReLU 激活, Â 为带自环的归一化邻接矩阵
    """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Linear(in_features, out_features, bias=True)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x, adj):
        """
        Args:
            x: (B, N, D_in) 节点特征
            adj: (N, N) 归一化邻接矩阵

        Returns:
            out: (B, N, D_out) 更新后的节点特征
        """
        # Â · H: 邻居聚合
        support = torch.matmul(adj, x)      # (B, N, D_in)
        out = self.weight(support)           # (B, N, D_out)
        out = self.activation(out)
        return out


# ==============================================================================
# MIRM: 多信息表示模块
# ==============================================================================

class MIRM(nn.Module):
    """
    Multi-Information Representation Module (论文 Section 3.3)

    将多源特征 V(l) 通过四种信息增强为多信息特征 G(l):
    1. 类别信息 (Eq.6): K-means 聚类 → 簇内特征
    2. 注意力信息 (Eq.8-9): 参数无关的注意力权重
    3. 时间信息 (Eq.11): 批次级 EMA 动态更新
    4. 均值增强 (Eq.14): 类内均值特征叠加
    """

    def __init__(self, num_clusters=10):
        super().__init__()
        self.num_clusters = num_clusters
        self.cluster_centers = None  # (C, K*D) 簇中心 (归一化空间)
        self._norm_mean = None       # 训练数据归一化均值
        self._norm_std = None        # 训练数据归一化标准差

    def fit_kmeans(self, all_features):
        """
        在每个 epoch 开始时调用, 对当前所有训练特征重新聚类

        论文 Section 3.3.1: 使用 K-means 对多源特征聚类为 C 个簇

        Args:
            all_features: (N_total, K*D) 所有训练样本的多源特征
        """
        n_samples = len(all_features)
        n_clusters = min(self.num_clusters, n_samples)
        device = all_features.device

        # 归一化后聚类
        feat_norm = all_features.clone()
        mean = feat_norm.mean(dim=0, keepdim=True)
        std = feat_norm.std(dim=0, keepdim=True) + 1e-8
        feat_norm = (feat_norm - mean) / std

        # 保存归一化参数 (保持在正确 device 上)
        self._norm_mean = mean.detach()
        self._norm_std = std.detach()

        kmeans = KMeans(n_clusters=n_clusters, init='k-means++',
                        random_state=42, n_init=5, max_iter=300)
        kmeans.fit(feat_norm.cpu().numpy())

        self.cluster_centers = torch.tensor(
            kmeans.cluster_centers_, dtype=all_features.dtype,
            device=device
        )

    def get_cluster_labels(self, features):
        """
        将样本分配到最近的簇

        Args:
            features: (B, K*D)

        Returns:
            labels: (B,) 簇标签
        """
        if self.cluster_centers is None:
            return torch.zeros(features.size(0), dtype=torch.long,
                               device=features.device)

        # 确保 cluster_centers 和归一化参数在正确 device 上
        centers = self.cluster_centers.to(features.device)
        norm_mean = self._norm_mean.to(features.device) if self._norm_mean is not None \
            else features.mean(dim=0, keepdim=True)
        norm_std = self._norm_std.to(features.device) if self._norm_std is not None \
            else features.std(dim=0, keepdim=True) + 1e-8

        feat_norm = (features - norm_mean) / norm_std

        dists = torch.cdist(feat_norm.unsqueeze(1),
                            centers.unsqueeze(0)).squeeze(1)
        return dists.argmin(dim=1)

    def compute_attention(self, features, cluster_labels):
        """
        论文 Eq.8-9: 注意力信息

        计算第 k 个区域特征在所属簇中的占比, softmax 归一化后作为注意力权重:
            w̃_k^(c) = exp(Σ v_k^(j)(c)) / exp(Σ_k Σ_j v_k^(j)(c))
            v_k^(c,a) = w_k^(c) · v_k^(c)

        Args:
            features: (B, K*D) 多源特征
            cluster_labels: (B,) 簇分配

        Returns:
            attended: (B, K*D) 带注意力信息的特征
        """
        B = features.size(0)
        # 按簇分组计算区域级能量和
        # 简化: 对每个样本, 计算其所属簇的平均区域能量作为归一化基准
        cluster_sums = {}
        for c in cluster_labels.unique():
            mask = (cluster_labels == c)
            # 该簇内所有样本的区域特征求和
            cluster_feats = features[mask]  # (n_c, K*D)
            region_sums = cluster_feats.view(cluster_feats.size(0), -1).sum(dim=0)  # (K*D,)
            cluster_sums[c.item()] = region_sums

        # 计算注意力权重 (用 F.softmax 避免 exp 溢出)
        attention_weights = torch.ones_like(features)  # (B, K*D)
        for c, region_sum in cluster_sums.items():
            mask = (cluster_labels == c)
            attn = F.softmax(region_sum.unsqueeze(0), dim=-1)  # (1, K*D)
            attention_weights[mask] = attn.expand(mask.sum(), -1)

        # 注意力加权 (Eq.9)
        attended = attention_weights * features
        return attended

    def temporal_update(self, prev_features, current_features, alpha=0.5):
        """
        论文 Eq.11: 时间信息 (批次级 EMA)

        M_t^{c,a} = α · M_{t-1}^{c,a} + (1 - α) · M_t^{c,a}

        Args:
            prev_features: 前一迭代的特征 (或 None)
            current_features: 当前迭代特征
            alpha: 时间衰减系数

        Returns:
            updated: 时间融合后的特征
        """
        if prev_features is None:
            return current_features
        return alpha * prev_features.to(current_features.device) + (1 - alpha) * current_features

    def add_mean_features(self, features, cluster_labels):
        """
        论文 Eq.14: 均值特征增强

        g_k^(l) = f_k^(l) + (1/n_c) Σ_{j=1}^{n_c} v_k^(j)(c)

        将同簇样本的区域特征均值叠加到当前样本

        Args:
            features: (B, K*D)
            cluster_labels: (B,)

        Returns:
            enriched: (B, K*D)
        """
        enriched = features.clone()
        for c in cluster_labels.unique():
            mask = (cluster_labels == c)
            cluster_mean = features[mask].mean(dim=0)  # (K*D,)
            enriched[mask] = enriched[mask] + cluster_mean.unsqueeze(0)
        return enriched


# ==============================================================================
# MIGCN-F: 多信息图卷积与融合模块
# ==============================================================================

class MIGCN_F(nn.Module):
    """
    Multi-Information Graph Convolutional Network and Fusion Module
    (论文 Section 3.3.4)

    图结构:
    - 6 个节点: le, re, no, lm, rm (先验知识) + gl (全局)
    - 先验-先验连接: 面部空间邻接关系
    - 先验-全局连接: 所有先验节点连接到全局节点
    - 可学习邻接矩阵: 从先验初始化, 训练中微调

    GCN (Eq.16): 2 层图卷积, W1(64→128), W2(128→64)
    Fusion (Eq.18): E = (1/(K-1)) Σ_{k=2}^{K} (f_1 ⊕ f_k)
    """

    # 节点顺序: le=0, re=1, no=2, lm=3, rm=4, gl=5
    # 先验邻接矩阵 (面部空间结构)
    PRIOR_ADJ = torch.tensor([
        # le  re  no  lm  rm  gl
        [1.,  1.,  1.,  0.,  0.,  1.],  # left eye:  邻接 re, no, gl
        [1.,  1.,  1.,  0.,  1.,  1.],  # right eye: 邻接 le, no, rm, gl
        [1.,  1.,  1.,  1.,  1.,  1.],  # nose:      邻接 le, re, lm, rm, gl
        [0.,  0.,  1.,  1.,  1.,  1.],  # left mouth:  邻接 no, rm, gl
        [0.,  1.,  1.,  1.,  1.,  1.],  # right mouth: 邻接 re, no, lm, gl
        [1.,  1.,  1.,  1.,  1.,  1.],  # global:    连接所有先验区域
    ])

    def __init__(self, node_dim=64, hidden_dim=128, num_gcn_layers=2):
        super().__init__()
        self.node_dim = node_dim
        self.num_nodes = 6  # K = 5 prior + 1 global

        # 可学习邻接矩阵 (从先验初始化, 训练中微调)
        self.adj_weight = nn.Parameter(self.PRIOR_ADJ.clone())

        # GCN 层
        gcn_layers = []
        in_dim = node_dim
        for i in range(num_gcn_layers):
            out_dim = hidden_dim if i < num_gcn_layers - 1 else node_dim
            gcn_layers.append(GCNLayer(in_dim, out_dim))
            in_dim = out_dim
        self.gcn_layers = nn.ModuleList(gcn_layers)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)

    def _normalize_adj(self):
        """D^{-1/2} · Â · D^{-1/2} 对称归一化"""
        adj = torch.sigmoid(self.adj_weight)  # 确保正值
        adj = adj * self.PRIOR_ADJ.to(adj.device)  # 保持先验结构掩码
        adj = adj + torch.eye(self.num_nodes, device=adj.device)  # 自环
        deg = adj.sum(dim=1).clamp(min=1e-6)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        deg_mat = torch.diag(deg_inv_sqrt)
        return deg_mat @ adj @ deg_mat

    def forward(self, node_features):
        """
        Args:
            node_features: (B, K, D) 各节点的多信息特征

        Returns:
            E: (B, D) 融合后的最终特征
        """
        adj_norm = self._normalize_adj()  # (K, K)

        h = node_features  # (B, K, D)
        for i, gcn in enumerate(self.gcn_layers):
            h = gcn(h, adj_norm)
            if i < len(self.gcn_layers) - 1:
                h = self.dropout(h)

        # 融合 (Eq.18): E = (1/(K-1)) Σ_{k=2}^{K} (f_1 ⊕ f_k)
        # f_1 = global node (index 5), f_k = prior nodes (indices 0-4)
        f_global = h[:, 5, :]  # (B, D) 全局节点特征
        f_priors = h[:, :5, :]  # (B, 5, D) 先验知识节点特征

        # f_global ⊕ f_k: 逐元素相加
        fused = f_global.unsqueeze(1) + f_priors  # (B, 5, D)
        E = fused.mean(dim=1)  # (B, D) — 论文 Eq.18 的平均

        return E


# ==============================================================================
# MIGCN 完整模型
# ==============================================================================

class MIGCN(nn.Module):
    """
    MIGCN 完整模型 (用于对比实验)

    由于 MSFE (ResNet-18 特征提取) 在预处理阶段完成,
    训练时模型接收预提取的多源特征, 执行 MIRM + MIGCN-F + 分类。

    前向流程:
    1. 获取簇分配 (K-means)
    2. MIRM: 注意力 → 时间更新 → 均值增强
    3. 重塑为节点特征 (B, K, D)
    4. MIGCN-F: GCN + 融合
    5. FC 分类

    Args:
        num_regions: 面部区域数 K (默认 6)
        feature_dim: 每区域特征维度 D (默认 64)
        num_classes: 分类数 (默认 2: alert/sleepy)
        hidden_dim: GCN 隐藏层维度 (默认 128)
        num_gcn_layers: GCN 层数 (默认 2)
        num_clusters: K-means 聚类数 C (默认 10)
        alpha: 时间 EMA 衰减系数 (默认 0.5)
    """

    def __init__(self, num_regions=6, feature_dim=64, num_classes=2,
                 hidden_dim=128, num_gcn_layers=2, num_clusters=10, alpha=0.5):
        super().__init__()
        self.num_regions = num_regions
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.alpha = alpha

        # MIRM
        self.mirm = MIRM(num_clusters=num_clusters)

        # MIGCN-F
        self.migcn_f = MIGCN_F(
            node_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_gcn_layers=num_gcn_layers
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

        # 簇分布分类头 (MSFD loss, 论文 Eq.19)
        self.cluster_head = nn.Linear(feature_dim, num_clusters)

        # 时间信息缓冲区 (跨批次 EMA)
        self._temporal_buffer = None

    def reset_temporal_buffer(self):
        """每个 epoch 开始时重置时间缓冲区"""
        self._temporal_buffer = None

    def fit_clusters(self, all_features):
        """
        在 epoch 开始时调用, 对训练集特征做 K-means 聚类

        Args:
            all_features: (N, K*D) numpy array 或 tensor
        """
        if isinstance(all_features, np.ndarray):
            all_features = torch.tensor(all_features, dtype=torch.float32)
        self.mirm.fit_kmeans(all_features)

    def forward(self, x, apply_temporal=False):
        """
        Args:
            x: (B, K*D) 多源特征向量 (来自预处理的 ResNet-18 特征)
            apply_temporal: 是否应用时间信息 EMA

        Returns:
            logits: (B, num_classes) 分类 logits
            cluster_logits: (B, num_clusters) 簇分布 logits (用于 MSFD loss)
        """
        B = x.size(0)

        # 1. 获取簇分配
        cluster_labels = self.mirm.get_cluster_labels(x)

        # 2. 注意力信息 (Eq.8-9)
        x_att = self.mirm.compute_attention(x, cluster_labels)

        # 3. 时间信息 (Eq.11)
        if apply_temporal:
            x_att = self.mirm.temporal_update(self._temporal_buffer, x_att, self.alpha)
            # 更新缓冲区: 当前批次的均值
            if self._temporal_buffer is None:
                self._temporal_buffer = x_att.detach().mean(dim=0, keepdim=True)
            else:
                self._temporal_buffer = (
                    self.alpha * self._temporal_buffer +
                    (1 - self.alpha) * x_att.detach().mean(dim=0, keepdim=True)
                )

        # 4. 均值增强 (Eq.14)
        x_enriched = self.mirm.add_mean_features(x_att, cluster_labels)

        # 5. 重塑为节点特征 (B, K, D)
        node_features = x_enriched.view(B, self.num_regions, self.feature_dim)

        # 6. MIGCN-F: GCN + 融合
        fused = self.migcn_f(node_features)  # (B, D)

        # 7. 分类
        logits = self.classifier(fused)  # (B, num_classes)

        # 8. 簇分布 logits (MSFD loss)
        cluster_logits = self.cluster_head(fused)  # (B, num_clusters)

        return logits, cluster_logits
