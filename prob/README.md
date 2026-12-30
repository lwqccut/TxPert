# TxPert 的 K562 单基因扰动实验

从项目根目录运行。保留原版 main.py 和 gspp，新增代码仅在 prob 下。使用原项目 Python 3.12 环境及对应的 PyTorch、PyG 和 torch-scatter。只加载可信的本地缓存。训练需要 cache/K562_single_cell_line 下的 de_adata_test.h5ad、splits/train_test_split.pkl 和 splits/subgroup.pkl。压缩包不含这些缓存。

## 快速检查

```bash
OMP_NUM_THREADS=1 python -m unittest prob.test_prob -v
python -m prob.train --mode prob --width 128 --k 4 --epochs 1 --out outputs/check
```

第一条命令使用小型模拟图分支和合成数据，检查四种模式的前向、反向、候选来源和重复推理。第二条命令运行真实 K562 的一个训练轮次和验证，需准备缓存。建议 GPU 运行。显存紧张时优先降低 draws、micro、k 和 width。micro 仅影响评估。

## 实验顺序

```bash
python -m prob.train --mode base --weight 0 --out outputs/mse
python -m prob.train --mode base
python -m prob.train --mode token
python -m prob.train --mode prob
python -m prob.train --mode jvp
```

各模式使用同一分组训练流程。base 复用原模型的基础编码器、Exphormer 和 Decoder。token 增加独立扰动 Token、全局自注意力和注意力池化。表达基因与图谱节点按名称映射，缺失的目标有独立 ID 并使用图特征。主分支是同批次对照平均，新增残差初始系数为 0.1。

prob 按批次对真实对照做 PCA 与 KMeans，每簇选距离中心最近的单细胞，按簇占比加权。候选分别加入目标事件和空事件，共享无 dropout 的转录组网络。逐层传递成对候选，在末层统计差分的均值和方差，送入可学习门控。默认 8 个候选、256 维、8 头、4 层。候选不代表真实配对干预。

jvp 在第 boundary 层（默认 1）初始化差分方差。后续每层用 4 个固定种子随机符号方向和中心有限差分估计对角方差传播，方差估计停止梯度，主干和门控参与训练。该模式借鉴 ProbFormer 的一阶近似，未逐算子复现论文。差分方差作为敏感性特征使用，未经校准。大规模全局注意力成本高，尚未实测显存。

## 评估

按官方单基因扰动划分。每次训练默认抽取两个条件，每条件按细胞数加权有放回抽两个批次，使用分组均值监督。损失为 MSE 加 weight 乘以 Pearson Δ 损失与截断加权 MSE 之和。验证覆盖各条件全部批次，按细胞数加权聚合预测、对照和真实表达，再按条件宏平均。此处 base 是内部对照，原论文复现请另用原版入口。指标需与官方评估器核对后再报告。

每个模式和种子使用独立输出目录，已有目录不会覆盖。按验证集 Pearson Δ 保存 best.pt。仅在确定配置后用新的 --out 目录并附加 --test，训练结束加载最佳权重并输出 test.npz。更换 --seed 重复验证。没有实测结果前不能推断性能提升。
