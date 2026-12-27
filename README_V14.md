# V14 TransferMoE Research Framework

统一课程报告实验工程。继承 V13 D2 的训练逻辑，旧版源码随包提供，无需从其他目录导入 Python。真实数据、BGE 特征和模型权重不随包分发。默认沿用用户已有的 V11_HerbRec 目录。建议先保留 V13 最佳提交，不覆盖任何历史输出。

## 1. Windows 环境与目录

```
code/
  V11_HerbRec/
    data/                 # items.csv symptoms.csv user_features.csv train_interactions.csv test.csv
    features/             # herb_bge.npz symptom_bge.npz
    ptm_research/         # data/ features/ research_test_truth.csv (仅全量源域需要)
    ptm_full_v11/ptm_full_research.pt
  V14_ResearchFramework/
    train_v14.py
    run_experiments.py
    ...
```

沿用现有 CUDA PyTorch 环境，不建议重新安装 torch。`python -m pip install matplotlib`；`python selftest_v14.py` 执行小型 CPU 测试。真实 GPU 复现仍需用户验证。运行前可使用 `--dry-run` 查看命令。所有路径可覆盖。

## 2. 第一批实验（推荐）

```powershell
python run_experiments.py --only D2 no_transfer no_moe uniform_gate embedding_only shared_only --confirm-source-authorized --dry-run
python run_experiments.py --only D2 no_transfer no_moe uniform_gate embedding_only shared_only --confirm-source-authorized
python generate_report_assets.py --results-dir results
```

`--confirm-source-authorized` 仅表示使用者确认授权，不是独立核实。D2 默认 20 epoch、patience 8、64 batch、共享 LR 1e-4、其他 LR 3e-4、EMA .995、Cosine、soft BCE + soft ranking .05、honest、score fusion、4 个 MoE 专家。新增 epoch0 评估与门控导出；预期接近 V13 D2，但不能保证 GPU 位级复现。

## 3. 批量实验

```powershell
python run_experiments.py --suite baseline --confirm-source-authorized --resume
python run_experiments.py --suite ablation --confirm-source-authorized --resume
python run_experiments.py --suite expert --confirm-source-authorized --resume
python run_experiments.py --suite fewshot --confirm-source-authorized --resume
python run_experiments.py --suite sensitivity --confirm-source-authorized --resume
python run_experiments.py --suite robustness --confirm-source-authorized --resume
```

`essential` 为报告优先组合，`all` 为当前注册的 50 个目标域实验，不包括源域预训练。`--resume` 只跳过配置及输入文件哈希匹配、且已完成的实验；不支持从中断的 optimizer step 继续。若输出目录不完整，先重命名保留日志，再运行。各 suite 共享结果目录。历史结果可以复制到独立子目录（至少 val_predictions.npz、config.json、history.json），由分析脚本读取；不要把历史结果伪装成新运行的签名。

- baseline：Popular、Stat5/20、症状邻居 KNN（不是传统 ItemKNN）、Tower、Direct、DeepFM、Cross、Cross+DCN、Cross+FiBiNET、Field/Unified Transformer。DeepFM 为本项目适配实现；Cross+DCN/FiBiNET 是代表性模块对照而非原论文完整复现。不能称为已验证 SOTA。
- ablation：无迁移、无 MoE、均匀 Gate、无 BGE、无统计、神经网络单独预测、四种损失组合。无统计采用中性先验与零统计输入，保留网络形状且不融合 Stat；BGE 消融保留从源域学得的其他参数，故是目标域输入消融而非完全无语义知识。损失对照统一神经网络输出，避免 binary/soft 分数融合尺度差异。
- transfer：Full/Shared/Embedding/None；expert：逐一移除四专家。原 V13 实现会保留未使用专家的参数张量，因此参数量不是有效激活参数量。
- fewshot：固定校准和外部验证集，嵌套抽样目标 fit 子集；统计重新计算。固定 epoch 上限，训练步数随数据量改变。
- robustness：固定 split_seed，改变训练 seed；不等于跨数据划分稳定性。

## 4. PTM 源域研究（V14 新增）

默认只读取 PTM 官方训练集并从中分组留出 10% 作为源域验证。不要将全量训练后的 PTM 官方测试集称为独立测试集。

```powershell
python run_pretraining_study.py --study epochs --confirm-source-authorized --dry-run
python run_pretraining_study.py --study epochs --confirm-source-authorized
python run_pretraining_study.py --study architecture --confirm-source-authorized --output-dir source_arch
python run_pretraining_study.py --study fraction --confirm-source-authorized --output-dir source_fraction
python run_pretraining_study.py --study auxiliary --confirm-source-authorized --output-dir source_aux
python run_pretraining_study.py --study overlap --confirm-source-authorized --output-dir source_overlap
```

`epochs` 一次 Cross 训练 50 轮，保存 5/10/20/30/40/50 轮并逐个迁移；共享同一 50 轮 cosine 调度，不等同于独立 20 轮训练。`architecture` 对比 Cross 与 MoE（同时改变源域架构与迁移参数范围）；`fraction` 固定 epoch 进行嵌套源域抽样；`auxiliary` 比较普通、掩码、掩码+反向+多正样本对比学习；`overlap` 按规范化症状集合排除与目标训练记录重合的源域记录，可能大幅减少源数据，若不足则停止。该对照不能证明数据完全独立，也混入源域样本量变化。`--full` 需要授权确认，使用原始 33765 条 PTM 记录（若未抽样或过滤），不再提供源域验证。源域数据与比赛数据可能同源，报告应披露来源、重合、授权和限制；不能把本地目标留出集描述为已独立核实源域隔离。

单独预训练：
```powershell
python pretrain_ptm_v14.py --ptm-root ../V11_HerbRec/ptm_research --arch moe --epochs 20 --save-every 5 --validation --output-dir pre_moe20
```
辅助任务可加 `--mask-weight 0.1 --reverse-weight 0.05 --contrast-weight 0.05`。预训练输出 epoch_005.pt 等、history.json、最终 ptm_full_research.pt（名称为兼容旧接口，即使非全量；以 scope 和 records 为准）。迁移完整 MoE 使用 `--transfer-experts all`，仅交互专家使用 `interaction`（重置 Gate/Prior），默认 `none` 兼容 V11 Cross。完整 MoE 迁移要求同一专家顺序、宽度和维度。默认 32 维，可手工设置预训练和目标相同 `--dim 64`。目前不支持从已有源域 checkpoint 继续 optimizer 训练。

## 5. 最终提交（保留验证，再全量 refit）

```powershell
python train_v14.py --data-dir ../V11_HerbRec/data --features-dir ../V11_HerbRec/features --pretrained-checkpoint ../V11_HerbRec/ptm_full_v11/ptm_full_research.pt --confirm-source-authorized --transfer-mode full --device cuda --experts stat,cross --honest --fusion --fusion-kind score --cross-prior5 --moe-branches fibi,dcn,deep,prior --moe-gate dynamic --batch-size 64 --ranking soft --rank-weight 0.05 --tau 1 --shared-lr 0.0001 --lr 0.0003 --epochs 20 --patience 8 --ema 0.995 --cosine --submit --refit --output-dir results/D2_submit
```

替换源 checkpoint 并增加 `--transfer-experts all` 可提交完整 MoE 预训练版本。检查 transfer_audit.jsonl 的目标 fit 行数、refit.pt、submission.csv。不要把 refit 前验证分数当作 refit 后独立分数。

## 6. 报告资产

```powershell
python generate_report_assets.py --results-dir results --output-dir report_assets
python generate_report_assets.py --results-dir source_study/target --output-dir report_source --reference cross50_e20
```

输出 metrics.csv（F1、P、R、NDCG、HitRate、Coverage、训练耗时/显存）、groups.csv、topk.csv、longtail.csv、gate.csv（均值及加权绝对残差）、paired_bootstrap.csv（对齐 ID/标签；有元数据时按症状聚类，否则标明普通样本 bootstrap）、seed_summary.csv、curves.csv，以及模型比较、门控热图、收敛曲线、少样本曲线 PNG/PDF（有相应数据才生成）。不同 split、fit_fraction、预训练范围的结果不要直接当作严格同配置对照。少样本分组支持度随 fit 子集改变，比较时需说明。源域预训练曲线在各 history.json 中，目标域迁移曲线在 source_study/target 的 metrics.csv 中。历史平台分数须人工登记并附真实截图。

## 7. 当前边界

未完成：原论文 PTM/SOTA 复现、自动 t-SNE/UMAP、病例自动选取、step 级 checkpoint/断点 optimizer 恢复、参数漂移、统一推理延迟 benchmark、自动 LaTeX/SVG 导出、完整报告生成。保留旧版训练脚本以兼容旧权重；V14 新功能只在 V14 入口中。CPU 合成数据端到端测试通过；真实 805/390 GPU、50 项全套实验、全量源域预训练均未运行。请勿将示例或合成结果写成真实实验结果。
