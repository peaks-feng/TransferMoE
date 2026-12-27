# V13 Transfer-MoE

基于 V12 的非 Transformer 残差多专家模型。Cross 主干保留原始参数名称和维度；共享症状/中药编码器只计算一次。新增 FiBiNET-inspired（3 fields, SE + 3 pairwise bilinear interactions on raw/reweighted fields）、低秩 DCN-inspired（2 layers）、Deep MLP、动态统计先验修正（Stat20 与 Stat5 的 logit 差）。样本级 softmax gate 使用症状表示、数量、统计支持度及 Stat5 置信度。四个残差输出均零初始化，eval 模式下加载相同 Cross 参数后初始预测完全一致。不是四个独立模型，也不是完整论文复现。动态统计先验不是 V9 AdaptiveRetriever 的精确重实现。

## 运行
解压到与 V11_HerbRec 同级。无需复制数据或 BGE。依赖沿用原环境（numpy, torch）。先 `python selftest_v13.py`。

默认不使用外部权重的架构对照：
```powershell
python train_v13.py --data-dir ../V11_HerbRec/data --features-dir ../V11_HerbRec/features --device cuda --experts stat,cross --honest --fusion --fusion-kind score --cross-prior5 --batch-size 64 --ranking soft --rank-weight 0.05 --tau 1 --lr 0.0003 --epochs 20 --patience 8 --ema 0.995 --cosine --output-dir v13_target_only
```

独立且赛事授权的源域 checkpoint 迁移接口沿用 V12：在上述命令中加入 `--pretrained-checkpoint PATH --confirm-source-authorized --transfer-mode full --shared-lr 0.0003`。PATH 必须是 V11 格式、词表唯一匹配、dim=32 的独立源域 checkpoint。程序不能独立核实标签独立性或赛事授权；不得使用含隐藏测试标签的权重。默认新专家学习率等于 --lr；--shared-lr 仅控制复制的共享网络层，不包括实体 embedding。源域 BGE、bias、optimizer 不复制。

消融：`--moe-branches none` 为原 Cross；`--moe-branches fibi` / `dcn` / `deep` / `prior` 或逗号组合；`--moe-gate uniform` 为均匀门控。默认 `fibi,dcn,deep,prior` + dynamic。子集模式仍构建未使用的分支参数，因此参数总数不代表有效激活量。`--moe-width 48`，`--moe-scale 1`。

训练命令加入 `--submit --refit` 生成 submission.csv（需要新 output-dir）。不加这两个参数只做本地验证。使用原有内部校准选 checkpoint 和融合权重；外层验证不参与选择。全量 refit 重新初始化并训练到选中轮次，新增 refit_history.json。`--predict-from <V13结果目录> --use-refit` 可从保存的 refit 权重复现提交，需保留同一数据和 BGE。

## 限制
当前仍按 epoch 校准，无 epoch0/step 选择、冻结策略、AMP 或独立新专家学习率。没有 V12 目标域 checkpoint warm start（避免外层验证与全量 refit 权重混用）。源域独立性仅由用户确认。真实 GPU 速度、显存、F1 未验证。V12 第一轮校准最好，建议保持原设置先做架构对照，再单独比较较低学习率或较短训练。输出目录必须为空。
