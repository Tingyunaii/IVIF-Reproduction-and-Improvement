# MSRS原架构匹配基线

使用已完成MSRS轻度光照Y实验的best.pt读取配置，从头训练作者P²Fusion原架构；不读取其融合参数。保留975/108/361划分、轻度光照扰动、原Y预处理、两教师参考、batch32、300轮、学习率及衰减点，移除FDN/DWAM/辅助重建与三项辅助损失。属于匹配基线，不等于论文训练流程逐项复现。

在联网电脑下载awmm-adaptation ZIP，将包内P2Fusion-AWMM目录单独上传为服务器项目P2Fusion-MSRS-baseline。该新项目应不含runs。复用原数据划分和教师：

```bash
cd /home/zj/miniconda3/envs/p2fusion/project/P2Fusion-MSRS-baseline
ln -s /home/zj/miniconda3/envs/p2fusion/project/P2Fusion-MSRS-Y/data_splits data_splits
ln -s /home/zj/miniconda3/envs/p2fusion/project/P2Fusion-MSRS-Y/nets/best_epoch_weights.pth nets/best_epoch_weights.pth
python tools/prepare_original_awmm_baseline.py \
  --reference-checkpoint /home/zj/miniconda3/envs/p2fusion/project/P2Fusion-MSRS-Y/runs/msrs_y_light_bs32_300/best.pt \
  --out configs/msrs_original_baseline_matched.json \
  --run-dir runs/p2fusion_original_msrs_light_bs32_300
CUDA_VISIBLE_DEVICES=0 python train_awmm.py \
  --config configs/msrs_original_baseline_matched.json --device cuda --smoke-test
CUDA_VISIBLE_DEVICES=0 python -u train_awmm.py \
  --config configs/msrs_original_baseline_matched.json --from-scratch --device cuda
```

prepare会拒绝覆盖已有输出配置。复用同一账户已缓存BRISQUE，无需服务器下载。

启动应显示model_variant=original_p2fusion、input_mode=original_y、data_task=msrs_light、975训练、108验证、val_batch_limit=0。只输出intensity、ssim、gradient、distill_ir、distill_vis与total；不应有consistency/orthogonality/self_supervision。预期约9300成功更新减去AMP跳步。原MSRS-Y工程及其训练权重不修改。

断点恢复：

```bash
CUDA_VISIBLE_DEVICES=0 python -u train_awmm.py \
  --config configs/msrs_original_baseline_matched.json \
  --resume runs/p2fusion_original_msrs_light_bs32_300/last.pt --device cuda
```

完成后使用infer_awmm.py自动按checkpoint选原架构，保留原版颜色还原。四个测试集、评估脚本及VIF模式均应与MSRS-Y结果保持相同。基线best按五项验证总损失选择，Y模型best按八项选择，二者total不能直接比较，也不是完全相同的选模准则。
