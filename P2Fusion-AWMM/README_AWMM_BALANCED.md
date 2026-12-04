# AWMM 每种天气1000组、250轮实验

新建项目 P2Fusion-AWMM-balanced3000，复用p2fusion环境、本地数据及教师。使用tools/prepare_awmm_balanced.py从原训练清单固定抽样，原模型和完整Y改进模型共享同一份训练清单。雾天669组全部保留并有放回补抽331组，雨雪各无放回抽1000组。固定3000个样本位置包含2669个不同原始记录ID，跨等级仍可能共享干净场景。每轮对该固定清单打乱顺序。验证711组、测试150组复用原文件。种子3407。

## 学习率

batch32时每轮ceil(3000/32)=94批，250轮最多23500次成功更新，AMP跳步会略减少更新数。调度按成功更新计数。

按用户确认的第40/80/120/160/200轮左右衰减，每次乘0.5。默认步数为3760、7520、11280、15040、18800，由每轮批数自动计算。AMP跳步使实际达到时刻略推迟。

对应学习率依次为1e-4 → 5e-5 → 2.5e-5 → 1.25e-5 → 6.25e-6 → 3.125e-6。最终约50轮保持3.125e-6。

## 准备

将分支ZIP中的P2Fusion-AWMM目录上传为独立项目后执行：

```bash
cd /home/zj/miniconda3/envs/p2fusion/project/P2Fusion-AWMM-balanced3000
ln -s /home/zj/miniconda3/envs/p2fusion/project/P2Fusion-AWMM-originalY/nets/best_epoch_weights.pth nets/best_epoch_weights.pth
python tools/prepare_awmm_balanced.py \
  --source-splits /home/zj/miniconda3/envs/p2fusion/project/P2Fusion-AWMM-originalY/splits/awmm \
  --reference-config /home/zj/miniconda3/envs/p2fusion/project/P2Fusion-AWMM-originalY/runs/awmm_original_y_bs32_300/config_resolved.json \
  --out experiments/awmm_balanced3000_250
```

若原清单位于其他项目，只修改source-splits路径。脚本检查训练/验证/测试之间的ID、分组和干净图哈希重叠，输出sampling_report.json，保存原清单哈希与天气/等级计数。已生成的实验目录会拒绝覆盖。

配置只读取旧实验JSON，不读取融合权重。其余设置继承旧AWMM-Y实验，五项共同损失及干净教师目标保留。原模型只用原五项损失，改进模型保留FDN/DWAM和三项辅助损失。两者各自从头训练，改进模型不接着原模型权重训练。

## 检查和顺序训练

```bash
CUDA_VISIBLE_DEVICES=0 python train_awmm.py --config experiments/awmm_balanced3000_250/original.json --device cuda --smoke-test
CUDA_VISIBLE_DEVICES=0 python train_awmm.py --config experiments/awmm_balanced3000_250/adapted.json --device cuda --smoke-test
CUDA_VISIBLE_DEVICES=0 python -u tools/run_awmm_balanced.py --experiment experiments/awmm_balanced3000_250 --device cuda
```

运行目录为experiments/awmm_balanced3000_250/runs/original和runs/adapted，分别保存best.pt和last.pt。确认原模型完成250轮才启动改进模型。再次运行同一顺序命令会跳过已经完成的实验，并从未完成实验的last.pt恢复。任一子进程失败即停止，修复后重跑原命令。

两者best.pt仍分别按五项和八项验证总损失选择，测试比较需用相同评估器。样本量、天气比例、轮数及学习率共同改变，旧新实验差异不能单独归因于天气均衡。
