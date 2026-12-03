# 运行说明（未完成GPU验收）

- 安装：`bash sh/install_MISSFormer.sh`，后台执行；查看打印的install.log。
- 训练：`bash sh/start_train_synapse.sh`，默认按CONDA_ENV_PREFIX激活MISSFormer并后台启动。
- 指定GPU：`CUDA_VISIBLE_DEVICES=1 bash sh/start_train_synapse.sh`。
- 指定数据：`DATA_ROOT=/公共目录/data/Synapse bash sh/start_train_synapse.sh`。
- 测试：`CKPT=/实际实验目录/epoch_399.pth bash sh/start_test_synapse.sh`。
- 默认共享测试权重：上四级/pretrained_pth/MISSFormer/missformer_synapse.pth，需要真实存在。
- 训练产物：model_pth/Synapse/dataset_Synapse/model_MISSFormer/img_224/batch_24/epochs_400/lr_0.05/seed_1234/deterministic_1/时间随机目录。
- 无独立验证入口，保留作者18/12划分；新增test_vol在线TopN评估，不能将末轮权重称为best。
- 暂无ACDC、ColonDB入口，不提供虚假的启动命令。
- 使用 `bash -n sh/install_MISSFormer.sh`、`bash -n sh/start_train_synapse.sh`、`bash -n sh/start_test_synapse.sh` 检查语法。
- 使用 `python -m compileall -q train.py test.py trainer.py utils.py experiment_paths.py networks datasets` 检查Python语法。
- 以上命令是供服务器执行的验收步骤，并非已经通过的测试记录。

## TopN 在线观察（新增）

默认 SYNAPSE_TOPK_ENABLED=1、SYNAPSE_TOPK_SIZE=6、SYNAPSE_TOPK_DICE_THRESHOLD=0、SYNAPSE_SAVE_FINAL=1。每轮训练结束后完整12例只读 Dice 筛选；入榜候选另做一次完整推理得到 Dice/HD95/IoU/ASSD。排名用第一次 Dice，权重名用第二次 Dice百分数、HD95网格单位，候选epoch从1计数。末轮独立权重仍沿用原作者零基epoch_399.pth命名。关闭TopN仍每轮评估并保存best.pth；若只想保留榜单/最佳权重，可关闭SAVE_FINAL。历史CSV/JSONL保留已淘汰候选记录。参数版本及缓冲区检查、eval/no_grad、训练模式及随机状态恢复均在评估内执行；不使用测试标签反传或更新优化器，但用test_vol挑权重仍属于测试集模型选择，不能当独立盲测。

    CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/MISSFormer SYNAPSE_TOPK_SIZE=8 SYNAPSE_TOPK_DICE_THRESHOLD=80 bash sh/start_train_synapse.sh

安装、训练、测试都使用 CONDA_BASE 与 CONDA_ENV_PREFIX；安装按 prefix 创建环境，训练测试自动激活完整路径。默认环境 MISSFormer，不使用 transunet。尚未在真实GPU执行。
