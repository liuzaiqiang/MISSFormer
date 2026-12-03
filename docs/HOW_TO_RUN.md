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

## 多种子连续训练（仅Synapse）

参考 EMCAD 的 sh/run_seed_queue.sh，新增 MISSFormer 的同名脚本。它默认后台运行，逐个 seed 复用原训练启动器，source 后等待真实 Python PID 退出才启动下一项，不自动调用独立测试脚本、不自动选择最佳种子，也不更改训练、模型、TopN或数据划分。每个 seed 仍然独立创建实验目录、日志及榜单。

    bash sh/run_seed_queue.sh synapse 2222 3407 5678

环境覆盖对整条队列生效：

    CONDA_BASE=/home/mlf/anaconda3 CONDA_ENV_PREFIX=/home/mlf/anaconda3/envs/MISSFormer CUDA_VISIBLE_DEVICES=1 SYNAPSE_TOPK_SIZE=6 bash sh/run_seed_queue.sh synapse 2222 3407 5678

CONTINUE_ON_ERROR=0（默认）失败即停止；1则失败后继续，但队列最终状态仍为失败。RUN_PURPOSE 可填写实验目的。拒绝重复seed、越界seed及非Synapse数据集。日志位于 logs/seed_queue_synapse_时间_随机后缀/，其中 queue.log 为队列日志，queue.pid 为队列PID，status 为总体状态，results.tsv 为每个seed的退出状态及训练目录、日志。启动时打印实际路径。停止前核对队列进程身份后使用 kill -TERM <queue PID>；队列尝试向当前训练进程转发TERM，且不再启动后续seed。不要用 kill -9 作为正常停止方式。此队列只保证同一队列内部串行，不禁止独立队列或其他进程使用同一GPU。

测试仍通过 CKPT=明确权重 bash sh/start_test_synapse.sh 独立执行；固定末轮权重可用于预先规定的统一报告协议，不根据12例测试指标事后挑种子。

验收：本地 bash -n 与模拟训练进程检查通过，覆盖三种子串行、训练失败停止、启动失败后继续、TERM停止、非法/重复种子拒绝。未在真实3090Ti、Conda及Synapse数据上执行。
